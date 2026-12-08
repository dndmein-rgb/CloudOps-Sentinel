
import operator
import sqlite3
from pathlib import Path
from typing import Annotated, Any, Literal, Required, TypeVar, TypedDict

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field, SecretStr
from tavily import TavilyClient

from src.config import get_settings
from src.vectorstore import get_retriever


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

class RAGState(TypedDict, total=False):
    user_question: str
    question: Required[str]
    memory: Annotated[list[str], operator.add]
    retrieval_query: str
    web_query: str
    need_retrieval: bool
    docs: list[Document]
    relevant_docs: list[Document]
    context: str
    answer: str
    support_status: Literal[
        "fully_supported", "partially_supported", "no_support", ""
    ]
    evidence: list[str]
    usefulness: Literal["useful", "not_useful", ""]
    use_reason: str
    support_retries: int
    retrieval_rewrites: int
    web_rewrites: int
    source_mode: Literal["internal", "web", "direct", "none"]
    used_web_search: bool
    trace: list[str]


# ---------------------------------------------------------------------------
# Structured output schemas
# ---------------------------------------------------------------------------

class RetrieveDecision(BaseModel):
    should_retrieve: bool


class RelevanceDecision(BaseModel):
    is_relevant: bool


class SupportDecision(BaseModel):
    status: Literal["fully_supported", "partially_supported", "no_support"]
    evidence: list[str] = Field(default_factory=list)


class UsefulnessDecision(BaseModel):
    status: Literal["useful", "not_useful"]
    reason: str


class QueryRewrite(BaseModel):
    query: str


# Generic type for structured Pydantic output.
T = TypeVar("T", bound=BaseModel)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _secret_value(value: str | SecretStr | None) -> str:
    """Return the raw value of a string or SecretStr configuration field."""
    if isinstance(value, SecretStr):
        return value.get_secret_value()
    return value or ""


def _llm() -> ChatGoogleGenerativeAI:
    """Create the configured Gemini chat model."""
    settings = get_settings()
    api_key = _secret_value(settings.google_api_key)

    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY is not configured")

    return ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=api_key,
        temperature=0,
    )


def _structured_output(
    schema: type[T],
    messages: Any,
) -> T:
    """
    Invoke a structured-output model and validate its result.

    LangChain may type the result as a dictionary or Pydantic model.
    model_validate() normalizes either representation into schema.
    """
    raw = _llm().with_structured_output(schema).invoke(messages)
    return schema.model_validate(raw)


def _invoke_text(messages: Any) -> str:
    """Invoke the LLM and return its textual response."""
    response = _llm().invoke(messages)
    return response.text


def _trace(state: RAGState, item: str) -> list[str]:
    return [*(state.get("trace") or []), item]


def _format_context(docs: list[Document]) -> str:
    blocks: list[str] = []

    for i, doc in enumerate(docs, 1):
        meta = doc.metadata or {}

        if meta.get("source_type") == "web":
            head = (
                f"[WEB {i}] "
                f"{meta.get('title', '')} | {meta.get('url', '')}"
            )
        else:
            title = (
                meta.get("title")
                or meta.get("document_name")
                or meta.get("source", "")
            )
            head = f"[INTERNAL {i}] {title}"

            if meta.get("page") is not None:
                head += f" | page {int(meta['page']) + 1}"

        blocks.append(f"{head}\n{doc.page_content}")

    return "\n\n---\n\n".join(blocks)


def _memory_text(state: RAGState, limit: int = 4) -> str:
    items = state.get("memory") or []

    if not items:
        return "No previous conversation context."

    return "\n\n".join(items[-limit:])


# ---------------------------------------------------------------------------
# Memory and question contextualization
# ---------------------------------------------------------------------------

def contextualize_question(state: RAGState) -> dict[str, Any]:
    history = _memory_text(state)
    user_question = state.get("user_question") or state.get("question", "")

    if not state.get("memory"):
        return {
            "question": user_question,
            "trace": _trace(state, "Memory: new incident session"),
        }

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Rewrite the newest user message as a standalone cloud-operations "
                "question using the previous conversation only when needed. "
                "Preserve service names, symptoms, errors, and constraints. "
                "If the message already stands alone, return it unchanged. "
                "Do not answer the question.",
            ),
            (
                "human",
                "Previous conversation:\n{history}\n\nNewest message:\n{question}",
            ),
        ]
    )

    out = _structured_output(
        QueryRewrite,
        prompt.format_messages(
            history=history,
            question=user_question,
        ),
    )

    return {
        "question": out.query,
        "trace": _trace(
            state,
            f"Memory contextualized question: {out.query}",
        ),
    }


def commit_memory(state: RAGState) -> dict[str, Any]:
    user_question = state.get("user_question") or state.get("question", "")
    answer = state.get("answer", "")
    route = state.get("source_mode", "none")

    entry = f"User: {user_question}\nAssistant ({route}): {answer}"

    return {
        "memory": [entry],
        "trace": _trace(state, "SQLite memory checkpoint updated"),
    }


# ---------------------------------------------------------------------------
# Retrieval decision
# ---------------------------------------------------------------------------

def decide_retrieval(state: RAGState) -> dict[str, Any]:
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You decide whether the question needs retrieval. Choose true "
                "for cloud operations, production incidents, service runbooks, "
                "deployment procedures, infrastructure behavior, troubleshooting "
                "steps, specific/current technical facts, or whenever evidence "
                "is needed. Choose false only for generic technical explanations "
                "that can safely be answered from general knowledge. "
                "If unsure choose true.",
            ),
            ("human", "Question: {question}"),
        ]
    )

    out = _structured_output(
        RetrieveDecision,
        prompt.format_messages(question=state["question"]),
    )

    return {
        "need_retrieval": out.should_retrieve,
        "trace": _trace(
            state,
            f"Retrieval decision: {out.should_retrieve}",
        ),
    }


def route_after_decide(
    state: RAGState,
) -> Literal["direct", "retrieve"]:
    return "retrieve" if state.get("need_retrieval", True) else "direct"


# ---------------------------------------------------------------------------
# Direct answer
# ---------------------------------------------------------------------------

def generate_direct(state: RAGState) -> dict[str, Any]:
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Answer briefly from general technical knowledge only. "
                "Do not invent organization-specific infrastructure, runbooks, "
                "credentials, incident history, or deployment procedures.",
            ),
            ("human", "{question}"),
        ]
    )

    answer = _invoke_text(
        prompt.format_messages(question=state["question"])
    )

    return {
        "answer": answer,
        "source_mode": "direct",
        "trace": _trace(state, "Generated direct answer"),
    }


# ---------------------------------------------------------------------------
# Internal document retrieval
# ---------------------------------------------------------------------------

def retrieve_internal(state: RAGState) -> dict[str, Any]:
    query = state.get("retrieval_query") or state["question"]
    docs = get_retriever().invoke(query)

    for doc in docs:
        doc.metadata = {
            **(doc.metadata or {}),
            "source_type": "internal",
        }

    return {
        "docs": docs,
        "relevant_docs": [],
        "source_mode": "internal",
        "trace": _trace(
            state,
            f"Internal retrieval: {len(docs)} chunks",
        ),
    }


# ---------------------------------------------------------------------------
# Document relevance grading
# ---------------------------------------------------------------------------

def grade_relevance(state: RAGState) -> dict[str, Any]:
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Judge relevance at the topic/evidence level. A document is "
                "relevant when it contains information useful for answering "
                "the user's question. Do not require the exact final answer. "
                "Be strict about unrelated content.",
            ),
            (
                "human",
                "Question:\n{question}\n\nDocument:\n{document}",
            ),
        ]
    )

    relevant: list[Document] = []
    docs = state.get("docs", [])

    for doc in docs:
        try:
            decision = _structured_output(
                RelevanceDecision,
                prompt.format_messages(
                    question=state["question"],
                    document=doc.page_content[:7000],
                ),
            )

            if decision.is_relevant:
                relevant.append(doc)

        except Exception as exc:
            # Do not silently treat a grading failure as a relevance result.
            # Record it and continue grading the remaining documents.
            print(f"Relevance grading failed: {exc}")

    mode = state.get("source_mode", "internal")

    return {
        "relevant_docs": relevant,
        "trace": _trace(
            state,
            f"Relevance grade ({mode}): "
            f"{len(relevant)}/{len(docs)} relevant",
        ),
    }


def route_after_relevance(
    state: RAGState,
) -> Literal["generate", "rewrite_internal", "rewrite_web", "no_answer"]:
    if state.get("relevant_docs"):
        return "generate"

    settings = get_settings()

    if state.get("source_mode") == "web":
        if state.get("web_rewrites", 0) < settings.max_web_rewrites:
            return "rewrite_web"
        return "no_answer"

    if state.get("retrieval_rewrites", 0) < settings.max_retrieval_rewrites:
        return "rewrite_internal"

    return "rewrite_web"


# ---------------------------------------------------------------------------
# Query rewriting
# ---------------------------------------------------------------------------

def rewrite_internal_query(state: RAGState) -> dict[str, Any]:
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Rewrite the operations question for semantic vector retrieval "
                "over internal cloud runbooks, SOPs, postmortems, architecture "
                "notes, and troubleshooting documents. Use 6-18 words, preserve "
                "service names and error symptoms, add useful operations "
                "keywords, remove filler, and do not answer.",
            ),
            (
                "human",
                "Question: {question}\nPrevious query: {previous}",
            ),
        ]
    )

    out = _structured_output(
        QueryRewrite,
        prompt.format_messages(
            question=state["question"],
            previous=state.get("retrieval_query", ""),
        ),
    )

    return {
        "retrieval_query": out.query,
        "retrieval_rewrites": state.get("retrieval_rewrites", 0) + 1,
        "docs": [],
        "relevant_docs": [],
        "trace": _trace(
            state,
            f"Rewrote internal query: {out.query}",
        ),
    }


def rewrite_web_query(state: RAGState) -> dict[str, Any]:
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Rewrite the question into a concise internet search query "
                "of 6-14 words. Preserve important entities. Add recency wording "
                "when the question asks for latest/current/today. Do not answer.",
            ),
            (
                "human",
                "Question: {question}\nPrevious web query: {previous}",
            ),
        ]
    )

    out = _structured_output(
        QueryRewrite,
        prompt.format_messages(
            question=state["question"],
            previous=state.get("web_query", ""),
        ),
    )

    return {
        "web_query": out.query,
        "web_rewrites": state.get("web_rewrites", 0) + 1,
        "docs": [],
        "relevant_docs": [],
        "trace": _trace(
            state,
            f"Prepared internet search query: {out.query}",
        ),
    }


# ---------------------------------------------------------------------------
# Web search
# ---------------------------------------------------------------------------

def web_search(state: RAGState) -> dict[str, Any]:
    settings = get_settings()
    api_key = _secret_value(settings.tavily_api_key)

    if not api_key:
        return {
            "docs": [],
            "relevant_docs": [],
            "source_mode": "web",
            "used_web_search": False,
            "trace": _trace(
                state,
                "Internet search unavailable: TAVILY_API_KEY missing",
            ),
        }

    client = TavilyClient(api_key=api_key)
    query = state.get("web_query") or state["question"]

    response = client.search(
        query=query,
        search_depth="advanced",
        max_results=5,
        include_answer=False,
    )

    docs: list[Document] = []

    for result in response.get("results", []):
        content = result.get("content", "")

        if not content:
            continue

        docs.append(
            Document(
                page_content=content,
                metadata={
                    "source_type": "web",
                    "source": result.get("url", ""),
                    "url": result.get("url", ""),
                    "title": result.get("title", ""),
                },
            )
        )

    return {
        "docs": docs,
        "relevant_docs": [],
        "source_mode": "web",
        "used_web_search": True,
        "trace": _trace(
            state,
            f"Internet search: {len(docs)} results",
        ),
    }


# ---------------------------------------------------------------------------
# Answer generation from evidence
# ---------------------------------------------------------------------------

def generate_from_context(state: RAGState) -> dict[str, Any]:
    context = _format_context(state.get("relevant_docs", []))

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are CloudOps Sentinel, an enterprise cloud operations "
                "and incident-response copilot. Answer using only the supplied "
                "evidence. Prefer private runbooks, SOPs, architecture notes, "
                "and postmortems when present. If the evidence comes from the "
                "web, clearly label it as external guidance and never present "
                "it as an organization-specific procedure. Do not invent "
                "infrastructure facts, credentials, commands, or incident "
                "history. Provide concise, actionable troubleshooting guidance "
                "and preserve any cautions contained in the evidence.",
            ),
            (
                "human",
                "Question:\n{question}\n\nEvidence:\n{context}",
            ),
        ]
    )

    answer = _invoke_text(
        prompt.format_messages(
            question=state["question"],
            context=context,
        )
    )

    return {
        "answer": answer,
        "context": context,
        "support_retries": 0,
        "trace": _trace(
            state,
            f"Generated answer from {state.get('source_mode', '')} evidence",
        ),
    }


# ---------------------------------------------------------------------------
# Answer support verification
# ---------------------------------------------------------------------------

def check_support(state: RAGState) -> dict[str, Any]:
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Verify whether every meaningful claim in the answer is "
                "supported by the supplied evidence. Return fully_supported "
                "only when all important claims are grounded; partially_supported "
                "when some claims are grounded but some are not; no_support "
                "when key claims are unsupported. Evidence excerpts should be short.",
            ),
            (
                "human",
                "Question:\n{question}\n\nAnswer:\n{answer}\n\nEvidence:\n{context}",
            ),
        ]
    )

    out = _structured_output(
        SupportDecision,
        prompt.format_messages(
            question=state["question"],
            answer=state.get("answer", ""),
            context=state.get("context", ""),
        ),
    )

    return {
        "support_status": out.status,
        "evidence": out.evidence,
        "trace": _trace(
            state,
            f"Support check: {out.status}",
        ),
    }


def route_after_support(
    state: RAGState,
) -> Literal["usefulness", "revise"]:
    if state.get("support_status") == "fully_supported":
        return "usefulness"

    if state.get("support_retries", 0) >= get_settings().max_support_retries:
        return "usefulness"

    return "revise"


# ---------------------------------------------------------------------------
# Answer revision
# ---------------------------------------------------------------------------

def revise_answer(state: RAGState) -> dict[str, Any]:
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Rewrite the answer so every factual claim is directly "
                "supported by the provided evidence. Remove unsupported "
                "interpretation and speculation. Still answer the question "
                "naturally; do not mention this verification process.",
            ),
            (
                "human",
                "Question:\n{question}\n\nCurrent answer:\n{answer}\n\nEvidence:\n{context}",
            ),
        ]
    )

    answer = _invoke_text(
        prompt.format_messages(
            question=state["question"],
            answer=state.get("answer", ""),
            context=state.get("context", ""),
        )
    )

    return {
        "answer": answer,
        "support_retries": state.get("support_retries", 0) + 1,
        "trace": _trace(state, "Revised answer for grounding"),
    }


# ---------------------------------------------------------------------------
# Answer usefulness grading
# ---------------------------------------------------------------------------

def check_usefulness(state: RAGState) -> dict[str, Any]:
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Judge only whether the answer directly addresses the user's "
                "question. Do not re-grade factual grounding. Return useful "
                "or not_useful and a one-line reason.",
            ),
            (
                "human",
                "Question:\n{question}\n\nAnswer:\n{answer}",
            ),
        ]
    )

    out = _structured_output(
        UsefulnessDecision,
        prompt.format_messages(
            question=state["question"],
            answer=state.get("answer", ""),
        ),
    )

    return {
        "usefulness": out.status,
        "use_reason": out.reason,
        "trace": _trace(
            state,
            f"Usefulness check: {out.status}",
        ),
    }


def route_after_usefulness(
    state: RAGState,
) -> Literal["end", "rewrite_internal", "rewrite_web", "no_answer"]:
    if state.get("usefulness") == "useful":
        return "end"

    settings = get_settings()

    if state.get("source_mode") == "internal":
        if state.get("retrieval_rewrites", 0) < settings.max_retrieval_rewrites:
            return "rewrite_internal"
        return "rewrite_web"

    if (
        state.get("source_mode") == "web"
        and state.get("web_rewrites", 0) < settings.max_web_rewrites
    ):
        return "rewrite_web"

    return "no_answer"


# ---------------------------------------------------------------------------
# No-answer fallback
# ---------------------------------------------------------------------------

def no_answer(state: RAGState) -> dict[str, Any]:
    return {
        "answer": (
            "I could not find enough reliable runbook or external evidence "
            "to recommend a safe troubleshooting action."
        ),
        "source_mode": "none",
        "trace": _trace(
            state,
            "Stopped: no reliable answer found",
        ),
    }


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def build_graph():
    graph = StateGraph(RAGState)

    graph.add_node("contextualize", contextualize_question)
    graph.add_node("decide_retrieval", decide_retrieval)
    graph.add_node("direct", generate_direct)
    graph.add_node("retrieve", retrieve_internal)
    graph.add_node("grade", grade_relevance)
    graph.add_node("rewrite_internal", rewrite_internal_query)
    graph.add_node("rewrite_web", rewrite_web_query)
    graph.add_node("web_search", web_search)
    graph.add_node("generate", generate_from_context)
    graph.add_node("support", check_support)
    graph.add_node("revise", revise_answer)
    graph.add_node("usefulness", check_usefulness)
    graph.add_node("no_answer", no_answer)
    graph.add_node("commit_memory", commit_memory)

    graph.add_edge(START, "contextualize")
    graph.add_edge("contextualize", "decide_retrieval")

    graph.add_conditional_edges(
        "decide_retrieval",
        route_after_decide,
        {
            "direct": "direct",
            "retrieve": "retrieve",
        },
    )

    graph.add_edge("direct", "commit_memory")
    graph.add_edge("retrieve", "grade")

    graph.add_conditional_edges(
        "grade",
        route_after_relevance,
        {
            "generate": "generate",
            "rewrite_internal": "rewrite_internal",
            "rewrite_web": "rewrite_web",
            "no_answer": "no_answer",
        },
    )

    graph.add_edge("rewrite_internal", "retrieve")
    graph.add_edge("rewrite_web", "web_search")
    graph.add_edge("web_search", "grade")
    graph.add_edge("generate", "support")

    graph.add_conditional_edges(
        "support",
        route_after_support,
        {
            "usefulness": "usefulness",
            "revise": "revise",
        },
    )

    graph.add_edge("revise", "support")

    graph.add_conditional_edges(
        "usefulness",
        route_after_usefulness,
        {
            "end": "commit_memory",
            "rewrite_internal": "rewrite_internal",
            "rewrite_web": "rewrite_web",
            "no_answer": "no_answer",
        },
    )

    graph.add_edge("no_answer", "commit_memory")
    graph.add_edge("commit_memory", END)

    db_path = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "langgraph_memory.sqlite"
    )
    db_path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(
        str(db_path),
        check_same_thread=False,
    )

    checkpointer = SqliteSaver(conn)
    checkpointer.setup()

    return graph.compile(checkpointer=checkpointer)


# ---------------------------------------------------------------------------
# Source formatting
# ---------------------------------------------------------------------------

def _sources(docs: list[Document]) -> list[dict[str, Any]]:
    seen: set[tuple[Any, ...]] = set()
    output: list[dict[str, Any]] = []

    for doc in docs or []:
        metadata = doc.metadata or {}

        source_type = (
            "web"
            if metadata.get("source_type") == "web"
            else "internal"
        )

        key = (
            source_type,
            metadata.get("url") or metadata.get("source"),
            metadata.get("page"),
        )

        if key in seen:
            continue

        seen.add(key)

        page = (
            int(metadata["page"]) + 1
            if source_type == "internal"
            and metadata.get("page") is not None
            else None
        )

        output.append(
            {
                "type": source_type,
                "title": (
                    metadata.get("title")
                    or metadata.get("document_name")
                    or ""
                ),
                "source": metadata.get("source") or "",
                "url": metadata.get("url") if source_type == "web" else None,
                "page": page,
            }
        )

    return output


# ---------------------------------------------------------------------------
# Public execution function
# ---------------------------------------------------------------------------

_graph = None


def run_self_rag(question: str, thread_id: str) -> dict[str, Any]:
    global _graph

    if _graph is None:
        _graph = build_graph()

    initial: RAGState = {
        "user_question": question,
        "question": question,
        "memory": [],
        "retrieval_query": question,
        "web_query": "",
        "docs": [],
        "relevant_docs": [],
        "context": "",
        "answer": "",
        "support_status": "",
        "evidence": [],
        "usefulness": "",
        "use_reason": "",
        "support_retries": 0,
        "retrieval_rewrites": 0,
        "web_rewrites": 0,
        "source_mode": "internal",
        "used_web_search": False,
        "trace": [],
    }

    result = _graph.invoke(
        initial,
        config={
            "configurable": {"thread_id": thread_id},
            "recursion_limit": 60,
        },
    )

    mode = result.get("source_mode", "none")

    route = {
        "internal": "Private Runbooks",
        "web": "Internet Search",
        "direct": "General Knowledge",
        "none": "No Reliable Evidence",
    }.get(mode, mode)

    return {
        "answer": result.get("answer", ""),
        "route": route,
        "used_web_search": bool(result.get("used_web_search")),
        "support_status": result.get("support_status", ""),
        "usefulness": result.get("usefulness", ""),
        "sources": _sources(result.get("relevant_docs", [])),
        "trace": result.get("trace", []),
        "thread_id": thread_id,
        "memory_turns": len(result.get("memory", [])),
    }
