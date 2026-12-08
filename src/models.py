from typing import Literal

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=2000)
    thread_id: str = Field(..., min_length=3, max_length=120)


class SourceItem(BaseModel):
    type: Literal["internal", "web"]
    title: str = ""
    source: str = ""
    url: str | None = None
    page: int | None = None


class ChatResponse(BaseModel):
    answer: str
    route: str
    used_web_search: bool
    support_status: str = ""
    usefulness: str = ""
    sources: list[SourceItem] = []
    trace: list[str] = []
    thread_id: str
    memory_turns: int = 0


class UploadResponse(BaseModel):
    filename: str
    chunks_indexed: int
    namespace: str
