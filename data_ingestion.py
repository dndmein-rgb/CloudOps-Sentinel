from src.config import get_settings
from src.db import init_db
from src.vault import DOCUMENTS_DIR, sync_seed_documents
from src.vectorstore import ensure_index


def main():
    s = get_settings()

    if not s.google_api_key:
        raise RuntimeError("GOOGLE_API_KEY is missing. Add it to your .env file.")
    if not s.pinecone_api_key:
        raise RuntimeError("PINECONE_API_KEY is missing. Add it to your .env file.")

    print("=" * 68)
    print("CloudOps Sentinel - Runbook Vault Sync")
    print("=" * 68)
    print(f"Embedding model   : {s.embedding_model} ({s.embedding_dimension}d)")
    print(f"Pinecone index    : {s.pinecone_index_name}")
    print(f"Pinecone namespace: {s.pinecone_namespace}")
    print(f"Seed directory    : {DOCUMENTS_DIR}")
    print()

    init_db()
    ensure_index()
    print("[1/2] Pinecone index is ready.")

    result = sync_seed_documents()
    print(f"[2/2] Added {len(result['added'])}, already present {len(result['skipped'])}.")
    for name in result["added"]:
        print(f"      + {name}")


if __name__ == "__main__":
    main()