# File: scripts/migrate_chroma_collection.py
"""
Migrate a Chroma collection to a new one that has an embedding_function bound.
- Reads all items from OLD collection (ids, documents, metadatas, embeddings if available)
- Creates NEW collection with EF (SentenceTransformer / E5)
- Adds items to NEW; if embeddings are present, reuses them; otherwise lets EF compute.
Usage:
  python -m scripts.migrate_chroma_collection --old legal_chunks --new legal_chunks_e5
"""

import argparse
import math
from typing import List

import chromadb
from chromadb.utils import embedding_functions
from src.core.config import settings

def batched(iterable, n=100):
    for i in range(0, len(iterable), n):
        yield iterable[i : i + n]

def run(old_name: str, new_name: str, batch: int = 128):
    client = chromadb.PersistentClient(path=str(settings.VECTOR_DIR))
    old = client.get_collection(name=old_name)  # open WITHOUT EF (as persisted)

    # Prepare NEW with EF
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=settings.EMBED_LOCAL_MODEL,
        normalize_embeddings=settings.EMBED_NORMALIZE,
    )
    new = client.get_or_create_collection(name=new_name, embedding_function=ef)

    # List all ids
    # Chroma lacks direct count in some versions; do a full pull with include=['metadatas']
    all = old.get(include=['metadatas', 'documents'], limit=10_000)  # adjust if needed
    ids: List[str] = all["ids"]
    docs: List[str] = all.get("documents") or []
    metas = all.get("metadatas") or []

    # Try to fetch embeddings
    with_emb = old.get(include=['embeddings'], ids=ids)
    have_emb = (with_emb is not None) and (with_emb.get("embeddings") is not None) and len(with_emb["embeddings"]) == len(ids)
    embs = with_emb["embeddings"] if have_emb else None

    for chunk_ids in batched(ids, n=batch):
        idxs = [ids.index(cid) for cid in chunk_ids]
        batch_docs = [docs[i] if i < len(docs) else None for i in idxs]
        batch_metas = [metas[i] if i < len(metas) else None for i in idxs]
        batch_embs = [embs[i] for i in idxs] if have_emb else None

        # Build kwargs
        kwargs = dict(ids=chunk_ids, metadatas=batch_metas)
        if batch_embs is not None:
            kwargs["embeddings"] = batch_embs
            # documents are optional when embeddings provided
            if any(d is not None for d in batch_docs):
                kwargs["documents"] = batch_docs
        else:
            # let EF compute from documents
            kwargs["documents"] = batch_docs

        new.add(**kwargs)

    print(f"Migration done: {len(ids)} records copied from '{old_name}' to '{new_name}'.")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--batch", type=int, default=128)
    args = ap.parse_args()
    run(args.old, args.new, args.batch)
