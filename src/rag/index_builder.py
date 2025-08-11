# -*- coding: utf-8 -*-
"""
End-to-end index builder for Phase 2:
- Load metadata.json and chunks.json
- Upsert into SQLite
- Create embeddings for each chunk.text
- Upsert vectors + metadata into Chroma
- Record index version into kv
"""
from __future__ import annotations
import json
import time
from pathlib import Path
from typing import Dict, Any, List, Iterable, Tuple

import numpy as np
from tqdm import tqdm

from src.storage.database import Database
from src.vector_store.vector_store import VectorStore
from src.llm.embeddings import BaseEmbedding

def _read_json_array(path: Path) -> List[Dict[str, Any]]:
    """Read a JSON array file fully into memory."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def build_index(
    chunks_path: Path,
    meta_path: Path,
    db_path: Path,
    vstore_dir: Path,
    embedder: BaseEmbedding,
    collection_name: str = "legal_chunks",
    batch_size: int = 64,
    record_version: bool = True
) -> Dict[str, Any]:
    t0 = time.time()
    db = Database(db_path)
    db.init_db()

    # --- load and upsert documents ---
    metas = _read_json_array(meta_path)
    n_docs = db.upsert_documents(metas)
    # --- load and upsert chunks ---
    chunks = _read_json_array(chunks_path)
    n_chunks = db.upsert_chunks(chunks)

    # --- vector store ---
    vs = VectorStore(vstore_dir, collection_name=collection_name)

    # --- build and upsert embeddings in batches ---
    ids: List[str] = []
    texts: List[str] = []
    metadatas: List[Dict[str, Any]] = []

    total_upserted = 0
    for c in tqdm(chunks, desc="Embedding & Upsert", unit="chunk"):
        ids.append(c["chunk_id"])
        texts.append(c.get("text", "") or "")
        metadatas.append({
            "chunk_id": c.get("chunk_id"),
            "doc_id": c.get("doc_id"),
            "section_title": c.get("section_title"),
            "chapter_number": c.get("chapter_number"),
            "chapter_title": c.get("chapter_title"),
            "section_type": c.get("section_type"),
            "article_number": c.get("article_number"),
            "subsection_type": c.get("subsection_type"),
            "subsection_number": c.get("subsection_number"),
        })

        if len(ids) >= batch_size:
            embs = embedder.embed_texts(texts)
            total_upserted += vs.upsert_embeddings(ids, embs, metadatas, documents=None)
            ids.clear(); texts.clear(); metadatas.clear()

    if ids:
        embs = embedder.embed_texts(texts)
        total_upserted += vs.upsert_embeddings(ids, embs, metadatas, documents=None)
        ids.clear(); texts.clear(); metadatas.clear()

    t1 = time.time()

    if record_version:
        db.set_kv("meta", "index_version", str(int(t1)))
        db.set_kv("meta", "index_built_docs", str(n_docs))
        db.set_kv("meta", "index_built_chunks", str(n_chunks))

    # quick sanity search (optional): embed a trivial query and ensure non-empty results
    try:
        q_emb = embedder.embed_query("آیین‌نامه اجرایی")
        _res = vs.semantic_search(q_emb, top_k=3, where=None)
        sample_ok = len(_res.get("ids", [[]])[0]) > 0
    except Exception:
        sample_ok = False

    return {
        "documents_in_db": n_docs,
        "chunks_in_db": n_chunks,
        "vectors_in_store": total_upserted,
        "duration_sec": round(t1 - t0, 2),
        "sample_search_ok": sample_ok
    }
