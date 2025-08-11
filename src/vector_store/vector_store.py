# -*- coding: utf-8 -*-
"""
ChromaDB vector store wrapper:
- persistent client/collection
- upsert embeddings with metadata
- semantic_search with optional metadata filter (where)
"""
from __future__ import annotations
from pathlib import Path
from typing import List, Dict, Any, Optional

import numpy as np

class VectorStore:
    """Manage a persistent Chroma collection for chunk embeddings."""
    def __init__(self, persist_dir: Path, collection_name: str = "legal_chunks"):
        import chromadb
        from chromadb.config import Settings

        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        # Compatibility with newer/older Chroma clients
        try:
            self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        except Exception:
            self.client = chromadb.Client(Settings(persist_directory=str(self.persist_dir)))
        self.collection = self.client.get_or_create_collection(name=collection_name)
        self.collection_name = collection_name

    def reset_collection(self) -> None:
        """Delete and recreate the collection (dev only)."""
        name = self.collection_name
        self.client.delete_collection(name)
        self.collection = self.client.get_or_create_collection(name=name)

    def upsert_embeddings(
        self,
        ids: List[str],
        embeddings: np.ndarray,
        metadatas: List[Dict[str, Any]],
        documents: Optional[List[str]] = None
    ) -> int:
        """Upsert precomputed embeddings and (optionally) raw docs (snippets)."""
        if isinstance(embeddings, np.ndarray):
            emb_list = embeddings.tolist()
        else:
            emb_list = embeddings
        self.collection.upsert(
            ids=ids,
            embeddings=emb_list,
            metadatas=metadatas,
            documents=documents
        )
        return len(ids)

    def semantic_search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 10,
        where: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Query by vector with optional metadata filter."""
        q = query_embedding.reshape(1, -1).tolist()
        kwargs = {"query_embeddings": q, "n_results": top_k}
        if where:  # only pass where if it's a non-empty dict
            kwargs["where"] = where
        res = self.collection.query(**kwargs)

        return res
