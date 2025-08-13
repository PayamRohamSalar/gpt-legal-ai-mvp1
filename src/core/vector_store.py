# File: src/core/vector_store.py
from __future__ import annotations
from typing import Optional, List, Dict, Any

import chromadb
from chromadb.utils import embedding_functions
from ..core.config import settings

class ChromaStore:
    def __init__(self, collection: Optional[str] = None, persist_dir: Optional[str] = None):
        self.client = chromadb.PersistentClient(path=str(persist_dir or settings.VECTOR_DIR))
        self._supports_text_query = True  # assume EF path

        # Prepare EF (E5 model)
        self._ef = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=settings.EMBED_LOCAL_MODEL,
            normalize_embeddings=settings.EMBED_NORMALIZE,
        )

        name = collection or settings.CHROMA_COLLECTION
        try:
            # Preferred path: bind EF to collection (Option A)
            self.collection = self.client.get_or_create_collection(
                name=name,
                embedding_function=self._ef,
            )
            self._supports_text_query = True
        except ValueError as e:
            # Handle "embedding function conflict"
            msg = str(e).lower()
            if "embedding function" in msg and "conflict" in msg:
                # Fallback: open existing collection WITHOUT EF
                self.collection = self.client.get_collection(name=name)  # no EF
                self._supports_text_query = False
            else:
                raise

        # local embedder for fallback query_embeddings path
        # (Ensures we can compute query embeddings if EF is not bound)
        try:
            from sentence_transformers import SentenceTransformer
            self._local_embedder = SentenceTransformer(settings.EMBED_LOCAL_MODEL)
            self._local_embedder_norm = settings.EMBED_NORMALIZE
        except Exception:
            self._local_embedder = None
            self._local_embedder_norm = True

    def query_texts(self, query_texts: List[str], n_results: int = 8, where: Optional[Dict[str, Any]] = None):
        params = dict(n_results=n_results)
        if where: params["where"] = where

        if self._supports_text_query:
            return self.collection.query(query_texts=query_texts, **params)

        # Fallback: compute embeddings locally then query by embeddings
        if self._local_embedder is None:
            raise RuntimeError("No embedding function bound and local embedder unavailable.")
        qe = self._local_embedder.encode(query_texts, normalize_embeddings=self._local_embedder_norm)
        return self.collection.query(query_embeddings=qe, **params)

    def query_embeddings(self, query_embeddings, n_results: int = 8, where: Optional[Dict[str, Any]] = None):
        params = dict(n_results=n_results)
        if where: params["where"] = where
        return self.collection.query(query_embeddings=query_embeddings, **params)
