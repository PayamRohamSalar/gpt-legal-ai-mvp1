# -*- coding: utf-8 -*-
"""
Embedding providers for Phase 2:
- LocalSentenceTransformerEmbedding using Sentence-Transformers
- OpenAIEmbedding using text-embedding models
Both expose embed_texts() and embed_query() and support L2 normalization.
"""
from __future__ import annotations
import os
import math
from typing import List, Iterable
import numpy as np

class BaseEmbedding:
    """Abstract base for embedders."""
    def embed_texts(self, texts: Iterable[str]) -> np.ndarray:
        raise NotImplementedError
    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_texts([text])[0:1][0]

def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalization."""
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms

class LocalSentenceTransformerEmbedding(BaseEmbedding):
    """Local embedding via Sentence-Transformers (e.g., intfloat/multilingual-e5-base)."""
    def __init__(self, model_name: str = "intfloat/multilingual-e5-base",
                 normalize: bool = True, batch_size: int = 64):
        from sentence_transformers import SentenceTransformer  # lazy import
        self.model = SentenceTransformer(model_name)
        self.normalize = normalize
        self.batch_size = batch_size

    def embed_texts(self, texts: Iterable[str]) -> np.ndarray:
        lst = list(texts)
        if not lst:
            return np.zeros((0, 0), dtype=np.float32)
        embs = self.model.encode(lst, batch_size=self.batch_size, show_progress_bar=False,
                                 convert_to_numpy=True, normalize_embeddings=False)
        embs = embs.astype(np.float32, copy=False)
        return _l2_normalize(embs) if self.normalize else embs

class OpenAIEmbedding(BaseEmbedding):
    """OpenAI embeddings (requires OPENAI_API_KEY)."""
    def __init__(self, model: str = "text-embedding-3-large", normalize: bool = True, batch_size: int = 1000):
        from openai import OpenAI  # lazy import
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        if not self.client.api_key:
            raise RuntimeError("OPENAI_API_KEY not set in environment.")
        self.model = model
        self.normalize = normalize
        self.batch_size = batch_size

    def embed_texts(self, texts: Iterable[str]) -> np.ndarray:
        lst = list(texts)
        if not lst:
            return np.zeros((0, 0), dtype=np.float32)
        all_vectors: List[List[float]] = []
        # batch to respect API limits and reduce latency
        for i in range(0, len(lst), self.batch_size):
            chunk = lst[i:i+self.batch_size]
            resp = self.client.embeddings.create(model=self.model, input=chunk)
            # API returns in the same order
            vecs = [d.embedding for d in resp.data]
            all_vectors.extend(vecs)
        embs = np.array(all_vectors, dtype=np.float32)
        return _l2_normalize(embs) if self.normalize else embs
