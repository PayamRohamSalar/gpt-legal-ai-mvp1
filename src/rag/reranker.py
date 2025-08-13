"""Optional cross-encoder reranker (CPU-friendly)."""
from __future__ import annotations
from dataclasses import dataclass
from typing import List

try:
    from sentence_transformers import CrossEncoder
except Exception:  # pragma: no cover
    CrossEncoder = None

from .retriever import CandidateChunk

@dataclass
class RerankerConfig:
    model_name: str = "BAAI/bge-reranker-v2-m3"

class Reranker:
    def __init__(self, cfg: RerankerConfig = RerankerConfig()):
        self.cfg = cfg
        self.model = CrossEncoder(cfg.model_name) if CrossEncoder else None

    def rerank(self, query: str, cands: List[CandidateChunk]) -> List[CandidateChunk]:
        if not self.model or not cands:
            return cands
        pairs = [(query, c.text or "") for c in cands]
        scores = self.model.predict(pairs).tolist()
        for c, s in zip(cands, scores):
            c.score = float(s)
            c.source = "rerank"
        return sorted(cands, key=lambda x: x.score, reverse=True)