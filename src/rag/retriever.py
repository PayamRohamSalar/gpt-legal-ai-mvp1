# File: src/rag/retriever.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from ..core.config import settings
from ..core.vector_store import ChromaStore


# -------------------------
# Data structures
# -------------------------
@dataclass
class CandidateChunk:
    """Container for a retrieved legal text chunk."""
    chunk_id: str
    doc_id: Optional[str]
    text: str
    score: float
    metadata: Dict[str, Any]
    section_type: Optional[str] = None
    article_number: Optional[str] = None


@dataclass
class RetrieverConfig:
    """Lightweight config snapshot for the retriever."""
    top_k_vec: int = settings.TOP_K_VEC
    top_k_keyword: int = settings.TOP_K_KEYWORD  # reserved for future hybrid path
    hybrid: bool = settings.HYBRID_SEARCH
    use_e5_prefix: bool = settings.USE_E5_PREFIX


# -------------------------
# Retriever
# -------------------------
class Retriever:
    """Vector retriever over Chroma that returns a list of CandidateChunk."""

    def __init__(self, cfg: RetrieverConfig, store: Optional[ChromaStore] = None) -> None:
        self.cfg = cfg
        self.store = store or ChromaStore()

    # ---- helpers ----
    def _prep_query(self, q: str) -> str:
        """Apply E5-style prefix if requested by config."""
        return f"query: {q}" if self.cfg.use_e5_prefix else q

    @staticmethod
    def _ensure_batch(res: Dict[str, Any]) -> Dict[str, Any]:
        """Ensure 2D shape [batch][items] in Chroma response."""
        def _get2(key: str) -> List[List[Any]]:
            val = res.get(key, [[]])
            if isinstance(val, list) and (len(val) > 0) and isinstance(val[0], list):
                return val  # already [batch][items]
            # convert flat -> 2D
            return [val if isinstance(val, list) else [val]]
        out = {
            "ids": _get2("ids"),
            "documents": _get2("documents"),
            "metadatas": _get2("metadatas"),
            "distances": _get2("distances"),
        }
        return out

    @staticmethod
    def _score_from_distance(dist: Optional[float]) -> float:
        """Convert Chroma distance to a descending score. Fallback-safe."""
        if dist is None:
            return 0.0
        try:
            d = float(dist)
        except Exception:
            return 0.0
        # Generic monotonic transform: higher=better
        # If distance is cosine distance in [0,2], use (1 - d) as a simple heuristic.
        return 1.0 - d

    @staticmethod
    def _extract_doc_id(meta: Dict[str, Any]) -> Optional[str]:
        for k in ("doc_id", "document_id", "documentId", "source_id"):
            if k in meta and meta[k]:
                return str(meta[k])
        return None

    @staticmethod
    def _extract_section(meta: Dict[str, Any]) -> Optional[str]:
        for k in ("section_type", "section", "type"):
            if k in meta and meta[k]:
                return str(meta[k])
        return None

    @staticmethod
    def _extract_article(meta: Dict[str, Any]) -> Optional[str]:
        for k in ("article_number", "article", "materia", "ماده"):
            if k in meta and meta[k]:
                return str(meta[k])
        return None

    def _to_candidates(self, res: Dict[str, Any]) -> List[CandidateChunk]:
        """Convert Chroma batched result (batch size 1) into CandidateChunk list."""
        res = self._ensure_batch(res)
        ids = res["ids"][0] if res["ids"] else []
        docs = res["documents"][0] if res["documents"] else []
        metas = res["metadatas"][0] if res["metadatas"] else []
        dists = res["distances"][0] if res["distances"] else []

        n = min(
            len(ids),
            len(docs) if isinstance(docs, list) else 0,
            len(metas) if isinstance(metas, list) else 0,
        )
        out: List[CandidateChunk] = []
        for i in range(n):
            cid = str(ids[i])
            text = docs[i] if (i < len(docs) and docs[i] is not None) else ""
            meta = metas[i] if (i < len(metas) and metas[i] is not None) else {}
            dist = dists[i] if (i < len(dists)) else None
            score = self._score_from_distance(dist)
            out.append(
                CandidateChunk(
                    chunk_id=cid,
                    doc_id=self._extract_doc_id(meta),
                    text=text,
                    score=score,
                    metadata=meta,
                    section_type=self._extract_section(meta),
                    article_number=self._extract_article(meta),
                )
            )
        return out

    # ---- public API ----
    def retrieve(self, query: str, filters: Optional[Dict[str, Any]] = None) -> List[CandidateChunk]:
        """Retrieve top-k vector candidates as CandidateChunk list."""
        q = self._prep_query(query)

        # Vector search (ChromaStore decides text vs. embedding path internally)
        vec_res = self.store.query_texts([q], n_results=self.cfg.top_k_vec, where=filters or None)

        # Convert to normalized candidates
        candidates = self._to_candidates(vec_res)

        # (Optional) Hybrid keyword path reserved for future:
        # if self.cfg.hybrid:
        #     kw_res = <FTS5/BM25 results>
        #     candidates = self._merge_vec_keyword(candidates, kw_res)

        return candidates
