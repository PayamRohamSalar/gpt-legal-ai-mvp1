"""Builds context with diversity and size control."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple

from ..core.config import settings
from .retriever import CandidateChunk

@dataclass
class ContextPack:
    context_text: str
    used_chunks: List[str]
    citation_map: Dict[str, str]  # chunk_id -> [n]

class ContextBuilder:
    def __init__(self, max_chars: int = settings.MAX_CONTEXT_CHARS):
        self.max_chars = max_chars

    def build(self, cands: List[CandidateChunk]) -> ContextPack:
        # Diversify by doc_id (round-robin)
        by_doc: Dict[str, List[CandidateChunk]] = {}
        for c in cands:
            by_doc.setdefault(c.doc_id, []).append(c)
        for v in by_doc.values():
            v.sort(key=lambda x: x.score, reverse=True)
        order: List[CandidateChunk] = []
        while any(by_doc.values()):
            for doc_id in list(by_doc.keys()):
                if by_doc[doc_id]:
                    order.append(by_doc[doc_id].pop(0))
            # stop if too many
            if len(order) >= len(cands):
                break
        # Assemble with labels
        context_parts: List[str] = []
        used: List[str] = []
        labels: Dict[str, str] = {}
        for i, c in enumerate(order, start=1):
            snippet = (c.text or "").strip()
            if not snippet:
                continue
            piece = f"[{i}] «{c.section_type or ''} {c.article_number or ''}» — {snippet}"
            if sum(len(p) for p in context_parts) + len(piece) > self.max_chars:
                break
            context_parts.append(piece)
            used.append(c.chunk_id)
            labels[c.chunk_id] = f"[{i}]"
        ctx = "\n\n".join(context_parts)
        return ContextPack(ctx, used, labels)