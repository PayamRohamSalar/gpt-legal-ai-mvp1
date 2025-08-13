# File: src/rag/context_builder.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple, Optional
import re

from ..core.config import settings
from .retriever import CandidateChunk


@dataclass
class ContextPack:
    """Container for context fed into the LLM."""
    context_text: str
    context_blocks: List[str]          # individual labeled blocks for prompts.py
    used_chunks: List[CandidateChunk]
    citation_map: Dict[str, int]       # chunk_id -> [n]
    quotes: List[Dict[str, Any]]       # {"chunk_id": str, "ref": int, "quote": str}


def _group_by_doc(cands: List[CandidateChunk]) -> Dict[str, List[CandidateChunk]]:
    groups: Dict[str, List[CandidateChunk]] = {}
    for c in cands:
        key = c.doc_id or f"__no_doc__:{c.chunk_id}"
        groups.setdefault(key, []).append(c)
    # sort inside each group by score desc
    for k in groups:
        groups[k].sort(key=lambda x: x.score, reverse=True)
    return groups


def _round_robin_pick(groups: Dict[str, List[CandidateChunk]], max_items: int) -> List[CandidateChunk]:
    """Pick chunks round-robin across documents to increase diversity."""
    picked: List[CandidateChunk] = []
    heads = {k: 0 for k in groups}
    while len(picked) < max_items:
        progressed = False
        for k in list(groups.keys()):
            i = heads[k]
            if i < len(groups[k]):
                picked.append(groups[k][i])
                heads[k] += 1
                progressed = True
                if len(picked) >= max_items:
                    break
        if not progressed:
            break
    return picked


_SENT_SPLIT = re.compile(r"[\.!\؟\!؛\n]")  # simple Persian/Arabic punctuation


def _find_snippet(text: str, keywords: Tuple[str, ...], max_chars: int = 300) -> str:
    """Return 1–2 sentences around the first keyword occurrence; fallback to the beginning."""
    if not text:
        return ""
    # Normalize
    hay = text.strip()
    # Try keyword search
    idx = -1
    lower = hay.lower()
    for kw in keywords:
        i = lower.find(kw.lower())
        if i != -1 and (idx == -1 or i < idx):
            idx = i
    # Split into sentences
    parts = [s.strip() for s in _SENT_SPLIT.split(hay) if s.strip()]
    if not parts:
        return hay[:max_chars]

    if idx == -1:
        # No keyword found; take first 1–2 sentences
        snip = " ".join(parts[:2])
        return snip[:max_chars]

    # Map char-index to sentence window
    # Re-assemble to locate which sentence contains idx
    pos = 0
    target_sent = 0
    for j, s in enumerate(parts):
        pos_end = pos + len(s)
        if pos <= idx <= pos_end:
            target_sent = j
            break
        pos = pos_end + 1  # account for split char
    # Take target ± 1 sentence
    win = parts[max(0, target_sent - 1): min(len(parts), target_sent + 2)]
    snip = " ".join(win).strip()
    return snip[:max_chars]


def build_context(
    candidates: List[CandidateChunk],
    max_chars: int = None,
    per_doc_limit: int = 2,
    snippet_keywords: Tuple[str, ...] = ("عضویت", "شرایط", "هیئت", "امنا", "انتصاب", "تبصره", "ماده"),
    snippet_max_chars: int = 300,
) -> ContextPack:
    """
    Build a context pack:
    - Round-robin across documents, up to per_doc_limit each
    - Stop when total characters exceed max_chars
    - Assign [n] labels
    - Extract short quote snippets per chunk
    """
    max_chars = max_chars or settings.MAX_CONTEXT_CHARS

    # Group & pick round-robin with per-doc cap
    groups = _group_by_doc(candidates)
    # First pick up to per_doc_limit per document
    staged: List[CandidateChunk] = []
    for doc_id, arr in groups.items():
        staged.extend(arr[:per_doc_limit])
    # If still not enough (due to small K), do full round-robin on remaining
    if len(staged) < len(candidates):
        remaining_by_doc = {k: v[per_doc_limit:] for k, v in groups.items()}
        staged += _round_robin_pick(remaining_by_doc, max_items=max(0, settings.TOP_K_VEC - len(staged)))

    # Enforce char budget
    used: List[CandidateChunk] = []
    total = 0
    for c in staged:
        t = c.text or ""
        if total + len(t) > max_chars:
            break
        used.append(c)
        total += len(t)

    # Assign [n]
    citation_map: Dict[str, int] = {}
    context_blocks: List[str] = []
    quotes: List[Dict[str, Any]] = []

    for idx, c in enumerate(used, start=1):
        citation_map[c.chunk_id] = idx

        # Prepare header for each block
        doc_name = c.metadata.get("doc_title") or c.metadata.get("title") or c.doc_id or "سند نامشخص"
        section = c.section_type or c.metadata.get("section_type") or ""
        article = c.article_number or c.metadata.get("article_number") or ""
        header_parts = [f"[{idx}] {doc_name}".strip()]
        if section:
            header_parts.append(section)
        if article:
            header_parts.append(str(article))
        header = " — ".join([p for p in header_parts if p])

        block = f"{header}\n{c.text.strip()}"
        context_blocks.append(block)

        # Quote snippet
        q = _find_snippet(c.text, keywords=snippet_keywords, max_chars=snippet_max_chars)
        if q:
            quotes.append({"chunk_id": c.chunk_id, "ref": idx, "quote": q})

    context_text = "\n\n".join(context_blocks)

    return ContextPack(
        context_text=context_text,
        context_blocks=context_blocks,
        used_chunks=used,
        citation_map=citation_map,
        quotes=quotes,
    )
