# File: src/rag/answer_builder.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional
import re

from .retriever import CandidateChunk
from ..core.config import settings


@dataclass
class AnswerResult:
    """Final answer bundle."""
    answer_text: str
    json_payload: Dict[str, Any]
    validation: Dict[str, Any]


# -------- helpers --------
def _norm_doc_title(meta: Dict[str, Any], fallback: Optional[str] = None) -> str:
    """Normalize a document title from metadata fields."""
    for key in ("doc_title", "title", "document_title", "name", "نام_سند", "عنوان"):
        val = meta.get(key)
        if val:
            return str(val)
    return fallback or "سند بدون‌عنوان"


def _norm_section_type(meta: Dict[str, Any], fallback: Optional[str] = None) -> str:
    """Normalize section type (e.g., ماده/تبصره/بند)."""
    for key in ("section_type", "type", "نوع"):
        val = meta.get(key)
        if val:
            return str(val)
    return fallback or ""


def _norm_article_number(meta: Dict[str, Any], fallback: Optional[str] = None) -> str:
    """Normalize article/number."""
    for key in ("article_number", "article", "شماره", "number", "num", "ماده"):
        val = meta.get(key)
        if val:
            return str(val)
    return fallback or ""


def _chunk_text_map(chunks: List[CandidateChunk]) -> Dict[str, str]:
    return {c.chunk_id: (c.text or "") for c in chunks}


_REF_PATTERN = re.compile(r"\[(\d+)\]")


def _validate_quotes(quotes: List[Dict[str, Any]], text_by_chunk_id: Dict[str, str]) -> List[str]:
    """Ensure every quote is a substring of its chunk text."""
    errs: List[str] = []
    for q in quotes:
        cid = q.get("chunk_id")
        quote = (q.get("quote") or "").strip()
        body = text_by_chunk_id.get(cid, "")
        if quote and quote not in body:
            errs.append(f"Quote not found in chunk_id={cid}")
    return errs


def _validate_refs_in_answer(answer_text: str, ref_set: set) -> List[str]:
    """Check that every [n] used in the answer points to an existing reference."""
    errs: List[str] = []
    for m in _REF_PATTERN.finditer(answer_text or ""):
        n = int(m.group(1))
        if n not in ref_set:
            errs.append(f"Reference [${n}] not present in citation map")
    return errs


# -------- main API --------
def build_answer(
    model_text: str,
    used_chunks: List[CandidateChunk],
    citation_map: Dict[str, int],
    quotes: List[Dict[str, Any]],
) -> AnswerResult:
    """
    Build the final answer payload:
    - Produce normalized citations array
    - Validate quotes
    - Validate [n] references in model_text
    """
    # Build citations
    citations: List[Dict[str, Any]] = []
    ref_set = set()
    for c in used_chunks:
        ref = citation_map.get(c.chunk_id)
        if not ref:
            continue
        ref_set.add(ref)
        meta = c.metadata or {}
        citations.append({
            "ref": ref,
            "doc_id": c.doc_id,
            "title": _norm_doc_title(meta, fallback=c.doc_id or "—"),
            "section_type": _norm_section_type(meta, fallback=c.section_type),
            "article_number": _norm_article_number(meta, fallback=c.article_number),
            "chunk_id": c.chunk_id,
        })

    # Sort citations by ref
    citations.sort(key=lambda x: x["ref"])

    # Validation: quotes & refs
    text_map = _chunk_text_map(used_chunks)
    quote_errs = _validate_quotes(quotes, text_map)
    ref_errs = _validate_refs_in_answer(model_text, ref_set)

    payload = {
        "answer_text": model_text,
        "citations": citations,
        "used_chunks": [c.chunk_id for c in used_chunks],
        "quotes": quotes,
    }
    validation = {
        "quote_mismatches": quote_errs,
        "bad_refs": ref_errs,
        "ok": (len(quote_errs) == 0 and len(ref_errs) == 0),
    }
    return AnswerResult(answer_text=model_text, json_payload=payload, validation=validation)
