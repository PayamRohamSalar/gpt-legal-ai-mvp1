"""Post-process raw LLM answer and assemble citations & JSON payload."""
from __future__ import annotations
from typing import Dict, List, Tuple

from ..core.database import SQLite
from .context_builder import ContextPack

class AnswerBuilder:
    def __init__(self, db: SQLite | None = None):
        self.db = db or SQLite()

    def build(self, raw_text: str, ctx: ContextPack) -> Tuple[str, Dict]:
        # Final text (already legal-formatted by prompt). We append a citation table.
        citation_lines: List[str] = ["\nمنابع و استنادات:"]
        citations_json: List[Dict] = []
        for cid in ctx.used_chunks:
            meta = self.db.get_chunk(cid) or {}
            doc = self.db.get_doc(meta.get("doc_id", "")) or {}
            label = ctx.citation_map.get(cid, "[]")
            section = (meta.get("section_type") or "").strip()
            art = (meta.get("article_number") or "").strip()
            title = doc.get("doc_title", "عنوان نامشخص")
            line = f"{label} {title} — {section} {art} — chunk_id={cid}"
            citation_lines.append(line)
            citations_json.append({
                "chunk_id": cid,
                "doc_id": meta.get("doc_id"),
                "doc_title": title,
                "section_type": section,
                "article_number": art,
                "citation_label": label,
            })
        final_text = raw_text.strip() + "\n\n" + "\n".join(citation_lines)
        payload = {
            "answer_text": raw_text.strip(),
            "citations": citations_json,
            "used_chunks": ctx.used_chunks,
            "meta": {"retrieval": {"k_vec": None, "k_kw": None, "reranker": None}},
        }
        return final_text, payload