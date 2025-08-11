# -*- coding: utf-8 -*-
"""
Chunker (Phase 1.4) — RAG-friendly splitting
Priority of split boundaries: Article > Note(تبصره) > Clause(بند) > Sentence
Run:
  python -m src.data_processing.chunker \
    --in data/processed/documents_parsed.json \
    --out data/processed/chunks.json \
    --report data/processed/chunking_report.json \
    --max_len 1000 --min_len 200 --overlap 100
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple

# جمله‌پران چندزبانه (فارسی و لاتین)
SENT_PUNCS = ["\n", "؟", "!", "؛", ".", "…"]

def _best_cut(text: str, start: int, max_len: int, min_len: int) -> int:
    """
    در بازه [start, start+max_len] نزدیک‌ترین مرز جمله را به انتها پیدا می‌کند.
    اگر مرزی نبود یا خیلی کوتاه بود، همان max_len را برمی‌گرداند.
    """
    L = len(text)
    end = min(L, start + max_len)
    window = text[start:end]
    # آخرین رخداد یکی از علائم جمله
    last = -1
    for ch in SENT_PUNCS:
        idx = window.rfind(ch)
        if idx > last:
            last = idx
    if last >= 0 and (last + 1) >= min_len:
        return start + last + 1
    # fallback: بریدن روی end
    return end

def _chunk_block(block_text: str, max_len: int, min_len: int, overlap: int) -> List[Tuple[int, int, str]]:
    """
    یک بلاک متنی را با قواعد اندازه و overlap به چند قطعه تقسیم می‌کند.
    خروجی: [(start_idx, end_idx, chunk_text), ...] اندیس‌ها نسبت به block_text هستند.
    """
    chunks: List[Tuple[int, int, str]] = []
    if not block_text:
        return chunks
    L = len(block_text)
    start = 0
    while start < L:
        cut = _best_cut(block_text, start, max_len, min_len)
        # جلوگیری از حلقهٔ بی‌انتها
        if cut <= start:
            cut = min(L, start + max_len)
            if cut <= start:
                break
        chunk_text = block_text[start:cut].strip()
        if not chunk_text:
            # پرش از فضای خالی
            start = cut
            continue
        # اگر خیلی کوتاه است و قبلی داریم، به قبلی بچسبانیم
        if len(chunk_text) < min_len and chunks:
            prev_s, prev_e, prev_t = chunks[-1]
            merged = (prev_s, cut, (prev_t + "\n" + chunk_text).strip())
            chunks[-1] = merged
        else:
            chunks.append((start, cut, chunk_text))
        # حرکت با overlap
        start = max(cut - overlap, start + 1)  # اطمینان از پیشرفت
    return chunks

def _blocks_from_article(article: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    از یک ماده، بلاک‌های اولویت‌دار می‌سازد:
      1) متن اصلی ماده
      2) هر تبصره به‌صورت بلاک مستقل
      3) هر بند به‌صورت بلاک مستقل
    """
    blocks: List[Dict[str, Any]] = []
    main = (article.get("content") or "").strip()
    art_no = article.get("article_number")
    if main:
        blocks.append({
            "section_type": "ماده",
            "article_number": art_no,
            "subsection_type": None,
            "subsection_number": None,
            "text": main
        })
    for ss in article.get("subsections", []):
        typ = ss.get("type")
        num = ss.get("number")
        txt = (ss.get("text") or "").strip()
        if not txt:
            continue
        if typ == "تبصره":
            blocks.append({
                "section_type": "تبصره",
                "article_number": art_no,
                "subsection_type": "تبصره",
                "subsection_number": num,
                "text": txt
            })
        elif typ == "بند":
            blocks.append({
                "section_type": "بند",
                "article_number": art_no,
                "subsection_type": "بند",
                "subsection_number": num,
                "text": txt
            })
        else:
            # سایر انواع احتمالی در آینده
            blocks.append({
                "section_type": typ or "زیربخش",
                "article_number": art_no,
                "subsection_type": typ,
                "subsection_number": num,
                "text": txt
            })
    return blocks

def _iter_blocks(parsed_doc: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    تمامی بلاک‌های یک سند را با رعایت ترتیب فصل/ماده/زیربخش برمی‌گرداند.
    """
    out: List[Dict[str, Any]] = []
    for ch in parsed_doc.get("chapters", []):
        chapter_number = ch.get("chapter_number")
        chapter_title = ch.get("chapter_title")
        for art in ch.get("articles", []):
            blocks = _blocks_from_article(art)
            for b in blocks:
                b["chapter_number"] = chapter_number
                b["chapter_title"] = chapter_title
                out.append(b)
    return out

def chunk_documents(
    parsed_docs: List[Dict[str, Any]],
    max_len: int = 1000,
    min_len: int = 200,
    overlap: int = 100
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    هستهٔ چانکینگ: از ساختار پارس‌شده، چانک‌ها را می‌سازد و گزارش تولید می‌کند.
    """
    all_chunks: List[Dict[str, Any]] = []
    report: Dict[str, Any] = {
        "total_documents": 0,
        "total_chunks": 0,
        "avg_chunk_len": 0,
        "by_section_type": {},  # ماده/تبصره/بند
        "docs": []              # آمار هر سند
    }

    for doc in parsed_docs:
        doc_id = doc.get("id")
        title = doc.get("title") or doc.get("doc_title")
        sec = doc.get("section_title")
        per_doc_count = 0
        per_doc_lens: List[int] = []
        per_doc_stype: Dict[str, int] = {}

        # شمارنده chunk درون هر سند
        seq = 1

        for block in _iter_blocks(doc):
            btext = block.get("text") or ""
            section_type = block.get("section_type") or "بخش"
            # تقسیم این بلاک به چند قطعه
            spans = _chunk_block(btext, max_len=max_len, min_len=min_len, overlap=overlap)
            for (s, e, txt) in spans:
                chunk_id = f"{doc_id}_c{seq:04d}"
                seq += 1
                chunk = {
                    "doc_id": doc_id,
                    "chunk_id": chunk_id,
                    "section_title": sec,
                    "chapter_number": block.get("chapter_number"),
                    "chapter_title": block.get("chapter_title"),
                    "section_type": section_type,                 # ماده / تبصره / بند
                    "article_number": block.get("article_number"),
                    "subsection_type": block.get("subsection_type"),
                    "subsection_number": block.get("subsection_number"),
                    "text": txt,
                    "start_idx": s,  # اندیس در متن بلاک
                    "end_idx": e
                }
                all_chunks.append(chunk)
                per_doc_count += 1
                per_doc_lens.append(len(txt))
                per_doc_stype[section_type] = per_doc_stype.get(section_type, 0) + 1

        # آمار هر سند
        avg_len = int(sum(per_doc_lens) / per_doc_count) if per_doc_count else 0
        report["docs"].append({
            "id": doc_id,
            "title": title,
            "section": sec,
            "chunks": per_doc_count,
            "avg_len": avg_len,
            "by_section_type": sorted(per_doc_stype.items(), key=lambda x: (-x[1], x[0]))
        })

        # تجمیع
        report["total_documents"] += 1
        report["total_chunks"] += per_doc_count
        for k, v in per_doc_stype.items():
            report["by_section_type"][k] = report["by_section_type"].get(k, 0) + v

    # میانگین طول کل
    if report["total_chunks"]:
        report["avg_chunk_len"] = int(sum(len(c["text"]) for c in all_chunks) / report["total_chunks"])
    else:
        report["avg_chunk_len"] = 0

    return all_chunks, report

# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Chunk parsed legal documents for RAG")
    parser.add_argument("--in", dest="in_path", default="data/processed/documents_parsed.json", help="Input parsed JSON")
    parser.add_argument("--out", dest="out_path", default="data/processed/chunks.json", help="Output chunks JSON")
    parser.add_argument("--report", dest="report_path", default="data/processed/chunking_report.json", help="Output report JSON")
    parser.add_argument("--max_len", type=int, default=1000, help="Maximum characters per chunk")
    parser.add_argument("--min_len", type=int, default=200, help="Minimum characters per chunk (merge small tails)")
    parser.add_argument("--overlap", type=int, default=100, help="Characters of overlap between adjacent chunks in a block")
    args = parser.parse_args()

    in_path = Path(args.in_path)
    if not in_path.exists():
        raise FileNotFoundError(f"Input not found: {in_path}")

    parsed_docs: List[Dict[str, Any]] = json.loads(in_path.read_text(encoding="utf-8"))
    chunks, rpt = chunk_documents(
        parsed_docs,
        max_len=args.max_len,
        min_len=args.min_len,
        overlap=args.overlap
    )

    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")

    report_path = Path(args.report_path)
    report_path.write_text(json.dumps(rpt, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[INFO] Chunks saved → {out_path} (count={len(chunks)})")
    print(f"[INFO] Report saved → {report_path}")
    print(f"[STATS] avg_len={rpt['avg_chunk_len']} | by_section_type={rpt['by_section_type']}")

if __name__ == "__main__":
    main()
