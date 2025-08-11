# -*- coding: utf-8 -*-
"""
Document Parser (Phase 1.3/1.4 friendly) — فصل/ماده/تبصره/بند
Run as a module:
  python -m src.data_processing.document_parser \
      --in data/processed/processed_texts.json \
      --out data/processed/documents_parsed.json \
      --report data/processed/parsing_report.json
"""

from __future__ import annotations
import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Any, Tuple


# ─────────────────────────────────────────────────────────────────────────────
# Regexes (پوشش شکل‌های متداول)
# ─────────────────────────────────────────────────────────────────────────────
# فصل (مثل: "فصل اول", "فصل دوم: عنوان فصل")
CHAPTER_RE = re.compile(
    r"^فصل\s+([^\n:–—-]+)(?:\s*[:\-–—]\s*(.*))?\s*$",
    flags=re.M
)

# ماده (پشتیبانی از «ماده واحده» یا «ماده ۱» با ارقام فارسی/لاتین)
ARTICLE_RE = re.compile(
    r"^ماده\s*(?:واحده|[۰-۹0-9]+)\s*(?:[.:：\-–—)]\s*)?",
    flags=re.M
)

# استخراج شماره ماده (یا «واحده») از هِدینگ
ARTICLE_NUM_RE = re.compile(
    r"^ماده\s*(?P<num>واحده|[۰-۹0-9]+)",
    flags=re.M
)

# تبصره (شماره اختیاری)
TABREH_RE = re.compile(
    r"^تبصره\s*([۰-۹0-9]*)\s*(?:[.:：\-–—)]\s*)?",
    flags=re.M
)

# بند (شماره/حرف اختیاری – پوشش حروف فارسی و ارقام)
BAND_RE = re.compile(
    r"^بند\s*([آ-یA-Za-z۰-۹0-9]+)?\s*(?:[).:：\-–—]\s*)?",
    flags=re.M
)

# پاورقی ساده (دلخواه)
FOOTNOTE_RE = re.compile(
    r"^\s*\[(\d+)\]\s*(.+)$",
    flags=re.M
)


# ─────────────────────────────────────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────────────────────────────────────
def _slice_blocks_by_positions(text: str, positions: List[Tuple[int, int, Any]]) -> List[Tuple[int, int]]:
    """
    Given sorted match start positions, produce (start, end) spans.
    `positions` items are (start_index, end_index, matchobj).
    """
    if not positions:
        return [(0, len(text))]
    spans: List[Tuple[int, int]] = []
    for i, (s, e, m) in enumerate(positions):
        start = s
        end = positions[i + 1][0] if i + 1 < len(positions) else len(text)
        spans.append((start, end))
    return spans


def _find_positions(pattern: re.Pattern, text: str) -> List[Tuple[int, int, Any]]:
    return [(m.start(), m.end(), m) for m in pattern.finditer(text)]


def _first_line(text: str, start: int) -> Tuple[str, int, int]:
    """
    Returns (line_text, line_start, line_end) for the first line that starts at/after 'start'.
    """
    line_start = text.rfind("\n", 0, start) + 1
    line_end = text.find("\n", start)
    if line_end == -1:
        line_end = len(text)
    return text[line_start:line_end], line_start, line_end


def _strip_heading_from_block(text: str, heading_start: int) -> Tuple[str, str]:
    """
    دریافت بلوکی که از heading شروع می‌شود و حذف خط هِدینگ از آن.
    خروجی: (heading_line, body_without_heading)
    """
    heading_line, _, heading_line_end = _first_line(text, heading_start)
    body = text[heading_line_end + 1:] if heading_line_end + 1 < len(text) else ""
    return heading_line.strip(), body.strip()


def _extract_article_number(heading_line: str) -> str | None:
    m = ARTICLE_NUM_RE.match(heading_line.strip())
    if not m:
        return None
    return m.group("num")


def _split_subsections(article_body: str) -> Tuple[str, List[Dict[str, Any]]]:
    """
    تبصره/بندها را به عنوان زیربخش استخراج می‌کند و متن اصلی ماده را بدون آنها برمی‌گرداند.
    """
    markers = _find_positions(TABREH_RE, article_body) + _find_positions(BAND_RE, article_body)
    markers.sort(key=lambda x: x[0])

    if not markers:
        return article_body.strip(), []

    subs: List[Dict[str, Any]] = []
    for i, (s, e, m) in enumerate(markers):
        end = markers[i + 1][0] if i + 1 < len(markers) else len(article_body)
        block = article_body[s:end].strip()
        typ = "تبصره" if m.re is TABREH_RE else "بند"

        number = None
        if typ == "تبصره":
            mm = TABREH_RE.match(block)
            if mm:
                number = mm.group(1) or None
        else:
            mm = BAND_RE.match(block)
            if mm:
                number = mm.group(1) or None

        subs.append({"type": typ, "number": number, "text": block})

    # متن اصلی ماده بدون زیربخش‌ها (قسمت پیش از اولین مارکر)
    main_start = 0
    main_end = markers[0][0]
    main_text = article_body[main_start:main_end].strip()
    return main_text, subs


def _split_articles(chapter_text: str) -> List[Dict[str, Any]]:
    """
    فصل را به مواد تقسیم می‌کند.
    اگر ماده‌ای پیدا نشود، کل فصل به صورت یک 'article' بدون شماره برمی‌گردد.
    """
    matches = _find_positions(ARTICLE_RE, chapter_text)
    if not matches:
        return [{
            "article_number": None,
            "content": chapter_text.strip(),
            "subsections": [],
            "notes": []
        }]

    articles: List[Dict[str, Any]] = []
    spans = _slice_blocks_by_positions(chapter_text, matches)
    for (s, e, m), (bs, be) in zip(matches, spans):
        # بلوک از شروع هِدینگ ماده تا قبل از ماده بعدی
        block = chapter_text[s:be]
        heading_line, body = _strip_heading_from_block(block, 0 if True else s)  # s داخل block = 0
        num = _extract_article_number(heading_line)  # "واحده" یا عدد
        main_text, subs = _split_subsections(body)
        articles.append({
            "article_number": num,
            "content": main_text,
            "subsections": subs,
            "notes": []
        })
    return articles


def _split_chapters(text: str) -> List[Dict[str, Any]]:
    """
    سند را به فصل‌ها تقسیم می‌کند؛ اگر فصل پیدا نشود، کل متن یک فصل واحد محسوب می‌شود.
    """
    matches = _find_positions(CHAPTER_RE, text)
    if not matches:
        return [{"chapter_number": None, "chapter_title": None, "text": text}]

    chapters: List[Dict[str, Any]] = []
    spans = _slice_blocks_by_positions(text, matches)
    for (s, e, m), (bs, be) in zip(matches, spans):
        ch_num = m.group(1).strip() if m.group(1) else None
        ch_title = m.group(2).strip() if m.group(2) else None
        ch_text = text[bs:be].strip()
        chapters.append({"chapter_number": f"فصل {ch_num}" if ch_num else None,
                         "chapter_title": ch_title,
                         "text": ch_text})
    return chapters


def _extract_footnotes(text: str) -> List[str]:
    return [m.group(0).strip() for m in FOOTNOTE_RE.finditer(text)]


def parse_document(rec: Dict[str, Any]) -> Dict[str, Any]:
    """
    ورودی رکوردی از processed_texts (یا individual_laws):
      { id, section_title, doc_title, content?, clean_content? }
    خروجی: ساختار پارس‌شده شامل فصل/مواد/زیربخش‌ها.
    """
    doc_id = rec.get("id")
    section_title = rec.get("section_title")
    title = rec.get("doc_title")  # همان عنوان سند
    text = rec.get("clean_content") or rec.get("content") or ""

    # در صورت وجود خط ابتدایی "بخش ..." آن را حذف کنیم (ما section_title را جدا داریم)
    lines = [ln for ln in text.splitlines()]
    if lines and lines[0].strip().startswith("بخش"):
        text = "\n".join(lines[1:])

    # فصل‌ها
    chapters_raw = _split_chapters(text)

    parsed_chapters: List[Dict[str, Any]] = []
    total_articles = 0
    total_tabareh = 0
    total_band = 0

    for ch in chapters_raw:
        articles = _split_articles(ch["text"])
        parsed_articles = []
        for a in articles:
            total_articles += 1 if a.get("article_number") is not None else 0
            # شمارش زیربخش‌ها
            for ss in a.get("subsections", []):
                if ss.get("type") == "تبصره":
                    total_tabareh += 1
                elif ss.get("type") == "بند":
                    total_band += 1

            parsed_articles.append({
                "article_number": a.get("article_number"),
                "content": a.get("content", ""),
                "subsections": a.get("subsections", []),
                "notes": a.get("notes", [])
            })

        parsed_chapters.append({
            "chapter_number": ch.get("chapter_number"),
            "chapter_title": ch.get("chapter_title"),
            "articles": parsed_articles
        })

    footnotes = _extract_footnotes(text)

    parsed = {
        "id": doc_id,
        "section_title": section_title,
        "title": title,
        "approval_date": None,          # استخراج دقیق تاریخ/مرجع در metadata_generator انجام می‌شود
        "approval_date_std": None,      # (در این مرحله خالی بماند)
        "chapters": parsed_chapters,
        "footnotes": footnotes,
        "num_articles": total_articles
    }

    # گزارش داخلی برای این سند
    per_doc_stats = {
        "id": doc_id,
        "title": title,
        "chapters": len(parsed_chapters),
        "articles": total_articles,
        "tabareh": total_tabareh,
        "band": total_band,
        "warnings": []
    }
    if total_articles == 0:
        per_doc_stats["warnings"].append("هیچ ماده‌ای شناسایی نشد (بررسی regex یا cleaning لازم است).")

    return parsed, per_doc_stats


# ─────────────────────────────────────────────────────────────────────────────
# IO / CLI
# ─────────────────────────────────────────────────────────────────────────────
def parse_all(in_path: Path, out_path: Path, report_path: Path, limit: int | None = None) -> None:
    if not in_path.exists():
        raise FileNotFoundError(f"Input not found: {in_path}")

    records: List[Dict[str, Any]] = json.loads(in_path.read_text(encoding="utf-8"))
    if limit is not None:
        records = records[:limit]

    all_parsed: List[Dict[str, Any]] = []
    report_items: List[Dict[str, Any]] = []

    for rec in records:
        parsed, stats = parse_document(rec)
        all_parsed.append(parsed)
        report_items.append(stats)

    # خروجی‌ها
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_parsed, ensure_ascii=False, indent=2), encoding="utf-8")

    # گزارش کلی
    total_docs = len(all_parsed)
    total_chapters = sum(len(p.get("chapters", [])) for p in all_parsed)
    total_articles = sum(p.get("num_articles", 0) for p in all_parsed)
    total_tabareh = sum(r.get("tabareh", 0) for r in report_items)
    total_band = sum(r.get("band", 0) for r in report_items)

    summary = {
        "total_documents": total_docs,
        "total_chapters": total_chapters,
        "total_articles": total_articles,
        "total_tabareh": total_tabareh,
        "total_band": total_band,
        "docs": report_items
    }
    report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[INFO] Parsed {total_docs} docs → {out_path}")
    print(f"[INFO] Report saved → {report_path}")
    print(f"[STATS] chapters={total_chapters} | articles={total_articles} | tabareh={total_tabareh} | band={total_band}")


def main():
    parser = argparse.ArgumentParser(description="Parse legal documents into Chapter/Article/Subsections")
    parser.add_argument("--in",  dest="in_path",  default="data/processed/processed_texts.json", help="Input JSON (from text_processor)")
    parser.add_argument("--out", dest="out_path", default="data/processed/documents_parsed.json", help="Output JSON (parsed structure)")
    parser.add_argument("--report", dest="report_path", default="data/processed/parsing_report.json", help="Parsing report JSON")
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N documents (for testing)")
    args = parser.parse_args()

    in_path = Path(args.in_path)
    out_path = Path(args.out_path)
    report_path = Path(args.report_path)

    parse_all(in_path, out_path, report_path, limit=args.limit)


if __name__ == "__main__":
    main()
