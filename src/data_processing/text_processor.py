# -*- coding: utf-8 -*-
"""
Text Processor (Phase 1.2) — Persian legal text cleaning
Run as a module:
  python -m src.data_processing.text_processor --in data/processed/individual_laws.json --out data/processed/processed_texts.json
"""

from __future__ import annotations
import argparse
import json
import re
from pathlib import Path
from typing import List, Dict, Any


# ---------- Character maps & helpers ----------

# ی/ک عربی → فارسی
ARABIC_TO_PERSIAN_MAP = {
    "\u064a": "ی",  # ي
    "\u0643": "ک",  # ك
}

# حذف/جایگزینی نویسه‌های مزاحم
INVISIBLE_CHARS_RE = re.compile(r"[\u200c\u200d\u200e\u200f\u202a-\u202e\u2066-\u2069]")  # ZWNJ/ZWS & bidi marks
MULTISPACE_RE = re.compile(r"[ \t\f\v]+")
SP_BEFORE_EOL_RE = re.compile(r"[ \t]+\n")
EOL_BEFORE_SP_RE = re.compile(r"\n[ \t]+")
NBSP_RE = re.compile(r"\xa0")

# یکدست‌سازی فاصله پیرامون علائم
PUNCT_SPACE_RULES = [
    (re.compile(r"\s+([،؛:!؟\)])"), r"\1"),   # حذف فاصله قبل از علائم پایانی
    (re.compile(r"([\(])\s+"), r"\1"),        # حذف فاصله بعد از (
    (re.compile(r"([،؛:!؟])([^\s])"), r"\1 \2"),  # یک فاصله بعد از علائم
]

# نرمال‌سازی خط تیره/کشیده
DASHES_RE = re.compile(r"[–—]+")
# یکدست‌سازی سه‌نقطه
ELLIPSIS_RE = re.compile(r"\.{3,}")

# ارقام فارسی/انگلیسی
PERSIAN_DIGITS = "۰۱۲۳۴۵۶۷۸۹"
EN_DIGITS = "0123456789"
FA2EN = str.maketrans(PERSIAN_DIGITS, EN_DIGITS)
EN2FA = str.maketrans(EN_DIGITS, PERSIAN_DIGITS)


def unify_persian_letters(text: str) -> str:
    if not text:
        return text
    for src, dst in ARABIC_TO_PERSIAN_MAP.items():
        text = text.replace(src, dst)
    return text


def normalize_spaces(text: str) -> str:
    if not text:
        return text
    text = NBSP_RE.sub(" ", text)
    text = INVISIBLE_CHARS_RE.sub("", text)
    text = MULTISPACE_RE.sub(" ", text)
    text = SP_BEFORE_EOL_RE.sub("\n", text)
    text = EOL_BEFORE_SP_RE.sub("\n", text)
    return text.strip()


def normalize_punctuation(text: str) -> str:
    if not text:
        return text
    text = DASHES_RE.sub("—", text)     # یکدست به dash بلند
    text = ELLIPSIS_RE.sub("…", text)   # سه‌نقطه
    for rx, rep in PUNCT_SPACE_RULES:
        text = rx.sub(rep, text)
    return text


def keep_persian_digits(text: str) -> str:
    """تضمین اینکه اگر عدد انگلیسی آمده، به فارسی برگردد (برای ظاهر متن)."""
    if not text:
        return text
    return text.translate(EN2FA)


def to_meta_form(value: str) -> str:
    """نسخه مناسب متادیتا: فقط ارقام را انگلیسی می‌کند (متن را دست نمی‌زند)."""
    if value is None:
        return value
    return value.translate(FA2EN)


def clean_text(text: str) -> str:
    """Pipeline تمیزکاری اصلی: حروف + فاصله + علائم + حفظ ارقام فارسی."""
    if not text:
        return text
    txt = unify_persian_letters(text)
    txt = normalize_spaces(txt)
    txt = normalize_punctuation(txt)
    # در پایان، اگر عدد انگلیسی هست به فارسی برگردان (ظاهر متن حقوقی)
    txt = keep_persian_digits(txt)
    return txt


# ---------- I/O ----------

def process_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    انتظار داریم رکوردها حداقل این فیلدها را داشته باشند:
      id, section_title, doc_title, content
    خروجی: همان رکوردها + clean_content
    """
    out = []
    for rec in records:
        content = rec.get("content", "")
        clean = clean_text(content)
        new_rec = {
            **rec,
            "clean_content": clean
        }
        out.append(new_rec)
    return out


def main():
    parser = argparse.ArgumentParser(description="Persian text cleaner for legal documents")
    parser.add_argument("--in", dest="in_path", default="data/processed/individual_laws.json", help="Input JSON (split records)")
    parser.add_argument("--out", dest="out_path", default="data/processed/processed_texts.json", help="Output JSON with clean_content")
    parser.add_argument("--preview", action="store_true", help="Print a short preview diff for first 2 records")
    args = parser.parse_args()

    in_path = Path(args.in_path)
    out_path = Path(args.out_path)
    if not in_path.exists():
        raise FileNotFoundError(f"Input not found: {in_path}")

    records = json.loads(in_path.read_text(encoding="utf-8"))
    processed = process_records(records)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(processed, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[INFO] Processed {len(processed)} records → {out_path}")

    if args.preview and processed:
        print("\n[PREVIEW] First record before/after:")
        print("ID:", records[0].get("id"))
        print("Title:", records[0].get("doc_title"))
        print("---- BEFORE ----")
        print((records[0].get("content") or "")[:500])
        print("---- AFTER  ----")
        print((processed[0].get("clean_content") or "")[:500])


if __name__ == "__main__":
    main()
