# -*- coding: utf-8 -*-
"""
Metadata Generator (Phase 1.3)
Run:
  python -m src.data_processing.metadata_generator \
    --in data/processed/individual_laws.json \
    --out data/processed/metadata.json \
    --report data/processed/metadata_report.json \
    --parsed data/processed/documents_parsed.json  # (اختیاری)
"""

from __future__ import annotations
import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

PERSIAN_DIGITS = "۰۱۲۳۴۵۶۷۸۹"
EN_DIGITS = "0123456789"
FA2EN = str.maketrans(PERSIAN_DIGITS, EN_DIGITS)

# برخی کاراکترها و فاصله‌ها
WS_RE = re.compile(r"\s+")
PARENS_CONTENT_RE = re.compile(r"\(([^)]*)\)")

# «مصوب / مصوّب + تاریخ + مرجع» — تاریخ به شکل d/m/yyyy یا dd/mm/yyyy
# مثال‌ها:
# (مصوب 22/12/1364 مجلس شورای اسلامی)
# (مصوب 5/5/1365 هیئت وزیران)
# (مصوّب 25/1/1370 هیئت وزیران)
APPROVAL_RE = re.compile(
    r"(?:مصوب|مصوّب)\s+([۰-۹0-9]{1,2})/([۰-۹0-9]{1,2})/([۰-۹0-9]{2,4})(?:\s+(.+))?$"
)

KNOWN_AUTHORITIES = [
    "مجلس شورای اسلامی",
    "هیئت وزیران",
    "شورای عالی انقلاب فرهنگی",
    "شورای عالی علوم، تحقیقات و فناوری",
    "شورای عالی علوم، تحقيقات و فناوری",
    "وزارت فرهنگ و آموزش عالی",
    "وزارت بهداشت، درمان و آموزش پزشکی",
    "سازمان برنامه و بودجه",
    "قوه قضاییه",
    "وزارت علوم، تحقیقات و فناوری",
]

# Stopwords ساده برای عنوان‌ها
STOP_WORDS = set("""
قانون آیین‌نامه آیین نامه آیین‌نامهٔ اساسنامه دستورالعمل اجرایی نحوه
مصوب مصوّب هیئت هیات وزیران کشور جمهوری اسلامی ایران اسلامی جمهوری
دانشگاه دانشگاه‌ها موسسه مؤسسه مؤسسات آموزش عالی تحقیقاتی پژوهشی حوزه
بخش دوم بخش سوم بخش چهارم بخش پنجم بخش ششم بخش هفتم بخش اول
""".split())


def to_en_digits(s: Optional[str]) -> Optional[str]:
    if s is None:
        return None
    return s.translate(FA2EN)


def _zero_pad(n: str, width: int = 2) -> str:
    return n.zfill(width)


def normalize_jalali_date(y: str, m: str, d: str) -> str:
    """
    ورودی: اعداد ممکن است فارسی/انگلیسی باشند و طول‌های 1/2/4 داشته باشند.
    خروجی: YYYY-MM-DD (همه انگلیسی)
    """
    ye = to_en_digits(y) or ""
    me = to_en_digits(m) or ""
    de = to_en_digits(d) or ""

    # سال 2 رقمی را 4 رقمی نکنیم مگر اینکه واقعاً لازم باشد؛ قوانین ما معمولاً 13xx هستند
    if len(ye) == 2:
        # فرض محافظه‌کارانه: 13 + yy
        ye = "13" + ye
    ye = _zero_pad(ye, 4)
    me = _zero_pad(me, 2)
    de = _zero_pad(de, 2)
    return f"{ye}-{me}-{de}"


def extract_approval_from_doc_title(doc_title: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """
    از doc_title، approval_date_raw, approval_date_std, approval_authority را برمی‌گرداند.
    ابتدا به دنبال پرانتزهای شامل «مصوب ...» می‌گردیم؛ در غیر اینصورت در کل عنوان.
    """
    if not doc_title:
        return None, None, None

    # 1) ابتدا داخل پرانتزها بگرد
    for m in PARENS_CONTENT_RE.finditer(doc_title):
        content = m.group(1).strip()
        am = APPROVAL_RE.search(content)
        if am:
            d, mo, y, tail = am.groups()
            std = normalize_jalali_date(y, mo, d)
            raw = f"مصوب {d}/{mo}/{y}" + (f" {tail.strip()}" if tail else "")
            authority = None
            tail_txt = (tail or "").strip()
            # تطبیق با مراجع شناخته‌شده
            for auth in KNOWN_AUTHORITIES:
                if auth in tail_txt:
                    authority = auth
                    break
            if not authority and tail_txt:
                authority = tail_txt  # اگر ناشناخته بود، همان رشته را بگذار
            return raw, std, authority

    # 2) اگر داخل پرانتز پیدا نشد، در کل عنوان بگرد
    am = APPROVAL_RE.search(doc_title)
    if am:
        d, mo, y, tail = am.groups()
        std = normalize_jalali_date(y, mo, d)
        raw = f"مصوب {d}/{mo}/{y}" + (f" {tail.strip()}" if tail else "")
        authority = None
        tail_txt = (tail or "").strip()
        for auth in KNOWN_AUTHORITIES:
            if auth in tail_txt:
                authority = auth
                break
        if not authority and tail_txt:
            authority = tail_txt
        return raw, std, authority

    return None, None, None


def guess_category(doc_id: str) -> Optional[str]:
    if not doc_id:
        return None
    if doc_id.startswith("Law_"):
        return "قانون"
    if doc_id.startswith("Reg_"):
        return "آیین‌نامه/دستورالعمل"
    if doc_id.startswith("Res_Cult_") or doc_id.startswith("Res_Cult"):
        return "مصوبات شورای عالی انقلاب فرهنگی"
    if doc_id.startswith("Res_ATF_") or doc_id.startswith("Res_ATF"):
        return "مصوبات شورای عالی عتف"
    if doc_id.startswith("Reg_MinistryATF_") or doc_id.startswith("Reg_MinistryATF"):
        return "آیین‌نامه‌ها/بخشنامه‌های وزارت علوم"
    if doc_id.startswith("Reg_Jud_") or doc_id.startswith("Reg_Jud"):
        return "آیین‌نامه‌های قوه قضاییه"
    if doc_id.startswith("Policy_") or doc_id.startswith("Policy"):
        return "سیاست‌های کلی"
    return None


def extract_keywords_from_title(doc_title: str, max_keywords: int = 5) -> List[str]:
    if not doc_title:
        return []
    # حذف پرانتز «مصوب ...»
    title_wo_parens = PARENS_CONTENT_RE.sub("", doc_title)
    # توکنیز ساده
    tokens = WS_RE.split(title_wo_parens)
    cleaned = []
    for t in tokens:
        t = t.strip("«»\"'()[]{}،؛:!؟.-—–_")
        if not t or t in STOP_WORDS or len(t) < 2:
            continue
        cleaned.append(t)
    # یکتا و حفظ ترتیب
    seen = set()
    out = []
    for t in cleaned:
        if t not in seen:
            out.append(t)
            seen.add(t)
        if len(out) >= max_keywords:
            break
    # حداقل 3 و حداکثر 7 (در صورت امکان)
    return out[: max(3, max_keywords)]


def build_id_index(parsed_docs: List[Dict[str, Any]]) -> Dict[str, Dict[str, int]]:
    """
    از documents_parsed.json یک نمایه برای شمارش‌ها می‌سازد: articles/tabareh/band
    """
    index: Dict[str, Dict[str, int]] = {}
    for d in parsed_docs:
        doc_id = d.get("id")
        arts = 0
        tab = 0
        band = 0
        for ch in d.get("chapters", []):
            for a in ch.get("articles", []):
                if a.get("article_number") is not None:
                    arts += 1
                for ss in a.get("subsections", []):
                    if ss.get("type") == "تبصره":
                        tab += 1
                    elif ss.get("type") == "بند":
                        band += 1
        index[doc_id] = {"articles": arts, "tabareh": tab, "band": band}
    return index


# ─────────────────────────────────────────────────────────────────────────────
# Core
# ─────────────────────────────────────────────────────────────────────────────

def generate_metadata(
    split_records: List[Dict[str, Any]],
    parsed_index: Optional[Dict[str, Dict[str, int]]] = None,
    max_keywords: int = 5
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for rec in split_records:
        doc_id = rec.get("id")
        section_title = rec.get("section_title")
        doc_title = rec.get("doc_title") or ""
        content = rec.get("clean_content") or rec.get("content") or ""

        # تاریخ/مرجع تصویب از doc_title
        approval_date_raw, approval_date_std, approval_authority = extract_approval_from_doc_title(doc_title)

        # طول‌ها
        length_chars = len(content) if content else 0
        length_words = len(content.split()) if content else 0

        # کلیدواژه‌ها
        keywords = extract_keywords_from_title(doc_title, max_keywords=max_keywords)

        # دسته
        category = guess_category(doc_id)

        # شمارش‌ها از parsed (اختیاری)
        articles = tabareh = band = None
        if parsed_index is not None and doc_id in parsed_index:
            counts = parsed_index[doc_id]
            articles = counts.get("articles")
            tabareh = counts.get("tabareh")
            band = counts.get("band")

        meta = {
            "id": doc_id,
            "section_title": section_title,
            "doc_title": doc_title,
            "category": category,
            "approval_date_raw": approval_date_raw,
            "approval_date_std": approval_date_std,  # YYYY-MM-DD (Jalali) - EN digits
            "approval_authority": approval_authority,
            "keywords": keywords,
            "length_words": length_words,
            "length_chars": length_chars,
        }
        if articles is not None:
            meta["articles"] = articles
        if tabareh is not None:
            meta["tabareh"] = tabareh
        if band is not None:
            meta["band"] = band

        # در صورت وجود، منبع فایل را نگه داریم
        if "source_file" in rec:
            meta["source_file"] = rec["source_file"]

        out.append(meta)
    return out


def summarize_metadata(metas: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(metas)
    auth_counter: Dict[str, int] = {}
    cat_counter: Dict[str, int] = {}
    with_date = 0
    for m in metas:
        auth = m.get("approval_authority") or "نامشخص"
        cat = m.get("category") or "نامشخص"
        auth_counter[auth] = auth_counter.get(auth, 0) + 1
        cat_counter[cat] = cat_counter.get(cat, 0) + 1
        if m.get("approval_date_std"):
            with_date += 1
    summary = {
        "total_documents": total,
        "with_approval_date": with_date,
        "authority_distribution": sorted(auth_counter.items(), key=lambda x: (-x[1], x[0])),
        "category_distribution": sorted(cat_counter.items(), key=lambda x: (-x[1], x[0])),
    }
    return summary


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Generate enriched metadata from split documents and parsed structure")
    parser.add_argument("--in", dest="in_path", default="data/processed/individual_laws.json", help="Input split JSON")
    parser.add_argument("--parsed", dest="parsed_path", default=None, help="Optional parsed JSON (documents_parsed.json)")
    parser.add_argument("--out", dest="out_path", default="data/processed/metadata.json", help="Output metadata JSON")
    parser.add_argument("--report", dest="report_path", default="data/processed/metadata_report.json", help="Output report JSON")
    parser.add_argument("--max_keywords", type=int, default=5, help="Maximum keywords to extract (min 3 applied)")
    args = parser.parse_args()

    in_path = Path(args.in_path)
    if not in_path.exists():
        raise FileNotFoundError(f"Input not found: {in_path}")

    split_records: List[Dict[str, Any]] = json.loads(in_path.read_text(encoding="utf-8"))

    # FIX: از parsed_path استفاده کن (یا هر دو اسم را پشتیبانی کن)
    parsed_arg = getattr(args, "parsed_path", None) or getattr(args, "parsed", None)
    parsed_index = None
    if parsed_arg:
        parsed_path = Path(parsed_arg)
        if parsed_path.exists():
            parsed_docs = json.loads(parsed_path.read_text(encoding="utf-8"))
            parsed_index = build_id_index(parsed_docs)
        else:
            print(f"[WARN] Parsed file not found: {parsed_path}")

    metas = generate_metadata(split_records, parsed_index=parsed_index, max_keywords=args.max_keywords)

    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metas, ensure_ascii=False, indent=2), encoding="utf-8")

    report = summarize_metadata(metas)
    report_path = Path(args.report_path)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[INFO] Metadata saved → {out_path}")
    print(f"[INFO] Report saved → {report_path}")
    print(f"[STATS] total={report['total_documents']} | with_date={report['with_approval_date']}")
    print("[STATS] top authorities:", report["authority_distribution"][:5])
    print("[STATS] categories:", report["category_distribution"])

if __name__ == "__main__":
    main()
