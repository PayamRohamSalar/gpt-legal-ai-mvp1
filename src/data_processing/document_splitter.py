# src/data_processing/document_splitter.py
import json
import re
from pathlib import Path
from docx import Document
from tqdm import tqdm

# ────────────────────────────────────────────────────────────────────────────────
# تنظیمات بخش‌ها بر اساس نام فایل
#   - بخش‌ها از روی پیشوند نام فایل (Part1_, Part2_, ...) تشخیص داده می‌شوند.
#   - برای هر بخش، section_title و پیشوند ID تعیین می‌گردد.
# ────────────────────────────────────────────────────────────────────────────────
SECTION_CONFIG = {
    "Part1": {"section_title": "بخش اول: سیاست‌های کلی حوزه پژوهش و فناوری", "id_prefix": "Policy"},
    "Part2": {"section_title": "بخش دوم: قوانین حوزه پژوهش و فناوری", "id_prefix": "Law"},
    "Part3": {"section_title": "بخش سوم: آیین‌نامه‌ها و دستورالعمل‌ها", "id_prefix": "Reg"},
    "Part4": {"section_title": "بخش چهارم: مصوبات شورای عالی انقلاب فرهنگی", "id_prefix": "Res_Cult"},
    "Part5": {"section_title": "بخش پنجم: مصوبات شورای عالی علوم، تحقیقات و فناوری (عتف)", "id_prefix": "Res_ATF"},
    "Part6": {"section_title": "بخش ششم: آیین‌نامه‌ها و بخشنامه‌های وزارت علوم", "id_prefix": "Reg_MinistryATF"},
    "Part7": {"section_title": "بخش هفتم: آیین‌نامه‌های قوه قضاییه", "id_prefix": "Reg_Jud"},
}

# مسیرهای ورودی/خروجی (در فاز ۱)
RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

OUT_INDIVIDUAL = PROCESSED_DIR / "individual_laws.json"
OUT_METADATA = PROCESSED_DIR / "metadata.json"

# الگوها
STAR_SEP_RE = re.compile(r"^\*{4,}\s*$")  # خط جداکننده از ستاره‌ها
APPROVAL_PAREN_RE = re.compile(r"\((\s*مصوب[^)]*)\)")  # مانند: (مصوب 22/12/1364 مجلس شورای اسلامی)
APPROVAL_LINE_RE = re.compile(r"^\s*\((\s*مصوب[^)]*)\)\s*$")  # اگر خط جداگانه فقط (مصوب...) باشد

def read_paragraphs(doc_path: Path):
    doc = Document(doc_path)
    return [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]

def detect_part_key(doc_path: Path) -> str:
    # مثال: Part2_Legals.docx → Part2
    return doc_path.stem.split("_")[0]

def split_by_star(paragraphs):
    """تقسیم سند با خط ستاره‌ای به چند سند مستقل."""
    parts, current = [], []
    for para in paragraphs:
        if STAR_SEP_RE.match(para):
            if current:
                parts.append("\n".join(current).strip())
                current = []
        else:
            current.append(para)
    if current:
        parts.append("\n".join(current).strip())
    return parts

def extract_titles_and_body(text: str, fixed_section_title: str):
    """
    خروجی:
      section_title: همان fixed_section_title (بدون افزودن مصوب)
      doc_title: عنوان سند + در صورت وجود، عبارت (مصوب ...)
      body: متن پس از حذف سطر/سطرهای عنوان و (مصوب ...)
    منطق:
      - اگر خط اول «بخش ...» بود، حذف می‌شود (چون عنوان مجموعه است).
      - اولین خط غیرخالی بعد از آن، عنوان سند است (doc_title_base).
      - در ۵–۶ خط ابتدایی، اگر (مصوب ...) وجود داشت، به انتهای doc_title اضافه می‌شود.
      - اگر (مصوب ...) یک خط مستقل باشد، از بدنه حذف می‌شود.
    """
    lines = [ln for ln in text.splitlines() if ln.strip()]
    idx = 0

    # اگر خط اول «بخش ...» است، ردش کن (section_title را از config می‌گیریم)
    if idx < len(lines) and lines[idx].startswith("بخش"):
        idx += 1

    # عنوان اصلی سند
    doc_title_base = lines[idx].strip() if idx < len(lines) else "بدون عنوان"
    idx += 1

    # در چند خط بعدی دنبال (مصوب ...) بگرد
    approval_str = None
    scan_upto = min(idx + 5, len(lines))
    remove_lines = set()

    # ۱) اگر همان خط عنوان شامل (مصوب ...) بود
    m_inline = APPROVAL_PAREN_RE.search(doc_title_base)
    if m_inline:
        approval_str = m_inline.group(0)  # خود پرانتزها با متن داخل
        # doc_title_base را بدون (مصوب ...) هم می‌توان نگه داشت، ولی خواسته کاربر: داخل doc_title بیاید
        # بنابراین doc_title_base را دست‌نخورده می‌گذاریم و بعداً doc_title = base + " " + (مصوب ...)
        # (اگر inline بود، دوباره اضافه نکنیم)
        approval_in_title = True
    else:
        approval_in_title = False

    # ۲) اگر در خطوط بعدی سطر مستقلی فقط (مصوب ...) بود
    if not approval_in_title:
        for i in range(idx, scan_upto):
            m_line = APPROVAL_LINE_RE.match(lines[i])
            if m_line:
                approval_str = "(" + m_line.group(1).strip() + ")"
                remove_lines.add(i)
                break

    # ساخت doc_title مطابق خواسته شما
    if approval_str:
        if approval_in_title:
            doc_title = doc_title_base.strip()  # قبلاً در خودِ عنوان آمده است
        else:
            doc_title = f"{doc_title_base.strip()} {approval_str}"
    else:
        doc_title = doc_title_base.strip()

    # باقی بدنه: از idx به بعد، منهای خطوطی که فقط (مصوب ...) بودند
    body_lines = []
    for i in range(idx, len(lines)):
        if i in remove_lines:
            continue
        body_lines.append(lines[i])

    body = "\n".join(body_lines).strip()

    # خروجی نهایی
    return fixed_section_title, doc_title, body

def split_document(doc_path: Path):
    """تفکیک سند ورودی به چند سند و استخراج doc_title/section_title/body."""
    part_key = detect_part_key(doc_path)
    if part_key not in SECTION_CONFIG:
        raise ValueError(f"بخش '{part_key}' در SECTION_CONFIG تعریف نشده است.")

    section_info = SECTION_CONFIG[part_key]
    fixed_section_title = section_info["section_title"]
    id_prefix = section_info["id_prefix"]

    paragraphs = read_paragraphs(doc_path)
    parts = split_by_star(paragraphs)

    docs = []
    metadata = []
    for idx, part in enumerate(parts, start=1):
        section_title, doc_title, body = extract_titles_and_body(part, fixed_section_title)
        doc_id = f"{id_prefix}_{idx:03d}"

        docs.append({
            "id": doc_id,
            "section_title": section_title,
            "doc_title": doc_title,
            "content": body
        })

        # متادیتای سبک (فعلاً) — تاریخ/مرجع در مرحله metadata_generator تکمیل می‌شود
        word_count = len(body.split()) if body else 0
        metadata.append({
            "id": doc_id,
            "section_title": section_title,
            "doc_title": doc_title,
            "word_count": word_count,
            "source_file": doc_path.name,
        })

    return docs, metadata

def main():
    all_docs = []
    all_meta = []
    files = sorted(RAW_DIR.glob("Part*.docx"))
    if not files:
        print("[WARN] فایلی در data/raw پیدا نشد.")
    for fp in tqdm(files, desc="Splitting documents"):
        docs, meta = split_document(fp)
        all_docs.extend(docs)
        all_meta.extend(meta)

    with open(OUT_INDIVIDUAL, "w", encoding="utf-8") as f:
        json.dump(all_docs, f, ensure_ascii=False, indent=2)

    with open(OUT_METADATA, "w", encoding="utf-8") as f:
        json.dump(all_meta, f, ensure_ascii=False, indent=2)

    print(f"[INFO] تعداد کل اسناد: {len(all_docs)}  → {OUT_INDIVIDUAL}")
    print(f"[INFO] متادیتا ذخیره شد: {OUT_METADATA}")

if __name__ == "__main__":
    main()