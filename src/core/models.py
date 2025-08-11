from typing import List, Optional, Literal
from pydantic import BaseModel, Field


# ─────────────────────────────────────────────────────────────────────────────
# مدل‌های داده مطابق فاز ۱ (Split → Clean → Parse → Metadata → Chunk)
# نکته: ارقام در متن اصلی فارسی می‌مانند؛ برای متادیتا می‌توانید نسخه‌ی
# انگلیسی‌شده‌ی تاریخ/شماره‌ها را در فیلدهای *_std نگه دارید.
# ─────────────────────────────────────────────────────────────────────────────

# 1) خروجی مرحله Splitter (document_splitter.py)
class DocumentSplit(BaseModel):
    id: str = Field(..., description="شناسه یکتا با پیشوند بخش مانند Law_001 / Reg_001 / ...")
    section_title: str = Field(..., description="عنوان بخش از CONFIG (مثلاً «بخش دوم: قوانین حوزه پژوهش و فناوری»)")
    doc_title: str = Field(..., description="عنوان سند + (مصوب ...)، در صورت وجود")
    content: str = Field(..., description="متن کامل سند پس از حذف خط مستقل (مصوب ...) و قبل از Cleaning")


# 2) متنِ تمیز مرحله Text Processor (text_processor.py)
class DocumentCleaned(BaseModel):
    id: str
    section_title: str
    doc_title: str
    clean_content: str = Field(..., description="متن تمیزشده (ارقام فارسی حفظ شده)")
    # فیلدهای اختیاری کمکی برای خط پردازش:
    notes: Optional[List[str]] = Field(default_factory=list)


# 3) ساختار پارس‌شده (document_parser.py)
class Subsection(BaseModel):
    type: Literal["تبصره", "بند", "یادداشت", "پاورقی"] = "تبصره"
    number: Optional[str] = None   # می‌تواند «۱» یا «الف» یا خالی باشد
    text: str


class Article(BaseModel):
    article_number: Optional[str] = Field(None, description="مثلاً «۱» یا «واحده»؛ ارقام فارسی حفظ می‌شود")
    content: str
    subsections: List[Subsection] = Field(default_factory=list)
    notes: List[str] = Field(default_factory=list)


class Chapter(BaseModel):
    chapter_number: Optional[str] = Field(None, description="مثل «فصل اول»")
    chapter_title: Optional[str] = Field(None, description="عنوان فصل در صورت وجود")
    articles: List[Article] = Field(default_factory=list)


class DocumentParsed(BaseModel):
    id: str
    section_title: Optional[str] = None
    title: Optional[str] = Field(None, description="می‌تواند همان doc_title یا نسخه‌ی بدون (مصوب ...) باشد")
    approval_date: Optional[str] = Field(None, description="رشته‌ی تاریخ (همان‌طور که در متن آمده)")
    approval_date_std: Optional[str] = Field(None, description="تاریخ استاندارد شده (مثلاً YYYY-MM-DD) در صورت امکان")
    chapters: List[Chapter] = Field(default_factory=list)
    footnotes: List[str] = Field(default_factory=list)
    num_articles: int = 0


# 4) متادیتای غنی‌شده (metadata_generator.py)
class DocumentMetadata(BaseModel):
    id: str
    section_title: str
    doc_title: str
    approval_date_raw: Optional[str] = None
    approval_date_std: Optional[str] = None
    approval_authority: Optional[str] = Field(None, description="مثل «مجلس شورای اسلامی»، «هیئت وزیران»، ...")
    keywords: List[str] = Field(default_factory=list)
    length_words: Optional[int] = None
    length_chars: Optional[int] = None
    source_file: Optional[str] = None


# 5) چانک‌های RAG (chunker.py)
class Chunk(BaseModel):
    doc_id: str
    chunk_id: str
    text: str
    article_number: Optional[str] = None   # برای حفظ کانتکست ماده
    start_idx: Optional[int] = None        # اندیس شروع در متن منبع (اختیاری)
    end_idx: Optional[int] = None          # اندیس پایان در متن منبع (اختیاری)
