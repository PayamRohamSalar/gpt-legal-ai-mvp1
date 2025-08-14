# LegalAI-R&T-MVP — دستیار هوشمند حقوقی (پژوهش و فناوری)

## 🎯 هدف پروژه

ساخت یک دستیار هوشمند حقوقی برای پاسخ‌دهی مستند به پرسش‌های حقوقی در حوزهٔ پژوهش و فناوری، با قابلیت استناددهی دقیق (عنوان سند + نوع/شماره ماده/تبصره/بند) و ارائهٔ خروجی ماشینی (JSON) قابل مشاهده/دانلود. مخاطب اصلی: مدیران فناوری و کارشناسان حقوقی وزارت علوم. (ر.ک: Prompt_Start Phase5)

## 🧭 نقشهٔ راه و فازها (خلاصه)

### فاز ۱: داده و پیش‌پردازش

- **خروجی‌ها:** `data/processed/individual_laws.json`, `processed_text.json`, `chunks.json` + SQLite: `data/db/legal_assistant.db` (جداول: `documents`, `chunks`, `kv`).
- **نکته:** نرمال‌سازی متادیتا (`doc_id`, `section_type`, `article_number`).
- **هدف:** آماده‌سازی بدنه اسناد برای ایندکس/بازیابی.
  *(منابع: Prompt_Start Phase5)*

### فاز ۲: ایندکس‌برداری (Vector Store)

- **خروجی‌ها:** `data/vector/chroma.sqlite3`؛ کالکشن: `legal_chunks` و نسخه EF: `legal_chunks_e5`.
- **هدف:** ساخت مخزن برداری پایدار برای جستجوی معنایی.
  *(منابع: Prompt_Start Phase5)*

### فاز ۳: RAG کامل

- **ماژول‌ها:** `src/core/config.py`, `src/core/vector_store.py`, `src/rag/retriever.py`, `src/rag/context_builder.py`, `src/rag/prompts.py`, `src/llm/generator.py`, `src/rag/answer_builder.py`, `src/rag/pipeline.py`.
- **رابط‌ها:** `scripts/ask.py` (CLI) و `src/api/app.py` (FastAPI → `POST /ask`).
- **پیکربندی LLM:** محلی (Ollama) یا API (مثل Gemini).
  *(منابع: Prompt_Start Phase5)*

### فاز ۴: مقایسه اسناد (در این نسخه تعمداً عقب افتاده)

- **هدف:** مقایسه سند جدید با پایگاه داده و گزارش موارد مشابه.
- **ماژول‌ها:** `document_comparator.py`, `similarity_calculator.py`, `report_generator.py`.
  *(منابع: Project Plan / First Structure)*

### فاز ۵: رابط کاربری وب (MVP)

- **الگو:** FastAPI + Jinja2 + Fetch + CSS ساده (بدون بیلدفرانت).
- **صفحهٔ واحد:** ورودی سؤال، کارت پاسخ، لیست استنادات، دکمه‌های «کپی/دانلود JSON».
- **Endpoint مورد استفاده:** `POST /ask` با بدنه `{ "question": "...", "filters": {...} }`.
  *(منابع: Prompt_Start Phase5)*

### فاز ۶: تست و استقرار

- **گستره:** تست‌های کارکردی/دقت/کارایی، بهینه‌سازی، Docker و مستندسازی.
  *(منابع: Project Plan)*

## 🧩 معماری اجرای فعلی (MVP وب)

- **بک‌اند:** FastAPI (`src/api/app.py`) — سرو `GET /` (Jinja2) و `POST /ask`.
- **فرانت‌اند:** `templates/index.html`، `static/css/styles.css`، `static/js/app.js`.
- **داده/بردار:** SQLite + Chroma Persist.

## 🚀 اجرای سریع (Quick Start)

1) محیط: `conda activate legal-ai`
2) نصب: `pip install fastapi jinja2 uvicorn[standard]`
3) اجرا:
   ```bash
   uvicorn src.api.app:app --reload --port 8000
   ```
