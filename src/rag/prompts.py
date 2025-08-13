# File: src/rag/prompts.py
from __future__ import annotations
from typing import List, Dict, Any


def build_system_prompt() -> str:
    """
    System instructions (Persian). The model must:
    - Answer ONLY using the provided context.
    - Attach at least one citation [n] to each legal claim.
    - Prefer precise, structured legal writing in Persian.
    - If evidence is insufficient, explicitly say so.
    - Avoid speculation, hallucination, and generic statements.
    - Summarize conditions (membership, appointment, term, disqualification, etc.) in bullets.
    - Use the exact [n] labels provided in the context for citations.
    """
    return (
        "شما یک دستیار حقوقی فارسی هستید. فقط و فقط بر اساس «متن‌های زمینه» که در ادامه می‌آید پاسخ دهید. "
        "هر گزاره یا نتیجه‌گیری حقوقی باید دست‌کم یک استناد [n] معتبر داشته باشد. "
        "از بیان کلیات مبهم، حدس، یا اضافه‌کردن مواد/تبصره‌هایی که در زمینه نیستند خودداری کنید. "
        "اگر شواهد کافی نیست، بنویسید: «بر اساس مستندات موجود نتیجه‌گیری قطعی ممکن نیست.» "
        "پاسخ را به‌صورت حرفه‌ای، ساخت‌یافته، و فارسیِ رسمی ارائه کنید."
    )


def _join_context_blocks(context_blocks: List[str]) -> str:
    return "\n\n".join(context_blocks)


def build_user_prompt(question: str, context_pack: Dict[str, Any]) -> str:
    """
    Build the user prompt with:
    - Question
    - Context passages (with [n] labels)
    - Key quotes section
    - Explicit formatting guide for the answer
    """
    # Context body
    context_blocks: List[str] = context_pack.get("context_blocks", [])
    context_text = _join_context_blocks(context_blocks)

    # Quote snippets
    quotes = context_pack.get("quotes", [])
    quote_lines = []
    for q in quotes:
        ref = q.get("ref")
        quote = q.get("quote", "").strip()
        if not quote:
            continue
        quote_lines.append(f"- «{quote}» [{ref}]")

    quotes_text = "\n".join(quote_lines) if quote_lines else "—"

    # Prompt
    return f"""### سؤال کاربر
{question}

### متن‌های مستند (هر بخش با برچسب استنادی مشخص شده است)
{context_text}

### نقل‌قول‌های کلیدی از مستندات
{quotes_text}

### دستورالعمل نگارش پاسخ
- ابتدا یک «خلاصهٔ پاسخ» ارائه کنید (بولت‌پوینت‌ها؛ دقیق و کوتاه).
- سپس «مواد/تبصره‌های مرتبط» را با ذکر عنوان سند، نوع/شماره (مثل ماده/تبصره/بند) و برچسب [n] فهرست کنید.
- در ادامه، «نقل‌قول‌های کوتاه» (۱–۲ خط) از متن مستند بیاورید و با [n] ارجاع دهید.
- در پایان، «جمع‌بندی حقوقی» خود را فقط بر مبنای همین مستندات بنویسید و برای هر گزاره از [n] استفاده کنید.
- اگر بخشی از پاسخ فاقد مستند کافی است، آن را شفاف اعلام کنید.
"""
