"""FastAPI service exposing the /ask endpoint and serving a simple web UI.

- Keeps POST /ask contract but makes `meta` optional to avoid validation errors
  when the pipeline does not return it.
- Serves GET / for the RTL web UI and passes `app_version` to the template.
- Adds GET /health for quick checks.
"""
from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from typing import Dict, Optional
from pathlib import Path

from ..rag.pipeline import QAPipeline  # unchanged

app = FastAPI(title="LegalAI-R&T-MVP API", version="0.1.0")
qa = QAPipeline()

class AskIn(BaseModel):
    question: str
    filters: Optional[Dict] = None

class AskOut(BaseModel):
    answer_text: str
    citations: list
    used_chunks: list
    # ✅ make optional to prevent response validation failures
    meta: Optional[Dict] = None

# paths to templates/static at repo root
BASE_DIR = Path(__file__).resolve().parents[2]
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))
app.mount(
    "/static",
    StaticFiles(directory=str(BASE_DIR / "static"), html=False),
    name="static",
)

@app.get("/")
async def index(request: Request):
    # ✅ pass app_version to the template (your HTML shows "نسخه:")
    return templates.TemplateResponse(
        "index.html",
        {"request": request, "app_version": getattr(app, "version", None)},
    )

@app.get("/health")
async def health():
    return {"ok": True, "version": getattr(app, "version", None)}

@app.post("/ask", response_model=AskOut)
async def ask(payload: AskIn):
    try:
        res = qa.answer(payload.question, filters=payload.filters)
        # ensure meta exists to satisfy the response model
        res.setdefault("meta", {})
        return AskOut(**res)
    except Exception as e:
        # ✅ graceful fallback: return a valid AskOut so frontend doesn't show
        # generic network error; surface the error in `meta`.
        return AskOut(
            answer_text="(خطا) سامانه نتوانست به سؤال پاسخ دهد.",
            citations=[],
            used_chunks=[],
            meta={"error": str(e)},
        )
