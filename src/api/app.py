"""FastAPI service exposing /ask endpoint."""
from __future__ import annotations
from fastapi import FastAPI
from pydantic import BaseModel
from typing import Dict, Optional

from ..rag.pipeline import QAPipeline

app = FastAPI(title="LegalAI-R&T-MVP API", version="0.1.0")
qa = QAPipeline()

class AskIn(BaseModel):
    question: str
    filters: Optional[Dict] = None

class AskOut(BaseModel):
    answer_text: str
    citations: list
    used_chunks: list
    meta: Dict

@app.post("/ask", response_model=AskOut)
async def ask(payload: AskIn):
    res = qa.answer(payload.question, filters=payload.filters)
    return AskOut(**res)