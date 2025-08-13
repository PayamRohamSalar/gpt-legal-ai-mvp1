"""End-to-end QA pipeline."""
from __future__ import annotations
from typing import Dict, Optional

from ..core.config import settings
from ..core.database import SQLite
from .retriever import Retriever, RetrieverConfig
from .reranker import Reranker, RerankerConfig
from .context_builder import ContextBuilder
from .prompts import get_system_prompt, format_user_prompt
from ..llm.generator import get_generator
from .answer_builder import AnswerBuilder

class QAPipeline:
    def __init__(self, use_reranker: bool | None = None):
        self.db = SQLite()
        self.retriever = Retriever(RetrieverConfig())
        self.reranker = Reranker() if (use_reranker if use_reranker is not None else settings.USE_RERANKER) else None
        self.ctx_builder = ContextBuilder()
        self.llm = get_generator()
        self.ans_builder = AnswerBuilder(self.db)

    def answer(self, question: str, filters: Optional[Dict] = None):
        cands = self.retriever.retrieve(question, filters=filters)
        if self.reranker:
            cands = self.reranker.rerank(question, cands)
        ctx = self.ctx_builder.build(cands)
        system = get_system_prompt()
        user = format_user_prompt(question, ctx.context_text)
        raw = self.llm.generate(system, user, temperature=0.1, max_tokens=1024)
        final_text, payload = self.ans_builder.build(raw, ctx)
        return {"answer_text": final_text, **payload}