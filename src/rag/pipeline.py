# File: src/rag/pipeline.py
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, Optional, List

from ..core.config import settings
from .retriever import Retriever, RetrieverConfig, CandidateChunk
from .context_builder import build_context, ContextPack
from .prompts import build_system_prompt, build_user_prompt
from ..llm.generator import LLMGenerator
from .answer_builder import build_answer, AnswerResult

logger = logging.getLogger(__name__)


@dataclass
class QAPipelineConfig:
    """
    Snapshot of pipeline-level knobs.
    Values are mainly sourced from global settings but kept here
    to decouple runtime choices (e.g., per-process overrides if needed).
    """
    top_k_vec: int = settings.TOP_K_VEC
    hybrid: bool = settings.HYBRID_SEARCH
    use_reranker: bool = settings.USE_RERANKER
    max_context_chars: int = settings.MAX_CONTEXT_CHARS
    per_doc_limit: int = settings.PER_DOC_LIMIT                      # diversify context across docs
    snippet_max_chars: int = settings.SNIPPET_MAX_CHARS               # quote snippet length
    
class QAPipeline:
    """
    End-to-end RAG pipeline:
    Retrieve -> (optional Rerank) -> Build Context -> Build Prompts
    -> Generate with LLM -> Build Answer (+citations JSON & validation).
    """

    def __init__(
        self,
        cfg: Optional[QAPipelineConfig] = None,
        retriever: Optional[Retriever] = None,
        llm: Optional[LLMGenerator] = None,
    ) -> None:
        self.cfg = cfg or QAPipelineConfig()
        self.retriever = retriever or Retriever(RetrieverConfig())
        self.llm = llm or LLMGenerator()

        # Reranker is optional and loaded lazily, with graceful degradation.
        self._reranker = None
        if self.cfg.use_reranker:
            self._init_reranker_safely()

    # --------------------------------------------------------------------- #
    # Internal helpers
    # --------------------------------------------------------------------- #
    def _init_reranker_safely(self) -> None:
        """
        Try to import and construct the reranker. If anything goes wrong
        (missing package, no internet to download model, CUDA issues, ...),
        we disable reranking and continue.
        """
        try:
            # The project uses a separate module for reranking.
            # It expects CandidateChunk list and a query string.
            from .reranker import Reranker, RerankerConfig  # type: ignore

            self._reranker = Reranker(RerankerConfig())
            logger.info("Reranker initialized.")
        except Exception as e:
            self._reranker = None
            logger.warning("Reranker not available, continue without it. Reason: %s", e)

    def _maybe_rerank(self, query: str, cands: List[CandidateChunk]) -> List[CandidateChunk]:
        """
        Apply reranking if configured and available. Be resilient to different
        method signatures in reranker.rerank(...).
        """
        if not self._reranker:
            return cands

        try:
            # Prefer positional to avoid keyword mismatches
            out = self._reranker.rerank(query, cands)
            return out or cands
        except TypeError:
            # Try common alternative keyword names used in other versions
            try:
                out = self._reranker.rerank(query=query, chunks=cands)   # alt name
                return out or cands
            except Exception as e:
                logger.warning("Reranker failed (alt signature); using original. Reason: %s", e)
                return cands
        except Exception as e:
            logger.warning("Reranker failed; using original candidates. Reason: %s", e)
            return cands


    # --------------------------------------------------------------------- #
    # Public API
    # --------------------------------------------------------------------- #
    def answer(self, question: str, filters: Optional[Dict[str, Any]] = None) -> AnswerResult:
        """
        Build a complete, validated answer for the given legal question.

        Args:
            question: User's question (Persian).
            filters: Optional filter dict passed to the vector store (Chroma 'where').

        Returns:
            AnswerResult: includes answer_text, json_payload, and validation info.
        """
        # 1) Retrieve
        candidates = self.retriever.retrieve(question, filters=filters)

        # If nothing fetched, return a safe fallback
        if not candidates:
            msg = "بر اساس مستندات موجود در پایگاه فعلی، نتیجه‌گیری قطعی ممکن نیست."
            payload = {
                "answer_text": msg,
                "citations": [],
                "used_chunks": [],
                "quotes": [],
            }
            validation = {"quote_mismatches": [], "bad_refs": [], "ok": True}
            return AnswerResult(answer_text=msg, json_payload=payload, validation=validation)

        # 2) Optional rerank
        cands = self._maybe_rerank(question, candidates)

        # 3) Build Context (with quote snippets & [n] labels)
        ctx: ContextPack = build_context(
            cands,
            max_chars=self.cfg.max_context_chars,
            per_doc_limit=self.cfg.per_doc_limit,
            snippet_max_chars=self.cfg.snippet_max_chars,
        )

        # Safety: no usable context after pruning
        if not ctx.used_chunks:
            msg = "متن‌های مرتبط کافی برای پاسخ‌گویی یافت نشد."
            payload = {
                "answer_text": msg,
                "citations": [],
                "used_chunks": [],
                "quotes": [],
            }
            validation = {"quote_mismatches": [], "bad_refs": [], "ok": True}
            return AnswerResult(answer_text=msg, json_payload=payload, validation=validation)

        # 4) Build Prompts
        sys_prompt = build_system_prompt()
        user_prompt = build_user_prompt(
            question,
            context_pack={"context_blocks": ctx.context_blocks, "quotes": ctx.quotes},
        )

        # 5) Generate with LLM
        try:
            model_text = self.llm.generate(sys_prompt=sys_prompt, user_prompt=user_prompt)
            # Safety: ensure we have a string
            if not isinstance(model_text, str) or not model_text.strip():
                raise ValueError("Empty model output")
        except Exception as e:
            logger.error("LLM generation failed: %s", e)
            fallback = "در فرآیند تولید پاسخ مشکلی رخ داد. لطفاً دوباره تلاش کنید."
            payload = {
                "answer_text": fallback,
                "citations": [],
                "used_chunks": [c.chunk_id for c in ctx.used_chunks],
                "quotes": ctx.quotes,
            }
            validation = {"quote_mismatches": [], "bad_refs": [], "ok": False}
            return AnswerResult(answer_text=fallback, json_payload=payload, validation=validation)

        # 6) Build final answer (citations JSON + validation)
        result = build_answer(
            model_text=model_text,
            used_chunks=ctx.used_chunks,
            citation_map=ctx.citation_map,
            quotes=ctx.quotes,
        )
        return result