# File: src/llm/generator.py
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

from ..core.config import settings


def _clip_text(s: str, max_chars: int = 32000) -> str:
    """Clip very long prompts to avoid ctx overflow or backend refusal."""
    s = (s or "").strip()
    if len(s) <= max_chars:
        return s
    head = s[: max_chars // 2]
    tail = s[-max_chars // 2 :]
    return head + "\n...\n" + tail


@dataclass
class LLMGeneratorConfig:
    """Lightweight runtime config."""
    provider: str = settings.LLM_PROVIDER          # "ollama" | "google_gemini"
    ollama_model: str = settings.OLLAMA_MODEL
    google_api_key: Optional[str] = settings.GOOGLE_API_KEY
    google_model: str = getattr(settings, "GOOGLE_MODEL_NAME", "gemini-1.5-pro")
    temperature: float = 0.2
    max_output_tokens: int = 2048  # (Gemini); Ollama ignores


class LLMGenerator:
    """Unified LLM interface (Ollama / Google Gemini)."""

    def __init__(self, cfg: Optional[LLMGeneratorConfig] = None) -> None:
        self.cfg = cfg or LLMGeneratorConfig()
        provider = (self.cfg.provider or "").strip().lower()
        if provider not in ("ollama", "google_gemini"):
            raise ValueError(
                f"Unsupported LLM_PROVIDER='{self.cfg.provider}'. Use 'ollama' or 'google_gemini'."
            )
        self.provider = provider
        self._ollama = None
        self._gemini_model = None

    # ----------------------------- Public API ----------------------------- #
    def generate(self, sys_prompt: str, user_prompt: str) -> str:
        if self.provider == "ollama":
            return self._generate_ollama(sys_prompt, user_prompt)
        else:
            return self._generate_gemini(sys_prompt, user_prompt)

    # --------------------------- Provider Impl ---------------------------- #
    def _generate_ollama(self, sys_prompt: str, user_prompt: str) -> str:
        """Call local Ollama (chat -> fallback to generate) with safe ctx."""
        try:
            if self._ollama is None:
                import ollama  # type: ignore
                self._ollama = ollama
        except Exception as e:
            raise ImportError(
                "Python package 'ollama' not found or failed to import. Install with: pip install ollama"
            ) from e

        # Respect server context length (your server logs showed 4096)
        ctx = int(os.getenv("OLLAMA_CONTEXT_LENGTH", "4096"))
        opts = {
            "temperature": self.cfg.temperature,
            "num_ctx": ctx,
            "num_predict": 512,
        }

        sys_prompt = _clip_text(sys_prompt, 24000)
        user_prompt = _clip_text(user_prompt, 24000)

        # 1) chat path
        try:
            resp = self._ollama.chat(
                model=self.cfg.ollama_model,
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                options=opts,
            )
            content = ""
            if isinstance(resp, dict):
                msg = resp.get("message") or {}
                content = (msg.get("content") or "").strip()
            if content:
                return content
        except Exception:
            pass  # try fallback

        # 2) fallback to generate (non-chat)
        try:
            prompt = f"### System\n{sys_prompt}\n\n### User\n{user_prompt}\n\n### Assistant"
            prompt = _clip_text(prompt, 30000)
            resp = self._ollama.generate(
                model=self.cfg.ollama_model,
                prompt=prompt,
                options=opts,
            )
            content = ""
            if isinstance(resp, dict):
                content = (resp.get("response") or "").strip()
            if content:
                return content
        except Exception as e:
            raise RuntimeError(f"Ollama generation failed: {e}") from e

        raise ValueError(
            "Empty response from Ollama (both chat and generate). "
            "Try an *instruct* model (e.g., 'qwen2.5:7b-instruct' or 'llama3.1:8b'), "
            "reduce MAX_CONTEXT_CHARS, or increase num_ctx."
        )

    def _generate_gemini(self, sys_prompt: str, user_prompt: str) -> str:
        """Call Google Gemini via google-generativeai."""
        if not self.cfg.google_api_key:
            raise ValueError(
                "GOOGLE_API_KEY is not set. Provide it in your .env when using 'google_gemini'."
            )
        try:
            import google.generativeai as genai  # type: ignore
        except Exception as e:
            raise ImportError(
                "Python package 'google-generativeai' not found. Install with: pip install google-generativeai"
            ) from e

        genai.configure(api_key=self.cfg.google_api_key)
        if self._gemini_model is None:
            self._gemini_model = genai.GenerativeModel(self.cfg.google_model)

        generation_config = {
            "temperature": self.cfg.temperature,
            "max_output_tokens": self.cfg.max_output_tokens,
        }
        resp = self._gemini_model.generate_content(
            [{"text": sys_prompt.strip()}, {"text": user_prompt.strip()}],
            generation_config=generation_config,
        )

        text = ""
        if hasattr(resp, "text") and isinstance(resp.text, str):
            text = resp.text.strip()
        elif getattr(resp, "candidates", None):
            try:
                parts = resp.candidates[0].content.parts
                if parts and hasattr(parts[0], "text"):
                    text = (parts[0].text or "").strip()
            except Exception:
                pass

        if not text:
            raise ValueError("Empty response from Gemini.")
        return text