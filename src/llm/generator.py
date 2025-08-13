"""LLM provider abstraction: Ollama (local) and Google Gemini."""
from __future__ import annotations
from typing import Optional
import json
import requests
import os

from ..core.config import settings

class BaseGenerator:
    def generate(self, system: str, user: str, temperature: float = 0.1, max_tokens: int = 1024) -> str:
        raise NotImplementedError

class OllamaGenerator(BaseGenerator):
    def __init__(self, model: Optional[str] = None, endpoint: str = "http://localhost:11434/api/generate"):
        self.model = model or settings.OLLAMA_MODEL
        self.endpoint = endpoint

    def generate(self, system: str, user: str, temperature: float = 0.1, max_tokens: int = 1024) -> str:
        prompt = f"<|system|>\n{system}\n<|user|>\n{user}"
        payload = {"model": self.model, "prompt": prompt, "options": {"temperature": temperature}}
        r = requests.post(self.endpoint, json=payload, timeout=120)
        r.raise_for_status()
        # Ollama streams line-delimited JSON; collect into text
        text_parts = []
        for line in r.iter_lines():
            if not line:
                continue
            try:
                obj = json.loads(line)
                if "response" in obj:
                    text_parts.append(obj["response"])
            except json.JSONDecodeError:
                continue
        return "".join(text_parts).strip()

class GeminiGenerator(BaseGenerator):
    def __init__(self, model: Optional[str] = None, api_key: Optional[str] = None):
        self.model = model or settings.GEMINI_MODEL
        self.api_key = api_key or settings.GOOGLE_API_KEY or os.getenv("GOOGLE_API_KEY")
        self.url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.api_key}"

    def generate(self, system: str, user: str, temperature: float = 0.1, max_tokens: int = 1024) -> str:
        if not self.api_key:
            raise RuntimeError("Missing GOOGLE_API_KEY for Gemini provider.")
        contents = [
            {"role": "user", "parts": [{"text": f"{system}\n\n{user}"}]}
        ]
        payload = {"contents": contents, "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens}}
        r = requests.post(self.url, json=payload, timeout=120)
        r.raise_for_status()
        data = r.json()
        try:
            return data["candidates"][0]["content"]["parts"][0]["text"].strip()
        except Exception:
            return json.dumps(data)  # fallback raw


def get_generator() -> BaseGenerator:
    provider = settings.LLM_PROVIDER.lower()
    if provider == "google_gemini":
        return GeminiGenerator()
    return OllamaGenerator()