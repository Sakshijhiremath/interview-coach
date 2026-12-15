"""Language-model providers behind one tiny interface.

Rules that keep this safe:
  * Every prompt goes through redact() before it reaches any provider.
  * Answers that must be JSON are validated with pydantic; bad output is thrown away.
  * If the provider is 'none' or fails, callers use deterministic fallbacks.
"""
import json
import re
import time
from typing import Optional, Type, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from .config import Settings
from .redact import redact

T = TypeVar("T", bound=BaseModel)


class LLM:
    name = "none"
    available = False

    def complete(self, prompt: str, json_mode: bool = False) -> Optional[str]:
        return None


class GeminiLLM(LLM):
    name = "gemini"
    available = True

    def __init__(self, api_key: str, model: str) -> None:
        self.api_key, self.model = api_key, model

    def complete(self, prompt: str, json_mode: bool = False) -> Optional[str]:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        config: dict = {"temperature": 0}            # same input, same answer: no run-to-run drift
        if json_mode:
            config["responseMimeType"] = "application/json"
        body: dict = {"contents": [{"parts": [{"text": prompt}]}], "generationConfig": config}
        try:
            for attempt in range(2):                       # one retry for "high demand" (503) or rate limit (429)
                r = httpx.post(url, json=body, headers={"x-goog-api-key": self.api_key}, timeout=60)
                if r.status_code in (429, 503) and attempt == 0:
                    time.sleep(2)
                    continue
                break
            r.raise_for_status()
            return r.json()["candidates"][0]["content"]["parts"][0]["text"]
        except Exception as exc:
            print(f"[llm] gemini call failed: {exc}")   # the key travels in a header, so it is never in this message
            return None


class OllamaLLM(LLM):
    name = "ollama"
    available = True

    def __init__(self, url: str, model: str) -> None:
        self.url, self.model = url.rstrip("/"), model

    def complete(self, prompt: str, json_mode: bool = False) -> Optional[str]:
        body = {"model": self.model, "stream": False, "options": {"temperature": 0},
                "messages": [{"role": "user", "content": prompt}]}
        if json_mode:
            body["format"] = "json"
        try:
            r = httpx.post(f"{self.url}/api/chat", json=body, timeout=120)
            r.raise_for_status()
            return r.json()["message"]["content"]
        except Exception as exc:
            print(f"[llm] ollama call failed: {exc}")
            return None


def make_llm(s: Settings) -> LLM:
    if s.llm_provider == "gemini" and s.gemini_api_key:
        return GeminiLLM(s.gemini_api_key, s.gemini_model)
    if s.llm_provider == "ollama":
        return OllamaLLM(s.ollama_url, s.ollama_model)
    return LLM()


def ask(llm: LLM, prompt: str, json_mode: bool = False) -> Optional[str]:
    """The single door to a model: redacts first."""
    if not llm.available:
        return None
    return llm.complete(redact(prompt), json_mode=json_mode)


def ask_validated(llm: LLM, prompt: str, model_cls: Type[T]) -> Optional[T]:
    text = ask(llm, prompt, json_mode=True)
    if not text:
        return None
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        return model_cls.model_validate_json(text)
    except (ValidationError, json.JSONDecodeError):
        return None
