"""Settings, read from environment variables so nothing secret is in the code."""
import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    llm_provider: str      # none | gemini | ollama
    gemini_api_key: str
    gemini_model: str
    ollama_url: str
    ollama_model: str
    embedder: str          # tfidf | fastembed


def load_settings() -> Settings:
    return Settings(
        llm_provider=os.getenv("LLM_PROVIDER", "none").lower(),
        gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
        # Model names are retired over time (gemini-2.5-flash already is for new users).
        # The "-latest" alias follows Google's current model; override with GEMINI_MODEL if needed.
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-flash-lite-latest"),
        ollama_url=os.getenv("OLLAMA_URL", "http://localhost:11434"),
        ollama_model=os.getenv("OLLAMA_MODEL", "llama3.2:1b"),
        embedder=os.getenv("EMBEDDER", "tfidf").lower(),
    )
