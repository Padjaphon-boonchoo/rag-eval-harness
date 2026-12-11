"""Runtime configuration for rag-eval-harness."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    """Configuration for RAG evaluation and optional Gemini LLM-as-a-Judge."""

    gemini_api_key: str | None = None
    gemini_model: str = "gemini-2.5-flash"
    min_faithfulness: float = 0.85
    min_citation_precision: float = 0.90
    max_hallucination_rate: float = 0.15

    @classmethod
    def from_env(cls, *, api_key_override: str | None = None) -> Settings:
        api_key = (api_key_override or os.getenv("GEMINI_API_KEY") or "").strip() or None
        model = os.getenv("RAG_EVAL_GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
        return cls(gemini_api_key=api_key, gemini_model=model)
