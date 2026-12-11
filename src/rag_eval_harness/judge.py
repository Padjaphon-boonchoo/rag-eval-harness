"""Optional Gemini LLM-as-a-Judge semantic verification layer."""

from __future__ import annotations

import json
from dataclasses import dataclass

from google import genai
from google.genai import types

from rag_eval_harness.evaluators import ContextPassage


@dataclass(frozen=True)
class JudgeAssessment:
    """Semantic entailment score produced by Gemini LLM-as-a-Judge."""

    faithful: bool
    score: float
    rationale: str


class GeminiJudge:
    """Optional Gemini judge for semantic faithfulness verification."""

    def __init__(self, api_key: str, model: str = "gemini-2.5-flash") -> None:
        self._client = genai.Client(api_key=api_key)
        self._model = model

    def assess_answer(self, question: str, answer: str, contexts: list[ContextPassage]) -> JudgeAssessment:
        """Evaluate whether ``answer`` is strictly entailed by ``contexts``."""
        ctx_block = "\n".join(f"[{c.doc_id}] {c.text}" for c in contexts)
        prompt = (
            "You are a strict RAG faithfulness judge. Determine if the Answer is fully supported by the Contexts "
            "without adding unsupported numbers or fabricated claims.\n\n"
            f"Question: {question}\n"
            f"Contexts:\n{ctx_block}\n\n"
            f"Answer:\n{answer}\n\n"
            'Respond strictly in JSON: {"faithful": bool, "score": float (0..1), "rationale": str}.'
        )
        resp = self._client.models.generate_content(
            model=self._model,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.0, response_mime_type="application/json"),
        )
        payload = json.loads(resp.text or "{}")
        return JudgeAssessment(
            faithful=bool(payload.get("faithful", False)),
            score=round(float(payload.get("score", 0.0)), 4),
            rationale=str(payload.get("rationale", "")).strip(),
        )
