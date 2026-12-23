"""FastAPI REST service for RAG faithfulness evaluation and A/B prompt matrix."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field

from rag_eval_harness import __version__
from rag_eval_harness.datasets import GOLDEN_DATASET, PROMPT_VARIANT_OUTPUTS
from rag_eval_harness.evaluators import ContextPassage, evaluate_case
from rag_eval_harness.runner import RecordValidationError, evaluate_custom_records, evaluate_variant, run_ab_demo


class PassagePayload(BaseModel):
    """Retrieved context passage."""

    doc_id: str
    text: str


class EvaluateSingleRequest(BaseModel):
    """Evaluate a single RAG answer against retrieved contexts."""

    case_id: str = "LIVE-01"
    answer: str
    contexts: list[PassagePayload]
    expected_facts: list[str] = Field(default_factory=list)
    is_unanswerable: bool = False
    question: str = ""


class EvaluateBatchRequest(BaseModel):
    """Evaluate a batch of RAG records."""

    variant_name: str = "candidate"
    records: list[dict[str, Any]]


def create_app() -> FastAPI:
    """Create and configure the RAG Eval Harness FastAPI app."""
    app = FastAPI(
        title="RAG Eval Harness API",
        description="LLM Faithfulness, Hallucination, Citation Precision, and A/B Prompt CI Harness.",
        version=__version__,
    )

    @app.get("/health", tags=["system"])
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/v1/ab-demo", tags=["benchmark"])
    def ab_demo() -> dict[str, Any]:
        return run_ab_demo()

    @app.get("/v1/golden-cases", tags=["benchmark"])
    def golden_cases() -> list[dict[str, Any]]:
        return [
            {
                "case_id": c.case_id,
                "question": c.question,
                "contexts": [{"doc_id": p.doc_id, "text": p.text} for p in c.contexts],
                "is_unanswerable": c.is_unanswerable,
                "baseline_answer": PROMPT_VARIANT_OUTPUTS["prompt_a_baseline"][c.case_id],
                "strict_answer": PROMPT_VARIANT_OUTPUTS["prompt_b_strict_grounded"][c.case_id],
            }
            for c in GOLDEN_DATASET
        ]

    @app.post("/v1/evaluate-case", tags=["evaluation"])
    def eval_single(payload: EvaluateSingleRequest) -> dict[str, Any]:
        res = evaluate_case(
            case_id=payload.case_id,
            answer=payload.answer,
            contexts=[ContextPassage(p.doc_id, p.text) for p in payload.contexts],
            expected_facts=payload.expected_facts,
            is_unanswerable=payload.is_unanswerable,
            question=payload.question,
        )
        return {
            "case_id": res.case_id,
            "faithfulness": res.faithfulness,
            "hallucination_rate": res.hallucination_rate,
            "citation_precision": res.citation_precision,
            "context_recall": res.context_recall,
            "abstention_correct": res.abstention_correct,
            "fabricated_citation_count": res.fabricated_citation_count,
            "claim_verdicts": [
                {
                    "claim": v.claim,
                    "supported": v.supported,
                    "support_score": v.support_score,
                    "fabricated_citations": list(v.fabricated_citations),
                    "missing_numbers": list(v.missing_numbers),
                }
                for v in res.claim_verdicts
            ],
        }

    @app.post("/v1/evaluate-batch", tags=["evaluation"])
    def eval_batch(payload: EvaluateBatchRequest) -> dict[str, Any]:
        try:
            report = evaluate_custom_records(payload.records, variant_name=payload.variant_name)
        except RecordValidationError as exc:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
        return report.to_dict(include_cases=False)

    @app.get("/v1/variant/{variant_name}", tags=["benchmark"])
    def get_variant(variant_name: str) -> dict[str, Any]:
        answers = PROMPT_VARIANT_OUTPUTS.get(variant_name) or PROMPT_VARIANT_OUTPUTS["prompt_b_strict_grounded"]
        return evaluate_variant(variant_name, answers).to_dict(include_cases=True)

    return app


app = create_app()
