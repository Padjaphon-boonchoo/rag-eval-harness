"""A/B RAG evaluation suite runner and CI quality gate."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from rag_eval_harness.datasets import GOLDEN_DATASET, PROMPT_VARIANT_OUTPUTS, GoldenRAGCase
from rag_eval_harness.evaluators import CaseEvaluation, ContextPassage, evaluate_case


@dataclass(frozen=True)
class SuiteReport:
    """Aggregate evaluation metrics for one prompt/model variant."""

    variant_name: str
    cases_evaluated: int
    mean_faithfulness: float
    mean_hallucination_rate: float
    mean_citation_precision: float
    mean_context_recall: float
    abstention_accuracy: float
    total_fabricated_citations: int
    gate_passed: bool
    case_results: tuple[CaseEvaluation, ...]

    def to_dict(self, *, include_cases: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "variant_name": self.variant_name,
            "cases_evaluated": self.cases_evaluated,
            "mean_faithfulness": self.mean_faithfulness,
            "mean_hallucination_rate": self.mean_hallucination_rate,
            "mean_citation_precision": self.mean_citation_precision,
            "mean_context_recall": self.mean_context_recall,
            "abstention_accuracy": self.abstention_accuracy,
            "total_fabricated_citations": self.total_fabricated_citations,
            "gate_passed": self.gate_passed,
        }
        if include_cases:
            payload["case_results"] = [asdict(c) for c in self.case_results]
        return payload


def evaluate_variant(
    variant_name: str,
    answers_by_case: dict[str, str],
    dataset: tuple[GoldenRAGCase, ...] | list[GoldenRAGCase] = GOLDEN_DATASET,
    *,
    min_faithfulness: float = 0.85,
    min_citation_precision: float = 0.90,
    max_hallucination_rate: float = 0.15,
) -> SuiteReport:
    """Evaluate one prompt/model variant across ``dataset`` and apply CI release gates."""
    case_evals: list[CaseEvaluation] = []
    for item in dataset:
        answer = answers_by_case.get(item.case_id, "")
        case_evals.append(
            evaluate_case(
                case_id=item.case_id,
                answer=answer,
                contexts=list(item.contexts),
                expected_facts=list(item.expected_facts),
                is_unanswerable=item.is_unanswerable,
                question=item.question,
            )
        )

    n = len(case_evals)
    if n == 0:
        return SuiteReport(variant_name, 0, 0.0, 1.0, 0.0, 0.0, 0.0, 0, False, ())

    mean_faith = round(sum(c.faithfulness for c in case_evals) / n, 4)
    mean_halluc = round(sum(c.hallucination_rate for c in case_evals) / n, 4)
    mean_cite = round(sum(c.citation_precision for c in case_evals) / n, 4)
    mean_recall = round(sum(c.context_recall for c in case_evals) / n, 4)
    abstention_acc = round(sum(1 for c in case_evals if c.abstention_correct) / n, 4)
    fabricated_total = sum(c.fabricated_citation_count for c in case_evals)

    gate_passed = (
        mean_faith >= min_faithfulness
        and mean_cite >= min_citation_precision
        and mean_halluc <= max_hallucination_rate
        and fabricated_total == 0
    )

    return SuiteReport(
        variant_name=variant_name,
        cases_evaluated=n,
        mean_faithfulness=mean_faith,
        mean_hallucination_rate=mean_halluc,
        mean_citation_precision=mean_cite,
        mean_context_recall=mean_recall,
        abstention_accuracy=abstention_acc,
        total_fabricated_citations=fabricated_total,
        gate_passed=gate_passed,
        case_results=tuple(case_evals),
    )


def run_ab_demo(
    *,
    min_faithfulness: float = 0.85,
    min_citation_precision: float = 0.90,
    max_hallucination_rate: float = 0.15,
) -> dict[str, Any]:
    """Compare prompt_a_baseline vs prompt_b_strict_grounded across the golden dataset.

    Simulated demo: both variants' answers are hand-written strings in
    ``datasets.PROMPT_VARIANT_OUTPUTS`` that illustrate failure modes; no LLM is called.
    """
    rep_a = evaluate_variant(
        "prompt_a_baseline",
        PROMPT_VARIANT_OUTPUTS["prompt_a_baseline"],
        min_faithfulness=min_faithfulness,
        min_citation_precision=min_citation_precision,
        max_hallucination_rate=max_hallucination_rate,
    )
    rep_b = evaluate_variant(
        "prompt_b_strict_grounded",
        PROMPT_VARIANT_OUTPUTS["prompt_b_strict_grounded"],
        min_faithfulness=min_faithfulness,
        min_citation_precision=min_citation_precision,
        max_hallucination_rate=max_hallucination_rate,
    )
    return {
        "data_source": "simulated: hand-written answers from datasets.PROMPT_VARIANT_OUTPUTS (no LLM called)",
        "prompt_a_baseline": rep_a.to_dict(include_cases=False),
        "prompt_b_strict_grounded": rep_b.to_dict(include_cases=False),
        "faithfulness_delta_pp": round((rep_b.mean_faithfulness - rep_a.mean_faithfulness) * 100, 2),
        "hallucination_delta_pp": round((rep_b.mean_hallucination_rate - rep_a.mean_hallucination_rate) * 100, 2),
        "winner": rep_b.variant_name if rep_b.mean_faithfulness >= rep_a.mean_faithfulness else rep_a.variant_name,
    }


class RecordValidationError(ValueError):
    """Raised when an external RAG output record does not match the documented schema."""


def _validate_record(idx: int, rec: Any) -> None:
    """Check one record against the schema documented in README / examples/rag_outputs.json."""
    where = f"record[{idx}]"
    if not isinstance(rec, dict):
        raise RecordValidationError(f"{where}: expected a JSON object, got {type(rec).__name__}.")
    if "case_id" in rec:
        where = f"{where} (case_id={rec['case_id']!r})"
    if not isinstance(rec.get("answer"), str):
        raise RecordValidationError(f"{where}: 'answer' is required and must be a string.")
    contexts = rec.get("contexts", [])
    if not isinstance(contexts, list):
        raise RecordValidationError(f"{where}: 'contexts' must be a list of {{doc_id, text}} objects.")
    for c_idx, ctx in enumerate(contexts):
        if not isinstance(ctx, dict) or not isinstance(ctx.get("doc_id"), str) or not isinstance(ctx.get("text"), str):
            raise RecordValidationError(
                f"{where}: contexts[{c_idx}] must be an object with string fields 'doc_id' and 'text'."
            )
    facts = rec.get("expected_facts", [])
    if not isinstance(facts, list) or not all(isinstance(f, str) for f in facts):
        raise RecordValidationError(f"{where}: 'expected_facts' must be a list of strings.")
    if "is_unanswerable" in rec and not isinstance(rec["is_unanswerable"], bool):
        raise RecordValidationError(f"{where}: 'is_unanswerable' must be true or false.")


def evaluate_custom_records(records: list[dict[str, Any]], *, variant_name: str = "custom") -> SuiteReport:
    """Evaluate external RAG outputs.

    Each record: ``answer`` (str, required), ``contexts`` (list of ``{doc_id, text}``), and optional
    ``case_id``, ``question``, ``expected_facts`` (list[str]), ``is_unanswerable`` (bool).
    Raises :class:`RecordValidationError` with the offending record index on malformed input.
    """
    if not isinstance(records, list):
        raise RecordValidationError("Input must be a JSON array of records.")
    dataset: list[GoldenRAGCase] = []
    answers: dict[str, str] = {}
    for idx, rec in enumerate(records):
        _validate_record(idx, rec)
        cid = str(rec.get("case_id") or f"CASE-{idx + 1}")
        contexts = tuple(ContextPassage(doc_id=c["doc_id"], text=c["text"]) for c in rec.get("contexts", []))
        dataset.append(
            GoldenRAGCase(
                case_id=cid,
                question=str(rec.get("question", "")),
                contexts=contexts,
                expected_facts=tuple(str(f) for f in rec.get("expected_facts", [])),
                is_unanswerable=bool(rec.get("is_unanswerable", False)),
            )
        )
        answers[cid] = str(rec.get("answer", ""))
    return evaluate_variant(variant_name, answers, dataset)
