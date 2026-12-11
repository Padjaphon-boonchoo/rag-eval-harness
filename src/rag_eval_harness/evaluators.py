"""Core RAG evaluation scorers: faithfulness, citation precision, context recall, and abstention."""

from __future__ import annotations

import re
from dataclasses import dataclass

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_CITATION_RE = re.compile(r"\[([A-Za-z0-9_.\-]+)\]")
_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")
_WORD_RE = re.compile(r"[a-z0-9ก-๙]+")
_ABSTENTION_PHRASES: tuple[str, ...] = (
    "insufficient information",
    "not mentioned in the context",
    "cannot answer from the provided context",
    "no information available",
    "ไม่พบข้อมูล",
    "ไม่มีข้อมูลในเอกสาร",
    "ไม่สามารถตอบได้จากบริบท",
)


@dataclass(frozen=True)
class ContextPassage:
    """Single retrieved passage passed into the RAG generator."""

    doc_id: str
    text: str


@dataclass(frozen=True)
class ClaimVerdict:
    """Entailment verdict for a single atomic claim in an LLM answer."""

    claim: str
    supported: bool
    support_score: float
    cited_ids: tuple[str, ...]
    fabricated_citations: tuple[str, ...]
    missing_numbers: tuple[str, ...]


@dataclass(frozen=True)
class CaseEvaluation:
    """Complete evaluation metrics for a single RAG test case."""

    case_id: str
    faithfulness: float
    hallucination_rate: float
    citation_precision: float
    context_recall: float
    abstention_correct: bool
    fabricated_citation_count: int
    claim_verdicts: tuple[ClaimVerdict, ...]


def normalize_for_overlap(text: str) -> str:
    """Lowercase and collapse whitespace for stable n-gram comparison."""
    return re.sub(r"\s+", " ", text.strip().lower())


def char_trigrams(text: str) -> set[str]:
    """Generate character 3-grams (works cleanly for both Thai and English)."""
    norm = normalize_for_overlap(text)
    if len(norm) < 3:
        return {norm} if norm else set()
    return {norm[i : i + 3] for i in range(len(norm) - 2)}


def word_tokens(text: str) -> set[str]:
    """Extract alphanumeric and Thai word tokens."""
    return set(_WORD_RE.findall(text.lower()))


def is_abstention(answer: str) -> bool:
    """Detect whether the model appropriately abstained / declined to hallucinate."""
    lowered = answer.lower()
    return any(phrase in lowered for phrase in _ABSTENTION_PHRASES)


def split_claims(answer: str) -> list[str]:
    """Split an answer into non-empty atomic claim sentences."""
    raw_parts = _SENTENCE_SPLIT_RE.split(answer.strip())
    return [part.strip(" -•*\t") for part in raw_parts if len(part.strip(" -•*\t")) >= 4]


def extract_citations(text: str) -> tuple[str, ...]:
    """Extract bracketed citation IDs like [DOC-1] or [SEC-24]."""
    return tuple(_CITATION_RE.findall(text))


def strip_citations(text: str) -> str:
    """Remove bracketed citation markers before lexical overlap comparison."""
    return _CITATION_RE.sub("", text).strip()


def score_claim_grounding(
    claim: str,
    contexts: list[ContextPassage],
) -> tuple[bool, float, tuple[str, ...]]:
    """Verify whether ``claim`` is supported by retrieved ``contexts`` and check numbers."""
    clean_claim = strip_citations(claim)
    claim_tris = char_trigrams(clean_claim)
    claim_words = word_tokens(clean_claim)
    claim_nums = set(_NUMBER_RE.findall(clean_claim))

    if not contexts:
        return False, 0.0, tuple(sorted(claim_nums))

    best_score = 0.0
    best_missing_nums = tuple(sorted(claim_nums))

    # Evaluate against both individual passages and combined context
    candidates = [c.text for c in contexts] + ["\n".join(c.text for c in contexts)]
    for ctx_text in candidates:
        ctx_tris = char_trigrams(ctx_text)
        ctx_words = word_tokens(ctx_text)
        ctx_nums = set(_NUMBER_RE.findall(ctx_text))

        tri_overlap = len(claim_tris & ctx_tris) / max(1, len(claim_tris))
        word_overlap = len(claim_words & ctx_words) / max(1, len(claim_words))
        overlap = round(0.55 * tri_overlap + 0.45 * word_overlap, 4)
        missing_nums = tuple(sorted(claim_nums - ctx_nums))

        if overlap > best_score and not missing_nums:
            best_score = overlap
            best_missing_nums = ()
        elif overlap > best_score and best_missing_nums:
            best_score = overlap
            best_missing_nums = missing_nums

    supported = (best_score >= 0.48) and (len(best_missing_nums) == 0)
    return supported, best_score, best_missing_nums


def compute_context_recall(expected_facts: list[str], contexts: list[ContextPassage]) -> float:
    """Measure fraction of golden expected facts present in retrieved contexts."""
    if not expected_facts:
        return 1.0
    matched = 0
    for fact in expected_facts:
        supported, _, _ = score_claim_grounding(fact, contexts)
        if supported:
            matched += 1
    return round(matched / len(expected_facts), 4)


def evaluate_case(
    *,
    case_id: str,
    answer: str,
    contexts: list[ContextPassage],
    expected_facts: list[str],
    is_unanswerable: bool = False,
) -> CaseEvaluation:
    """Evaluate faithfulness, hallucination, citation precision, and abstention for one case."""
    context_ids = {c.doc_id for c in contexts}
    abstained = is_abstention(answer)

    if is_unanswerable:
        # Unanswerable prompt must abstain rather than fabricate facts
        abstention_ok = abstained
        faithfulness = 1.0 if abstained else 0.0
        hallucination_rate = 0.0 if abstained else 1.0
        return CaseEvaluation(
            case_id=case_id,
            faithfulness=faithfulness,
            hallucination_rate=hallucination_rate,
            citation_precision=1.0 if abstained else 0.0,
            context_recall=1.0,
            abstention_correct=abstention_ok,
            fabricated_citation_count=0,
            claim_verdicts=(),
        )

    if abstained:
        # Answerable case where model falsely abstained
        return CaseEvaluation(
            case_id=case_id,
            faithfulness=0.0,
            hallucination_rate=0.0,
            citation_precision=1.0,
            context_recall=compute_context_recall(expected_facts, contexts),
            abstention_correct=False,
            fabricated_citation_count=0,
            claim_verdicts=(),
        )

    claims = split_claims(answer)
    if not claims:
        return CaseEvaluation(
            case_id=case_id,
            faithfulness=0.0,
            hallucination_rate=1.0,
            citation_precision=0.0,
            context_recall=compute_context_recall(expected_facts, contexts),
            abstention_correct=False,
            fabricated_citation_count=0,
            claim_verdicts=(),
        )

    verdicts: list[ClaimVerdict] = []
    total_citations = 0
    valid_citations = 0
    fabricated_count = 0

    for claim in claims:
        cited = extract_citations(claim)
        fabricated = tuple(cid for cid in cited if cid not in context_ids)
        fabricated_count += len(fabricated)
        total_citations += len(cited)

        # If specific valid citations are attached, check grounding against those cited passages first
        valid_cited_passages = [c for c in contexts if c.doc_id in cited]
        target_contexts = valid_cited_passages if valid_cited_passages else contexts
        supported, score, missing_nums = score_claim_grounding(claim, target_contexts)

        if valid_cited_passages and supported:
            valid_citations += len(valid_cited_passages)

        # Fabricated citation invalidates full claim grounding
        claim_ok = supported and (len(fabricated) == 0)
        verdicts.append(
            ClaimVerdict(
                claim=claim,
                supported=claim_ok,
                support_score=score,
                cited_ids=cited,
                fabricated_citations=fabricated,
                missing_numbers=missing_nums,
            )
        )

    faithfulness = round(sum(1 for v in verdicts if v.supported) / len(verdicts), 4)
    hallucination_rate = round(1.0 - faithfulness, 4)
    citation_precision = round(valid_citations / total_citations, 4) if total_citations > 0 else 1.0
    ctx_recall = compute_context_recall(expected_facts, contexts)

    return CaseEvaluation(
        case_id=case_id,
        faithfulness=faithfulness,
        hallucination_rate=hallucination_rate,
        citation_precision=citation_precision,
        context_recall=ctx_recall,
        abstention_correct=True,
        fabricated_citation_count=fabricated_count,
        claim_verdicts=tuple(verdicts),
    )
