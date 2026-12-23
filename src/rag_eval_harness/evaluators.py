"""Core RAG evaluation scorers: faithfulness, citation precision, context recall, and abstention."""

from __future__ import annotations

import re
from dataclasses import dataclass

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_CITATION_RE = re.compile(r"\[([A-Za-z0-9_.\-]+)\]")
# Digit-only lookarounds (not \b): Thai script has no spaces, so "24ชั่วโมง" must still yield "24".
_NUMBER_RE = re.compile(r"(?<![\d.,])\d+(?:[.,]\d+)*(?!\d)")
_THAI_DIGITS = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")
_THOUSANDS_RE = re.compile(r"^\d{1,3}(?:,\d{3})+$")
# A hedge followed by one of these usually introduces a claim ("no info, but the rate is ...").
_CONTRAST_RE = re.compile(r"\b(?:but|however|although|though|that said)\b|แต่|อย่างไรก็ตาม|ทั้งนี้", re.IGNORECASE)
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


def extract_numbers(text: str) -> set[str]:
    """Extract numeric tokens, normalising Thai digits (๐-๙) and thousands separators."""
    normalized = text.translate(_THAI_DIGITS)
    numbers: set[str] = set()
    for raw in _NUMBER_RE.findall(normalized):
        numbers.add(raw.replace(",", "") if _THOUSANDS_RE.match(raw) else raw)
    return numbers


@dataclass(frozen=True)
class ContextPassage:
    """Single retrieved passage passed into the RAG generator."""

    doc_id: str
    text: str


@dataclass(frozen=True)
class ClaimVerdict:
    """Lexical-grounding verdict for a single claim (n-gram/word overlap + exact number match).

    This is a heuristic proxy for support, not semantic entailment: paraphrases can score low
    and negations that reuse the context's wording can score high.
    """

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


def contains_abstention_phrase(answer: str) -> bool:
    """True if the answer contains any known hedge/abstention phrase."""
    lowered = answer.lower()
    return any(phrase in lowered for phrase in _ABSTENTION_PHRASES)


def is_abstention(answer: str, *, question: str = "") -> bool:
    """Detect a *pure* abstention: a hedge phrase with no additional factual claims.

    A hedge alone is not enough -- "ไม่มีข้อมูลในเอกสาร แต่อัตราคือ 4.5%" still asserts a figure.
    The answer counts as an abstention only if it contains a hedge phrase, introduces no numbers
    beyond those already in ``question``, has no contrast clause ("but ..." / "แต่ ..."), and every
    sentence carries a hedge phrase.
    """
    if not contains_abstention_phrase(answer):
        return False
    body = strip_citations(answer)
    if extract_numbers(body) - extract_numbers(question):
        return False
    if _CONTRAST_RE.search(body):
        return False
    return all(contains_abstention_phrase(claim) for claim in split_claims(body))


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
    """Score lexical support of ``claim`` by ``contexts`` and require every number to appear there.

    Returns ``(supported, overlap_score, missing_numbers)``. Support is a weighted char-trigram /
    word overlap threshold, i.e. a lexical heuristic rather than NLI entailment.
    """
    clean_claim = strip_citations(claim)
    claim_tris = char_trigrams(clean_claim)
    claim_words = word_tokens(clean_claim)
    claim_nums = extract_numbers(clean_claim)

    if not contexts:
        return False, 0.0, tuple(sorted(claim_nums))

    best_score = 0.0
    best_missing_nums = tuple(sorted(claim_nums))

    # Evaluate against both individual passages and combined context
    candidates = [c.text for c in contexts] + ["\n".join(c.text for c in contexts)]
    for ctx_text in candidates:
        ctx_tris = char_trigrams(ctx_text)
        ctx_words = word_tokens(ctx_text)
        ctx_nums = extract_numbers(ctx_text)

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
    """Retriever metric: fraction of golden ``expected_facts`` lexically found in the retrieved contexts.

    It is independent of the generated answer, so it only moves when retrieval changes. With a
    fixed retrieval set (as in the built-in A/B demo) it is constant across prompt variants.
    """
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
    question: str = "",
) -> CaseEvaluation:
    """Evaluate faithfulness, hallucination, citation precision, and abstention for one case.

    ``question`` is optional; numbers it contains may be restated in an abstention.
    """
    context_ids = {c.doc_id for c in contexts}
    abstained = is_abstention(answer, question=question)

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
