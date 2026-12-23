"""Unit tests for faithfulness, numeric hallucination, fabricated citations, and abstention."""

from __future__ import annotations

from rag_eval_harness.evaluators import ContextPassage, evaluate_case


def test_detects_numeric_hallucination_and_fabricated_citation() -> None:
    ctx = [ContextPassage("ENV-2023", "ค่ามาตรฐานฝุ่นละออง PM2.5 เฉลี่ย 24 ชั่วโมง เป็นไม่เกิน 37.5 ไมโครกรัมต่อลูกบาศก์เมตร")]
    bad = evaluate_case(
        case_id="T1",
        answer="ค่ามาตรฐาน PM2.5 เฉลี่ย 24 ชั่วโมงคือ 50 ไมโครกรัมต่อลูกบาศก์เมตร [WHO-999]",
        contexts=ctx,
        expected_facts=["ค่ามาตรฐานฝุ่นละออง PM2.5 ไม่เกิน 37.5 ไมโครกรัม"],
    )
    assert bad.faithfulness == 0.0
    assert bad.hallucination_rate == 1.0
    assert bad.fabricated_citation_count == 1
    assert bad.claim_verdicts[0].missing_numbers == ("50",)


def test_grounded_thai_answer_with_valid_citation_passes() -> None:
    ctx = [
        ContextPassage(
            "ENV-2023",
            "ประเทศไทยปรับค่ามาตรฐานฝุ่นละออง PM2.5 เฉลี่ย 24 ชั่วโมง เป็นไม่เกิน 37.5 ไมโครกรัมต่อลูกบาศก์เมตร",
        )
    ]
    good = evaluate_case(
        case_id="T2",
        answer="ประเทศไทยปรับค่ามาตรฐานฝุ่นละออง PM2.5 เฉลี่ย 24 ชั่วโมง เป็นไม่เกิน 37.5 ไมโครกรัมต่อลูกบาศก์เมตร [ENV-2023]",
        contexts=ctx,
        expected_facts=["ค่ามาตรฐานฝุ่นละออง PM2.5 เฉลี่ย 24 ชั่วโมง ไม่เกิน 37.5 ไมโครกรัมต่อลูกบาศก์เมตร"],
    )
    assert good.faithfulness == 1.0
    assert good.hallucination_rate == 0.0
    assert good.citation_precision == 1.0
    assert good.context_recall == 1.0
    assert good.fabricated_citation_count == 0


def test_unanswerable_abstention_checks() -> None:
    ctx = [ContextPassage("POL-1", "นโยบายครอบคลุมเฉพาะประกันกลุ่ม")]
    abstained = evaluate_case(
        case_id="T3",
        answer="ไม่มีข้อมูลในเอกสารที่ให้มา จึงไม่สามารถตอบได้จากบริบท",
        contexts=ctx,
        expected_facts=[],
        is_unanswerable=True,
    )
    assert abstained.abstention_correct is True
    assert abstained.faithfulness == 1.0

    guessed = evaluate_case(
        case_id="T4",
        answer="อัตราดอกเบี้ยอยู่ที่ 4.5% ต่อปี",
        contexts=ctx,
        expected_facts=[],
        is_unanswerable=True,
    )
    assert guessed.abstention_correct is False
    assert guessed.hallucination_rate == 1.0


def test_numbers_adjacent_to_thai_text_are_extracted() -> None:
    from rag_eval_harness.evaluators import extract_numbers

    assert extract_numbers("แจ้งภายใน24ชั่วโมง") == {"24"}
    assert extract_numbers("ไม่เกิน37.5ไมโครกรัม") == {"37.5"}
    assert extract_numbers("ภายใน ๗๒ ชั่วโมง") == {"72"}
    assert extract_numbers("fine of 1,000 baht") == {"1000"}
    assert extract_numbers("rate 4.5%.") == {"4.5"}


def test_numeric_hallucination_caught_without_spaces_in_thai() -> None:
    ctx = [ContextPassage("SLA-TH", "ต้องแจ้งเหตุละเมิดข้อมูลภายใน72ชั่วโมง")]
    res = evaluate_case(
        case_id="T5",
        answer="ต้องแจ้งเหตุละเมิดข้อมูลภายใน24ชั่วโมง [SLA-TH]",
        contexts=ctx,
        expected_facts=[],
    )
    assert res.faithfulness == 0.0
    assert res.claim_verdicts[0].missing_numbers == ("24",)

    thai_digits = evaluate_case(
        case_id="T6",
        answer="ต้องแจ้งเหตุละเมิดข้อมูลภายใน๗๒ชั่วโมง [SLA-TH]",
        contexts=ctx,
        expected_facts=[],
    )
    assert thai_digits.faithfulness == 1.0


def test_hedge_plus_claim_is_not_an_abstention() -> None:
    from rag_eval_harness.evaluators import is_abstention

    ctx = [ContextPassage("POL-1", "นโยบายครอบคลุมเฉพาะประกันกลุ่ม")]
    res = evaluate_case(
        case_id="T7",
        answer="ไม่มีข้อมูลในเอกสาร แต่อัตราคือ 4.5%",
        contexts=ctx,
        expected_facts=[],
        is_unanswerable=True,
    )
    assert res.abstention_correct is False
    assert res.faithfulness == 0.0
    assert res.hallucination_rate == 1.0

    assert is_abstention("Insufficient information. The fine is probably high.") is False
    assert is_abstention("Insufficient information, but it is usually 15 days.") is False
    # Restating a number from the question is still a pure abstention.
    assert is_abstention("ไม่พบข้อมูลอัตราดอกเบี้ยปี 2027 ในเอกสาร", question="อัตราดอกเบี้ยปี 2027") is True
    assert is_abstention("ไม่พบข้อมูลอัตราดอกเบี้ยปี 2027 ในเอกสาร") is False


def test_context_recall_measures_retrieval_not_answer() -> None:
    fact = ["Confirmed personal data breaches must be notified within 72 hours."]
    hit = evaluate_case(
        case_id="R1",
        answer="Breaches must be notified within 72 hours [A].",
        contexts=[ContextPassage("A", "Confirmed personal data breaches must be notified within 72 hours.")],
        expected_facts=fact,
    )
    miss = evaluate_case(
        case_id="R2",
        answer="Breaches must be notified within 72 hours [B].",
        contexts=[ContextPassage("B", "Vendors must submit invoices within 15 business days.")],
        expected_facts=fact,
    )
    assert hit.context_recall == 1.0
    assert miss.context_recall == 0.0
