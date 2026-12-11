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
