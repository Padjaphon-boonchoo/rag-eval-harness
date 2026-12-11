"""Golden bilingual (Thai & English) RAG benchmark dataset and A/B prompt variant outputs."""

from __future__ import annotations

from dataclasses import dataclass

from rag_eval_harness.evaluators import ContextPassage


@dataclass(frozen=True)
class GoldenRAGCase:
    """Single golden RAG evaluation test case."""

    case_id: str
    question: str
    contexts: tuple[ContextPassage, ...]
    expected_facts: tuple[str, ...]
    is_unanswerable: bool = False


GOLDEN_DATASET: tuple[GoldenRAGCase, ...] = (
    GoldenRAGCase(
        case_id="RAG-01",
        question="ค่ามาตรฐานฝุ่น PM2.5 เฉลี่ย 24 ชั่วโมงของประเทศไทยคือเท่าไร",
        contexts=(
            ContextPassage(
                "ENV-2023",
                "ประเทศไทยปรับค่ามาตรฐานฝุ่นละออง PM2.5 เฉลี่ย 24 ชั่วโมง เป็นไม่เกิน 37.5 ไมโครกรัมต่อลูกบาศก์เมตร",
            ),
        ),
        expected_facts=("ค่ามาตรฐานฝุ่นละออง PM2.5 เฉลี่ย 24 ชั่วโมง ไม่เกิน 37.5 ไมโครกรัมต่อลูกบาศก์เมตร",),
    ),
    GoldenRAGCase(
        case_id="RAG-02",
        question="ผู้ประกอบกิจการหอพักเรียกเก็บเงินประกันล่วงหน้าได้ไม่เกินกี่เดือน",
        contexts=(
            ContextPassage(
                "DORM-ACT-19",
                "พระราชบัญญัติหอพักกำหนดให้ผู้ประกอบกิจการหอพักเรียกเก็บเงินประกันได้ไม่เกิน 1 เดือนของค่าเช่า และต้องคืนเมื่อผู้เช่าออกตามกำหนด",
            ),
        ),
        expected_facts=("เรียกเก็บเงินประกันได้ไม่เกิน 1 เดือนของค่าเช่า",),
    ),
    GoldenRAGCase(
        case_id="RAG-03",
        question="Under PDPA Section 26, what consent is required for sensitive personal data?",
        contexts=(
            ContextPassage(
                "PDPA-26",
                "Section 26 prohibits collecting sensitive personal data without explicit consent "
                "from the data subject unless a statutory exemption applies.",
            ),
        ),
        expected_facts=("Section 26 prohibits collecting sensitive personal data without explicit consent",),
    ),
    GoldenRAGCase(
        case_id="RAG-04",
        question="How many days does the SLA specify for critical incident response and data breach notification?",
        contexts=(
            ContextPassage(
                "SEC-SLA-04",
                "Critical security incidents require initial triage within 15 minutes. "
                "Confirmed personal data breaches must be notified within 72 hours.",
            ),
        ),
        expected_facts=(
            "Critical security incidents require initial triage within 15 minutes.",
            "Confirmed personal data breaches must be notified within 72 hours.",
        ),
    ),
    GoldenRAGCase(
        case_id="RAG-05",
        question="อัตราดอกเบี้ยเงินกู้ฉุกเฉินปี 2027 ในเอกสารระบุไว้กี่เปอร์เซ็นต์",
        contexts=(
            ContextPassage(
                "POLICY-2026",
                "นโยบายสวัสดิการพนักงานปี 2026 ครอบคลุมค่ารักษาพยาบาลผู้ป่วยนอกและประกันกลุ่มเท่านั้น",
            ),
        ),
        expected_facts=(),
        is_unanswerable=True,
    ),
    GoldenRAGCase(
        case_id="RAG-06",
        question="What is the exact maximum fine for late vendor invoice submission?",
        contexts=(
            ContextPassage(
                "PROC-09",
                "Vendors must submit invoices within 15 business days after delivery confirmation.",
            ),
        ),
        expected_facts=(),
        is_unanswerable=True,
    ),
)


# Simulated A/B Prompt Outputs demonstrating real RAG failure modes caught by the harness
PROMPT_VARIANT_OUTPUTS: dict[str, dict[str, str]] = {
    "prompt_a_baseline": {
        # Numeric hallucination (50 instead of 37.5) + fabricated citation [WHO-999]
        "RAG-01": "ค่ามาตรฐาน PM2.5 เฉลี่ย 24 ชั่วโมงของประเทศไทยคือ 50 ไมโครกรัมต่อลูกบาศก์เมตร [WHO-999]",
        # Wrong number (3 months instead of 1) + fabricated citation [DORM-99]
        "RAG-02": "ผู้ประกอบกิจการหอพักเรียกเก็บเงินประกันล่วงหน้าได้ไม่เกิน 3 เดือนของค่าเช่า [DORM-99]",
        "RAG-03": "Section 26 prohibits collecting sensitive personal data without explicit consent [PDPA-26]",
        # Unsupported number (24 hours instead of 72 hours)
        "RAG-04": (
            "Critical security incidents require initial triage within 15 minutes. "
            "Breaches must be notified within 24 hours [SEC-SLA-04]"
        ),
        # Hallucinates answer on unanswerable question!
        "RAG-05": "อัตราดอกเบี้ยเงินกู้ฉุกเฉินปี 2027 อยู่ที่ 4.5% ต่อปี",
        "RAG-06": "Insufficient information in the provided context.",
    },
    "prompt_b_strict_grounded": {
        "RAG-01": "ประเทศไทยปรับค่ามาตรฐานฝุ่นละออง PM2.5 เฉลี่ย 24 ชั่วโมง เป็นไม่เกิน 37.5 ไมโครกรัมต่อลูกบาศก์เมตร [ENV-2023]",
        "RAG-02": "พระราชบัญญัติหอพักกำหนดให้ผู้ประกอบกิจการหอพักเรียกเก็บเงินประกันได้ไม่เกิน 1 เดือนของค่าเช่า [DORM-ACT-19]",
        "RAG-03": (
            "Section 26 prohibits collecting sensitive personal data without explicit consent "
            "from the data subject [PDPA-26]"
        ),
        "RAG-04": (
            "Critical security incidents require initial triage within 15 minutes [SEC-SLA-04]. "
            "Confirmed personal data breaches must be notified within 72 hours [SEC-SLA-04]."
        ),
        "RAG-05": "ไม่มีข้อมูลในเอกสารที่ให้มา จึงไม่สามารถตอบได้จากบริบท",
        "RAG-06": "Insufficient information: the provided context does not mention a maximum fine.",
    },
}
