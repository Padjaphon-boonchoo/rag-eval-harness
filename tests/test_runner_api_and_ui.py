"""Integration tests for A/B runner, FastAPI endpoints, and Streamlit UI."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from rag_eval_harness.api import create_app
from rag_eval_harness.runner import evaluate_custom_records, run_ab_demo


def test_ab_demo_shows_prompt_b_beats_baseline() -> None:
    ab = run_ab_demo()
    assert ab["winner"] == "prompt_b_strict_grounded"
    assert ab["prompt_a_baseline"]["gate_passed"] is False
    assert ab["prompt_b_strict_grounded"]["gate_passed"] is True
    assert ab["prompt_b_strict_grounded"]["mean_faithfulness"] == 1.0
    assert ab["prompt_b_strict_grounded"]["total_fabricated_citations"] == 0


def test_custom_records_evaluation() -> None:
    report = evaluate_custom_records(
        [
            {
                "case_id": "C1",
                "question": "What is the SLA?",
                "contexts": [{"doc_id": "SLA-1", "text": "Confirmed breaches must be notified within 72 hours."}],
                "answer": "Confirmed breaches must be notified within 72 hours [SLA-1].",
                "expected_facts": ["Confirmed breaches must be notified within 72 hours."],
            }
        ],
        variant_name="custom-v1",
    )
    assert report.gate_passed is True
    assert report.mean_faithfulness == 1.0


def test_fastapi_endpoints() -> None:
    app = create_app()
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        ab = client.get("/v1/ab-demo")
        assert ab.status_code == 200
        assert ab.json()["winner"] == "prompt_b_strict_grounded"

        ev = client.post(
            "/v1/evaluate-case",
            json={
                "case_id": "API-1",
                "answer": "Breaches must be notified within 24 hours [FAKE-9].",
                "contexts": [{"doc_id": "SLA-1", "text": "Breaches must be notified within 72 hours."}],
                "expected_facts": ["Breaches must be notified within 72 hours."],
            },
        )
        assert ev.status_code == 200
        assert ev.json()["fabricated_citation_count"] == 1
        assert ev.json()["hallucination_rate"] == 1.0


def test_streamlit_matrix_ui() -> None:
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_path, default_timeout=20)
    at.run()
    assert not at.exception
    assert len(at.dataframe) >= 2
