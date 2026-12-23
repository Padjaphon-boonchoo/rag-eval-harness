"""Streamlit A/B RAG Evaluation & Hallucination Matrix Dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from rag_eval_harness.config import Settings
from rag_eval_harness.datasets import GOLDEN_DATASET, PROMPT_VARIANT_OUTPUTS
from rag_eval_harness.evaluators import ContextPassage, evaluate_case
from rag_eval_harness.judge import GeminiJudge
from rag_eval_harness.runner import evaluate_variant, run_ab_demo

st.set_page_config(page_title="RAG Eval Harness", layout="wide")
st.title("RAG Eval Harness: Faithfulness & Hallucination CI Matrix")
st.caption("Evaluate Thai/English RAG Faithfulness, Citation Precision, Numeric Hallucinations & A/B Prompts")

with st.sidebar:
    st.header("CI Quality Gate Thresholds")
    min_faith = st.slider("Min Faithfulness", 0.50, 1.00, 0.85, 0.05)
    min_cite = st.slider("Min Citation Precision", 0.50, 1.00, 0.90, 0.05)
    max_halluc = st.slider("Max Hallucination Rate", 0.00, 0.50, 0.15, 0.05)
    api_key = st.text_input("Gemini API Key (optional Judge)", type="password")
    settings = Settings.from_env(api_key_override=api_key or None)

ab = run_ab_demo(
    min_faithfulness=min_faith,
    min_citation_precision=min_cite,
    max_hallucination_rate=max_halluc,
)
rep_a = evaluate_variant(
    "prompt_a_baseline",
    PROMPT_VARIANT_OUTPUTS["prompt_a_baseline"],
    min_faithfulness=min_faith,
    min_citation_precision=min_cite,
    max_hallucination_rate=max_halluc,
)
rep_b = evaluate_variant(
    "prompt_b_strict_grounded",
    PROMPT_VARIANT_OUTPUTS["prompt_b_strict_grounded"],
    min_faithfulness=min_faith,
    min_citation_precision=min_cite,
    max_hallucination_rate=max_halluc,
)

tab_matrix, tab_claims, tab_sandbox = st.tabs(
    ["1. A/B Prompt CI Matrix", "2. Claim & Citation Inspector", "3. Live Answer Sandbox"]
)

with tab_matrix:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Faithfulness (A -> B)",
        f"{rep_b.mean_faithfulness * 100:.1f}%",
        f"{ab['faithfulness_delta_pp']:+.1f} pp",
    )
    c2.metric(
        "Hallucination (A -> B)",
        f"{rep_b.mean_hallucination_rate * 100:.1f}%",
        f"{ab['hallucination_delta_pp']:+.1f} pp",
    )
    c3.metric(
        "Fabricated Citations (A -> B)",
        f"{rep_a.total_fabricated_citations} -> {rep_b.total_fabricated_citations}",
    )
    c4.metric("Prompt B CI Gate", "PASSED" if rep_b.gate_passed else "FAILED")

    matrix_df = pd.DataFrame(
        [
            {
                "Variant": rep_a.variant_name,
                "Faithfulness": rep_a.mean_faithfulness,
                "Hallucination Rate": rep_a.mean_hallucination_rate,
                "Citation Precision": rep_a.mean_citation_precision,
                "Abstention Accuracy": rep_a.abstention_accuracy,
            },
            {
                "Variant": rep_b.variant_name,
                "Faithfulness": rep_b.mean_faithfulness,
                "Hallucination Rate": rep_b.mean_hallucination_rate,
                "Citation Precision": rep_b.mean_citation_precision,
                "Abstention Accuracy": rep_b.abstention_accuracy,
            },
        ]
    )
    st.plotly_chart(
        px.bar(
            matrix_df,
            x="Variant",
            y=["Faithfulness", "Citation Precision", "Abstention Accuracy", "Hallucination Rate"],
            barmode="group",
            title="A/B Prompt Comparison Across RAG Quality Metrics",
        ),
        width="stretch",
    )
    st.dataframe(matrix_df, width="stretch")

with tab_claims:
    chosen = st.radio("Inspect Variant", ["prompt_a_baseline", "prompt_b_strict_grounded"], horizontal=True)
    active_rep = rep_a if chosen == "prompt_a_baseline" else rep_b
    rows = [
        {
            "case_id": c.case_id,
            "faithfulness": c.faithfulness,
            "hallucination_rate": c.hallucination_rate,
            "citation_precision": c.citation_precision,
            "abstention_correct": c.abstention_correct,
            "fabricated_citations": c.fabricated_citation_count,
        }
        for c in active_rep.case_results
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch")

with tab_sandbox:
    case_choice = st.selectbox("Select Golden Case", [c.case_id for c in GOLDEN_DATASET])
    g_case = next(c for c in GOLDEN_DATASET if c.case_id == case_choice)
    st.write(f"**Question:** {g_case.question}")
    for p in g_case.contexts:
        st.info(f"[{p.doc_id}] {p.text}")

    test_answer = st.text_area(
        "Test Candidate Answer",
        value=PROMPT_VARIANT_OUTPUTS["prompt_a_baseline"][g_case.case_id],
        height=100,
    )
    if st.button("Score Answer", type="primary"):
        res = evaluate_case(
            case_id=g_case.case_id,
            answer=test_answer,
            contexts=list(g_case.contexts),
            expected_facts=list(g_case.expected_facts),
            is_unanswerable=g_case.is_unanswerable,
            question=g_case.question,
        )
        st.write(
            f"Faithfulness: **{res.faithfulness:.2f}** | Hallucination: **{res.hallucination_rate:.2f}** | "
            f"Fabricated Citations: **{res.fabricated_citation_count}**"
        )
        if settings.gemini_api_key:
            judge = GeminiJudge(settings.gemini_api_key, settings.gemini_model)
            j_res = judge.assess_answer(
                g_case.question,
                test_answer,
                [ContextPassage(p.doc_id, p.text) for p in g_case.contexts],
            )
            st.caption(f"Gemini Judge: faithful={j_res.faithful}, score={j_res.score} — {j_res.rationale}")
