# RAG Eval Harness

Automated **LLM Faithfulness, Hallucination, Citation Precision, and A/B Prompt CI Evaluation Harness** supporting both **Thai & English** RAG pipelines.

[![CI](https://github.com/Padjaphon-boonchoo/rag-eval-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/Padjaphon-boonchoo/rag-eval-harness/actions/workflows/ci.yml)

## What It Catches

- **Numeric & Fact Hallucinations**: Detects when an LLM swaps numbers (e.g. `50` instead of `37.5` µg/m³, or `24 hours` instead of `72 hours`) even when the surrounding phrasing looks fluent.
- **Fabricated Citations**: Verifies bracketed citations (`[ENV-2023]`, `[PDPA-26]`) exist in the retrieved context and entail the attached claim—catching invented IDs like `[WHO-999]`.
- **Unanswerable Abstention Failures**: Tests out-of-scope prompts where the model must abstain instead of guessing.
- **A/B Prompt CI Release Gates**: Compares prompt/model variants side-by-side and exits non-zero in CI if faithfulness or citation precision falls below threshold.

## Evaluation Flow

```mermaid
flowchart LR
    Q["Golden Bilingual Cases (Answerable + Unanswerable)"] --> AB["Variant A (Baseline) vs Variant B (Strict Grounded)"]
    AB --> CLM["Atomic Claim Splitter & Citation Extractor"]
    CLM --> GRD["Bilingual Overlap + Numeric Verification (+ Optional Gemini Judge)"]
    GRD --> MET["Faithfulness, Hallucination Rate, Citation Precision, Context Recall"]
    MET --> GATE["CI Release Gate + Streamlit A/B Matrix"]
```

## Benchmark Demo (`uv run rag-eval demo`)

| Variant | Faithfulness | Hallucination Rate | Citation Precision | Abstention Accuracy | Fabricated Citations | CI Gate |
|---|---:|---:|---:|---:|---:|---|
| `prompt_a_baseline` | 41.67% | 58.33% | 33.33% | 83.33% | 2 | FAILED |
| `prompt_b_strict_grounded` | **100.00%** | **0.00%** | **100.00%** | **100.00%** | **0** | **PASSED (+58.33 pp)** |

## Quickstart

```zsh
# 1. Install dependencies
uv sync

# 2. Run built-in A/B prompt comparison demo
uv run rag-eval demo

# 3. Evaluate custom RAG output JSON with CI gate
uv run rag-eval evaluate --input rag_outputs.json --variant v2

# 4. Launch Streamlit Matrix UI or FastAPI service
uv run streamlit run app.py
uv run uvicorn rag_eval_harness.api:app --reload
```

## Quality Checks

```zsh
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
```
