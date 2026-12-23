# RAG Eval Harness

Automated **LLM Faithfulness, Hallucination, Citation Precision, and A/B Prompt CI Evaluation Harness** supporting both **Thai & English** RAG pipelines.

[![CI](https://github.com/Padjaphon-boonchoo/rag-eval-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/Padjaphon-boonchoo/rag-eval-harness/actions/workflows/ci.yml)

## What It Catches

- **Numeric & Fact Hallucinations**: Flags a claim when it contains a number that does not appear in the retrieved context (e.g. `50` instead of `37.5` µg/m³, or `24 hours` instead of `72 hours`), even when the surrounding wording looks fluent. Works on unspaced Thai (`24ชั่วโมง`) and Thai digits (`๗๒`).
- **Fabricated Citations**: Checks that bracketed citations (`[ENV-2023]`, `[PDPA-26]`) refer to a retrieved passage and that the claim **lexically overlaps** that passage (char-trigram + word overlap plus exact number match). Invented IDs like `[WHO-999]` are caught. This is a lexical heuristic, not semantic entailment: correct paraphrases can score low, and a negation that reuses the context's words can score high.
- **Unanswerable Abstention Failures**: Tests out-of-scope prompts where the model must abstain instead of guessing. An answer only counts as an abstention if it hedges **and** makes no further claim. "ไม่มีข้อมูลในเอกสาร แต่อัตราคือ 4.5%" counts as a hallucination, not an abstention.
- **A/B Prompt CI Release Gates**: Compares prompt/model variants side-by-side and exits non-zero in CI if faithfulness or citation precision falls below threshold.

## Evaluation Flow

```mermaid
flowchart LR
    Q["Golden Bilingual Cases (Answerable + Unanswerable)"] --> AB["Variant A (Baseline) vs Variant B (Strict Grounded)"]
    AB --> CLM["Atomic Claim Splitter & Citation Extractor"]
    CLM --> GRD["Bilingual Lexical Overlap + Numeric Verification"]
    GRD --> MET["Faithfulness, Hallucination Rate, Citation Precision, Context Recall"]
    MET --> GATE["CI Release Gate + Streamlit A/B Matrix"]
```

The optional Gemini judge (`judge.py`) is **not** part of this pipeline, the metrics, or the CI gate. It only runs in the Streamlit "sandbox" tab, as a second opinion on a single answer, when you supply a `GEMINI_API_KEY`.

## Metrics

| Metric | What it measures |
|---|---|
| Faithfulness | Share of answer claims that pass the lexical-overlap + number check against the retrieved contexts and have no fabricated citations |
| Hallucination rate | `1 - faithfulness` |
| Citation precision | Valid cited passages on supported claims ÷ all citations |
| Context recall | **Retriever** metric: share of `expected_facts` found (lexically) in the retrieved contexts. It does not depend on the answer, so in the built-in demo, where retrieval is fixed, it is 1.0 for both variants. It is only informative when you evaluate your own retrieval output. |
| Abstention accuracy | Unanswerable cases correctly declined and answerable cases not wrongly declined |

## Simulated A/B Demo (`uv run rag-eval demo`)

> **This is a simulated demo, not a model benchmark.** Both variants' answers are hand-written strings in `datasets.PROMPT_VARIANT_OUTPUTS`, made up to show the failure modes the harness catches. No LLM is called. The table shows the harness scoring those canned answers, not how real prompts perform.

| Variant | Faithfulness | Hallucination Rate | Citation Precision | Abstention Accuracy | Fabricated Citations | CI Gate |
|---|---:|---:|---:|---:|---:|---|
| `prompt_a_baseline` | 41.67% | 58.33% | 33.33% | 83.33% | 2 | FAILED |
| `prompt_b_strict_grounded` | **100.00%** | **0.00%** | **100.00%** | **100.00%** | **0** | **PASSED (+58.33 pp)** |

## Evaluating Your Own RAG Outputs

`rag-eval evaluate --input FILE` reads a JSON array of records. See [`examples/rag_outputs.json`](examples/rag_outputs.json) for an example.

| Field | Type | Required | Notes |
|---|---|---|---|
| `answer` | string | yes | Generated answer; cite passages as `[doc_id]` |
| `contexts` | list of `{"doc_id": str, "text": str}` | yes (may be empty) | Retrieved passages given to the generator |
| `case_id` | string | no | Defaults to `CASE-<n>` |
| `question` | string | no | Numbers in the question may be repeated in an abstention |
| `expected_facts` | list of strings | no | Golden facts, used for context recall |
| `is_unanswerable` | bool | no | `true` if the correct behaviour is to abstain |

Malformed records are rejected with a clear message naming the record (e.g. `record[0] (case_id='X'): contexts[0] must be an object with string fields 'doc_id' and 'text'`). The CLI exits with code 1 when the CI gate fails. On invalid input it also exits with code 1 and prints an `error:` message to stderr. `POST /v1/evaluate-batch` returns HTTP 422 for invalid input.

## Quickstart

```zsh
# 1. Install dependencies
uv sync

# 2. Run the simulated A/B demo (canned answers, no LLM call)
uv run rag-eval demo

# 3. Evaluate custom RAG output JSON with CI gate
uv run rag-eval evaluate --input examples/rag_outputs.json --variant v2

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
