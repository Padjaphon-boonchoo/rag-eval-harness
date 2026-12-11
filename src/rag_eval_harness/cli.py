"""CLI entrypoint for running A/B RAG evaluations and CI faithfulness gates."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rag_eval_harness.runner import evaluate_custom_records, run_ab_demo


def main() -> None:
    """Execute rag-eval subcommands (demo, evaluate)."""
    parser = argparse.ArgumentParser(description="RAG Faithfulness & Hallucination CI Harness")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run A/B comparison of prompt_a_baseline vs prompt_b_strict_grounded.")

    eval_p = sub.add_parser("evaluate", help="Evaluate a custom RAG JSON output file against CI thresholds.")
    eval_p.add_argument("--input", required=True, help="Path to JSON array of RAG evaluation records.")
    eval_p.add_argument("--variant", default="candidate")

    args = parser.parse_args()
    if args.command == "demo":
        print(json.dumps(run_ab_demo(), ensure_ascii=False, indent=2))
        return

    if args.command == "evaluate":
        records = list(json.loads(Path(args.input).read_text(encoding="utf-8")))
        report = evaluate_custom_records(records, variant_name=args.variant)
        print(json.dumps(report.to_dict(include_cases=False), ensure_ascii=False, indent=2))
        if not report.gate_passed:
            sys.exit(1)


if __name__ == "__main__":
    main()
