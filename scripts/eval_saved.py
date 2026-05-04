"""Run RAGAS from saved QA payload in a clean process."""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.m4_eval import evaluate_ragas, failure_analysis, save_report


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: python scripts/eval_saved.py <input_json>")
        return 1

    input_path = sys.argv[1]
    if not os.path.exists(input_path):
        print(f"Input not found: {input_path}")
        return 1

    with open(input_path, encoding="utf-8") as f:
        payload = json.load(f)

    questions = payload.get("questions", [])
    answers = payload.get("answers", [])
    contexts = payload.get("contexts", [])
    ground_truths = payload.get("ground_truths", [])

    print(f"[EVAL] Loaded {len(questions)} rows", flush=True)
    results = evaluate_ragas(questions, answers, contexts, ground_truths)
    failures = failure_analysis(results.get("per_question", []))
    save_report(results, failures)
    print("[EVAL] Done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
