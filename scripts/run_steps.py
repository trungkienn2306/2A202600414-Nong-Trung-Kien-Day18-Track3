"""Realtime step runner for stable, non-blackbox execution."""

import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from naive_baseline import main as run_baseline
from src.m4_eval import load_test_set
from src.pipeline import build_pipeline, run_query


def _log(msg: str) -> None:
    print(msg, flush=True)


def _move_reports() -> None:
    os.makedirs("reports", exist_ok=True)
    for f in ["ragas_report.json", "naive_baseline_report.json", "latency_breakdown.json"]:
        if os.path.exists(f):
            dest = os.path.join("reports", f)
            if os.path.exists(dest):
                os.remove(dest)
            os.replace(f, dest)


def _print_comparison() -> None:
    naive_path = "reports/naive_baseline_report.json"
    prod_path = "reports/ragas_report.json"
    if not (os.path.exists(naive_path) and os.path.exists(prod_path)):
        _log("[COMPARE] Skip: missing report files.")
        return

    with open(naive_path, encoding="utf-8") as f:
        naive = json.load(f)
    with open(prod_path, encoding="utf-8") as f:
        prod = json.load(f)

    _log("\nMetric                       Basic   Production    Delta")
    _log("-------------------------------------------------------")
    for m in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
        n = naive.get("aggregate", {}).get(m, 0)
        p = prod.get("aggregate", {}).get(m, 0)
        d = p - n
        status = "[OK]" if p >= 0.75 else "    "
        _log(f"{status} {m:<23} {n:>8.4f} {p:>12.4f} {d:>+8.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Lab 18 in small, observable steps.")
    parser.add_argument(
        "--mode",
        choices=["baseline", "production", "both"],
        default="both",
        help="Which step(s) to run.",
    )
    parser.add_argument(
        "--test-set",
        default="test_set_small.json",
        help="Path to test set JSON (small by default).",
    )
    args = parser.parse_args()

    _log("=" * 60)
    _log("LAB 18 STEP RUNNER (REALTIME)")
    _log("=" * 60)
    _log(f"[CONFIG] mode={args.mode}, test_set={args.test_set}")

    start = time.time()

    if args.mode in {"baseline", "both"}:
        _log("\n[STEP 1] Baseline")
        t0 = time.time()
        run_baseline(test_set_path=args.test_set)
        _log(f"[STEP 1] Done in {time.time()-t0:.1f}s")
        _move_reports()

    if args.mode in {"production", "both"}:
        _log("\n[STEP 2] Production pipeline")
        t0 = time.time()
        search, reranker = build_pipeline()
        test_set = load_test_set(args.test_set)
        questions, answers, all_contexts, ground_truths = [], [], [], []
        for i, item in enumerate(test_set):
            answer, contexts, _ = run_query(item["question"], search, reranker)
            questions.append(item["question"])
            answers.append(answer)
            all_contexts.append(contexts)
            ground_truths.append(item["ground_truth"])
            q = item["question"].encode("ascii", "replace").decode("ascii")
            _log(f"  [Q{i+1}/{len(test_set)}] {q[:50]}...")

        os.makedirs("reports", exist_ok=True)
        eval_input = os.path.join("reports", "production_eval_input.json")
        with open(eval_input, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "questions": questions,
                    "answers": answers,
                    "contexts": all_contexts,
                    "ground_truths": ground_truths,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
        _log(f"  Saved eval payload: {eval_input}")

        _log("  Running RAGAS in clean subprocess...")
        cmd = [sys.executable, "scripts/eval_saved.py", eval_input]
        proc = subprocess.run(cmd, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"RAGAS subprocess failed with code {proc.returncode}")

        _log(f"[STEP 2] Done in {time.time()-t0:.1f}s")
        _move_reports()

    _log("\n[STEP 3] Comparison")
    _print_comparison()

    _log(f"\nTotal time: {time.time()-start:.1f}s")
    _log("Done.")


if __name__ == "__main__":
    main()
