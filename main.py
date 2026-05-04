"""
Lab 18: Production RAG Pipeline — Main Entry Point
===================================================
Usage:
    python main.py
"""

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: F401  — sets UTF-8 + HF offline early


def main():
    print("=" * 60)
    print("LAB 18: PRODUCTION RAG PIPELINE")
    print("=" * 60)
    start = time.time()

    os.makedirs("reports", exist_ok=True)

    # Step 1: Basic Baseline
    print("\n[STEP 1] Running Basic RAG Baseline...")
    print("-" * 40)
    from naive_baseline import main as run_baseline
    run_baseline()

    # Step 2: Production Pipeline
    print("\n[STEP 2] Running Production Pipeline...")
    print("-" * 40)
    from src.pipeline import build_pipeline, evaluate_pipeline
    search, reranker = build_pipeline()
    prod_results = evaluate_pipeline(search, reranker)

    # Move reports to reports/
    for f in ["ragas_report.json", "naive_baseline_report.json", "latency_breakdown.json"]:
        if os.path.exists(f):
            dest = f"reports/{f}"
            if os.path.exists(dest):
                os.remove(dest)
            os.rename(f, dest)

    # Step 3: Comparison
    print("\n[STEP 3] Comparison")
    print("-" * 40)
    naive_path = "reports/naive_baseline_report.json"
    prod_path = "reports/ragas_report.json"

    if os.path.exists(naive_path) and os.path.exists(prod_path):
        with open(naive_path, encoding="utf-8") as f:
            naive = json.load(f)
        with open(prod_path, encoding="utf-8") as f:
            prod = json.load(f)

        print(f"\n{'Metric':<25} {'Basic':>8} {'Production':>12} {'Delta':>8}")
        print("-" * 55)
        for m in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
            n = naive.get("aggregate", {}).get(m, 0)
            p = prod.get("aggregate", {}).get(m, 0)
            d = p - n
            status = "[OK]" if p >= 0.75 else "    "
            print(f"{status} {m:<23} {n:>8.4f} {p:>12.4f} {d:>+8.4f}")

    elapsed = time.time() - start
    print(f"\nTotal time: {elapsed:.1f}s")
    print("\nNext steps:")
    print("  1. Check analysis/failure_analysis.md")
    print("  2. Check analysis/group_report.md")
    print("  3. Write analysis/reflections/reflection_[Name].md")
    print("  4. Run: python check_lab.py")


if __name__ == "__main__":
    main()
