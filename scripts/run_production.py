"""Run ONLY the production pipeline (Step 2) without re-running baseline."""
import os, sys, time, json, faulthandler
faulthandler.enable(file=sys.stderr, all_threads=True)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

print("Starting production pipeline...", flush=True)

import config  # noqa: F401

print("Config loaded, importing pipeline...", flush=True)

from src.pipeline import build_pipeline, evaluate_pipeline

print("Building pipeline...", flush=True)
search, reranker = build_pipeline()

print("Evaluating pipeline...", flush=True)
prod_results = evaluate_pipeline(search, reranker)

os.makedirs("reports", exist_ok=True)
for f in ["ragas_report.json", "latency_breakdown.json"]:
    if os.path.exists(f):
        dest = f"reports/{f}"
        if os.path.exists(dest):
            os.remove(dest)
        os.rename(f, dest)

if os.path.exists("naive_baseline_report.json"):
    dest = "reports/naive_baseline_report.json"
    if os.path.exists(dest):
        os.remove(dest)
    os.rename("naive_baseline_report.json", dest)

print("Reports saved to reports/", flush=True)
print("Done!", flush=True)
