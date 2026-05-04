"""Module 4: RAGAS Evaluation — 4 metrics + failure analysis."""

import os, sys, json, math, time
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import TEST_SET_PATH, OPENAI_API_KEY

METRIC_KEYS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]


@dataclass
class EvalResult:
    question: str
    answer: str
    contexts: list[str]
    ground_truth: str
    faithfulness: float
    answer_relevancy: float
    context_precision: float
    context_recall: float


def load_test_set(path: str = TEST_SET_PATH) -> list[dict]:
    """Load test set from JSON."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _build_llm_and_embeddings():
    """Build RAGAS-compatible LLM and embeddings wrappers (RAGAS 0.4+)."""
    os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY

    from langchain_openai import ChatOpenAI, OpenAIEmbeddings as LCOpenAIEmbeddings
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper

    llm = LangchainLLMWrapper(ChatOpenAI(model="gpt-4o-mini"))
    emb = LangchainEmbeddingsWrapper(LCOpenAIEmbeddings(model="text-embedding-3-small"))
    return llm, emb


def _safe_float(value) -> float:
    """Convert a RAGAS result value (may be list, np scalar, NaN) to a plain float."""
    if isinstance(value, (list, tuple)):
        value = value[0] if value else 0.0
    try:
        v = float(value)
        return 0.0 if math.isnan(v) else v
    except (TypeError, ValueError):
        return 0.0


def _safe_console(text: str) -> str:
    """Return console-safe text for non-UTF8 terminals."""
    return text.encode("ascii", "replace").decode("ascii")


def evaluate_ragas(questions: list[str], answers: list[str],
                   contexts: list[list[str]], ground_truths: list[str]) -> dict:
    """Run RAGAS evaluation with OpenAI as judge LLM.

    To reduce Windows crash risk, evaluate metrics sequentially with max_workers=1.
    """
    from ragas import evaluate
    from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
    from ragas.run_config import RunConfig
    from datasets import Dataset

    llm, emb = _build_llm_and_embeddings()

    metric_defs = [
        ("faithfulness", faithfulness),
        ("answer_relevancy", answer_relevancy),
        ("context_precision", context_precision),
        ("context_recall", context_recall),
    ]
    run_cfg = RunConfig(max_workers=1, max_wait=180)

    per_question_rows: list[dict] = []
    for i in range(len(questions)):
        per_question_rows.append({
            "question": questions[i],
            "answer": answers[i],
            "contexts": contexts[i],
            "ground_truth": ground_truths[i],
            "faithfulness": 0.0,
            "answer_relevancy": 0.0,
            "context_precision": 0.0,
            "context_recall": 0.0,
        })

    # Evaluate per-question to reduce crash blast radius.
    for i in range(len(questions)):
        one_row = Dataset.from_dict({
            "question": [questions[i]],
            "answer": [answers[i]],
            "contexts": [contexts[i]],
            "ground_truth": [ground_truths[i]],
        })
        print(f"[RAGAS] Q{i+1}/{len(questions)}: {_safe_console(str(questions[i])[:60])}", flush=True)

        for metric_name, metric_obj in metric_defs:
            t0 = time.perf_counter()
            try:
                result = evaluate(
                    one_row,
                    metrics=[metric_obj],
                    llm=llm,
                    embeddings=emb,
                    run_config=run_cfg,
                )
                score = _safe_float(result[metric_name])
                per_question_rows[i][metric_name] = score
                print(f"  - {metric_name}={score:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)
            except Exception as e:
                print(f"  - {metric_name}=0.0000 (error: {e})", flush=True)
                per_question_rows[i][metric_name] = 0.0

    aggregate_scores: dict[str, float] = {}
    for metric_name, _ in metric_defs:
        vals = [_safe_float(row.get(metric_name, 0.0)) for row in per_question_rows]
        aggregate_scores[metric_name] = sum(vals) / max(len(vals), 1)

    per_question: list[EvalResult] = []
    for row in per_question_rows:
        per_question.append(EvalResult(
            question=row.get("question", ""),
            answer=row.get("answer", ""),
            contexts=row.get("contexts", []),
            ground_truth=row.get("ground_truth", ""),
            faithfulness=_safe_float(row.get("faithfulness", 0)),
            answer_relevancy=_safe_float(row.get("answer_relevancy", 0)),
            context_precision=_safe_float(row.get("context_precision", 0)),
            context_recall=_safe_float(row.get("context_recall", 0)),
        ))

    return {**aggregate_scores, "per_question": per_question}


def failure_analysis(eval_results: list[EvalResult], bottom_n: int = 10) -> list[dict]:
    """Analyze bottom-N worst questions using Diagnostic Tree."""
    if not eval_results:
        return []

    DIAG_MAP = {
        "faithfulness": ("LLM hallucinating", "Tighten prompt, lower temperature"),
        "context_recall": ("Missing relevant chunks", "Improve chunking or add BM25"),
        "context_precision": ("Too many irrelevant chunks", "Add reranking or metadata filter"),
        "answer_relevancy": ("Answer doesn't match question", "Improve prompt template"),
    }

    scored: list[tuple[float, EvalResult]] = []
    for r in eval_results:
        vals = [_safe_float(v) for v in [r.faithfulness, r.answer_relevancy, r.context_precision, r.context_recall]]
        avg = sum(vals) / 4.0
        scored.append((avg, r))

    scored.sort(key=lambda x: x[0])
    bottom = scored[:bottom_n]

    failures: list[dict] = []
    for avg_score, r in bottom:
        metrics = {
            "faithfulness": r.faithfulness,
            "answer_relevancy": r.answer_relevancy,
            "context_precision": r.context_precision,
            "context_recall": r.context_recall,
        }
        worst_metric = min(metrics, key=metrics.get)  # type: ignore[arg-type]
        diagnosis, fix = DIAG_MAP[worst_metric]

        failures.append({
            "question": r.question,
            "avg_score": round(avg_score, 4),
            "worst_metric": worst_metric,
            "score": round(metrics[worst_metric], 4),
            "diagnosis": diagnosis,
            "suggested_fix": fix,
        })
    return failures


def save_report(results: dict, failures: list[dict], path: str = "ragas_report.json") -> None:
    """Save evaluation report to JSON (NaN-safe)."""
    report = {
        "aggregate": {k: _safe_float(v) for k, v in results.items() if k != "per_question"},
        "num_questions": len(results.get("per_question", [])),
        "failures": failures,
    }

    def _nan_to_null(obj):
        if isinstance(obj, float) and math.isnan(obj):
            return None
        if isinstance(obj, dict):
            return {k: _nan_to_null(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_nan_to_null(v) for v in obj]
        return obj

    with open(path, "w", encoding="utf-8") as f:
        json.dump(_nan_to_null(report), f, ensure_ascii=False, indent=2)
    print(f"Report saved to {path}")


if __name__ == "__main__":
    test_set = load_test_set()
    print(f"Loaded {len(test_set)} test questions")
    print("Run pipeline.py first to generate answers, then call evaluate_ragas().")
