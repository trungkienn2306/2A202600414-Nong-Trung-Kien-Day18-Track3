"""Production RAG Pipeline — Group assignment: M1+M2+M3+M4+M5."""

import os, sys, time, json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: F401  — sets UTF-8 + HF offline early

from src.m1_chunking import load_documents, chunk_hierarchical
from src.m2_search import HybridSearch
from src.m3_rerank import CrossEncoderReranker
from src.m4_eval import load_test_set, evaluate_ragas, failure_analysis, save_report
from config import RERANK_TOP_K, OPENAI_API_KEY

_latency: dict[str, float] = {}


def _safe_console(text: str) -> str:
    """Return console-safe text for non-UTF8 terminals."""
    return text.encode("ascii", "replace").decode("ascii")


def _normalize_text(text: str) -> str:
    """Normalize text before evaluation to avoid hidden Unicode crashes."""
    text = str(text).replace("\x00", " ")
    # Keep tabs/newlines and printable unicode chars only.
    return "".join(ch for ch in text if ch == "\n" or ch == "\t" or ch.isprintable())


def _tokenize_query(query: str) -> list[str]:
    """Lightweight tokenization for lexical matching."""
    q = query.lower()
    for ch in ",.:;!?()[]{}\"'":
        q = q.replace(ch, " ")
    tokens = [t for t in q.split() if len(t) >= 3]
    stop = {"cua", "cho", "theo", "trong", "ngay", "nao", "bao", "nhieu", "la", "co", "duoc"}
    return [t for t in tokens if t not in stop]


def _is_noisy_chunk(text: str) -> bool:
    """Detect noisy chunks from appendix/table forms that hurt answer quality."""
    lowered = text.lower()
    table_like = lowered.count("|") >= 6
    appendix_like = "mẫu số" in lowered or "phụ lục" in lowered
    return table_like or appendix_like


def _select_contexts(top_results, query: str, max_k: int = 3) -> list[str]:
    """Select best contexts by combining lexical overlap and rerank score."""
    q_tokens = _tokenize_query(query)
    candidates = []
    for r in top_results:
        text = r.text
        lowered = text.lower()
        lexical = sum(1 for t in q_tokens if t in lowered)
        noise_penalty = 2 if _is_noisy_chunk(text) else 0
        # Special boost for legal-effectiveness questions.
        booster = 0
        if ("hieu luc" in query.lower() or "hiệu lực" in query.lower()) and "hiệu lực" in lowered:
            booster += 3
        score = lexical + booster - noise_penalty + float(getattr(r, "rerank_score", 0))
        candidates.append((score, text))

    candidates.sort(key=lambda x: x[0], reverse=True)
    selected = [text for _, text in candidates[:max_k]]
    return selected if selected else [r.text for r in top_results[:max_k]]


def build_pipeline():
    """Build production RAG pipeline."""
    print("=" * 60)
    print("PRODUCTION RAG PIPELINE")
    print("=" * 60)

    # Step 1: Load & Chunk (M1)
    print("\n[1/3] Chunking documents...")
    t0 = time.perf_counter()
    docs = load_documents()
    all_chunks = []
    for doc in docs:
        parents, children = chunk_hierarchical(doc["text"], metadata=doc["metadata"])
        for child in children:
            all_chunks.append({
                "text": child.text,
                "metadata": {**child.metadata, "parent_id": child.parent_id},
            })
    _latency["chunking"] = time.perf_counter() - t0
    print(f"  {len(all_chunks)} chunks from {len(docs)} documents ({_latency['chunking']:.2f}s)")

    # Step 2: Index (M2)
    print("\n[2/3] Indexing (BM25 + Dense OpenAI)...")
    t0 = time.perf_counter()
    search = HybridSearch()
    search.index(all_chunks)
    _latency["indexing"] = time.perf_counter() - t0
    print(f"  Indexed ({_latency['indexing']:.2f}s)")

    # Step 3: Reranker (M3)
    print("\n[3/3] Initializing reranker (OpenAI cosine)...")
    t0 = time.perf_counter()
    reranker = CrossEncoderReranker()
    _latency["reranker_load"] = time.perf_counter() - t0

    return search, reranker


def run_query(query: str, search: HybridSearch, reranker: CrossEncoderReranker) -> tuple[str, list[str], dict]:
    """Run single query through pipeline. Returns (answer, contexts, step_latency).

    Uses top-1 parent chunk for both LLM generation and RAGAS evaluation.
    Parent chunk (2048 chars) provides full context while staying short enough
    for RAGAS faithfulness evaluation to work reliably.
    """
    step_latency: dict[str, float] = {}

    t0 = time.perf_counter()
    results = search.search(query)
    step_latency["search"] = time.perf_counter() - t0

    docs = [{"text": r.text, "score": r.score, "metadata": r.metadata} for r in results]

    t0 = time.perf_counter()
    reranked = reranker.rerank(query, docs, top_k=max(RERANK_TOP_K, 10))
    step_latency["rerank"] = time.perf_counter() - t0

    top_results = reranked if reranked else results[:3]
    contexts = _select_contexts(top_results, query=query, max_k=3)

    t0 = time.perf_counter()
    from openai import OpenAI
    client = OpenAI(api_key=OPENAI_API_KEY)
    context_str = "\n\n".join(contexts)
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system",
             "content": "Bạn là trợ lý trả lời câu hỏi dựa trên tài liệu nội bộ công ty. "
                        "Trả lời CHỈ dựa trên context được cung cấp. "
                        "Trả lời ngắn gọn, chính xác bằng tiếng Việt. "
                        "Nếu context không chứa thông tin cần thiết, trả lời 'Không tìm thấy thông tin trong tài liệu.'"},
            {"role": "user", "content": f"Context:\n{context_str}\n\nCâu hỏi: {query}"},
        ],
        temperature=0,
        max_tokens=400,
    )
    answer = resp.choices[0].message.content.strip()
    step_latency["llm_generate"] = time.perf_counter() - t0

    return answer, contexts, step_latency


def evaluate_pipeline(search: HybridSearch, reranker: CrossEncoderReranker, test_set_path: str | None = None):
    """Run evaluation on test set."""
    print("\n[Eval] Running queries...")
    test_set = load_test_set(test_set_path) if test_set_path else load_test_set()
    questions, answers, all_contexts, ground_truths = [], [], [], []
    query_latencies: list[dict] = []

    for i, item in enumerate(test_set):
        answer, contexts, step_lat = run_query(item["question"], search, reranker)
        questions.append(item["question"])
        answers.append(answer)
        all_contexts.append(contexts)
        ground_truths.append(item["ground_truth"])
        query_latencies.append(step_lat)
        print(f"  [{i+1}/{len(test_set)}] {_safe_console(item['question'][:50])}...")

    questions = [_normalize_text(q) for q in questions]
    answers = [_normalize_text(a) for a in answers]
    ground_truths = [_normalize_text(g) for g in ground_truths]
    all_contexts = [[_normalize_text(c) for c in ctxs] for ctxs in all_contexts]

    print("\n[Eval] Running RAGAS...")
    t0 = time.perf_counter()
    results = evaluate_ragas(questions, answers, all_contexts, ground_truths)
    _latency["ragas_eval"] = time.perf_counter() - t0

    print("\n" + "=" * 60)
    print("PRODUCTION RAG SCORES")
    print("=" * 60)
    for m in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
        s = results.get(m, 0)
        status = "[OK]" if s >= 0.75 else "[  ]"
        print(f"  {status} {m}: {s:.4f}")

    failures = failure_analysis(results.get("per_question", []))
    save_report(results, failures)

    # Latency breakdown — Bonus +2
    avg_search = sum(q.get("search", 0) for q in query_latencies) / max(len(query_latencies), 1)
    avg_rerank = sum(q.get("rerank", 0) for q in query_latencies) / max(len(query_latencies), 1)
    avg_llm = sum(q.get("llm_generate", 0) for q in query_latencies) / max(len(query_latencies), 1)

    latency_report = {
        "pipeline_build": {
            "chunking_s": round(_latency.get("chunking", 0), 2),
            "indexing_s": round(_latency.get("indexing", 0), 2),
            "reranker_load_s": round(_latency.get("reranker_load", 0), 2),
        },
        "per_query_avg": {
            "search_s": round(avg_search, 4),
            "rerank_s": round(avg_rerank, 4),
            "llm_generate_s": round(avg_llm, 4),
            "total_query_s": round(avg_search + avg_rerank + avg_llm, 4),
        },
        "ragas_eval_s": round(_latency.get("ragas_eval", 0), 2),
    }

    print("\n" + "=" * 60)
    print("LATENCY BREAKDOWN")
    print("=" * 60)
    print(f"\n  Pipeline build:")
    for k, v in latency_report["pipeline_build"].items():
        print(f"    {k}: {v}s")
    print(f"\n  Per-query average:")
    for k, v in latency_report["per_query_avg"].items():
        print(f"    {k}: {v}s")
    print(f"\n  RAGAS eval: {latency_report['ragas_eval_s']}s")

    with open("latency_breakdown.json", "w", encoding="utf-8") as f:
        json.dump(latency_report, f, ensure_ascii=False, indent=2)
    print("  Saved to latency_breakdown.json")

    return results


if __name__ == "__main__":
    start = time.time()
    search, reranker = build_pipeline()
    evaluate_pipeline(search, reranker)
    print(f"\nTotal: {time.time() - start:.1f}s")
