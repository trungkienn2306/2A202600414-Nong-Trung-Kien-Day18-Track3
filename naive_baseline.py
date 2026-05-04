"""
Basic RAG Baseline — Chạy TRƯỚC để có scores so sánh.
=====================================================
Basic = paragraph chunking + dense-only search (không hybrid, không rerank, không enrichment).
Đây là RAG đã học ở buổi trước — hôm nay sẽ cải thiện từng bước.
"""

import sys, os, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: F401  — sets UTF-8 + HF offline early

from openai import OpenAI
from src.m1_chunking import load_documents, chunk_basic
from src.m2_search import DenseSearch
from src.m4_eval import load_test_set, evaluate_ragas, save_report
from config import NAIVE_COLLECTION, OPENAI_API_KEY


def _safe_console(text: str) -> str:
    """Return console-safe text for non-UTF8 terminals."""
    return text.encode("ascii", "replace").decode("ascii")


def _generate_answer(client: OpenAI, query: str, contexts: list[str]) -> str:
    """Simple LLM answer generation for baseline (no reranking, basic prompt)."""
    context_str = "\n\n".join(contexts) if contexts else ""
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system",
             "content": "Ban la tro ly tra loi cau hoi dua tren tai lieu. "
                        "Tra loi CHI dua tren context. Tra loi ngan gon bang tieng Viet."},
            {"role": "user", "content": f"Context:\n{context_str}\n\nCau hoi: {query}"},
        ],
        temperature=0,
        max_tokens=300,
    )
    return resp.choices[0].message.content.strip()


def main(test_set_path: str | None = None):
    print("=" * 60)
    print("BASIC RAG BASELINE")
    print("(paragraph chunking + dense-only, no rerank, no enrichment)")
    print("=" * 60)

    docs = load_documents()
    chunks = []
    for doc in docs:
        for c in chunk_basic(doc["text"], metadata=doc["metadata"]):
            chunks.append({"text": c.text, "metadata": c.metadata})
    print(f"  {len(chunks)} basic paragraph chunks")

    search = DenseSearch()
    search.index(chunks, collection=NAIVE_COLLECTION)

    client = OpenAI(api_key=OPENAI_API_KEY)
    test_set = load_test_set(test_set_path) if test_set_path else load_test_set()
    questions, answers, all_contexts, ground_truths = [], [], [], []
    for i, item in enumerate(test_set):
        results = search.search(item["question"], top_k=3, collection=NAIVE_COLLECTION)
        contexts = [r.text for r in results]
        answer = _generate_answer(client, item["question"], contexts)
        questions.append(item["question"])
        answers.append(answer)
        all_contexts.append(contexts)
        ground_truths.append(item["ground_truth"])
        print(f"  [{i+1}/{len(test_set)}] {_safe_console(item['question'][:50])}...")

    results = evaluate_ragas(questions, answers, all_contexts, ground_truths)
    print("\nBASIC BASELINE SCORES")
    for m in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
        print(f"  {m}: {results.get(m, 0):.4f}")
    save_report(results, [], path="naive_baseline_report.json")
    print("\nDone! Now implement advanced modules and run: python main.py")


if __name__ == "__main__":
    start = time.time()
    main()
    print(f"Total: {time.time() - start:.1f}s")
