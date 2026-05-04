"""Quick test: 3 questions, eval one-metric-at-a-time, real-time ASCII logging."""
import sys, os, time, math, traceback, json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config


def log(msg):
    try:
        print(msg, flush=True)
    except Exception:
        print(msg.encode("ascii", "replace").decode(), flush=True)


log("[STEP 0] Imports...")
from src.m1_chunking import load_documents, chunk_hierarchical
from src.m2_search import HybridSearch
from src.m3_rerank import CrossEncoderReranker
from config import RERANK_TOP_K, OPENAI_API_KEY

log("[STEP 0] Imports OK")

TEST_QS = [
    {
        "question": "Nghi dinh 13/2023 co hieu luc tu ngay nao?",
        "question_vn": "Nghị định 13/2023/NĐ-CP có hiệu lực từ ngày nào?",
        "ground_truth": "Nghị định 13/2023/NĐ-CP có hiệu lực thi hành từ ngày 01 tháng 7 năm 2023.",
    },
    {
        "question": "Su im lang cua chu the du lieu co duoc coi la su dong y khong?",
        "question_vn": "Sự im lặng của chủ thể dữ liệu có được coi là sự đồng ý không?",
        "ground_truth": "Không. Sự im lặng hoặc không phản hồi của chủ thể dữ liệu không được coi là sự đồng ý.",
    },
    {
        "question": "Thue GTGT con phai nop trong ky [40] la bao nhieu?",
        "question_vn": "Thuế GTGT còn phải nộp trong kỳ ([40]) là bao nhiêu đồng?",
        "ground_truth": "Thuế GTGT còn phải nộp trong kỳ [40] = 52.133.830 đồng.",
    },
]

# --- STEP 1: Build pipeline ---
log("\n[STEP 1] Building pipeline...")
t0 = time.time()
docs = load_documents()
all_chunks = []
for doc in docs:
    parents, children = chunk_hierarchical(doc["text"], metadata=doc["metadata"])
    for child in children:
        all_chunks.append(
            {
                "text": child.text,
                "metadata": {**child.metadata, "parent_id": child.parent_id},
            }
        )
log(f"  Chunks: {len(all_chunks)}")

log("  Indexing BM25 + Dense...")
search = HybridSearch()
search.index(all_chunks)
log("  Indexing done")

reranker = CrossEncoderReranker()
log(f"[STEP 1] Pipeline built in {time.time()-t0:.1f}s")

# --- STEP 2: Generate answers ---
log("\n[STEP 2] Generating answers...")
from openai import OpenAI

client = OpenAI(api_key=OPENAI_API_KEY)

questions, answers, all_contexts, ground_truths = [], [], [], []

for i, item in enumerate(TEST_QS):
    q_vn = item["question_vn"]
    log(f"  Q{i+1}: searching...")
    results = search.search(q_vn)
    docs_for_rerank = [
        {"text": r.text, "score": r.score, "metadata": r.metadata} for r in results
    ]
    reranked = reranker.rerank(q_vn, docs_for_rerank, top_k=RERANK_TOP_K)
    top = reranked if reranked else results[:3]
    contexts = [r.text for r in top]

    log(f"  Q{i+1}: generating answer (ctx={sum(len(c) for c in contexts)} chars)...")
    context_str = "\n\n".join(contexts)
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": "Bạn là trợ lý trả lời câu hỏi dựa trên tài liệu nội bộ công ty. "
                "Trả lời CHỈ dựa trên context được cung cấp. "
                "Trả lời ngắn gọn, chính xác bằng tiếng Việt. "
                "Nếu context không chứa thông tin cần thiết, trả lời 'Không tìm thấy thông tin trong tài liệu.'",
            },
            {
                "role": "user",
                "content": f"Context:\n{context_str}\n\nCâu hỏi: {q_vn}",
            },
        ],
        temperature=0,
        max_tokens=400,
    )
    answer = resp.choices[0].message.content.strip()
    questions.append(q_vn)
    answers.append(answer)
    all_contexts.append(contexts)
    ground_truths.append(item["ground_truth"])
    # ASCII-safe truncated answer for log
    ans_safe = answer.encode("ascii", "replace").decode()[:100]
    log(f"  Q{i+1} DONE: {ans_safe}")

log("[STEP 2] All answers generated")

# --- STEP 3: RAGAS eval --- metric by metric ---
log("\n[STEP 3] RAGAS evaluation (metric-by-metric, max_workers=1)...")

os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY
from langchain_openai import ChatOpenAI, OpenAIEmbeddings as LCOpenAIEmbeddings
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)
from ragas.run_config import RunConfig
from datasets import Dataset

log("  Creating LLM + Embeddings wrappers...")
llm = LangchainLLMWrapper(ChatOpenAI(model="gpt-4o-mini"))
emb = LangchainEmbeddingsWrapper(LCOpenAIEmbeddings(model="text-embedding-3-small"))
log("  LLM + Embeddings ready")

dataset = Dataset.from_dict(
    {
        "question": questions,
        "answer": answers,
        "contexts": all_contexts,
        "ground_truth": ground_truths,
    }
)
log(f"  Dataset: {len(dataset)} rows")

run_cfg = RunConfig(max_workers=1, max_wait=180)

all_scores = {}
for metric_name, metric_obj in [
    ("faithfulness", faithfulness),
    ("answer_relevancy", answer_relevancy),
    ("context_precision", context_precision),
    ("context_recall", context_recall),
]:
    log(f"\n  >> Evaluating {metric_name}...")
    t0 = time.time()
    try:
        result = evaluate(
            dataset,
            metrics=[metric_obj],
            llm=llm,
            embeddings=emb,
            run_config=run_cfg,
        )
        score = result[metric_name]
        if isinstance(score, (list, tuple)):
            score = score[0] if score else 0.0
        score = float(score)
        if math.isnan(score):
            score = 0.0

        try:
            df = result.to_pandas()
            col = metric_name
            if col in df.columns:
                per_q = df[col].tolist()
                safe_pq = [
                    round(float(v), 3) if not math.isnan(float(v)) else 0.0
                    for v in per_q
                ]
                log(f"     per-question: {safe_pq}")
        except Exception:
            pass

        all_scores[metric_name] = score
        log(f"  << {metric_name} = {score:.4f} ({time.time()-t0:.1f}s)")
    except Exception as e:
        log(f"  !! {metric_name} FAILED: {e}")
        traceback.print_exc()
        all_scores[metric_name] = 0.0

log("\n" + "=" * 50)
log("FINAL SCORES")
log("=" * 50)
for m in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
    v = all_scores.get(m, 0)
    status = "OK" if v >= 0.5 else "!!"
    log(f"  [{status}] {m}: {v:.4f}")

# Save to file for reference
with open("quick_test_scores.json", "w") as f:
    json.dump(all_scores, f, indent=2)
log("\nScores saved to quick_test_scores.json")
log("DONE.")
