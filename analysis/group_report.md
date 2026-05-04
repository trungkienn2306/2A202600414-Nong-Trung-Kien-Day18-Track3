# Báo cáo nhóm — Lab 18: Production RAG Pipeline

> **Lưu ý:** Bài lab được thực hiện **cá nhân** bởi Nông Trung Kiên (2A202600414).  
> Template báo cáo nhóm được điền theo hình thức nộp cá nhân.

---

## Thông tin nhóm

| Thông tin | Chi tiết |
|-----------|----------|
| Tên thành viên | Nông Trung Kiên |
| MSSV | 2A202600414 |
| Lab | Day 18 — Track 3: Production RAG |
| Ngày cập nhật báo cáo | 05/05/2026 |

---

## 1. Tóm tắt kiến trúc hệ thống

### 1.1 Dữ liệu đầu vào

Hai tài liệu thực tế tiếng Việt:

1. **Nghị định 13/2023/NĐ-CP** (`data/nghi_dinh_13_2023_bao_ve_du_lieu.md`) — quy định bảo vệ dữ liệu cá nhân.  
2. **BCTC / tờ khai GTGT Q4/2024** (`data/bctc_dha_surfaces_q4_2024.md`) — số liệu thuế dạng bảng.

### 1.2 Pipeline kiến trúc

```
Tài liệu (2 file .md)
    ↓ M1: Hierarchical chunking (parent / child)
    ↓ M2: Hybrid search (BM25 + dense OpenAI → Qdrant, RRF)
    ↓ M3: Rerank (cosine embedding query–doc, pool ≥ 10)
    ↓ Chọn context: _select_contexts(..., max_k=3) → tối đa 3 parent đưa vào LLM
    ↓ LLM: gpt-4o-mini
    ↓ M4: RAGAS (chạy subprocess scripts/eval_saved.py sau bước production)
    └── reports: ragas_report.json, naive_baseline_report.json, latency_breakdown.json
```

### 1.3 Quyết định kỹ thuật quan trọng

**Không dùng BGE local:** Trên Windows + Python 3.12 từng gặp lỗi native khi load model nặng; chuyển **OpenAI `text-embedding-3-small`** (1536 chiều) cho dense và rerank cosine để pipeline ổn định.

**Không chạy M5 trong pipeline chính:** Giảm thời gian và số API call; mã M5 vẫn trong repo để đối chiếu.

**Đánh giá tách bước:** `scripts/run_steps.py` ghi `production_eval_input.json` rồi gọi `scripts/eval_saved.py` để RAGAS chạy trong process riêng, tránh treo/crash khó debug trên Windows.

---

## 2. Kết quả RAGAS

*Cùng bộ `test_set.json` (20 cặp Q&A). Số aggregate lấy từ `reports/naive_baseline_report.json` và `reports/ragas_report.json`.*

### 2.1 Baseline (Naive / Basic RAG)

| Metric | Score | Pass (≥ 0.75)? |
|--------|-------|----------------|
| faithfulness | 0.8817 | Có |
| answer_relevancy | 0.5571 | Không |
| context_precision | 0.8500 | Có |
| context_recall | 0.8150 | Có |

### 2.2 Production RAG

| Metric | Score | Pass (≥ 0.75)? |
|--------|-------|----------------|
| faithfulness | 0.7500 | Đúng ngưỡng |
| answer_relevancy | 0.4149 | Không |
| context_precision | 0.8375 | Có |
| context_recall | 0.7833 | Có |

Theo rubric B2 (≥ 2 metric ≥ 0.75): **context_precision** và **context_recall** đều ≥ 0.75.

### 2.3 So sánh Baseline vs Production

| Metric | Baseline | Production | Delta |
|--------|----------|------------|-------|
| faithfulness | 0.8817 | 0.7500 | −0.1317 |
| answer_relevancy | 0.5571 | 0.4149 | −0.1422 |
| context_precision | 0.8500 | 0.8375 | −0.0125 |
| context_recall | 0.8150 | 0.7833 | −0.0317 |

**Ghi chú:** Sau khi tăng số context LLM từ 2 lên **3** chunk, `context_recall` production tăng so với cấu hình 2 chunk trước đó (~0.71), đủ ngưỡng 0.75; `faithfulness` và `answer_relevancy` giảm nhẹ so với baseline — trade-off phổ biến khi thêm nhiễu hoặc khi prompt “chỉ trả lời từ context” gặp chunk thiếu đoạn điều khoản đầy đủ.

---

## 3. Latency Breakdown

*Theo `reports/latency_breakdown.json` (một lần đo trên máy cục bộ; indexing phụ thuộc mạng/API).*

### Pipeline build

| Bước | Thời gian (s) |
|------|----------------|
| Chunking | 0.00 |
| Indexing (embedding + Qdrant) | 6.06 |
| Reranker init | 0.20 |

### Trung bình mỗi câu hỏi (20 câu)

| Bước | Thời gian (s) |
|------|----------------|
| Hybrid search | 0.2764 |
| Reranking | 0.4830 |
| LLM generation | 1.6532 |
| Tổng (search + rerank + LLM) | 2.4126 |

**RAGAS:** ~187 s ghi trong file latency (tổng eval trong pipeline); lần chạy đầy đủ qua `run_steps.py` với eval từng metric tuần tự có thể ~13 phút tùy máy.

---

## 4. Phân tích kỹ thuật từng module

### Module 1 — Chunking

**Chiến lược:** Hierarchical parent–child (theo `src/m1_chunking.py`).

- Một lần build gần đây: **215** chunk được index từ 2 tài liệu (số cụ thể phụ thuộc tokenizer và nội dung file).

**Lý do hierarchical:** Văn bản pháp lý có chương/điều/khoản; parent dài hơn giúp LLM đọc ngữ cảnh, child nhỏ hơn phục vụ retrieval.

### Module 2 — Hybrid search

- **BM25:** tokenization tiếng Việt (underthesea), `rank_bm25`.  
- **Dense:** OpenAI embeddings, Qdrant, cosine.  
- **Fusion:** RRF (trong code hiện tại của `m2_search`).

### Module 3 — Reranking

Cosine similarity giữa embedding câu hỏi và từng candidate; `top_k = max(RERANK_TOP_K, 10)` rồi **`_select_contexts`** chọn tối đa **3** parent để ghép prompt.

### Module 4 — RAGAS

Bốn metric chuẩn lab; judge/embedding qua LangChain wrappers OpenAI. Per-metric tuần tự và log an toàn console trên Windows.

### Module 5 — Enrichment

Có mã (tóm tắt, HyQA, prepend, metadata) nhưng **không** bật trong pipeline chấm điểm chính.

---

## 5. Khó khăn và giải pháp

| Khó khăn | Giải pháp |
|----------|-----------|
| Crash / exit code lạ khi chạy dài trong shell | Tách bước `run_steps.py` + subprocess `eval_saved.py` |
| `UnicodeEncodeError` (cp1252) khi in tiếng Việt | Log ASCII-safe trong eval/pipeline |
| `context_recall` production < 0.75 khi chỉ 2 chunk | Tăng `max_k` context lên **3** |
| Bảng thuế HTML/markdown khó retrieve đúng ô [xx] | Hướng xử lý: flatten bảng / chunk theo dòng (xem failure_analysis) |
| Qdrant qua `localhost` | Dùng `127.0.0.1` trong config |

---

## 6. Files nộp

```
reports/
├── ragas_report.json
├── naive_baseline_report.json
└── latency_breakdown.json

analysis/
├── failure_analysis.md
├── group_report.md
└── reflections/
    └── reflection_NongTrungKien.md
```

---

## 7. Nhận xét và bài học

1. **Context dài hơn không luôn tốt hơn:** 3 chunk cải thiện recall nhưng có thể kéo thêm đoạn header hoặc bảng lệch, làm faithfulness/answer_relevancy giảm nếu LLM vẫn “an toàn” với câu hỏi số ô tờ khai.

2. **Ground truth và metric:** `answer_relevancy` phạt nhẹ các câu trả lời đúng ý nhưng khác cấu trúc câu ground truth (ví dụ thiếu “Không. Theo Điều …”).

3. **Dữ liệu thật > demo:** BCTC + Nghị định phản ánh đúng noise của văn bản pháp lý và form — phân tích failure nên bám payload thực tế (`production_eval_input.json`).

4. **Ổn định môi trường:** API-based retrieval/rerank phù hợp deadline lab hơn stack model local nặng trên Windows.
