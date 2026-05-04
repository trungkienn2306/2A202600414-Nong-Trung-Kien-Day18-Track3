# Individual Reflection — Lab 18: Production RAG Pipeline

**Họ và tên:** Nông Trung Kiên  
**MSSV:** 2A202600414  
**Lab:** Day 18 — Track 3: Production RAG  
**Ngày nộp:** 04/05/2026  

---

## 1. Phân công công việc (Cá nhân)

Tôi thực hiện toàn bộ bài lab này một mình với tư cách cá nhân (không làm nhóm). Tôi chịu trách nhiệm cho tất cả 5 module:

| Module | Nội dung | Trạng thái |
|--------|----------|------------|
| M1 | Chunking: Hierarchical (parent 2048 / child 256), Semantic, Structure-Aware | Hoàn thành |
| M2 | Hybrid Search: BM25 (underthesea) + Dense (OpenAI text-embedding-3-small) + RRF | Hoàn thành |
| M3 | Reranker: OpenAI cosine similarity (query vs document embeddings) | Hoàn thành |
| M4 | RAGAS Evaluation: faithfulness, answer_relevancy, context_precision, context_recall | Hoàn thành |
| M5 | Enrichment: summarization, HyQA, contextual prepend, auto metadata extraction | Code viết xong, không chạy trong pipeline chính |

---

## 2. Những gì tôi đã học được

### 2.1 RAGAS Framework
- Hiểu rõ 4 metric chính của RAGAS và cách chúng đo lường chất lượng RAG
- Faithfulness: câu trả lời có được hỗ trợ bởi context không?
- Answer Relevancy: câu trả lời có liên quan đến câu hỏi không?
- Context Precision: context được retrieve có chính xác không?
- Context Recall: context có bao phủ đủ ground truth không?
- Học cách cài đặt RAGAS v0.4 với LangChain wrappers (`LangchainLLMWrapper`, `LangchainEmbeddingsWrapper`)

### 2.2 Hybrid Search
- Kết hợp BM25 (keyword-based) với Dense Search (semantic) tăng recall
- Reciprocal Rank Fusion (RRF) là cách đơn giản và hiệu quả để merge ranked lists
- Vietnamese tokenization với `underthesea` cải thiện BM25 đáng kể cho tiếng Việt

### 2.3 Hierarchical Chunking
- Parent-child chunking: parent chunk (lớn) dùng để generate context, child chunk (nhỏ) dùng để index
- Kích thước chunk ảnh hưởng lớn đến context_recall: child chunk quá nhỏ có thể không chứa đủ thông tin

### 2.4 RAG Pipeline Engineering
- Tầm quan trọng của việc tách biệt các bước: chunk → index → search → rerank → generate
- Latency breakdown giúp phát hiện bottleneck (trong bài này, RAGAS evaluation là phần tốn thời gian nhất)

---

## 3. Khó khăn chính gặp phải: Native Crash với Local BGE Models

### 3.1 Mục tiêu ban đầu

Ban đầu tôi muốn sử dụng model BGE local để lấy điểm bonus:
- `BAAI/bge-m3` (~2.2 GB) để embedding
- `BAAI/bge-reranker-v2-m3` (~1.1 GB) để reranking

### 3.2 Lỗi gặp phải

Khi chạy pipeline với local BGE models, tôi liên tục gặp lỗi native crash:

```
exit code -1073741819  (Windows fatal exception: access violation)
Windows fatal exception: access violation
```

### 3.3 Quá trình debug

**Attempt 1**: Thêm `HF_HUB_OFFLINE=1` và `TRANSFORMERS_OFFLINE=1` để tránh network calls
- Kết quả: Vẫn crash, lần này do `onnxruntime.InferenceSession` initialization

**Attempt 2**: Sử dụng `snapshot_download(local_files_only=True)` để load từ cache
- Kết quả: Một số lần load được nhưng vẫn crash intermittently

**Attempt 3**: Đổi `use_fp16=True` sang `use_fp16=False` cho `FlagReranker`
- Kết quả: Thoát khỏi crash khi load model, nhưng crash khi compute scores

**Attempt 4**: Chuyển sang `local_files_only=True` + `CPUExecutionProvider` explicit cho ONNX
- Kết quả: Crash tiếp tục

### 3.4 Root Cause

Sau nhiều lần debug, xác định root cause là **`socket.getaddrinfo()` trong Python 3.12 trên Windows 10 gây native access violation** khi:
1. HuggingFace Hub cố gắng verify model files qua network (dù đã set `local_files_only=True`, nó vẫn gọi socket functions)
2. ONNX Runtime initialization trên một số Windows configurations
3. Qdrant client khi dùng `host="localhost"` (đã fix bằng `host="127.0.0.1"`)

Môi trường bị ảnh hưởng: **Python 3.12.0 + Windows 10 + ONNX Runtime + HuggingFace Hub**

### 3.5 Quyết định cuối cùng

Sau nhiều giờ debug, tôi quyết định **bỏ điểm bonus và chuyển sang OpenAI-only solution**:
- Embedding: `text-embedding-3-small` (OpenAI API, dim=1536)
- Reranking: Cosine similarity giữa query embedding và document embeddings (OpenAI)
- Kết quả: Pipeline chạy ổn định, không có native crashes

---

## 4. Đóng góp kỹ thuật (Các hàm/class đã viết)

### M1 — `src/m1_chunking.py`
- `load_documents()`: Đọc tất cả file `.md` trong thư mục `data/`
- `chunk_hierarchical()`: Hierarchical parent-child chunking
- `chunk_semantic()`: Semantic chunking dựa trên sentence similarity
- `chunk_structure_aware()`: Chunking theo cấu trúc Markdown

### M2 — `src/m2_search.py`
- `segment_vietnamese()`: Vietnamese word segmentation với underthesea
- `BM25Search.index()`, `BM25Search.search()`: BM25 với Vietnamese tokenization
- `DenseSearch._embed()`: OpenAI text-embedding-3-small embedding
- `DenseSearch.index()`: Batch embedding + Qdrant upsert
- `DenseSearch.search()`: Vector similarity search qua Qdrant
- `reciprocal_rank_fusion()`: RRF fusion algorithm
- `HybridSearch`: Kết hợp BM25 + Dense + RRF

### M3 — `src/m3_rerank.py`
- `_cosine_similarity()`: Pure Python cosine similarity
- `CrossEncoderReranker.rerank()`: Reranking bằng OpenAI embedding cosine sim
- `benchmark_reranker()`: Latency benchmark

### M4 — `src/m4_eval.py`
- `evaluate_ragas()`: RAGAS evaluation với proper LangChain wrappers
- `failure_analysis()`: Extract worst-performing queries
- `save_report()`: Save report với NaN-safe JSON serialization

### M5 — `src/m5_enrichment.py`
- `EnrichedChunk` dataclass
- `enrich_chunks()`: Enrichment pipeline (summarization, HyQA, contextual prepend, auto metadata)

---

## 5. Nếu có thêm 1 tiếng, tôi sẽ làm gì?

### Priority 1: Fix Local Model Loading
Tôi sẽ thử chạy trên **Python 3.11** hoặc **WSL2 (Ubuntu)** để tránh `socket.getaddrinfo()` crash. Theo research, đây là issue đặc thù của Python 3.12.0 trên Windows với một số native libraries. Python 3.11 không có bug này.

### Priority 2: Cải thiện Context Recall
Baseline `context_recall = 0.0` cho thấy basic paragraph chunks không match với ground truth. Tôi sẽ:
1. Implement **parent-document retrieval**: retrieve child chunk, nhưng trả về parent chunk làm context
2. **Query expansion** với Vietnamese synonyms để improve recall
3. Thử **multi-vector indexing** (sparse + dense trong cùng một collection)

### Priority 3: Enable M5 Enrichment
Chạy enrichment pipeline với đầy đủ HyQA + contextual prepend sẽ cải thiện context_precision đáng kể vì mỗi chunk sẽ có thêm "câu hỏi giả định" giúp dense search tìm đúng hơn.

---

## 6. Kết quả đạt được

| Metric | Baseline (Basic) | Production | Delta |
|--------|-----------------|------------|-------|
| faithfulness | 1.0000 | _xem ragas_report.json_ | - |
| answer_relevancy | 0.8215 | _xem ragas_report.json_ | - |
| context_precision | 0.5000 | _xem ragas_report.json_ | - |
| context_recall | 0.0000 | _xem ragas_report.json_ | - |

*Lưu ý: Điểm production sẽ được cập nhật sau khi pipeline hoàn thành.*

---

## 7. Lessons Learned

1. **Local models có trade-off rõ ràng**: Tiết kiệm cost API nhưng cần environment phù hợp. Trên production, nên dùng containerization (Docker) để tránh OS-specific issues.

2. **RAGAS v0.4 có breaking changes**: Column names thay đổi (`question` → `user_input`, `contexts` → `retrieved_contexts`). Luôn kiểm tra changelog khi upgrade.

3. **UTF-8 encoding trên Windows**: `sys.stdout.reconfigure()` conflicts với piped output. Dùng `PYTHONUTF8=1` env var thay thế.

4. **Qdrant `localhost` vs `127.0.0.1`**: Không phải lúc nào cũng giống nhau trên Windows. Luôn dùng `127.0.0.1` để tránh DNS resolution calls.

5. **Test set quality matters**: Ground truth cần được extract verbatim từ documents để RAGAS context_recall có thể match đúng.
