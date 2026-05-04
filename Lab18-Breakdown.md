# Tài liệu Giải thích Lab 18 — Production RAG Pipeline

---

## 1. Mục đích bài lab — học về gì?

Bài lab dạy cách xây dựng một **hệ thống RAG (Retrieval-Augmented Generation) cấp production** — tức là RAG thực chiến, không phải đơn giản chỉ "lấy chunk rồi nhét vào LLM".

### Vấn đề của RAG đơn giản (naive)

```
User hỏi → Tìm văn bản gần nhất → Nhét vào LLM → Trả lời
```

Hệ thống này bị hỏng vì:
- Chunk cắt ngẫu nhiên, mất ngữ cảnh
- Chỉ dùng vector similarity, miss keyword tiếng Việt
- Không lọc chunk kém, LLM bịa thêm (hallucination)
- Không đo lường được chất lượng

### Hệ thống production mà lab này xây dựng

```
Tài liệu → Cắt thông minh (M1) → Làm giàu nội dung (M5)
         → Index kép (BM25 + Vector) (M2)
         → Hybrid Search + RRF (M2)
         → Cross-Encoder Rerank (M3)
         → LLM tạo câu trả lời
         → Đánh giá tự động bằng RAGAS (M4)
```

Mục tiêu đo được: **RAGAS score ≥ 0.75** cho ít nhất 2 metric, và **Faithfulness ≥ 0.85** để nhận bonus.

---

## 2. Dữ liệu thực sự ở đâu?

Đúng như bạn nhắc: dữ liệu nguồn thực tế để làm bài là các file PDF trong `data/`, cụ thể:

| File | Vai trò |
|------|---------|
| `data/BCTC.pdf` | Tài liệu nghiệp vụ/domain để truy xuất thông tin |
| `data/Nghi_dinh_so_13-2023_ve_bao_ve_du_lieu_ca_nhan_508ee.pdf` | Văn bản pháp lý về bảo vệ dữ liệu cá nhân |

Trong flow làm bài, hai PDF này thường được OCR/chuyển đổi sang text/markdown trước (hoặc đã có bước tiền xử lý tương đương), rồi mới đưa vào chunking/indexing.

**File `test_set.json`** chứa **20 cặp câu hỏi / ground truth** dùng để evaluate bằng RAGAS, ví dụ:
```json
{
  "question": "Mật khẩu phải thay đổi sau bao lâu?",
  "ground_truth": "Mật khẩu phải thay đổi mỗi 90 ngày."
}
```
Đây là dữ liệu chấm để RAGAS so sánh câu trả lời hệ thống với đáp án chuẩn.

---

## 3. Kiến trúc tổng quan — các lớp xếp chồng

```
┌─────────────────────────────────────────────────────────┐
│  data/*.pdf (nguồn) → OCR/text/markdown (corpus)        │
└──────────────────────────┬──────────────────────────────┘
                           │ load_documents()
                           ▼
┌─────────────────────────────────────────────────────────┐
│  M1: Chunking          src/m1_chunking.py               │
│  ── Semantic / Hierarchical / Structure-Aware            │
└──────────────────────────┬──────────────────────────────┘
                           │ chunks[]
                           ▼
┌─────────────────────────────────────────────────────────┐
│  M5: Enrichment (Bonus)  src/m5_enrichment.py           │
│  ── Contextual prepend, HyQA, Tóm tắt, Auto metadata    │
└──────────────────────────┬──────────────────────────────┘
                           │ enriched_chunks[]
                           ▼
┌─────────────────────────────────────────────────────────┐
│  M2: Indexing + Search   src/m2_search.py               │
│  ── BM25 (underthesea) + Dense (bge-m3 → Qdrant) + RRF  │
└──────────────────────────┬──────────────────────────────┘
                           │ top-20 candidates
                           ▼
┌─────────────────────────────────────────────────────────┐
│  M3: Reranking           src/m3_rerank.py               │
│  ── bge-reranker-v2-m3 cross-encoder → top-3            │
└──────────────────────────┬──────────────────────────────┘
                           │ top-3 contexts
                           ▼
┌─────────────────────────────────────────────────────────┐
│  LLM Generation          gpt-4o-mini (OpenAI API)       │
│  ── Trả lời bằng tiếng Việt, temperature=0              │
└──────────────────────────┬──────────────────────────────┘
                           │ answer
                           ▼
┌─────────────────────────────────────────────────────────┐
│  M4: RAGAS Evaluation    src/m4_eval.py                 │
│  ── Faithfulness, Answer Relevancy, Precision, Recall   │
└─────────────────────────────────────────────────────────┘
```

---

## 4. Các bước chạy theo trình tự tuần tự

### 4.0 Checklist command nhanh (dùng **venv**, chạy **data cũ** trước)

```powershell
# 0) Vào repo
cd e:\LabAIThucChien\Day18-Track3-Production-RAG

# 1) Tạo venv + activate
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2) Cài dependencies trong venv
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3) Chạy Qdrant
docker compose up -d

# 4) (Nếu có OCR markdown mới) tạm đổi đuôi để chỉ chạy data cũ sample_*.md
Rename-Item "data\datalab-output-BCTC.pdf.md" "data\datalab-output-BCTC.pdf.md.bak" -ErrorAction SilentlyContinue
Rename-Item "data\datalab-output-Nghi_dinh_so_13-2023_ve_bao_ve_du_lieu_ca_nhan_508ee.pdf.md" "data\datalab-output-Nghi_dinh_so_13-2023_ve_bao_ve_du_lieu_ca_nhan_508ee.pdf.md.bak" -ErrorAction SilentlyContinue

# 5) Chạy baseline + production
python main.py

# 6) Kiểm tra định dạng nộp
python check_lab.py

# 7) Chạy test
python -m pytest tests/ -v
```

Khi muốn quay lại data OCR mới, đổi tên `.md.bak` về `.md` rồi chạy lại `python main.py`.

### 4.0.1 Chạy lab có logging (không còn black box)

```powershell
# 0) Vào repo + bật venv
cd e:\LabAIThucChien\Day18-Track3-Production-RAG
.venv\Scripts\Activate.ps1

# 1) Tạo thư mục log theo timestamp
$ts = Get-Date -Format "yyyyMMdd_HHmmss"
$logDir = "logs\lab_run_$ts"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

# 2) Ghi transcript toàn session (log đầy đủ command + output)
Start-Transcript -Path "$logDir\session.log" -Force

# 3) Chạy từng bước + tee ra file riêng
python -m pip install -r requirements.txt 2>&1 | Tee-Object -FilePath "$logDir\01_pip_install.log"
docker compose up -d 2>&1 | Tee-Object -FilePath "$logDir\02_docker_up.log"
python main.py 2>&1 | Tee-Object -FilePath "$logDir\03_main.log"
python check_lab.py 2>&1 | Tee-Object -FilePath "$logDir\04_check_lab.log"
python -m pytest tests/ -v 2>&1 | Tee-Object -FilePath "$logDir\05_pytest.log"

# 4) Kết thúc transcript
Stop-Transcript

# 5) Mở thư mục log
explorer $logDir
```

> Mẹo: Nếu chỉ muốn log 1 bước riêng lẻ, dùng pattern  
> `python <command> 2>&1 | Tee-Object -FilePath "logs\<ten_buoc>.log"`

### Bước 0 — Chuẩn bị môi trường (chạy 1 lần)

```powershell
# 1. Khởi động Qdrant (vector database local)
docker compose up -d
```

**Làm gì:** Khởi động container Docker chạy **Qdrant** — cơ sở dữ liệu vector, lắng nghe cổng 6333.  
**File liên quan:** `docker-compose.yml`  
**Đầu vào:** Không  
**Đầu ra:** Qdrant chạy tại `http://localhost:6333`

```powershell
# 2. Cài thư viện Python
pip install -r requirements.txt
```

**Làm gì:** Cài đặt tất cả thư viện cần thiết.  
**File liên quan:** `requirements.txt`  
**Đáng chú ý:** Ghim `transformers<5.0` vì `FlagEmbedding` chưa tương thích transformers 5.x.

```powershell
# 3. Tải model local lần đầu (~8.5 GB tổng)
python scripts/download_bge_m3.py          # BAAI/bge-m3 (~8.5 GB)
# bge-reranker-v2-m3 (~4.3 GB) sẽ tự tải khi chạy lần đầu
```

**Làm gì:** Tải model embedding và reranking về cache `HF_HOME` (cấu hình trong `.env`).  
**Đầu ra:** Cache tại `E:\huggingface\hub\models--BAAI--bge-m3\` và `models--BAAI--bge-reranker-v2-m3\`

---

### Bước 1 — Chạy Naive Baseline

```powershell
python naive_baseline.py
```

**File code:** `naive_baseline.py` → gọi `src/m1_chunking.py` (chunk_basic) + `src/m2_search.py` (DenseSearch) + `src/m4_eval.py` (evaluate_ragas)

**Logic chi tiết:**

| Bước con | Hàm | Làm gì |
|----------|-----|--------|
| Load tài liệu | `load_documents()` | Đọc corpus đã OCR/text hóa từ PDF trong `data/` |
| Chunk đơn giản | `chunk_basic(text, chunk_size=500)` | Cắt theo `\n\n` (đoạn văn), ~500 ký tự/chunk |
| Index Qdrant | `DenseSearch.index(chunks, collection="lab18_naive")` | Embed bằng `bge-m3`, lưu vào Qdrant collection riêng |
| Tìm kiếm | `DenseSearch.search(question, top_k=3)` | Chỉ dùng dense vector, không BM25, không rerank |
| "Trả lời" | Copy nguyên chunk đầu tiên làm answer | Không có LLM, không tạo câu trả lời tự nhiên |
| Đánh giá | `evaluate_ragas(questions, answers, contexts, ground_truths)` | So sánh với 20 câu trong `test_set.json` |

**Đầu vào:**
- Dữ liệu nguồn: `data/BCTC.pdf`, `data/Nghi_dinh_so_13-2023_ve_bao_ve_du_lieu_ca_nhan_508ee.pdf` (qua bước OCR/text hóa)
- `test_set.json` (20 câu hỏi + ground truth)

**Đầu ra:**
- `naive_baseline_report.json` — điểm RAGAS của baseline (thấp, ~0.3–0.5)
- Ví dụ điển hình:
```json
{
  "aggregate": {
    "faithfulness": 0.35,
    "answer_relevancy": 0.28,
    "context_precision": 0.40,
    "context_recall": 0.38
  }
}
```

---

### Bước 2 — Chạy Production Pipeline

```powershell
python main.py
```

**File code:** `main.py` → điều phối `naive_baseline.py` + `src/pipeline.py`

Bên trong `src/pipeline.py` chạy 4 bước lớn:

#### Bước 2.1 — M1 Chunking (Hierarchical)

**Hàm:** `chunk_hierarchical(text, parent_size=2048, child_size=256)`  
**File:** `src/m1_chunking.py`

```
"Nhân viên chính thức được nghỉ phép..."  (full section, ~2048 chars)
    ↓ parent chunk (ngữ cảnh đầy đủ)
    ├── child_1: "Nhân viên chính thức..." (~256 chars, để tìm kiếm chính xác)
    ├── child_2: "Số ngày nghỉ tăng thêm..." (~256 chars)
    └── child_3: "Nhân viên phải đăng ký..." (~256 chars)
```

**Ý nghĩa:** Child nhỏ → tìm kiếm chính xác hơn. Parent lớn → lấy ngữ cảnh đầy đủ khi trả lời.  
**Đầu vào:** 3 file `.md`  
**Đầu ra:** ~50–80 child chunks + parent chunks tương ứng

#### Bước 2.2 — M5 Enrichment (Bonus)

**Hàm:** `enrich_chunks(chunks, methods=["contextual", "hyqa", "metadata"])`  
**File:** `src/m5_enrichment.py`

3 kỹ thuật được áp dụng cho mỗi chunk, gọi `gpt-4o-mini`:

| Kỹ thuật | Hàm | Kết quả |
|----------|-----|---------|
| Contextual Prepend | `contextual_prepend(text, doc_name)` | Thêm "Đây là đoạn trích từ Sổ tay nhân viên về nghỉ phép..." trước chunk |
| HyQA | `generate_hypothesis_questions(text, n=3)` | Tạo 3 câu hỏi giả định → index kèm chunk để bridge vocabulary gap |
| Auto Metadata | `extract_metadata(text)` | Trích xuất `{"topic": "nghỉ phép", "department": "HR", "keywords": [...]}` |

**Đầu vào:** Child chunks từ M1  
**Đầu ra:** `EnrichedChunk` objects — text dài hơn, metadata phong phú hơn

#### Bước 2.3 — M2 Hybrid Search + Index

**Hàm:** `HybridSearch.index(chunks)`, `HybridSearch.search(query)`  
**File:** `src/m2_search.py`

Kết hợp 2 phương pháp tìm kiếm:

```
Query: "Nhân viên được nghỉ phép bao nhiêu ngày?"
        │
        ├── BM25Search (underthesea tokenize tiếng Việt)
        │     "nghỉ_phép" → ["nghỉ", "phép"] → tìm exact keyword
        │     → top-20 kết quả BM25
        │
        └── DenseSearch (bge-m3 → Qdrant)
              embed query → 1024-dim vector → cosine similarity
              → top-20 kết quả dense
              │
              └── RRF (Reciprocal Rank Fusion)
                    score = 1/(60+rank_bm25) + 1/(60+rank_dense)
                    → top-20 kết quả hybrid tốt nhất
```

**Tại sao hybrid?** BM25 giỏi keyword cụ thể tiếng Việt ("VPN WireGuard"), dense giỏi ngữ nghĩa ("kết nối từ xa an toàn").

**Đầu vào:** Enriched chunks, query từ user  
**Đầu ra:** Top-20 `SearchResult` (text + score + metadata + method)

#### Bước 2.4 — M3 Cross-Encoder Reranking

**Hàm:** `CrossEncoderReranker.rerank(query, documents, top_k=3)`  
**File:** `src/m3_rerank.py`  
**Model:** `BAAI/bge-reranker-v2-m3`

```
Top-20 candidates từ M2
    → bge-reranker-v2-m3 chấm điểm từng cặp (query, chunk)
    → Sắp xếp lại theo relevance thực sự
    → Giữ lại top-3 chính xác nhất
```

**Tại sao cần rerank?** Bi-encoder (dùng trong M2) tìm nhanh nhưng không chính xác hoàn toàn. Cross-encoder đọc cả query lẫn document cùng lúc → chấm điểm chính xác hơn nhưng chậm hơn → chỉ dùng cho top-20.

**Đầu vào:** Top-20 chunks + query  
**Đầu ra:** Top-3 `RerankResult` (rerank_score, rank)

#### Bước 2.5 — LLM Generation

**Trong:** `src/pipeline.py`, hàm `run_query()`  
**Model:** `gpt-4o-mini` (OpenAI API)

```python
context = "\n\n".join([r.text for r in top3_reranked])
# System: "Trả lời CHỈ dựa trên context, tiếng Việt, ngắn gọn"
# User: f"Context:\n{context}\n\nCâu hỏi: {query}"
```

**Đầu vào:** Top-3 chunks + câu hỏi  
**Đầu ra:** Câu trả lời tự nhiên bằng tiếng Việt, temperature=0

#### Bước 2.6 — M4 RAGAS Evaluation

**Hàm:** `evaluate_ragas(questions, answers, contexts, ground_truths)`  
**File:** `src/m4_eval.py`  
**Sử dụng:** OpenAI API làm judge LLM

4 metric RAGAS đo:

| Metric | Đo cái gì | Câu hỏi nền |
|--------|-----------|-------------|
| **Faithfulness** | Câu trả lời có bịa thêm không? | "Mọi thông tin trong answer có trong context không?" |
| **Answer Relevancy** | Câu trả lời có đúng chủ đề câu hỏi không? | "Answer có trả lời đúng question không?" |
| **Context Precision** | Trong top-3 chunk lấy lên, có bao nhiêu thực sự liên quan? | "Tỉ lệ chunk hữu ích / tổng chunk?" |
| **Context Recall** | Thông tin cần thiết có được lấy lên không? | "Ground truth có được cover bởi context không?" |

**Đầu vào:** 20 câu hỏi + 20 câu trả lời LLM + 20 × 3 contexts + 20 ground truths từ `test_set.json`  
**Đầu ra:** `ragas_report.json`

---

### Bước 3 — Kiểm tra trước khi nộp

```powershell
python check_lab.py
```

**File:** `check_lab.py`  
**Làm gì:** Kiểm tra tất cả tiêu chí nộp bài:
- Có đủ `reports/ragas_report.json` với đúng keys không?
- Có `analysis/failure_analysis.md` và `group_report.md` không?
- Có file `reflection_*.md` không?
- Còn `# TODO` trong `src/` không?
- Tỉ lệ test pass?

**Đầu ra:** Danh sách ✅ / ❌ / ⚠️ trên terminal.

---

## 5. Sơ đồ luồng file — Command → Code → Đầu ra

```
Command                 │ File code chính          │ Đầu ra
────────────────────────┼──────────────────────────┼──────────────────────────────
docker compose up -d    │ docker-compose.yml        │ Qdrant tại localhost:6333
pip install -r req.txt  │ requirements.txt          │ Thư viện Python cài xong
download_bge_m3.py      │ scripts/download_bge_m3.py│ Cache model tại E:\huggingface
                        │                           │
naive_baseline.py       │ m1_chunking.chunk_basic   │ naive_baseline_report.json
                        │ m2_search.DenseSearch     │
                        │ m4_eval.evaluate_ragas    │
                        │                           │
main.py                 │ pipeline.build_pipeline() │ reports/ragas_report.json
                        │  → m1_chunking            │ reports/naive_baseline_report.json
                        │  → m5_enrichment          │ reports/latency_breakdown.json
                        │  → m2_search.HybridSearch │ (terminal: bảng so sánh scores)
                        │  → m3_rerank              │
                        │  → gpt-4o-mini            │
                        │  → m4_eval.evaluate_ragas │
                        │                           │
check_lab.py            │ check_lab.py              │ Checklist ✅/❌ trên terminal
```

---

## 6. Test — Command và data test là gì?

### Chạy toàn bộ test

```powershell
cd e:\LabAIThucChien\Day18-Track3-Production-RAG
python -m pytest tests/ -v
```

### Chạy từng module

```powershell
python -m pytest tests/test_m1.py -v    # 8 tests — chunking strategies
python -m pytest tests/test_m2.py -v    # 5 tests — BM25 + RRF (không cần Qdrant)
python -m pytest tests/test_m3.py -v    # 5 tests — rerank + benchmark
python -m pytest tests/test_m4.py -v    # 4 tests — RAGAS evaluation
python -m pytest tests/test_m5.py -v    # 8 tests — enrichment functions
```

### Data test là gì?

**Các test KHÔNG dùng `test_set.json`** (đó là data để chạy RAGAS trong pipeline). Mỗi file test tự định nghĩa **data inline nhỏ** ngay trong code:

| File test | Data test dùng |
|-----------|----------------|
| `test_m1.py` | Đoạn Markdown mẫu hardcode trong file (`TEXT = "# Nghỉ phép\n\n..."`) + corpus trong `data/` (nếu có file `.md` sau OCR) |
| `test_m2.py` | 3 dict chunk hardcode: `{"text": "Nhân viên được nghỉ 12 ngày/năm", ...}` |
| `test_m3.py` | 3 dict chunk hardcode cùng nội dung như M2 |
| `test_m4.py` | 2 câu hỏi + answer + context hardcode, gọi OpenAI API thật |
| `test_m5.py` | 2 chunk hardcode: nghỉ phép + mật khẩu, gọi OpenAI API thật |

**`test_set.json`** (20 câu hỏi/ground truth) chỉ được dùng bởi `evaluate_pipeline()` trong `src/pipeline.py` và `naive_baseline.py` khi chạy full eval.

### Kết quả mong đợi

```
37 passed, 14 warnings
```

(37 tests pass = toàn bộ M1+M2+M3+M4+M5, warnings là deprecation của ragas/transformers — không ảnh hưởng điểm)
