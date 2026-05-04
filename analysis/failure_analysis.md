# Failure Analysis — Lab 18: Production RAG

**Nhóm:** Production RAG Team  
**Thành viên:** Nông Trung Kiên — M1 Chunking, M2 Hybrid Search, M3 Reranking, M4 Evaluation, M5 Enrichment (code, không chạy trong pipeline chính)

**Nguồn số liệu:** `reports/naive_baseline_report.json`, `reports/ragas_report.json`, `reports/production_eval_input.json` (sau lần chạy `python scripts/run_steps.py --mode production --test-set test_set.json`, production dùng **3 chunk** context).

---

## RAGAS Scores (aggregate, 20 câu)

| Metric | Naive Baseline | Production | Delta |
|--------|----------------|------------|-------|
| Faithfulness | 0.8817 | 0.7500 | −0.1317 |
| Answer relevancy | 0.5571 | 0.4149 | −0.1422 |
| Context precision | 0.8500 | 0.8375 | −0.0125 |
| Context recall | 0.8150 | 0.7833 | −0.0317 |

**Nhận xét ngắn:** Production đạt **≥ 0.75** cho `context_precision` và `context_recall` (đủ điều kiện B2 mức 10 điểm theo rubric). `faithfulness` = 0.75 đúng ngưỡng. `answer_relevancy` thấp hơn baseline — nhiều câu trả lời đúng hướng nhưng cách diễn đạt không khớp cách viết ground truth (hoặc bị RAGAS đánh giá thấp).

---

## Bottom-5 Failures (theo `ragas_report.json` — worst trước)

### #1 — Faithfulness / retrieval miss

- **Question:** Nghị định 13/2023 quy định bao nhiêu hành vi bị nghiêm cấm trong xử lý dữ liệu cá nhân?
- **Expected:** 5 hành vi (liệt kê theo Nghị định).
- **Got:** `Không tìm thấy thông tin trong tài liệu.`
- **Worst metric:** faithfulness (0.0 theo từng câu trong log RAGAS).
- **Error tree:** Output từ chối → Context không chứa đủ đoạn Điều khoản liệt kê 5 hành vi (log payload: nhiều chunk header/preamble) → Hybrid search + rerank ưu tiên nhầm mảng “Chương IV / hiệu lực” thay vì điều khoản nghiêm cấm → **Root cause:** truy vấn “bao nhiêu hành vi” khó khớp dense với đoạn văn bản pháp lý dài; BM25 có thể không đủ trọng số với cấu trúc markdown của file nguồn.
- **Suggested fix:** boost theo từ khóa “nghiêm cấm”, “hành vi”; hoặc metadata theo Điều; query expansion (synonym).

### #2 — Faithfulness (bảng thuế / ô [36])

- **Question:** Thuế GTGT phát sinh trong kỳ ([36]) của Công ty DHA Surfaces là bao nhiêu?
- **Expected:** 129.511.633 đồng (từ công thức [35]−[25] trên tờ khai).
- **Got:** `Không tìm thấy thông tin trong tài liệu.`
- **Worst metric:** faithfulness.
- **Error tree:** Model không trích số → Context có fragment bảng HTML/markdown nhưng không đủ ràng buộc ô [36] với câu hỏi → Chunk BCTC chứa bảng bị cắt nhỏ / nhiễu ký hiệu `<b>` → **Root cause:** parent context không ghép đủ một “view” bảng rõ ràng cho LLM.
- **Suggested fix:** chunking theo hàng bảng hoặc preserve block bảng; OCR-style flatten bảng trước index.

### #3 — Faithfulness (doanh thu [32])

- **Question:** Tổng doanh thu hàng hóa dịch vụ bán ra chịu thuế suất 10% ([32]) là bao nhiêu?
- **Expected:** 3.703.688.610 đồng (và có thể kèm thuế GTGT [33]).
- **Got:** `Không tìm thấy thông tin trong tài liệu.`
- **Worst metric:** faithfulness.
- **Error tree:** Giống #2 — câu hỏi gắn mã ô tờ khai → retrieval không đưa đúng hàng [32] vào top-3 parent → LLM an toàn trả “không tìm thấy”.
- **Suggested fix:** post-process markdown bảng thành text line-per-row; keyword expansion `[32]`, `thuế suất 10%`.

### #4 — Faithfulness (Điều 9 — danh sách 11 quyền)

- **Question:** Chủ thể dữ liệu có những quyền gì theo Điều 9 Nghị định 13/2023?
- **Expected:** 11 quyền (liệt kê đầy đủ theo ground truth).
- **Got:** `Không tìm thấy thông tin trong tài liệu.`
- **Worst metric:** faithfulness.
- **Error tree:** Context có câu “Bảo đảm các quyền của chủ thể dữ liệu theo quy định tại Điều 9” nhưng **không** có block liệt kê 11 quyền → `_select_contexts` chọn parent có overlap từ khóa nhưng thiếu phần danh sách → **Root cause:** lexical overlap đánh dấu đúng “Điều 9” nhưng chunk parent không chứa toàn bộ khoản.
- **Suggested fix:** ưu tiên chunk bắt đầu bằng tiêu đề `Điều 9`; tăng pool rerank hoặc giảm penalty để không loại parent chứa full điều.

### #5 — Answer relevancy (đúng ý, khác văn)

- **Question:** Khi rút lại sự đồng ý, việc rút lại có ảnh hưởng đến tính hợp pháp của dữ liệu đã xử lý trước đó không?
- **Expected:** Không — nêu rõ theo Điều 12 khoản 1 (câu trả lời có “Không.” và căn cứ điều khoản).
- **Got:** `Việc rút lại sự đồng ý không ảnh hưởng đến tính hợp pháp của việc xử lý dữ liệu đã được đồng ý trước khi rút lại sự đồng ý.`
- **Worst metric:** answer_relevancy (thấp dù nội dung đúng pháp lý).
- **Error tree:** Output đúng bản chất → Context có Điều 12 → RAGAS (embedding/LLM judge) không align với cách viết ground truth (“Không. Theo…”) → **Root cause:** metric nhạy với format và trích dẫn điều khoản, không phải sai tri thức.
- **Suggested fix:** chuẩn hóa ground truth theo style một câu; hoặc prompt “Trả lời: Có/Không, sau đó trích dẫn Điều…”.

---

## Case study (trình bày)

**Câu hỏi:** “Nghị định 13/2023 quy định bao nhiêu hành vi bị nghiêm cấm trong xử lý dữ liệu cá nhân?”

**Error tree (rút gọn):**

1. **Output đúng?** Không — hệ thống trả “không tìm thấy” trong khi văn bản pháp quy có đáp án (5 hành vi).
2. **Context đủ đáp án?** Không — ba parent được chọn lệch về phần hiệu lực / đầu văn bản thay vì mục nghiêm cấm.
3. **Retrieval có thể sửa tại đâu?** Query + index + selection: cần đưa đúng đoạn có chữ “nghiêm cấm” và số đếm hành vi lên top.

**Nếu có thêm 1 giờ:** thêm 1–2 few-shot cho câu “bao nhiêu” + bắt buộc trích số từ context; tune `_select_contexts` để ưu tiên chunk có “nghiêm cấm” / “hành vi”.
