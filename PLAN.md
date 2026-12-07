# LAB 21: việc cần làm và cách chia cho nhóm 3 người

## Câu hỏi của lab

Model `Qwen3-0.6B` sau khi fine-tune bằng LoRA có thắng được chính nó không, khi bản gốc (base) được dùng prompt tốt nhất (`zero` hoặc `few`), trên cùng bộ task dev?

Điểm được chấm theo cách đo, không theo ai thắng. Adapter thua base nhưng đo trung thực vẫn được điểm tốt.

**Thời gian:** 105′ trong buổi (11:00–12:45). Đẩy bản đầu lúc 12:45–13:00. **Hạn chót 23h59 hôm nay (GMT+7).**

---

## Phần 1: Việc cần làm

### Bước 0: Chuẩn bị (trước 11:00)
```bash
git clone <repo> && cd <repo>
pip install -r requirements.txt     # Colab: notebooks/Lab21_colab.ipynb, chọn T4 GPU
python -m pytest -q tests           # 43 test phải xanh
```
- Tên repo theo mẫu: `K5-L3B-Track3-Day21-<TenNhom>-LoRASFT`. Để public hoặc mời GV/TA vào.
- Ít nhất một máy cần có GPU (Colab T4). Train trên CPU khoảng 5 giây/dòng, quá chậm.

### CP1: Mask audit (15′, 15 điểm)
```bash
python steps/1_mask_audit.py
python steps/1_mask_audit.py --mode everything
```
- **Nộp:** `submission/mask_audit.md` và `results/mask_audit.json`.
- Viết **3–5 câu nhận xét** ở cuối `mask_audit.md`, rồi **xoá dòng `<!-- auto -->`**.
- Nhận xét phải nêu được ba ý:
  1. Loss chỉ rơi vào quyết định cuối `<tool_call>…</tool_call><|im_end|>`, khoảng 1–5% số token (3.1% ở dòng mẫu).
  2. Tool result không bao giờ mang loss, vì đó là lời của thế giới. Nếu train lên nó, model học cách tự bịa observation.
  3. Prompt lúc inference phải là prefix của text lúc train.
- **Tự kiểm tra:** `python verify.py` có hai dòng `PASS 1 · …`.

### CP2: Data + train (45′, 20 điểm)
```bash
python steps/2_train.py --smoke   # 1–2 phút, kiểm tra pipeline
python steps/2_train.py           # r=16, α=32, all-linear, lr 2e-4, 1 epoch
```
- Pipeline: lọc theo verdict → khử trùng → mỗi quyết định một dòng → tách theo `task_id`. Task dev không bao giờ vào train.
- Kết quả là `adapters/n21-lora/`, trong đó có `adapter_config.json`. **Không commit adapter.** Upload lên HF hoặc Drive rồi để link trong REPORT.
- REPORT §2 ghi: config, số dòng train, thời gian train, cách split.
- Không chọn adapter theo loss.
- Hết giờ hoặc không có GPU: dùng adapter của GV và gắn nhãn `recorded`.

### CP3: So sánh (25′, 25 + 15 điểm)
```bash
python steps/3_compare.py --adapter adapters/n21-lora     # có thể thêm --limit 20
# hoặc, với adapter của GV:
python steps/3_compare.py --adapter <adapter GV> --label recorded
```
- **Nộp:** `results/base-*.json`, `results/adapted-*.json`, `results/compare.json`, `results/summary.md` và bảng ở REPORT §3.
- Bảng gồm: pass^k (k=3), token / task giải được, regression trên contract B (SQL), nhãn live/recorded.
- **Không đổi `--limit` giữa các run**, nếu không base và adapted sẽ lệch task IDs.
- Hai số pass^k trong REPORT phải khớp `compare.json`, viết 2 chữ số thập phân.

### CP4: Export GGUF (20′, 10 điểm)
```bash
python steps/4_export.py --adapter adapters/n21-lora --limit 30
```
- Bước này cần `results/adapted-tool-zero.json` từ CP3, nên phải chạy CP3 trước.
- Chuỗi export: merge → GGUF f16 → Q8_0 / Q4_K_M → `llama-server --jinja` → chạy lại dev slice.
- **Nộp:** `results/export.json` và REPORT §4: export có làm tụt điểm không. File GGUF để link, không commit.

### Hoàn thiện bài nộp (15 điểm Trung thực)
- `submission/REPORT.md`: không còn ô `[điền …]`. §5 ghi rõ giới hạn, run nào live, run nào recorded.
- `TEAM.md`: đủ 3 người, MSSV, vai trò, % đóng góp, mỗi người một mục `## HoVaTen-MSSV`. Thiếu sẽ bị trừ 5 điểm.
- `python verify.py` không còn dòng `FAIL`.
- Commit toàn bộ `results/`.
- **Mỗi người tự nộp link repo lên LMS.**

### Bonus (tối đa +10, làm nếu còn thời gian)
- `--no-template-kwargs` khi export, có giải thích: +2 (rẻ nhất).
- So sánh `--target q_proj,v_proj` với all-linear ở số tham số tương đương: +3.
- Micro-sweep rank × lr: +5.
- Train cả hai contract (`--contracts tool sql`): +5.

---

## Phần 2: Chia việc cho 3 người

Phần lớn thời gian chờ nằm ở việc train (45′), nên hai người còn lại làm song song trong lúc đó.

| | **A: Trưởng nhóm, train + export** | **B: Mask audit + đánh giá** | **C: Báo cáo + nộp bài** |
|---|---|---|---|
| **Trước buổi** | Tạo repo đúng tên, mời B, C và GV/TA. Chuẩn bị Colab T4. | Cài môi trường, chạy `pytest`. | Đọc RUBRIC và SUBMISSION. Mở sẵn khung REPORT và TEAM.md. |
| **11:00–11:15** | Chạy `2_train.py --smoke` trên Colab. | **CP1:** chạy hai lệnh mask audit, đọc output. | Cùng B đọc mask, viết 3–5 câu nhận xét, xoá `<!-- auto -->`. |
| **11:15–12:00** | **CP2:** train full, ghi config, số dòng, thời gian. Upload adapter lên HF/Drive. | **Phương án dự phòng:** chạy `3_compare.py` với adapter GV, nhãn `recorded`. Đọc `failures` và `samples` để hiểu vì sao base hỏng. | Viết REPORT §2 (data, split theo `task_id`, config). Điền TEAM.md. |
| **12:00–12:25** | Hỗ trợ B. Chuẩn bị llama.cpp cho bước export. | **CP3:** chạy `3_compare.py --adapter adapters/n21-lora`, nhãn live, cùng `--limit` với các run khác. | Viết REPORT §3: bảng pass^k, token / task giải được, regression. Đối chiếu số với `compare.json`. |
| **12:25–12:45** | **CP4:** `4_export.py`, upload GGUF lên Drive/HF. | Đọc `export.json`, so điểm trước và sau export. | Viết REPORT §4 và §5. Chạy `verify.py`, sửa đến khi hết FAIL. |
| **12:45–13:00** | Commit và push bản đầu. | Kiểm tra `results/` đã commit đủ. | Kiểm tra checklist SUBMISSION. |
| **Sau buổi (trước 23h59)** | Bonus: `--no-template-kwargs` (+2), q,v so với all-linear (+3). | Bonus: micro-sweep r × lr (+5). | Đưa kết quả bonus vào REPORT, chạy `verify.py` lần cuối. |
| **Cả 3 người** | Nộp link LMS. | Nộp link LMS. | Nộp link LMS. |

### Lưu ý để tránh mất điểm
- **Phụ thuộc giữa các bước:** CP3 cần adapter từ CP2, CP4 cần `adapted-tool-zero.json` từ CP3. Run `recorded` của B ở khung 11:15–12:00 là phương án dự phòng nếu train không kịp.
- **Không bịa số:** số trong REPORT phải khớp `results/`. Nếu lệch, nhóm mất 0 điểm Trung thực và bị trừ thêm 30.
- **Nhãn phải đúng:** run dùng adapter tự train là `live`, run dùng adapter GV là `recorded`. Nếu có cả hai, ghi rõ trong REPORT §5.
- **Giữ cùng `--limit`** cho mọi run so sánh.
- Phần nào không chạy được thì nói rõ trong REPORT, sẽ không bị trừ ở tiêu chí đó.