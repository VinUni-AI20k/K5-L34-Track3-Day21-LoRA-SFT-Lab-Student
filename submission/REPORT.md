# LAB 21 · Báo cáo (1 trang)

Nhóm: TungMountain · Máy: Colab T4 · Adapter: live do nhóm train
Đường: LogiX · Model: Qwen3-0.6B
Repo: https://github.com/phuthaitran/K5-L3B-Track3-Day21-TungMountain-LoRASFT · Thành viên và đóng góp: xem `TEAM.md`
Link adapter / GGUF: https://drive.google.com/drive/folders/1kZkiSeGBICwAr7Iq2Cvgma3qoyjV0rY0?usp=sharing · Công cụ AI đã dùng: [điền, hoặc "không"]

## 1 · Mask audit
[viết 2–3 câu: phần nào được tính loss, phần nào bị loại, vì sao]

## 2 · Train
Config: r=16 α=32 lr=0.0002 epochs=1.0 → adapters/n21-lora · rows: 1040 · thời gian: 12,1 phút.

**Loss nói gì, và vì sao không dùng nó để kết luận?**

Khi train model, loss chỉ thể hiện mức độ khớp (fit) của model trên tập dữ liệu huấn luyện hiện tại (training set). Nó không phản ánh chính xác khả năng tổng quát hóa (generalization) của model trên dữ liệu mới thực tế (dev/test set), do đó không thể dùng nó làm cơ sở duy nhất để kết luận model có hoạt động tốt hay không vì có nguy cơ bị overfitting

## 3 · Base vs adapted trên cùng dev task / benchmark item IDs (k = [số])

| | prompt | pass^k | tokens / solved |
|---|---|---|---|
| base (prompt tốt nhất) | [điền mode] | [số] | [số] |
| adapted | zero | [số] | [số] |
| regression: contract còn lại | base → adapted | [số] → [số] | |

Kết luận: [viết: train có thắng prompt mạnh nhất không, trên contract nào, đổi lại cái gì]

## 4 · Export
| file | MB | pass^k |
|---|---|---|
| trước export (HF) | — | [số] |
| [điền file] | [số] | [số] |

[viết 1–2 câu: export có làm mất gì không? template có nằm trong GGUF không?]

## 5 · Điều chúng tôi chưa chắc
[viết: giới hạn của phép đo: số task, k, một seed, máy khác nhau …]
