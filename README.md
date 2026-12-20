# tabm-pm25-forecasting
Enhancing TabM for PM2.5 forecasting in Ho Chi Minh City with station-aware temporal decay encoding and sensor-outage-robust ensemble pruning.

## Tái lập TabM trên House 16H

Mục tiêu đầu tiên là kiểm tra mô hình gốc trên House 16H. [Kết quả chạy của nhóm](results/house/comparison.md) tách riêng khỏi [số liệu của tác giả](vendor/tabm/paper/exp/tabm/house/0-evaluation). Bước này chưa dùng HelthyAir, M1 hoặc M2.

### Nguồn và phạm vi

- Y. Gorishniy, A. Kotelnikov và A. Babenko, [TabM: Advancing Tabular Deep Learning With Parameter-Efficient Ensembling](https://proceedings.iclr.cc/paper_files/paper/2025/file/c1ba41c694834aeef91ae161711d4939-Paper-Conference.pdf#page=27), ICLR 2025. [CORE A*](https://portal.core.edu.au/conf-ranks/2273/) · [Ảnh tra cứu ngày 20/12/2026](docs/evidence/ICLR-CORE-A-star.png).
- Bản sao từ [yandex-research/tabm tại b53fd7c](https://github.com/yandex-research/tabm/tree/b53fd7cf2d9be2d66b918ca6cf66e0365e4ce11c/paper), giữ nguyên [Apache 2.0](vendor/tabm/LICENSE). Gồm bin, lib, tools, tệp cấu hình môi trường và tài liệu, exp/debug cùng exp/tabm/house. Không kèm các thí nghiệm khác.
- [Dữ liệu từ hướng dẫn tác giả](https://huggingface.co/datasets/rototoHF/tabm-data/tree/c2d6629df1192e714e2b35ac4c6df925d938adb0). Script tải 1,03 GB, đối chiếu SHA-256 rồi chỉ giải nén House. Dữ liệu giữ điều khoản sử dụng gốc.
- House 16H có 16 biến số, 14.581 mẫu train, 3.646 validation và 4.557 test. Dùng cấu hình đã tinh chỉnh của tác giả, không tìm lại siêu tham số. Một mô hình có 32 nhánh, 5 khối MLP rộng 784, batch 256, AdamW, patience 16 và AMP.

### Chạy trên Windows x64 với NVIDIA và uv

Từ thư mục gốc repo trong PowerShell, chuẩn bị khoảng 12 GB trống cho môi trường, bộ nhớ đệm và dữ liệu.

```powershell
uv venv --python 3.10 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements-win-cu118.txt
.venv/Scripts/python.exe scripts/reproduce_house.py
```

- Mặc định chạy seed 0, 1, 2. Thêm `--seeds 0` để chạy một seed, hoặc `--verify-only` để kiểm tra các lượt đã chạy mà không train lại.
- Trên Linux, dùng môi trường theo [hướng dẫn tác giả](vendor/tabm/paper/README.md), sau đó chạy `python scripts/reproduce_house.py` từ gốc repo. Tệp requirements ở trên dành riêng cho Windows và CUDA 11.8.
- Mỗi lượt gọi trực tiếp `bin/model.py` từ thư mục paper với bản sao TOML, không ghi đè kết quả tác giả. Script dùng lại lượt có DONE và dừng nếu gặp lượt dở. Để chạy mới, lưu riêng thư mục exp/reproduce/house hiện có trước khi chạy lại.
- Kết quả mới nằm ở `vendor/tabm/paper/exp/reproduce/house/`. Mỗi seed có log, checkpoint.pt, predictions.npz và report.json. Bảng comparison.md được tạo sau khi kiểm tra dự đoán. Git chỉ lưu báo cáo và log chọn lọc trong results/house.

### Đọc kết quả

1. Đối chiếu đúng hàng **TabM**, cột **Single model** tại trang 27. Bài báo ghi 3,0038 ± 0,0097, tương ứng số liệu gốc chia 10.000. Dùng trường RMSE dương thay vì score âm.
2. Trung bình của 15 báo cáo tác giả là 30.038,298 ± 96,720. Ví dụ 30.002,387 trong README gốc không khớp các báo cáo này. Nhóm dùng 15 tệp JSON và so sánh thêm với đúng các seed đã chạy.
3. Sai lệch tương đối = |RMSE tái lập − RMSE gốc| / RMSE gốc. Mốc 5% chỉ phục vụ kiểm tra tái lập. Kết quả 3 seed không đại diện cho toàn bộ 15 seed.
4. Nhóm dùng Windows, Python 3.10.22, PyTorch 2.0.1+cu118, RTX 3050 Ti Laptop 4 GB, driver 566.36. Tác giả dùng A100 80 GB và môi trường Pixi ghi Python 3.10.12. Kết quả có thể khác giữa thiết bị.
