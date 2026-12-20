# Cách kiểm tra bản tái lập của nhóm 16

## Kiểm tra không cần GPU

Mở [notebook](../notebooks/reproduce.ipynb) trong bản clone của nhánh `reproduce/house-16h`. Chọn **Run All** với Python 3.10 trở lên, để `RUN_GPU = False`. Các ô mặc định chỉ sử dụng thư viện chuẩn và đọc tệp trong Git. Nếu chỉ có Python, từ gốc repo có thể chạy `python scripts/check_evidence.py`. Đường dẫn và số dòng dưới đây áp dụng cho [bản tác giả b53fd7c](https://github.com/yandex-research/tabm/tree/b53fd7cf2d9be2d66b918ca6cf66e0365e4ce11c/paper).

| GV hỏi | Cách truy lại |
|---|---|
| Số nào là kết quả nhóm? | [Bảng theo seed](../results/house/seeds.csv), cột reproduced. Cột reported lấy từ 0-evaluation của tác giả. Mở seed-i/report.json để xem metrics.test.rmse dương. |
| Vì sao có 32 nhánh mà vẫn là một mô hình? | [Model.forward](../vendor/tabm/paper/bin/model.py#L244) dùng chung ma trận lớn. [LinearEfficientEnsemble](../vendor/tabm/paper/lib/deep.py) nhân từng phần tử với r, nhân ma trận chung, nhân với s rồi cộng bias từng nhánh. |
| Khi train, 32 nhánh có nhận cùng hàng? | Với share_training_batches=false, mỗi nhánh có hoán vị riêng trong [vòng lặp huấn luyện](../vendor/tabm/paper/bin/model.py#L572). Khi đánh giá, một hàng được mở rộng theo chiều nhánh. |
| Tối ưu đại lượng nào? | [Hàm loss](../vendor/tabm/paper/bin/model.py#L441) lấy MSE trên dự báo từng nhánh. [Đánh giá](../vendor/tabm/paper/bin/model.py#L543) lấy trung bình dự báo rồi tính RMSE. Hai thao tác khác nhau vì bình phương là phi tuyến. |
| Có chọn checkpoint trên test? | [Dòng 645–656](../vendor/tabm/paper/bin/model.py#L645) so sánh score validation bằng âm RMSE. Log in cả test nhưng giá trị này không quyết định lưu hay dừng. Ví dụ seed 0 có 57 bước/epoch, bước 1.539 là cuối epoch 27. Dừng ở epoch 43 sau 16 epoch không cải thiện. |
| Vì sao cột Ensemble có n = 3? | [ensemble.py](../vendor/tabm/paper/bin/ensemble.py) nhóm 15 mô hình thành ba nhóm năm seed liền nhau. Mỗi nhóm lấy trung bình dự đoán, sau đó tính RMSE. |
| Vì sao TabM[G] có chỉ số lặp? | [Dòng 742–776](../vendor/tabm/paper/bin/model.py#L742) chỉ đánh dấu nhánh khởi đầu. Ví dụ seed 1 chọn 15 lượt, 11 nhánh riêng. Một nhánh xuất hiện hai lần có trọng số gấp đôi. Không tự bỏ phần tử lặp khi tái lập. |
| Phần nào chưa kiểm chứng? | Chưa dò lại siêu tham số, chưa tái lập toàn bộ 46 dataset. House chỉ kiểm tra baseline. Khi làm M2 cần tách TabM[G] gốc và greedy không lặp cùng ngân sách. Không dùng kết quả House để khẳng định hiệu quả dự báo PM2.5. |

## Kiểm tra có dữ liệu

Chạy theo [README](../README.md). Script lấy SHA-256 của archive gốc rồi kiểm tra tám tệp House, gồm hai tệp mô tả và sáu mảng. Kết quả kiểm tra offline chỉ dùng báo cáo, cấu hình và log. Tính lại RMSE từ dự đoán cần tệp predictions.npz ở máy đã train và nhãn House gốc. SHA-256 trong seeds.csv định danh tệp của lượt chạy này, không bắt buộc trùng từng byte khi train lại trên thiết bị khác.

- [Môi trường](../results/house/environment.json) ghi phiên bản khi chạy kiểm toán. [Danh mục nguồn](evidence/upstream.json) ghi SHA-256 của 73 tệp, đã đối chiếu với Git tại commit tác giả.
- [Đường hội tụ](../results/house/curves.csv) lấy từ log hiển thị đã làm tròn. Trường selected đánh dấu checkpoint của seed, epoch tính từ 1. Dùng report.json cho các phép tính cần đủ độ chính xác.
- model_s là thời gian do model.py ghi. log_s là khoảng thời gian giữa mốc bắt đầu và kết thúc trong log của từng tiến trình, bao gồm cả bước chọn nhánh. Không cộng hai đại lượng này với nhau.
- [Thăm dò](../results/pilot) dùng [HelthyAir v1](https://doi.org/10.17632/pk6tzrjks8.1), CC BY 4.0. Script dựng lại lưới giờ từng trạm, điền tiến, tạo đặc trưng trễ và chia theo giờ nhãn. Dữ liệu không được đóng gói trong repo.
- Để dựng lại PDF từ gốc repo, dùng môi trường riêng có ReportLab 5.1.3, rồi chạy `python scripts/render_audit.py`. Đặt biến AUDIT_FONTS trỏ tới thư mục chứa arial.ttf và arialbd.ttf nếu không dùng thư mục font mặc định của Windows. Không cần ReportLab khi huấn luyện.

## Trước khi nộp

Báo cáo và notebook là sản phẩm của mục 2.3–2.4. Đề cương một trang thuộc mốc duyệt đề tài riêng. Nhóm kiểm tra lại lịch Classroom, duyệt nội dung và luyện giải thích từng dòng mã liên quan. Nhóm dùng OpenAI Codex để chạy lệnh, kiểm tra dữ liệu, soạn mã kiểm toán, notebook và báo cáo. Giữ khai báo sử dụng AI trong phụ lục cuối kỳ.
