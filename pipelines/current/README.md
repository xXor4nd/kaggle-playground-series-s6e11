# `pipelines/current/`

Thư mục làm việc tạm cho phiên bản pipeline đang phát triển (trước khi đóng băng thành một bản phát hành Kiểu 1 trong `pipelines/releases/vX.Y.Z-<label>/`).

- Khi nhóm tích hợp xong các thử nghiệm đã `accepted` (Kiểu 2) từ nhánh `exp/...` vào notebook/pipeline chính trên `main`, hãy lưu bản sao notebook hoặc config hiện hành tại đây.
- Sau khi chạy kiểm tra và có điểm Pooled OOF AUC chính thức, chạy `python -m src.version_manager pipeline release ...` để đóng băng thành một snapshot bất biến trong `pipelines/releases/`.

