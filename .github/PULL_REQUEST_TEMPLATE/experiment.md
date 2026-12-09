## Thử nghiệm (Kiểu 2 — Modular Experiment)

- **Experiment ID**: `E###`
- **Stage**: `eda | model_ladder | fe | tuning | ensemble | holdout_audit`
- **Base Pipeline**: `v0.1.0-baseline` (hoặc bản release đang làm gốc)
- **Git Branch**: `exp/<stage>/<E###>-<slug>`

## Checklist chống Data Leakage & đồng bộ OOF

- [ ] Sử dụng đúng file `data_split.csv` chung của nhóm (85% `dev` / 15% `holdout`)
- [ ] Đã lọc `split == "dev"` và giữ `.sort_values("id").reset_index(drop=True)` để khớp thứ tự `oof_*.npy`
- [ ] Mọi phép biến đổi học tham số từ dữ liệu (`StandardScaler`, `OneHotEncoder`, `TargetEncoder`, `SimpleImputer`) đều nằm **bên trong từng fold**
- [ ] Chưa mở tập `holdout` 15%
- [ ] Đã chạy `python -m src.version_manager exp log ...` để cập nhật `metrics.json`, `registry/experiments.csv` và `registry/LEADERBOARD.md`
- [ ] Đã chạy `python -m src.version_manager validate` không có lỗi

## Kết quả & Gate

- **Pooled OOF ROC-AUC**: `...` (`delta_auc = ...`)
- **Average Precision (AP)**: `...`
- **Trạng thái Gate**: `accepted` / `rejected` (giữ kết quả âm để đưa vào báo cáo) / `logged`

