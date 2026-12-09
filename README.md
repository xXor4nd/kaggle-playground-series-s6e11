# Kaggle S6E11 — Credit Card Fraud ML Version Workflow

Hệ thống quản lý phiên bản 2 tầng (Git + Python CLI) cho dự án **Kaggle Playground Series S6E11: Credit Card Fraud**, thiết kế để bám sát lộ trình 4 tuần và nguyên tắc **Zero-Leakage**.

## Hai kiểu Version được quản lý

1. **Kiểu 1 — Toàn bộ Pipeline (`pipelines/releases/` + `registry/pipelines.csv` + Git tag `pipeline-vX.Y.Z-<label>`)**
   - Đóng băng các cột mốc hoàn chỉnh từ đầu đến cuối (`v0.1.0-baseline` -> `v0.2.0-model-ladder` -> `v0.3.0-fe-v1` -> ... -> `v1.0.0-final-holdout`).
   - Hiện đã khởi tạo sẵn mốc **`v0.1.0-baseline`** (`logreg_G0`, Pooled OOF AUC = `0.94257`, AP = `0.48892`, 15% holdout sealed).
2. **Kiểu 2 — Các phần thử nghiệm (`experiments/<stage>/<E###>_<slug>/` + `registry/experiments.csv` + Git branch `exp/<stage>/<E###>-<slug>`)**
   - Quản lý từng giả thuyết riêng lẻ across 6 giai đoạn: `eda`, `model_ladder`, `fe`, `tuning`, `ensemble`, `holdout_audit`.
   - Tự động chấm Gate (`+0.0005` AUC cho `fe`/`tuning`, `+0.0010` AUC cho `ensemble`) và lưu giữ cả các thử nghiệm `rejected` (kết quả âm) phục vụ bảng Ablation Study trong báo cáo.

## Cấu trúc thư mục

```text
ml_workflow/
├── configs/project_contract.json        # Hợp đồng 24 features, 5-Fold CV, anchor & gates
├── src/
│   ├── contract.py                      # Helper sort_values("id") & tính OOF/AP/KS/Review Capacity
│   └── version_manager.py               # CLI quản lý Kiểu 1 & Kiểu 2 (pure Python stdlib)
├── pipelines/
│   ├── current/                         # Bản nháp pipeline đang tích hợp
│   └── releases/v0.1.0-baseline/        # Snapshot bất biến của các mốc Pipeline (Kiểu 1)
├── experiments/                         # Từng phần thử nghiệm theo stage (Kiểu 2)
│   ├── eda/
│   ├── model_ladder/
│   ├── fe/
│   ├── tuning/
│   ├── ensemble/
│   └── holdout_audit/
├── registry/
│   ├── pipelines.csv                    # Bảng lịch sử Kiểu 1
│   ├── experiments.csv                  # Bảng lịch sử Kiểu 2
│   └── LEADERBOARD.md                   # Bảng tổng hợp tự động sinh từ CLI
├── data/                                # Chứa data cục bộ (đã .gitignore file .csv nặng)
├── artifacts/                           # oof/, submissions/, figures/ (đã .gitignore binary nặng)
├── tests/test_version_manager.py        # Unit tests cho CLI & validation
├── .github/                             # PR templates + CI workflow validate registry
├── WORKFLOW.md                          # Hướng dẫn chi tiết quy trình & ví dụ từng lệnh
└── README.md
```

## Quickstart

Xem bảng xếp hạng và kiểm tra tính toàn vẹn registry:

```powershell
python -m src.version_manager validate
python -m src.version_manager pipeline list
```

Tạo và log một thử nghiệm mới (Kiểu 2):

```powershell
python -m src.version_manager exp new --stage model_ladder --name lightgbm-g0 --base-pipeline v0.1.0-baseline --hypothesis "Chạy LightGBM trên G0 để vượt anchor 0.94257" --branch
python -m src.version_manager exp log --id E001 --pooled-auc 0.94850 --ap 0.54200 --decision logged --note "LightGBM G0 vượt LogReg +0.00593"
```

Xem hướng dẫn đầy đủ cho cả 4 tuần tại [WORKFLOW.md](WORKFLOW.md) và bảng tổng hợp tại [registry/LEADERBOARD.md](registry/LEADERBOARD.md).

## Đẩy lên GitHub (chỉ 2 bước)

Repo local đã được `git init`, commit và gắn tag `pipeline-v0.1.0-baseline` trên nhánh `main`. Sau khi bạn tạo một repository trống trên GitHub (không tích chọn README/.gitignore), chạy:

```powershell
git remote add origin https://github.com/<username>/<repo-name>.git
git push -u origin main --tags
```

