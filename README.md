# Kaggle S6E11 — Credit Card Fraud ML Workflow & Report

Hệ thống quản lý thực nghiệm 2 tầng (Git + Python CLI) cho bài toán **Kaggle Playground Series S6E11: Credit Card Fraud** (Nhóm 7 -- BOAT, UET-VNU), được thiết kế theo kỷ luật **Zero-Leakage** từ bước chia tập cố định (`85% dev` / `15% holdout`) đến nghiệm thu phiên bản cuối `v1.0.0-final-holdout`.

## Kết quả Tổng hợp (`v1.0.0-final-holdout`)

Tổ hợp **Weighted Logit Ensemble (`E017`)** kết hợp 4 họ thuật toán (`LightGBM G1a 25.6% + XGBoost Tuned 21.7% + CatBoost G1a 22.1% + Logistic Regression G1d 30.6%`):

| Tập đánh giá | ROC-AUC | Step-wise AP | Ghi chú |
| --- | ---: | ---: | --- |
| **5-Fold OOF CV** (85% `dev` = 594,966 dòng) | **0.94763** | **0.51233** | Ổn định ($\pm 0.00156$), vượt mô hình đơn $+0.00100$ |
| **15% Holdout niêm phong** (104,994 dòng) | **0.94719** | **0.52451** | Generalization Gap $= -0.00044$ (**PASS**) |
| **Kaggle Public LB** | **0.94750** | --- | Khớp sát 5-Fold CV (lệch $-0.00013$) |
| **Kaggle Private LB** | **0.94390** | --- | Cao nhất trong toàn bộ các phiên bản đã nộp |

## Cấu trúc Thư mục Dự án

```text
ml_workflow/
├── configs/project_contract.json        # Hợp đồng 24 features, 5-Fold CV & acceptance gates
├── src/
│   ├── contract.py                      # Helper sort_values("id") & tính OOF ROC-AUC / AP
│   └── version_manager.py               # CLI quản lý Pipeline (Kiểu 1) & Experiments (Kiểu 2)
├── pipelines/
│   └── releases/                        # v0.1.0-baseline, v0.2.0-model-ladder, v1.0.0-final-holdout
├── experiments/                         # 17 thí nghiệm (E001..E017) qua eda/model_ladder/fe/tuning/ensemble
├── registry/
│   ├── pipelines.csv                    # Bảng lịch sử các mốc Pipeline (Kiểu 1)
│   ├── experiments.csv                  # Bảng lịch sử 17 thí nghiệm (Kiểu 2)
│   └── LEADERBOARD.md                   # Bảng tổng hợp tự động sinh từ CLI
├── report/
│   ├── main.tex                         # Báo cáo IEEE tiếng Việt
│   ├── main_eng.tex                     # Báo cáo IEEE tiếng Anh (B2-level)
│   ├── slides_beamer.tex                # Slide thuyết trình LaTeX Beamer (34 slides)
│   ├── figures/                         # 5 hình trực quan hóa EDA & Correlation Heatmap
│   └── IEEEtran.cls
├── tests/test_version_manager.py        # Unit tests cho CLI & registry validation
├── .github/workflows/validate_registry.yml
├── WORKFLOW.md                          # Hướng dẫn chi tiết quy trình lệnh CLI
└── README.md
```

## Kiểm tra Tính toàn vẹn & Unit Tests

Chạy xác thực registry và toàn bộ unit tests (chỉ dùng Python standard library):

```powershell
python -m src.version_manager validate
python -m src.version_manager pipeline list
python -m unittest discover -s tests -v
```

## Mã nguồn & Liên kết

- GitHub Repository: https://github.com/xXor4nd/kaggle-playground-series-s6e11
- Xem chi tiết bảng tổng hợp 3 pipeline releases và 17 experiments tại [registry/LEADERBOARD.md](registry/LEADERBOARD.md).
