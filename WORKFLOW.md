# Sổ tay Quy trình Quản lý 2 Kiểu Version — Kaggle S6E11 Credit Card Fraud

Tài liệu này quy định cách nhóm quản lý mã nguồn, thử nghiệm và kết quả thực nghiệm trên GitHub theo **2 tầng version song song** nhưng liên kết chặt chẽ với nhau.

---

## 1. Hai kiểu Version trong dự án

### Kiểu 1: Toàn bộ Pipeline (`pipelines/releases/`)
Dùng để **đóng băng các cột mốc hoàn chỉnh từ đầu đến cuối** (end-to-end) khớp với lộ trình 4 tuần.

- **Thư mục lưu**: `pipelines/releases/<semver>-<label>/` (bất biến — không sửa lại sau khi release).
- **File theo dõi**: `registry/pipelines.csv` và bảng 1 trong `registry/LEADERBOARD.md`.
- **Quy ước Git**: Chốt trực tiếp trên nhánh `main` và gắn annotated tag `pipeline-<semver>-<label>` (ví dụ `pipeline-v0.1.0-baseline`, `pipeline-v0.2.0-model-ladder`, `pipeline-v0.3.0-fe-v1`, `pipeline-v0.4.0-tuned-ensemble`, `pipeline-v1.0.0-final-holdout`).
- **Các cột mốc đề xuất theo lộ trình 4 tuần**:
  - `v0.1.0-baseline` (Tuần 1): Logistic Regression G0 (`0.94257` AUC, `0.48892` AP), chốt `data_split.csv`.
  - `v0.2.0-model-ladder` (Tuần 2): Hoàn thành 6 mô hình gốc G0 (Dummy -> LogReg -> RF -> CatBoost/LightGBM/XGBoost).
  - `v0.3.0-fe-v1` (Tuần 2): Tích hợp các nhóm feature đạt gate `>= +0.0005` AUC.
  - `v0.4.0-tuned-ensemble` (Tuần 3): Optuna tuning + Blending các mô hình ít tương quan + Review Capacity & Error Inspection.
  - `v1.0.0-final-holdout` (Tuần 4): Mở niêm phong Holdout 15% đúng 1 lần, kiểm tra gap `<= 0.02`, retrain full dev+holdout để nộp Kaggle.

### Kiểu 2: Các phần thử nghiệm (`experiments/`)
Dùng cho **từng giả thuyết / biến đổi độc lập** (1 biến FE mới, 1 thí nghiệm loại biến `G3_no_aiscam`, 1 bộ tham số Optuna, hoặc 1 kết quả âm để ghi vào báo cáo).

- **Thư mục lưu**: `experiments/<stage>/<E###>_<slug>/`
  - Các `stage` hợp lệ: `eda`, `model_ladder`, `fe`, `tuning`, `ensemble`, `holdout_audit`.
  - Mỗi thư mục chứa: `config.json`, `metrics.json`, `notes.md`, `notebooks/`.
- **File theo dõi**: `registry/experiments.csv` và bảng 2 trong `registry/LEADERBOARD.md`.
- **Quy ước Git**: Mỗi thử nghiệm chạy trên một nhánh riêng `exp/<stage>/<E###>-<slug>` (tạo tự động nếu thêm cờ `--branch`).
- **Quy tắc Gate tự động (`--decision auto`)**:
  - `fe` hoặc `tuning`: tự động `accepted` nếu `delta_auc >= +0.0005`, ngược lại là `rejected`.
  - `ensemble`: tự động `accepted` nếu `delta_auc >= +0.0010`, ngược lại là `rejected`.
  - `eda`, `model_ladder`, `holdout_audit`: mặc định `logged`.
- **Nguyên tắc vàng với kết quả âm (`rejected`)**:
  - **Không xóa** thư mục hay nhánh của thử nghiệm thất bại (ví dụ `count_encoding` hoặc `TE theo giá trị amount_usd`).
  - Giữ lại log trong `registry/experiments.csv` để đưa thẳng vào mục **Ablation Study / Negative Results** trong Report Tuần 4.

---

## 2. Quy tắc kỹ thuật bắt buộc (Zero-Leakage & Alignment)

1. **Khớp ID tuyệt đối khi ghép Ensemble**:
   Mọi notebook Kaggle khi đọc `data_split.csv` phải lọc `split == "dev"` và chạy `.sort_values("id").reset_index(drop=True)` (hoặc gọi `load_and_align_dev_split(train_df, split_df)` từ `src/contract.py`).
2. **Fit bên trong từng Fold**:
   Mọi phép `StandardScaler`, `OneHotEncoder`, `TargetEncoder`, `SimpleImputer` chỉ được `.fit()` trên `X_tr` của từng fold.
3. **Không đẩy dữ liệu nặng lên GitHub**:
   `.gitignore` đã chặn `data/*.csv`, `artifacts/oof/*.npy`, file model nặng (`.pkl`, `.cbm`, ...). Chỉ commit code, notebook nhẹ, config JSON, registry CSV và `LEADERBOARD.md`.

---

## 3. Các lệnh CLI thường dùng

### Tạo một thử nghiệm mới (Kiểu 2)
Ví dụ tạo thử nghiệm `fe` cho `customer_age` Target Encoding in-fold dựa trên `v0.2.0-model-ladder` (hoặc `v0.1.0-baseline`):

```powershell
python -m src.version_manager exp new `
  --stage fe `
  --name age-target-encoding `
  --base-pipeline v0.1.0-baseline `
  --owner duc `
  --hypothesis "In-fold Target Encoding theo từng tuổi giúp thu đỉnh nhọn rủi ro ở tuổi 70 (6.65%)" `
  --branch
```

### Ghi kết quả thử nghiệm sau khi chạy trên Kaggle
```powershell
python -m src.version_manager exp log `
  --id E001 `
  --pooled-auc 0.94380 `
  --fold-mean-auc 0.94395 `
  --fold-std-auc 0.00110 `
  --ap 0.49510 `
  --ks 0.6820 `
  --top1-recall 0.4520 `
  --top2-recall 0.6410 `
  --decision auto `
  --note "Đạt gate +0.00123 AUC; giữ để đưa vào v0.3.0" `
  --tag
```

Nếu thử nghiệm là kết quả âm (`delta_auc < +0.0005`), CLI sẽ tự gán `rejected`. Bạn commit nhánh `exp/...` đó lên GitHub để lưu bằng chứng cho báo cáo, **nhưng không merge code thay đổi mô hình vào pipeline chính**.

### Đóng băng Toàn bộ Pipeline mới (Kiểu 1)
Sau khi hợp nhất các thử nghiệm `accepted` (ví dụ `E001,E003`) vào `main` và chạy lại toàn bộ pipeline trên Kaggle:

```powershell
python -m src.version_manager pipeline release `
  --version v0.2.0 `
  --label fe-v1 `
  --pooled-auc 0.95120 `
  --fold-mean-auc 0.95140 `
  --fold-std-auc 0.00095 `
  --ap 0.56400 `
  --experiments E001,E003 `
  --kaggle-url "https://www.kaggle.com/code/..." `
  --summary "Gộp GBDT LightGBM + age TE (E001) + balance bin TE (E003)" `
  --commit `
  --tag
```

### Đóng băng bản Tuần 4 — Mở niêm phong Holdout 15% (`v1.0.0`)
```powershell
python -m src.version_manager pipeline release `
  --version v1.0.0 `
  --label final-holdout `
  --pooled-auc 0.95610 `
  --ap 0.61200 `
  --holdout-auc 0.95540 `
  --experiments E001,E003,E007,E009 `
  --summary "Chốt mô hình Ensemble cuối cùng và kiểm định Holdout 1 lần duy nhất (gap -0.00070)" `
  --commit `
  --tag
```

### Kiểm tra tính toàn vẹn trước khi push
```powershell
python -m src.version_manager validate
python -m src.version_manager pipeline list
python -m src.version_manager exp list
```

