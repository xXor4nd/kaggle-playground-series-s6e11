# Pipeline Release `v0.1.0-baseline`

- **Model**: `logreg_G0` (Logistic Regression Baseline)
- **Pooled OOF ROC-AUC**: `0.94257`
- **Average Precision (AP)**: `0.48892` (tăng ~29.3× so với tỷ lệ ngẫu nhiên 1.67%)
- **Holdout 15%**: Đang niêm phong (`holdout_sealed = true`)
- **Kaggle Notebook**: https://www.kaggle.com/code/vanducdo/logistics-regression-baseline-model-siuuu
- **Git Tag**: `pipeline-v0.1.0-baseline`

## Điểm chuẩn (Anchor) cho các phiên bản tiếp theo

1. Mọi mô hình GBDT (CatBoost, LightGBM, XGBoost) và Feature Engineering sau này phải vượt mốc `0.94257` ROC-AUC và `0.48892` AP.
2. Mọi thay đổi thuộc nhóm `fe` hoặc `tuning` chỉ được chấp nhận (`accepted`) khi `delta_auc >= +0.0005`.
3. Mọi mô hình đọc `data_split.csv` đều phải lọc `split == "dev"` và giữ `.sort_values("id").reset_index(drop=True)`.

