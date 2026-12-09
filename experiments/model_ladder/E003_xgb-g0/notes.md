# Experiment E003: xgb-g0

- **Stage**: `model_ladder`
- **Base Pipeline**: `v0.1.0-baseline` (OOF AUC `0.94257`)
- **Owner**: team
- **Git Branch**: `exp/model_ladder/E003-xgb-g0`
- **Created**: 2026-12-03T20:22:26+07:00

## Hypothesis

XGBoost hist cây nông (max_depth=4, min_child_weight=50) + enable_categorical trên 5-fold split

## Zero-Leakage Checklist

- [ ] Đọc `data_split.csv`, lọc `split == 'dev'` và chạy `.sort_values('id').reset_index(drop=True)`
- [ ] Mọi phép `fit()` (scaler, encoder, target encoding, imputation) nằm bên trong từng fold
- [ ] Không dùng tập `holdout` để chọn feature hay tham số

## Results & Observations

*(Cập nhật sau khi chạy `exp log`)*
