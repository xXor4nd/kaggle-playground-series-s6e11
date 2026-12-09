# Experiment E004: cat-g0

- **Stage**: `model_ladder`
- **Base Pipeline**: `v0.1.0-baseline` (OOF AUC `0.94257`)
- **Owner**: team
- **Git Branch**: `exp/model_ladder/E004-cat-g0`
- **Created**: 2026-12-03T20:22:31+07:00

## Hypothesis

CatBoost cây nông (depth=4, l2_leaf_reg=5.0) + Ordered Target Statistics trên 5-fold split

## Zero-Leakage Checklist

- [ ] Đọc `data_split.csv`, lọc `split == 'dev'` và chạy `.sort_values('id').reset_index(drop=True)`
- [ ] Mọi phép `fit()` (scaler, encoder, target encoding, imputation) nằm bên trong từng fold
- [ ] Không dùng tập `holdout` để chọn feature hay tham số

## Results & Observations

*(Cập nhật sau khi chạy `exp log`)*
