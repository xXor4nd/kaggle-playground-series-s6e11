# Experiment E001: rf-g0

- **Stage**: `model_ladder`
- **Base Pipeline**: `v0.1.0-baseline` (OOF AUC `0.94257`)
- **Owner**: team
- **Git Branch**: `exp/model_ladder/E001-rf-g0`
- **Created**: 2026-12-03T11:14:31+07:00

## Hypothesis

Chạy Random Forest G0 (200 cây, max_depth=14) trên cùng 5-fold split

## Zero-Leakage Checklist

- [ ] Đọc `data_split.csv`, lọc `split == 'dev'` và chạy `.sort_values('id').reset_index(drop=True)`
- [ ] Mọi phép `fit()` (scaler, encoder, target encoding, imputation) nằm bên trong từng fold
- [ ] Không dùng tập `holdout` để chọn feature hay tham số

## Results & Observations

*(Cập nhật sau khi chạy `exp log`)*
