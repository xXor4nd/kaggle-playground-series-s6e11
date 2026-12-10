# Experiment E009: rf-step1-drop-ohe-noise

- **Stage**: `fe`
- **Base Pipeline**: `v0.1.0-baseline` (OOF AUC `0.94257`)
- **Owner**: team
- **Git Branch**: `exp/fe/E009-rf-step1-drop-ohe-noise`
- **Created**: 2026-12-10T19:29:25+07:00

## Hypothesis

RF Step 1: Bỏ 31 cột OHE nhiễu (time_of_day_hour, day_of_week) để giảm pha loãng max_features=sqrt

## Zero-Leakage Checklist

- [ ] Đọc `data_split.csv`, lọc `split == 'dev'` và chạy `.sort_values('id').reset_index(drop=True)`
- [ ] Mọi phép `fit()` (scaler, encoder, target encoding, imputation) nằm bên trong từng fold
- [ ] Không dùng tập `holdout` để chọn feature hay tham số

## Results & Observations

*(Cập nhật sau khi chạy `exp log`)*
