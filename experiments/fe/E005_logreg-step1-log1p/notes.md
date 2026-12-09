# Experiment E005: logreg-step1-log1p

- **Stage**: `fe`
- **Base Pipeline**: `v0.1.0-baseline` (OOF AUC `0.94257`)
- **Owner**: team
- **Git Branch**: `exp/fe/E005-logreg-step1-log1p`
- **Created**: 2026-12-09T20:15:50+07:00

## Hypothesis

LogReg Step 1: Thay 4 biến lệch đuôi phải bằng log1p + thêm amount_to_balance

## Zero-Leakage Checklist

- [ ] Đọc `data_split.csv`, lọc `split == 'dev'` và chạy `.sort_values('id').reset_index(drop=True)`
- [ ] Mọi phép `fit()` (scaler, encoder, target encoding, imputation) nằm bên trong từng fold
- [ ] Không dùng tập `holdout` để chọn feature hay tham số

## Results & Observations

*(Cập nhật sau khi chạy `exp log`)*
