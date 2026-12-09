# Experiment E008: logreg-step4-infold-te

- **Stage**: `fe`
- **Base Pipeline**: `v0.1.0-baseline` (OOF AUC `0.94257`)
- **Owner**: team
- **Git Branch**: `exp/fe/E008-logreg-step4-infold-te`
- **Created**: 2026-12-09T20:49:36+07:00

## Hypothesis

LogReg Step 4: Giữ Step 3 + thêm In-fold Smoothed TE (customer_age, bal_q500, hours_q500)

## Zero-Leakage Checklist

- [ ] Đọc `data_split.csv`, lọc `split == 'dev'` và chạy `.sort_values('id').reset_index(drop=True)`
- [ ] Mọi phép `fit()` (scaler, encoder, target encoding, imputation) nằm bên trong từng fold
- [ ] Không dùng tập `holdout` để chọn feature hay tham số

## Results & Observations

*(Cập nhật sau khi chạy `exp log`)*
