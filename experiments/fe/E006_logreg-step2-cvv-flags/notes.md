# Experiment E006: logreg-step2-cvv-flags

- **Stage**: `fe`
- **Base Pipeline**: `v0.1.0-baseline` (OOF AUC `0.94257`)
- **Owner**: team
- **Git Branch**: `exp/fe/E006-logreg-step2-cvv-flags`
- **Created**: 2026-12-09T20:23:28+07:00

## Hypothesis

LogReg Step 2: Giữ Step 1 + chuyển cvv_retry_count sang One-Hot + thêm 4 cờ ngưỡng phi tuyến

## Zero-Leakage Checklist

- [ ] Đọc `data_split.csv`, lọc `split == 'dev'` và chạy `.sort_values('id').reset_index(drop=True)`
- [ ] Mọi phép `fit()` (scaler, encoder, target encoding, imputation) nằm bên trong từng fold
- [ ] Không dùng tập `holdout` để chọn feature hay tham số

## Results & Observations

*(Cập nhật sau khi chạy `exp log`)*
