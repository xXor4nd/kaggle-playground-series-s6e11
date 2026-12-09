# Experiment E007: logreg-step3-splines

- **Stage**: `fe`
- **Base Pipeline**: `v0.1.0-baseline` (OOF AUC `0.94257`)
- **Owner**: team
- **Git Branch**: `exp/fe/E007-logreg-step3-splines`
- **Created**: 2026-12-09T20:38:26+07:00

## Hypothesis

LogReg Step 3: Giữ Step 2 + thêm SplineTransformer 20 knots cho 3 biến liên tục phi tuyến mạnh

## Zero-Leakage Checklist

- [ ] Đọc `data_split.csv`, lọc `split == 'dev'` và chạy `.sort_values('id').reset_index(drop=True)`
- [ ] Mọi phép `fit()` (scaler, encoder, target encoding, imputation) nằm bên trong từng fold
- [ ] Không dùng tập `holdout` để chọn feature hay tham số

## Results & Observations

*(Cập nhật sau khi chạy `exp log`)*
