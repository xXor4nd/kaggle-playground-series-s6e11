# Experiment E012: lgb-step2-full-te

- **Stage**: `fe`
- **Base Pipeline**: `v0.2.0-model-ladder` (OOF AUC `0.94602`)
- **Owner**: team
- **Git Branch**: `exp/fe/E012-lgb-step2-full-te`
- **Created**: 2026-12-10T19:53:40+07:00

## Hypothesis

LGB G1b: Giữ age_te + thêm bal_q500_te, hours_q500_te, n_risk_flags, amount_to_balance

## Zero-Leakage Checklist

- [ ] Đọc `data_split.csv`, lọc `split == 'dev'` và chạy `.sort_values('id').reset_index(drop=True)`
- [ ] Mọi phép `fit()` (scaler, encoder, target encoding, imputation) nằm bên trong từng fold
- [ ] Không dùng tập `holdout` để chọn feature hay tham số

## Results & Observations

*(Cập nhật sau khi chạy `exp log`)*
