# Experiment E017: ensemble-logit-blend-v1

- **Stage**: `ensemble`
- **Base Pipeline**: `v0.2.0-model-ladder` (OOF AUC `0.94602`)
- **Owner**: team
- **Git Branch**: `exp/ensemble/E017-ensemble-logit-blend-v1`
- **Created**: 2026-12-10T21:31:44+07:00

## Hypothesis

Ensemble Weighted Logit (LGB G1a + XGB Tuned + CAT G1a + LogReg G1d, kiểm chứng Out-of-Block Block A<->B)

## Zero-Leakage Checklist

- [ ] Đọc `data_split.csv`, lọc `split == 'dev'` và chạy `.sort_values('id').reset_index(drop=True)`
- [ ] Mọi phép `fit()` (scaler, encoder, target encoding, imputation) nằm bên trong từng fold
- [ ] Không dùng tập `holdout` để chọn feature hay tham số

## Results & Observations

*(Cập nhật sau khi chạy `exp log`)*
