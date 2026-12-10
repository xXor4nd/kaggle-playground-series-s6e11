# Experiment E014: cat-g1a-age-te

- **Stage**: `fe`
- **Base Pipeline**: `v0.2.0-model-ladder` (OOF AUC `0.94602`)
- **Owner**: team
- **Git Branch**: `exp/fe/E014-cat-g1a-age-te`
- **Created**: 2026-12-10T20:28:21+07:00

## Hypothesis

CatBoost G1a (GPU): Chỉ thêm 1 biến age_te (In-fold TE theo từng customer_age), giữ nguyên tham số G0

## Zero-Leakage Checklist

- [ ] Đọc `data_split.csv`, lọc `split == 'dev'` và chạy `.sort_values('id').reset_index(drop=True)`
- [ ] Mọi phép `fit()` (scaler, encoder, target encoding, imputation) nằm bên trong từng fold
- [ ] Không dùng tập `holdout` để chọn feature hay tham số

## Results & Observations

*(Cập nhật sau khi chạy `exp log`)*
