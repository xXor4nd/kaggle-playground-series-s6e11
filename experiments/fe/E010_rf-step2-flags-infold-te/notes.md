# Experiment E010: rf-step2-flags-infold-te

- **Stage**: `fe`
- **Base Pipeline**: `v0.1.0-baseline` (OOF AUC `0.94257`)
- **Owner**: team
- **Git Branch**: `exp/fe/E010-rf-step2-flags-infold-te`
- **Created**: 2026-12-10T19:35:58+07:00

## Hypothesis

RF Step 2: Giữ Step 1 + thêm n_risk_flags, 4 cờ/tỉ lệ và 3 biến In-fold TE

## Zero-Leakage Checklist

- [ ] Đọc `data_split.csv`, lọc `split == 'dev'` và chạy `.sort_values('id').reset_index(drop=True)`
- [ ] Mọi phép `fit()` (scaler, encoder, target encoding, imputation) nằm bên trong từng fold
- [ ] Không dùng tập `holdout` để chọn feature hay tham số

## Results & Observations

*(Cập nhật sau khi chạy `exp log`)*
