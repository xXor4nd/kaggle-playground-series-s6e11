# Experiment E016: rf-step3-tune-structure

- **Stage**: `tuning`
- **Base Pipeline**: `v0.2.0-model-ladder` (OOF AUC `0.94602`)
- **Owner**: team
- **Git Branch**: `exp/tuning/E016-rf-step3-tune-structure`
- **Created**: 2026-12-10T21:08:02+07:00

## Hypothesis

RF Step 3 Tuned: Giữ nguyên FE Step 2, chỉnh max_features=0.35, max_depth=16, min_samples_leaf=5 để giảm pha loãng cột và co cụm xác suất

## Zero-Leakage Checklist

- [ ] Đọc `data_split.csv`, lọc `split == 'dev'` và chạy `.sort_values('id').reset_index(drop=True)`
- [ ] Mọi phép `fit()` (scaler, encoder, target encoding, imputation) nằm bên trong từng fold
- [ ] Không dùng tập `holdout` để chọn feature hay tham số

## Results & Observations

*(Cập nhật sau khi chạy `exp log`)*
