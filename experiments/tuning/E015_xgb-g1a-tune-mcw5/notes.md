# Experiment E015: xgb-g1a-tune-mcw5

- **Stage**: `tuning`
- **Base Pipeline**: `v0.2.0-model-ladder` (OOF AUC `0.94602`)
- **Owner**: team
- **Git Branch**: `exp/tuning/E015-xgb-g1a-tune-mcw5`
- **Created**: 2026-12-10T20:47:33+07:00

## Hypothesis

XGBoost G1a Tuned: Chỉ hạ min_child_weight 50->5 để giải phóng giới hạn Hessian (~3000 -> ~300 dòng/lá ở 1.67% fraud)

## Zero-Leakage Checklist

- [ ] Đọc `data_split.csv`, lọc `split == 'dev'` và chạy `.sort_values('id').reset_index(drop=True)`
- [ ] Mọi phép `fit()` (scaler, encoder, target encoding, imputation) nằm bên trong từng fold
- [ ] Không dùng tập `holdout` để chọn feature hay tham số

## Results & Observations

*(Cập nhật sau khi chạy `exp log`)*
