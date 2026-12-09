## Phát hành Toàn bộ Pipeline (Kiểu 1 — Full Pipeline Release)

- **Version**: `vX.Y.Z-<label>` (ví dụ: `v0.2.0-gbdt-ladder`, `v0.3.0-fe-v1`, `v1.0.0-final-holdout`)
- **Danh sách Experiment (`accepted`) được gộp vào**: `E..., E...`

## Checklist Release

- [ ] Chỉ gộp các phần thử nghiệm có trạng thái `accepted` (hoặc `logged` đối với `eda`/`model_ladder`)
- [ ] Đã chạy end-to-end lại toàn bộ pipeline mới trên 5-Fold Stratified CV (`dev_df` sorted by `id`)
- [ ] Đã chạy `python -m src.version_manager pipeline release ... --commit --tag`
- [ ] Đã cập nhật `registry/pipelines.csv` và `registry/LEADERBOARD.md`
- [ ] Nếu là Tuần 1–3: `holdout_sealed` vẫn là `true` (chưa mở holdout)
- [ ] Nếu là Tuần 4 (`v1.0.0`): đã kiểm tra `|holdout_auc - pooled_oof_auc| <= 0.02`
- [ ] Đã chạy `python -m src.version_manager validate` thành công

