# Leaderboard & Version Registry — Kaggle Playground Series S6E11 - Credit Card Fraud

> Anchor Baseline: `v0.1.0-baseline` (`logreg_G0`) | Pooled OOF AUC = `0.94257` | AP = `0.48892`

## Quy tắc Gate (Acceptance Rules)

- **Feature Engineering (`fe`) & Tuning (`tuning`)**: `delta_auc >= +0.0005`
- **Ensembling (`ensemble`)**: `delta_auc >= +0.0010`
- **Fold-to-OOF Gap Warning**: `fold_mean_auc - pooled_oof_auc > 0.0020`
- **Holdout Audit Max Gap (Tuần 4)**: `|holdout_auc - pooled_oof_auc| <= 0.0200`

## Kiểu 1 — Toàn bộ Pipeline (`pipelines/releases/`)

| Version | Date | Pooled OOF AUC | Fold Mean AUC | AP | Holdout AUC | Sealed | Experiments | Git Tag | Summary |
| --- | --- | ---: | ---: | ---: | ---: | :---: | --- | --- | --- |
| `v0.1.0-baseline` | 2026-12-03 | 0.94257 | — | 0.48892 | — | true | — | `pipeline-v0.1.0-baseline` | Logistic Regression baseline G0 on 85% dev 5-Fold CV (15% holdout sealed) |

## Kiểu 2 — Các phần thử nghiệm (`experiments/`)

| ID | Stage | Name | Base Pipeline | Status | Pooled OOF AUC | Delta AUC | AP | Branch | Note |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |
| *(chưa có experiment — dùng `python -m src.version_manager exp new ...`)* | — | — | — | — | — | — | — | — | — |
