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
| `v0.2.0-model-ladder` | 2026-12-03 | 0.94602 | 0.94605 | 0.50225 | — | true | E001;E002;E003;E004 | `pipeline-v0.2.0-model-ladder` | Hoàn thành Model Ladder G0 (6 models trên 85% dev); LightGBM dẫn đầu AUC 0.94602 / KS 0.7476, CatBoost dẫn đầu AP 0.50651 |

## Kiểu 2 — Các phần thử nghiệm (`experiments/`)

| ID | Stage | Name | Base Pipeline | Status | Pooled OOF AUC | Delta AUC | AP | Branch | Note |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |
| `E001` | `model_ladder` | rf-g0 | `v0.1.0-baseline` | **logged** | 0.93234 | -0.01023 | 0.46146 | `exp/model_ladder/E001-rf-g0` | Thua LogReg (0.94210) -0.00976 AUC; KS=0.7115; Decile 10=78.98% |
| `E002` | `model_ladder` | lgb-g0 | `v0.1.0-baseline` | **logged** | 0.94602 | +0.00345 | 0.50225 | `exp/model_ladder/E002-lgb-g0` | Vượt LogReg +0.00345 AUC & +0.01333 AP; KS=0.7476; chạy CPU 139.3s |
| `E003` | `model_ladder` | xgb-g0 | `v0.1.0-baseline` | **logged** | 0.94423 | +0.00166 | 0.49402 | `exp/model_ladder/E003-xgb-g0` | Vượt LogReg +0.00166 AUC & +0.00510 AP; chạy CPU 208.9s |
| `E004` | `model_ladder` | cat-g0 | `v0.1.0-baseline` | **logged** | 0.94579 | +0.00322 | 0.50651 | `exp/model_ladder/E004-cat-g0` | AP cao nhất (0.50651) & Top 1% Recall 38.78%; chạy CPU 3329.8s (lần sau bật GPU T4) |
| `E005` | `fe` | logreg-step1-log1p | `v0.1.0-baseline` | **logged** | 0.94247 | -0.00010 | 0.48949 | `exp/fe/E005-logreg-step1-log1p` | vs LogReg G0 (0.94210 / 0.48738): +0.00037 AUC, +0.00211 AP, KS 0.7372, 43.9s |
| `E006` | `fe` | logreg-step2-cvv-flags | `v0.1.0-baseline` | **logged** | 0.94291 | +0.00034 | 0.49047 | `exp/fe/E006-logreg-step2-cvv-flags` | vs G0: +0.00081 AUC, +0.00309 AP | vs Step 1: +0.00044 AUC, +0.00098 AP (38.0s) |
| `E007` | `fe` | logreg-step3-splines | `v0.1.0-baseline` | **logged** | 0.94440 | +0.00183 | 0.49854 | `exp/fe/E007-logreg-step3-splines` | vs G0: +0.00230 AUC, +0.01116 AP | vs Step 2: +0.00149 AUC, +0.00807 AP (vuot XGBoost G0 0.94423, 66.8s) |
| `E008` | `fe` | logreg-step4-infold-te | `v0.1.0-baseline` | **logged** | 0.94522 | +0.00265 | 0.50046 | `exp/fe/E008-logreg-step4-infold-te` | vs G0: +0.00312 AUC, +0.01308 AP | vs Step 3: +0.00082 AUC (AP vuot 0.50, Decile 10 = 82.49%, 79.8s) |
