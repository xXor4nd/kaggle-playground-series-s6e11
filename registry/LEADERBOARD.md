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
| `v1.0.0-final-holdout` | 2026-12-10 | 0.94763 | 0.94765 | 0.51233 | 0.94719 | false | E008;E011;E014;E015;E017 | `pipeline-v1.0.0-final-holdout` | Final Weighted Logit Ensemble (LGB G1a + XGB Tuned + CAT G1a + LogReg G1d): OOF 0.94763, Sealed 15% Holdout 0.94719 (gap -0.00044 PASS, AP 0.52451), Kaggle Public 0.94750 / Private 0.94390 |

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
| `E009` | `fe` | rf-step1-drop-ohe-noise | `v0.1.0-baseline` | **logged** | 0.93376 | -0.00881 | 0.46165 | `exp/fe/E009-rf-step1-drop-ohe-noise` | vs RF G0 (0.93234 / 0.46146): +0.00142 AUC, +0.00019 AP, KS 0.7159, Max prob 0.7965->0.8618 (571.4s) |
| `E010` | `fe` | rf-step2-flags-infold-te | `v0.1.0-baseline` | **logged** | 0.93388 | -0.00869 | 0.46680 | `exp/fe/E010-rf-step2-flags-infold-te` | vs RF G0: +0.00154 AUC, +0.00534 AP | vs Step 1: +0.00012 AUC, +0.00515 AP (std 0.00274->0.00245, 610.6s) |
| `E011` | `fe` | lgb-step1-age-te | `v0.2.0-model-ladder` | **accepted** | 0.94664 | +0.00062 | 0.50465 | `exp/fe/E011-lgb-step1-age-te` | ACCEPTED vs v0.2.0 (0.94602): +0.00062 AUC, +0.00240 AP, std 0.00177->0.00153, Decile 10=82.82% (122.8s) |
| `E012` | `fe` | lgb-step2-full-te | `v0.2.0-model-ladder` | **rejected** | 0.94616 | +0.00014 | 0.49969 | `exp/fe/E012-lgb-step2-full-te` | REJECTED vs G0 (+0.00014) & thua G1a (0.94664): 500-bin TE gay target leakage noi bo trong X_tr khien cay bam nhieu, tut AP 0.50465->0.49969 |
| `E013` | `fe` | xgb-g1a-age-te | `v0.2.0-model-ladder` | **logged** | 0.94504 | -0.00098 | 0.49716 | `exp/fe/E013-xgb-g1a-age-te` | vs XGB G0 (0.94423 / 0.49402): +0.00081 AUC, +0.00314 AP, KS 0.7431, std 0.00224->0.00199 (180.8s) |
| `E014` | `fe` | cat-g1a-age-te | `v0.2.0-model-ladder` | **logged** | 0.94644 | +0.00042 | 0.50742 | `exp/fe/E014-cat-g1a-age-te` | vs CatBoost G0 GPU (0.94577 / 0.50479): +0.00067 AUC, +0.00263 AP | AP #1 toan du an (0.50742) & Top 1% 38.87%, std 0.00200->0.00173, 235.8s GPU |
| `E015` | `tuning` | xgb-g1a-tune-mcw5 | `v0.2.0-model-ladder` | **accepted** | 0.94659 | +0.00057 | 0.50292 | `exp/tuning/E015-xgb-g1a-tune-mcw5` | ACCEPTED vs v0.2.0 (+0.00057) & vs XGB G1a (+0.00155 AUC, +0.00576 AP): std thap nhat toan du an (0.00143), Decile 1 = 0/59497 fraud, Top 5% = 71.54%, 197.0s CPU |
| `E016` | `tuning` | rf-step3-tune-structure | `v0.2.0-model-ladder` | **logged** | 0.93541 | -0.01061 | 0.46627 | `exp/tuning/E016-rf-step3-tune-structure` | vs RF G0 (0.93234 / 0.46146): +0.00307 AUC, +0.00481 AP | vs RF Step 2 (0.93388): +0.00153 AUC, Max prob 0.7965->0.9756, Decile 10=79.59%, 1050.4s CPU |
| `E017` | `ensemble` | ensemble-logit-blend-v1 | `v0.2.0-model-ladder` | **accepted** | 0.94763 | +0.00161 | 0.51233 | `exp/ensemble/E017-ensemble-logit-blend-v1` | ACCEPTED: +0.00100 AUC vs Best Single LGB_G1a (0.94664), +0.00491 AP vs CAT_G1a (0.50742), KS=0.7504, Decile 10=83.18%, Weights: LGB 0.256 + XGB 0.217 + CAT 0.221 + LogReg 0.306 (RF=0.000) |
