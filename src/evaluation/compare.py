"""A/B comparison for two aligned OOF probability arrays."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def compare_oof_models(
    dev_df: pd.DataFrame,
    oof_base: Any,
    oof_new: Any,
    feature_cols: list[str] | None = None,
    target_col: str = "is_fraud",
    n_boot: int = 200,
    seed: int = 42,
    top_n: int = 15,
) -> dict[str, Any]:
    """Compare two aligned OOF arrays: Paired Bootstrap, Prediction Diff, Diversity."""
    y = dev_df[target_col].to_numpy(dtype=np.int64)
    p_base = np.asarray(oof_base, dtype=np.float64)
    p_new = np.asarray(oof_new, dtype=np.float64)

    if len(y) != len(p_base) or len(y) != len(p_new):
        raise ValueError("oof_base, oof_new, and dev_df must have the same length.")

    obs_delta_auc = float(roc_auc_score(y, p_new) - roc_auc_score(y, p_base))
    obs_delta_ap = float(average_precision_score(y, p_new) - average_precision_score(y, p_base))

    rng = np.random.default_rng(seed)
    n = len(y)
    boot_d_auc: list[float] = []
    boot_d_ap: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        boot_d_auc.append(float(roc_auc_score(yb, p_new[idx]) - roc_auc_score(yb, p_base[idx])))
        boot_d_ap.append(float(average_precision_score(yb, p_new[idx]) - average_precision_score(yb, p_base[idx])))

    d_auc_arr = np.asarray(boot_d_auc, dtype=np.float64)
    d_ap_arr = np.asarray(boot_d_ap, dtype=np.float64)

    bootstrap = {
        "n_boot": int(len(d_auc_arr)),
        "delta_auc": obs_delta_auc,
        "ci95_auc": (float(np.quantile(d_auc_arr, 0.025)), float(np.quantile(d_auc_arr, 0.975))),
        "p_new_better_auc": float((d_auc_arr > 0).mean()),
        "delta_ap": obs_delta_ap,
        "ci95_ap": (float(np.quantile(d_ap_arr, 0.025)), float(np.quantile(d_ap_arr, 0.975))),
        "p_new_better_ap": float((d_ap_arr > 0).mean()),
    }

    diff = p_new - p_base
    quad_specs = [
        ("y=1, diff>0 (Fraud boosted)", (y == 1) & (diff > 0)),
        ("y=1, diff<0 (Fraud dropped)", (y == 1) & (diff < 0)),
        ("y=0, diff>0 (Legit false alarm+)", (y == 0) & (diff > 0)),
        ("y=0, diff<0 (Legit cleared)", (y == 0) & (diff < 0)),
    ]
    quad_rows = []
    for label, mask in quad_specs:
        cnt = int(mask.sum())
        quad_rows.append(
            {
                "quadrant": label,
                "count": cnt,
                "mean_shift": float(diff[mask].mean()) if cnt > 0 else 0.0,
                "max_abs_shift": float(np.abs(diff[mask]).max()) if cnt > 0 else 0.0,
            }
        )
    diff_summary = pd.DataFrame(quad_rows)

    cols = feature_cols if feature_cols is not None else []
    view_cols = ["id", target_col, *[c for c in cols if c in dev_df.columns]]
    work = dev_df[view_cols].copy()
    work["oof_base"] = p_base
    work["oof_new"] = p_new
    work["diff"] = diff
    fraud_work = work[work[target_col] == 1]
    top_improved_fraud = fraud_work.sort_values("diff", ascending=False).head(top_n).reset_index(drop=True)
    top_regressed_fraud = fraud_work.sort_values("diff", ascending=True).head(top_n).reset_index(drop=True)

    pearson_all = float(np.corrcoef(p_base, p_new)[0, 1]) if np.std(p_base) > 0 and np.std(p_new) > 0 else 0.0
    fraud_mask = y == 1
    pearson_fraud = (
        float(np.corrcoef(p_base[fraud_mask], p_new[fraud_mask])[0, 1])
        if np.std(p_base[fraud_mask]) > 0 and np.std(p_new[fraud_mask]) > 0
        else 0.0
    )
    spearman_fraud = float(pd.Series(p_base[fraud_mask]).corr(pd.Series(p_new[fraud_mask]), method="spearman"))

    top_k = max(1, int(np.floor(n * 0.02)))
    th_base = float(np.partition(p_base, -top_k)[-top_k])
    th_new = float(np.partition(p_new, -top_k)[-top_k])
    fn_base = fraud_mask & (p_base < th_base)
    fn_new = fraud_mask & (p_new < th_new)
    union_fn = int((fn_base | fn_new).sum())
    fn_jaccard = float((fn_base & fn_new).sum() / union_fn) if union_fn > 0 else 1.0

    diversity = {
        "pearson_all": pearson_all,
        "pearson_fraud": pearson_fraud,
        "spearman_fraud": spearman_fraud,
        "fn_jaccard_at_top2pct": fn_jaccard,
        "fn_base_only": int((fn_base & ~fn_new).sum()),
        "fn_new_only": int((~fn_base & fn_new).sum()),
        "fn_both": int((fn_base & fn_new).sum()),
    }

    return {
        "bootstrap": bootstrap,
        "diff_summary": diff_summary,
        "top_improved_fraud": top_improved_fraud,
        "top_regressed_fraud": top_regressed_fraud,
        "diversity": diversity,
    }
