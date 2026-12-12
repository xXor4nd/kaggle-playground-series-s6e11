"""Post-prediction error inspection, slice diagnostics, residuals, and error trees."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import OrdinalEncoder
from sklearn.tree import DecisionTreeClassifier, export_text


def _compare_numeric_profiles(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    numeric_cols: list[str],
    label_a: str,
    label_b: str,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for col in numeric_cols:
        s_a = df_a[col].dropna()
        s_b = df_b[col].dropna()
        if s_a.empty or s_b.empty:
            continue
        med_a = float(s_a.median())
        med_b = float(s_b.median())
        mean_a = float(s_a.mean())
        mean_b = float(s_b.mean())
        pooled_std = float(np.sqrt((s_a.var(ddof=0) + s_b.var(ddof=0)) / 2.0))
        std_diff = (mean_a - mean_b) / pooled_std if pooled_std > 1e-12 else 0.0
        rows.append(
            {
                "feature": col,
                f"{label_a}_median": med_a,
                f"{label_b}_median": med_b,
                f"{label_a}_mean": mean_a,
                f"{label_b}_mean": mean_b,
                "std_diff": std_diff,
                "abs_std_diff": abs(std_diff),
            }
        )
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values("abs_std_diff", ascending=False).drop(columns=["abs_std_diff"])
    return out.reset_index(drop=True)


def inspect_worst_errors(
    dev_df: pd.DataFrame,
    oof_preds: Any,
    feature_cols: list[str],
    target_col: str = "is_fraud",
    top_n: int = 20,
    fn_thresh: float = 0.1,
    fp_thresh: float = 0.5,
) -> dict[str, pd.DataFrame]:
    """Return worst FN/FP transactions and FN-vs-TP / FP-vs-TN feature profiles."""
    p = np.asarray(oof_preds, dtype=np.float64)
    work = dev_df[["id", target_col, *feature_cols]].copy()
    work["oof_pred"] = p

    pos = work[work[target_col] == 1]
    neg = work[work[target_col] == 0]

    top_fn = pos.sort_values("oof_pred", ascending=True).head(top_n).reset_index(drop=True)
    top_fp = neg.sort_values("oof_pred", ascending=False).head(top_n).reset_index(drop=True)

    numeric_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(work[c])]

    fn_mask = pos["oof_pred"] < fn_thresh
    if fn_mask.sum() < 5 or (~fn_mask).sum() < 5:
        q20 = float(pos["oof_pred"].quantile(0.20))
        fn_mask = pos["oof_pred"] <= q20
    fn_vs_tp = _compare_numeric_profiles(
        pos[fn_mask], pos[~fn_mask], numeric_cols, "FN", "TP"
    )

    fp_mask = neg["oof_pred"] >= fp_thresh
    if fp_mask.sum() < 5 or (~fp_mask).sum() < 5:
        q99 = float(neg["oof_pred"].quantile(0.99))
        fp_mask = neg["oof_pred"] >= q99
    fp_vs_tn = _compare_numeric_profiles(
        neg[fp_mask], neg[~fp_mask], numeric_cols, "FP", "TN"
    )

    return {
        "top_fn": top_fn,
        "top_fp": top_fp,
        "fn_vs_tp_profile": fn_vs_tp,
        "fp_vs_tn_profile": fp_vs_tn,
    }


def evaluate_subgroups(
    dev_df: pd.DataFrame,
    oof_preds: Any,
    slice_cols: list[str] | None = None,
    target_col: str = "is_fraud",
    top_k_pct: float = 2.0,
    min_positives: int = 20,
) -> pd.DataFrame:
    """Evaluate AUC, AP, and Recall@TopK across data slices to surface blind spots."""
    if slice_cols is None:
        slice_cols = [
            "channel",
            "merchant_category",
            "device_type",
            "is_foreign_transaction",
            "is_ai_generated_scam_attempt",
            "customer_age",
            "amount_usd",
        ]
    slice_cols = [c for c in slice_cols if c in dev_df.columns]

    y_all = dev_df[target_col].to_numpy(dtype=np.int64)
    p_all = np.asarray(oof_preds, dtype=np.float64)
    top_n_global = max(1, int(np.floor(len(y_all) * (top_k_pct / 100.0))))
    global_thresh = float(np.partition(p_all, -top_n_global)[-top_n_global])

    records: list[dict[str, Any]] = []
    for col in slice_cols:
        series = dev_df[col]
        if pd.api.types.is_numeric_dtype(series) and series.nunique(dropna=True) > 12:
            groups = pd.qcut(series, q=5, duplicates="drop").astype(str)
        else:
            groups = series.astype(str)

        tmp = pd.DataFrame(
            {
                "slice_val": groups,
                "y": y_all,
                "p": p_all,
                "flagged": (p_all >= global_thresh).astype(np.int64),
            }
        )
        for val, grp in tmp.groupby("slice_val", observed=True):
            n_rows = len(grp)
            n_fraud = int(grp["y"].sum())
            if n_fraud < min_positives or n_fraud == n_rows:
                continue
            y_g = grp["y"].to_numpy()
            p_g = grp["p"].to_numpy()
            records.append(
                {
                    "feature": col,
                    "slice": str(val),
                    "n_rows": n_rows,
                    "n_fraud": n_fraud,
                    "fraud_rate": float(n_fraud / n_rows),
                    "auc": float(roc_auc_score(y_g, p_g)),
                    "ap": float(average_precision_score(y_g, p_g)),
                    f"recall_at_top{top_k_pct:g}pct": float(grp.loc[grp["y"] == 1, "flagged"].mean()),
                }
            )

    out = pd.DataFrame(records)
    if not out.empty:
        out = out.sort_values("auc", ascending=True).reset_index(drop=True)
    return out


def analyze_feature_residuals(
    dev_df: pd.DataFrame,
    oof_preds: Any,
    feature_cols: list[str],
    target_col: str = "is_fraud",
    n_bins: int = 10,
    min_count: int = 100,
    z_thresh: float = 2.0,
) -> pd.DataFrame:
    """Compute per-bin residual (y - p) and z-score to detect systematic bias."""
    y = dev_df[target_col].to_numpy(dtype=np.float64)
    p = np.asarray(oof_preds, dtype=np.float64)
    residual = y - p

    rows: list[dict[str, Any]] = []
    for col in feature_cols:
        if col not in dev_df.columns:
            continue
        series = dev_df[col]
        if pd.api.types.is_numeric_dtype(series) and series.nunique(dropna=True) > 20:
            bins = pd.qcut(series, q=n_bins, duplicates="drop").astype(str)
        else:
            bins = series.astype(str)

        tmp = pd.DataFrame({"bin": bins, "y": y, "p": p, "res": residual})
        agg = tmp.groupby("bin", observed=True).agg(
            n=("res", "size"),
            actual_rate=("y", "mean"),
            pred_rate=("p", "mean"),
            mean_residual=("res", "mean"),
        )
        for bin_val, r in agg.iterrows():
            n = int(r["n"])
            if n < min_count:
                continue
            pred_r = float(r["pred_rate"])
            se = float(np.sqrt(max(pred_r * (1.0 - pred_r), 1e-9) / n))
            z = float(r["mean_residual"]) / se
            if abs(z) < z_thresh:
                continue
            direction = "under-predict" if z > 0 else "over-predict"
            rows.append(
                {
                    "feature": col,
                    "bin": str(bin_val),
                    "n": n,
                    "actual_rate": float(r["actual_rate"]),
                    "pred_rate": pred_r,
                    "mean_residual": float(r["mean_residual"]),
                    "z_score": z,
                    "direction": direction,
                }
            )

    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.reindex(out["z_score"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    return out


def fit_surrogate_error_tree(
    dev_df: pd.DataFrame,
    oof_preds: Any,
    feature_cols: list[str],
    target_col: str = "is_fraud",
    error_type: str = "fn",
    max_depth: int = 3,
    min_samples_leaf: int = 50,
) -> dict[str, Any]:
    """Fit a shallow decision tree on FN or FP errors to surface interaction rules."""
    if error_type not in ("fn", "fp"):
        raise ValueError(f"error_type must be 'fn' or 'fp', got '{error_type}'.")

    y = dev_df[target_col].to_numpy(dtype=np.int64)
    p = np.asarray(oof_preds, dtype=np.float64)

    if error_type == "fn":
        sub_mask = y == 1
        sub_p = p[sub_mask]
        thresh = min(0.20, float(np.quantile(sub_p, 0.25))) if len(sub_p) > 0 else 0.20
        err_target = (sub_p <= thresh).astype(np.int64)
        if len(np.unique(err_target)) < 2 and len(sub_p) >= 2:
            err_target = (sub_p <= float(np.median(sub_p))).astype(np.int64)
    else:
        sub_mask = y == 0
        sub_p = p[sub_mask]
        thresh = float(np.quantile(sub_p, 0.98)) if len(sub_p) > 0 else 0.50
        err_target = (sub_p >= thresh).astype(np.int64)
        if len(np.unique(err_target)) < 2 and len(sub_p) >= 2:
            err_target = (sub_p >= float(np.median(sub_p))).astype(np.int64)

    X_sub = dev_df.loc[sub_mask, feature_cols].copy()
    num_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(X_sub[c])]
    cat_cols = [c for c in feature_cols if c not in num_cols]

    if num_cols:
        num_imp = SimpleImputer(strategy="median")
        X_sub[num_cols] = num_imp.fit_transform(X_sub[num_cols])
    if cat_cols:
        cat_enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        X_sub[cat_cols] = cat_enc.fit_transform(X_sub[cat_cols].astype(str))

    eff_leaf = max(1, min(min_samples_leaf, max(1, len(X_sub) // 10)))
    tree = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_leaf=eff_leaf,
        random_state=42,
    )
    tree.fit(X_sub, err_target)

    base_rate = float(err_target.mean()) if len(err_target) > 0 else 0.0
    rules_text = export_text(tree, feature_names=feature_cols, decimals=3)

    leaf_ids = tree.apply(X_sub)
    leaf_rows: list[dict[str, Any]] = []
    for lid in np.unique(leaf_ids):
        mask_l = leaf_ids == lid
        n_l = int(mask_l.sum())
        err_rate_l = float(err_target[mask_l].mean())
        lift_l = err_rate_l / base_rate if base_rate > 0 else 0.0
        leaf_rows.append(
            {
                "leaf_id": int(lid),
                "n_samples": n_l,
                "n_errors": int(err_target[mask_l].sum()),
                "error_rate": err_rate_l,
                "lift_vs_base": lift_l,
            }
        )
    leaf_summary = pd.DataFrame(leaf_rows).sort_values(
        "error_rate", ascending=False
    ).reset_index(drop=True)

    importances = pd.DataFrame(
        {"feature": feature_cols, "importance": tree.feature_importances_}
    ).sort_values("importance", ascending=False).reset_index(drop=True)

    return {
        "error_type": error_type,
        "threshold_used": float(thresh),
        "n_subset": int(len(X_sub)),
        "base_error_rate": base_rate,
        "rules_text": rules_text,
        "leaf_summary": leaf_summary,
        "feature_importances": importances,
    }
