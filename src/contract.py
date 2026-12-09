"""Zero-leakage data alignment and OOF evaluation contract for Kaggle S6E11."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


DEFAULT_CONTRACT_PATH = (
    Path(__file__).resolve().parent.parent / "configs" / "project_contract.json"
)


def load_project_contract(contract_path: str | Path | None = None) -> dict[str, Any]:
    """Load the frozen project contract JSON using UTF-8 encoding."""
    path = Path(contract_path) if contract_path is not None else DEFAULT_CONTRACT_PATH
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_and_align_dev_split(train_df: Any, split_df: Any) -> Any:
    """Merge train_df with shared split_df, keep 'dev', and sort strictly by id.

    Enforces deterministic row ordering across all team members so every
    ``oof_*.npy`` array aligns 1-to-1 by transaction ``id``.
    """
    import pandas as pd

    if "transaction_id" in train_df.columns and "id" not in train_df.columns:
        train_df = train_df.rename(columns={"transaction_id": "id"})

    required_train_cols = {"id", "is_fraud"}
    missing_train = required_train_cols - set(train_df.columns)
    if missing_train:
        raise ValueError(f"train_df missing required columns: {sorted(missing_train)}")

    required_split_cols = {"id", "split", "fold"}
    missing_split = required_split_cols - set(split_df.columns)
    if missing_split:
        raise ValueError(f"split_df missing required columns: {sorted(missing_split)}")

    if train_df["id"].duplicated().any():
        raise ValueError("train_df contains duplicate id values.")

    non_test_split = split_df[split_df["split"] != "test"][["id", "split", "fold"]]
    if non_test_split["id"].duplicated().any():
        raise ValueError("split_df contains duplicate non-test id values.")

    merged = pd.merge(train_df, non_test_split, on="id", how="inner", validate="one_to_one")
    dev_df = (
        merged[merged["split"] == "dev"]
        .sort_values("id")
        .reset_index(drop=True)
    )

    if dev_df.empty:
        raise ValueError("Aligned dev_df is empty after filtering split == 'dev'.")
    if not dev_df["id"].is_monotonic_increasing:
        raise AssertionError("dev_df id is not monotonically increasing.")
    if dev_df["fold"].isna().any():
        raise ValueError("dev_df contains missing fold assignments.")

    return dev_df


def evaluate_oof(y_true: Any, oof_preds: Any, folds: Any) -> dict[str, Any]:
    """Compute standardized OOF metrics, KS statistic, review capacity, and deciles."""
    import numpy as np
    from sklearn.metrics import average_precision_score, roc_auc_score

    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(oof_preds, dtype=np.float64)
    f = np.asarray(folds)

    if y.shape != p.shape or y.shape != f.shape:
        raise ValueError(
            f"Shape mismatch: y_true={y.shape}, oof_preds={p.shape}, folds={f.shape}"
        )
    if np.isnan(p).any():
        raise ValueError("oof_preds contains NaN values.")

    unique_folds = sorted(np.unique(f).tolist())
    fold_aucs: dict[str, float] = {}
    for fold_id in unique_folds:
        mask = f == fold_id
        fold_aucs[str(fold_id)] = float(roc_auc_score(y[mask], p[mask]))

    fold_values = list(fold_aucs.values())
    pooled_oof_auc = float(roc_auc_score(y, p))
    fold_mean_auc = float(np.mean(fold_values))
    fold_std_auc = float(np.std(fold_values, ddof=0))
    ap = float(average_precision_score(y, p))

    # Kolmogorov-Smirnov statistic between positive and negative score distributions
    order = np.argsort(p, kind="mergesort")
    y_sorted = y[order]
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Both positive and negative classes must be present in y_true.")
    cdf_pos = np.cumsum(y_sorted == 1) / n_pos
    cdf_neg = np.cumsum(y_sorted == 0) / n_neg
    ks_statistic = float(np.max(np.abs(cdf_neg - cdf_pos)))

    # Review capacity @ Top K%
    desc_idx = np.argsort(-p, kind="mergesort")
    y_desc = y[desc_idx]
    n_total = len(y)
    base_rate = n_pos / n_total

    review_capacity: list[dict[str, Any]] = []
    for k_pct in (1, 2, 5, 10):
        top_n = max(1, int(np.floor(n_total * (k_pct / 100.0))))
        tp_top = int(y_desc[:top_n].sum())
        precision_at_k = tp_top / top_n
        recall_at_k = tp_top / n_pos
        lift = precision_at_k / base_rate if base_rate > 0 else 0.0
        review_capacity.append(
            {
                "top_pct": k_pct,
                "count": top_n,
                "fraud_caught": tp_top,
                "recall": float(recall_at_k),
                "precision": float(precision_at_k),
                "lift": float(lift),
            }
        )

    # 10 Risk Deciles (1 = lowest predicted risk, 10 = highest predicted risk)
    asc_idx = np.argsort(p, kind="mergesort")
    decile_splits = np.array_split(asc_idx, 10)
    risk_deciles: list[dict[str, Any]] = []
    for decile_num, idx_slice in enumerate(decile_splits, start=1):
        dec_y = y[idx_slice]
        dec_count = int(len(dec_y))
        dec_fraud = int(dec_y.sum())
        risk_deciles.append(
            {
                "decile": decile_num,
                "count": dec_count,
                "fraud_count": dec_fraud,
                "fraud_rate": float(dec_fraud / dec_count) if dec_count > 0 else 0.0,
                "share_of_total_fraud": float(dec_fraud / n_pos),
            }
        )

    return {
        "pooled_oof_auc": pooled_oof_auc,
        "fold_mean_auc": fold_mean_auc,
        "fold_std_auc": fold_std_auc,
        "fold_aucs": fold_aucs,
        "average_precision": ap,
        "ks_statistic": ks_statistic,
        "review_capacity": review_capacity,
        "risk_deciles": risk_deciles,
    }

