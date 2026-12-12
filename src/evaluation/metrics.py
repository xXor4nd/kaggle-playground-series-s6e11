"""Data loading, calibration, cost-sensitive analysis, and summary tables."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.contract import (
    evaluate_oof,
    load_and_align_dev_split,
    load_project_contract,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def resolve_data_dir(project_root: Path | None = None) -> Path:
    """Resolve competition data directory across local workspace and Kaggle."""
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    candidates = [
        root / "data",
        Path("/kaggle/input/playground-series-s6e11"),
        Path("/kaggle/input/competitions/playground-series-s6e11"),
    ]
    for path in candidates:
        if (path / "train.csv").exists():
            return path
    raise FileNotFoundError(
        "Could not find train.csv in local data/ or /kaggle/input/."
    )


def get_feature_columns(contract: dict[str, Any]) -> list[str]:
    """Return ordered list of all raw contract features."""
    cols: list[str] = []
    for group_cols in contract["features"].values():
        cols.extend(group_cols)
    return cols


def load_aligned_dev(
    data_dir: Path | None = None,
    split_path: Path | None = None,
    project_root: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load train.csv + data_split.csv, filter dev, and sort strictly by id."""
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    contract = load_project_contract(root / "configs" / "project_contract.json")
    resolved_dir = Path(data_dir) if data_dir is not None else resolve_data_dir(root)

    if split_path is not None:
        resolved_split = Path(split_path)
    elif (resolved_dir / "data_split.csv").exists():
        resolved_split = resolved_dir / "data_split.csv"
    else:
        resolved_split = root / contract["validation"]["split_file"]

    if not resolved_split.exists():
        raise FileNotFoundError(f"Could not find data_split.csv at {resolved_split}")

    train_df = pd.read_csv(resolved_dir / "train.csv")
    split_df = pd.read_csv(resolved_split)
    dev_df = load_and_align_dev_split(train_df, split_df)
    return dev_df, contract


def run_quick_logreg_baseline(
    dev_df: pd.DataFrame,
    contract: dict[str, Any],
    save_oof_path: Path | None = None,
) -> dict[str, Any]:
    """Run zero-leakage 5-fold LogisticRegression G0 baseline on dev_df."""
    features = contract["features"]
    numeric_cols = features["NUMERIC_CONT"] + features["NUMERIC_COUNT"]
    cat_cols = features["CATEGORICAL"] + features["CYCLIC_CODES"]
    binary_cols = features["BINARY_FLAGS"]
    all_cols = numeric_cols + cat_cols + binary_cols

    target_col = contract["target"]
    y = dev_df[target_col].to_numpy(dtype=np.int64)
    folds = dev_df["fold"].to_numpy()
    X = dev_df[all_cols]

    oof_preds = np.zeros(len(dev_df), dtype=np.float64)
    train_aucs: list[float] = []
    val_aucs: list[float] = []

    for fold_id in sorted(np.unique(folds).tolist()):
        tr_idx = folds != fold_id
        va_idx = folds == fold_id

        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "num",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="median")),
                            ("scaler", StandardScaler()),
                        ]
                    ),
                    numeric_cols,
                ),
                (
                    "cat",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="most_frequent")),
                            (
                                "ohe",
                                OneHotEncoder(
                                    handle_unknown="ignore", sparse_output=True
                                ),
                            ),
                        ]
                    ),
                    cat_cols,
                ),
                ("bin", "passthrough", binary_cols),
            ],
            remainder="drop",
        )
        clf = Pipeline(
            [
                ("prep", preprocessor),
                ("model", LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs")),
            ]
        )
        clf.fit(X.iloc[tr_idx], y[tr_idx])

        tr_pred = clf.predict_proba(X.iloc[tr_idx])[:, 1]
        va_pred = clf.predict_proba(X.iloc[va_idx])[:, 1]
        oof_preds[va_idx] = va_pred
        train_aucs.append(float(roc_auc_score(y[tr_idx], tr_pred)))
        val_aucs.append(float(roc_auc_score(y[va_idx], va_pred)))

    if save_oof_path is not None:
        out = Path(save_oof_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.save(out, oof_preds)

    return {
        "oof_preds": oof_preds,
        "train_aucs": train_aucs,
        "val_aucs": val_aucs,
    }


def compute_calibration_metrics(
    y_true: Any, oof_preds: Any, n_bins: int = 10
) -> dict[str, float]:
    """Compute Brier score and Expected Calibration Error (ECE)."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.clip(np.asarray(oof_preds, dtype=np.float64), 0.0, 1.0)
    brier = float(brier_score_loss(y, p))

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.clip(np.digitize(p, edges[1:-1], right=False), 0, n_bins - 1)
    n_total = len(y)
    ece = 0.0
    for b in range(n_bins):
        mask = bin_ids == b
        count = int(mask.sum())
        if count > 0:
            ece += (count / n_total) * abs(float(y[mask].mean()) - float(p[mask].mean()))

    return {"brier_score": brier, "ece": float(ece)}


def _evaluate_cost_mode(
    thresholds: np.ndarray,
    k_counts: np.ndarray,
    cum_tp: np.ndarray,
    cum_fp: np.ndarray,
    total_pos: int,
    total_neg: int,
    fp_cost: float,
    fn_cost: float | None = None,
    cum_tp_amt: np.ndarray | None = None,
    total_pos_amt: float | None = None,
) -> dict[str, Any]:
    """Vectorized cost computation across sorted prefix counts k_counts."""
    tp = np.where(k_counts > 0, cum_tp[np.maximum(k_counts - 1, 0)], 0)
    fp = np.where(k_counts > 0, cum_fp[np.maximum(k_counts - 1, 0)], 0)
    fn = total_pos - tp
    tn = total_neg - fp

    if cum_tp_amt is not None and total_pos_amt is not None:
        tp_amt = np.where(k_counts > 0, cum_tp_amt[np.maximum(k_counts - 1, 0)], 0.0)
        fn_amt = total_pos_amt - tp_amt
        costs = fn_amt + fp * fp_cost
        no_model_cost = float(total_pos_amt)
    else:
        assert fn_cost is not None
        costs = fn * fn_cost + fp * fp_cost
        no_model_cost = float(total_pos * fn_cost)

    best_idx = int(np.argmin(costs))
    min_cost = float(costs[best_idx])
    savings = no_model_cost - min_cost
    savings_pct = (savings / no_model_cost * 100.0) if no_model_cost > 0 else 0.0

    return {
        "best_threshold": float(thresholds[best_idx]),
        "min_cost": min_cost,
        "no_model_cost": no_model_cost,
        "savings": float(savings),
        "savings_pct": float(savings_pct),
        "tp": int(tp[best_idx]),
        "fp": int(fp[best_idx]),
        "fn": int(fn[best_idx]),
        "tn": int(tn[best_idx]),
        "thresholds": thresholds,
        "costs": costs,
    }


def compute_cost_curve(
    y_true: Any,
    oof_preds: Any,
    amounts: Any = None,
    fn_cost: float = 500.0,
    fp_cost: float = 5.0,
    n_thresholds: int = 200,
) -> dict[str, Any]:
    """Compute vectorized fixed-cost and optional amount-weighted cost curves."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(oof_preds, dtype=np.float64)

    order = np.argsort(-p, kind="mergesort")
    p_desc = p[order]
    y_s = y[order]

    cum_tp = np.cumsum(y_s)
    cum_fp = np.cumsum(1 - y_s)
    total_pos = int(y_s.sum())
    total_neg = len(y_s) - total_pos

    thresholds = np.linspace(0.005, 0.995, n_thresholds)
    k_counts = np.searchsorted(-p_desc, -thresholds, side="right")

    result: dict[str, Any] = {
        "fixed": _evaluate_cost_mode(
            thresholds=thresholds,
            k_counts=k_counts,
            cum_tp=cum_tp,
            cum_fp=cum_fp,
            total_pos=total_pos,
            total_neg=total_neg,
            fp_cost=fp_cost,
            fn_cost=fn_cost,
        )
    }

    if amounts is not None:
        amt = np.asarray(amounts, dtype=np.float64)
        amt_s = amt[order]
        cum_tp_amt = np.cumsum(y_s * amt_s)
        total_pos_amt = float((y_s * amt_s).sum())
        result["amount_weighted"] = _evaluate_cost_mode(
            thresholds=thresholds,
            k_counts=k_counts,
            cum_tp=cum_tp,
            cum_fp=cum_fp,
            total_pos=total_pos,
            total_neg=total_neg,
            fp_cost=fp_cost,
            cum_tp_amt=cum_tp_amt,
            total_pos_amt=total_pos_amt,
        )

    return result


def build_summary_report(
    dev_df: pd.DataFrame,
    oof_preds: Any,
    contract: dict[str, Any],
    train_aucs: list[float] | None = None,
    fn_cost: float = 500.0,
    fp_cost: float = 5.0,
) -> dict[str, Any]:
    """Build complete summary metrics, calibration, cost curves, and warnings."""
    target_col = contract["target"]
    y = dev_df[target_col].to_numpy(dtype=np.int64)
    p = np.asarray(oof_preds, dtype=np.float64)
    folds = dev_df["fold"].to_numpy()
    amounts = dev_df["amount_usd"].to_numpy(dtype=np.float64) if "amount_usd" in dev_df.columns else None

    base_eval = evaluate_oof(y, p, folds)
    cal = compute_calibration_metrics(y, p)
    cost = compute_cost_curve(y, p, amounts=amounts, fn_cost=fn_cost, fp_cost=fp_cost)

    fold_oof_gap = base_eval["fold_mean_auc"] - base_eval["pooled_oof_auc"]
    train_mean_auc: float | None = float(np.mean(train_aucs)) if train_aucs else None
    train_oof_gap: float | None = (
        train_mean_auc - base_eval["pooled_oof_auc"] if train_mean_auc is not None else None
    )

    warnings: list[str] = []
    gates = contract["acceptance_gates"]
    anchor = contract["baseline_anchor"]

    if fold_oof_gap > float(gates["fold_oof_gap_warn"]):
        warnings.append(
            f"Fold-to-OOF gap = {fold_oof_gap:+.5f} > {gates['fold_oof_gap_warn']:.4f} "
            "(probability scale mismatch across folds)."
        )
    if base_eval["average_precision"] < float(anchor["average_precision"]):
        warnings.append(
            f"Average Precision ({base_eval['average_precision']:.5f}) < baseline anchor "
            f"({anchor['average_precision']:.5f})."
        )
    if train_oof_gap is not None and train_oof_gap > 0.02:
        warnings.append(
            f"Train-OOF AUC gap = {train_oof_gap:+.5f} (> 0.02, check overfitting)."
        )

    decile_rates = [d["fraud_rate"] for d in base_eval["risk_deciles"]]
    non_monotonic = [
        (i + 1, i + 2)
        for i in range(len(decile_rates) - 1)
        if decile_rates[i + 1] + 1e-12 < decile_rates[i]
    ]
    if non_monotonic:
        warnings.append(
            f"Risk Deciles non-monotonic at transitions: {non_monotonic}."
        )

    return {
        **base_eval,
        "calibration": cal,
        "cost_analysis": cost,
        "fold_oof_gap": float(fold_oof_gap),
        "train_mean_auc": train_mean_auc,
        "train_oof_gap": train_oof_gap,
        "deciles_monotonic": len(non_monotonic) == 0,
        "non_monotonic_pairs": non_monotonic,
        "warnings": warnings,
    }


def format_summary_tables(
    report: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Format report dict into 3 clean DataFrames (Overview, Review Capacity, Deciles)."""
    fixed = report["cost_analysis"]["fixed"]
    overview_rows = [
        {"metric": "Pooled OOF ROC-AUC", "value": f"{report['pooled_oof_auc']:.5f}"},
        {"metric": "Fold Mean ± Std AUC", "value": f"{report['fold_mean_auc']:.5f} ± {report['fold_std_auc']:.5f}"},
        {"metric": "Fold-to-OOF Gap", "value": f"{report['fold_oof_gap']:+.5f}"},
        {
            "metric": "Train Mean AUC / Gap",
            "value": (
                f"{report['train_mean_auc']:.5f} (gap {report['train_oof_gap']:+.5f})"
                if report["train_mean_auc"] is not None
                else "N/A"
            ),
        },
        {"metric": "Average Precision (AP)", "value": f"{report['average_precision']:.5f}"},
        {"metric": "KS Statistic", "value": f"{report['ks_statistic']:.4f}"},
        {"metric": "Brier Score / ECE", "value": f"{report['calibration']['brier_score']:.5f} / {report['calibration']['ece']:.5f}"},
        {
            "metric": "Fixed Cost Opt ($500/$5)",
            "value": f"t*={fixed['best_threshold']:.3f} | min=${fixed['min_cost']:,.0f} (save {fixed['savings_pct']:.1f}%)",
        },
    ]
    if "amount_weighted" in report["cost_analysis"]:
        amt = report["cost_analysis"]["amount_weighted"]
        overview_rows.append(
            {
                "metric": "Amount-Weighted Cost Opt",
                "value": f"t*={amt['best_threshold']:.3f} | min=${amt['min_cost']:,.0f} (save {amt['savings_pct']:.1f}%)",
            }
        )

    overview_df = pd.DataFrame(overview_rows)
    review_df = pd.DataFrame(report["review_capacity"])
    deciles_df = pd.DataFrame(report["risk_deciles"])
    return overview_df, review_df, deciles_df


def save_json_report(report: dict[str, Any], path: Path) -> None:
    """Serialize report summary (excluding large arrays) to JSON."""
    serializable = json.loads(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k != "cost_analysis"
            },
            default=str,
        )
    )
    cost_summary: dict[str, Any] = {}
    for mode, data in report.get("cost_analysis", {}).items():
        cost_summary[mode] = {
            k: v for k, v in data.items() if k not in ("thresholds", "costs")
        }
    serializable["cost_analysis"] = cost_summary
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(serializable, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
