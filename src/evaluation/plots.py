"""Diagnostic plots for Kaggle S6E11 OOF evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def plot_evaluation_overview(
    y_true: Any,
    oof_preds: Any,
    report: dict[str, Any],
    save_path: Path | None = None,
) -> Any:
    """Plot 1x3 diagnostic figure: 10 Risk Deciles | CDF & KS | Cost Curve."""
    import matplotlib.pyplot as plt

    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(oof_preds, dtype=np.float64)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Panel 1: 10 Risk Deciles
    deciles = report["risk_deciles"]
    d_nums = [d["decile"] for d in deciles]
    d_rates = [d["fraud_rate"] * 100.0 for d in deciles]
    d10_share = deciles[-1]["share_of_total_fraud"] * 100.0
    colors = ["#94a3b8"] * 9 + ["#dc2626"]
    axes[0].bar(d_nums, d_rates, color=colors, edgecolor="#1e293b", linewidth=0.6)
    axes[0].set_xticks(d_nums)
    axes[0].set_xlabel("Risk Decile (1 = Lowest, 10 = Highest)")
    axes[0].set_ylabel("Realized Fraud Rate (%)")
    mono_label = "Monotonic" if report["deciles_monotonic"] else "Broken"
    axes[0].set_title(f"10 Risk Deciles ({mono_label} | D10 share={d10_share:.1f}%)")
    for x_val, y_val in zip(d_nums, d_rates):
        axes[0].text(x_val, y_val, f"{y_val:.2f}%", ha="center", va="bottom", fontsize=8)

    # Panel 2: CDF & KS Statistic
    order = np.argsort(p, kind="mergesort")
    p_sorted = p[order]
    y_sorted = y[order]
    n_pos = max(1, int((y == 1).sum()))
    n_neg = max(1, int((y == 0).sum()))
    cdf_pos = np.cumsum(y_sorted == 1) / n_pos
    cdf_neg = np.cumsum(y_sorted == 0) / n_neg
    diff = np.abs(cdf_neg - cdf_pos)
    ks_idx = int(np.argmax(diff))
    ks_val = float(diff[ks_idx])
    ks_t = float(p_sorted[ks_idx])

    step = max(1, len(p_sorted) // 2000)
    axes[1].plot(p_sorted[::step], cdf_neg[::step], label="Normal (y=0)", color="#2563eb", lw=2)
    axes[1].plot(p_sorted[::step], cdf_pos[::step], label="Fraud (y=1)", color="#dc2626", lw=2)
    axes[1].vlines(
        ks_t,
        float(cdf_pos[ks_idx]),
        float(cdf_neg[ks_idx]),
        color="#16a34a",
        linestyle="--",
        linewidth=2.2,
        label=f"KS={ks_val:.4f} @ t={ks_t:.3f}",
    )
    axes[1].set_xlabel("Predicted Probability (p)")
    axes[1].set_ylabel("Cumulative Probability (CDF)")
    axes[1].set_title(f"Score CDF & KS Statistic (KS = {ks_val:.4f})")
    axes[1].legend(loc="lower right", fontsize=8)
    axes[1].grid(alpha=0.25)

    # Panel 3: Cost-Sensitive Curve
    cost_key = "amount_weighted" if "amount_weighted" in report["cost_analysis"] else "fixed"
    c_data = report["cost_analysis"][cost_key]
    axes[2].plot(c_data["thresholds"], c_data["costs"], color="#0f766e", lw=2)
    axes[2].scatter(
        [c_data["best_threshold"]],
        [c_data["min_cost"]],
        color="#dc2626",
        s=70,
        zorder=5,
        label=f"t*={c_data['best_threshold']:.3f} (${c_data['min_cost']:,.0f})",
    )
    title_mode = "Amount-Weighted" if cost_key == "amount_weighted" else "Fixed ($500/$5)"
    axes[2].set_xlabel("Decision Threshold (t)")
    axes[2].set_ylabel("Total Cost ($)")
    axes[2].set_title(f"Cost Curve ({title_mode} | Save {c_data['savings_pct']:.1f}%)")
    axes[2].legend(loc="upper right", fontsize=8)
    axes[2].grid(alpha=0.25)

    fig.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
    return fig
