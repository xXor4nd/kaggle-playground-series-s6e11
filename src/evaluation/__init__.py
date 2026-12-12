"""Post-prediction evaluation and error-analysis package for Kaggle S6E11."""

from src.evaluation.compare import compare_oof_models
from src.evaluation.diagnostics import (
    analyze_feature_residuals,
    evaluate_subgroups,
    fit_surrogate_error_tree,
    inspect_worst_errors,
)
from src.evaluation.metrics import (
    build_summary_report,
    compute_calibration_metrics,
    compute_cost_curve,
    format_summary_tables,
    get_feature_columns,
    load_aligned_dev,
    resolve_data_dir,
    run_quick_logreg_baseline,
    save_json_report,
)
from src.evaluation.plots import plot_evaluation_overview

__all__ = [
    "resolve_data_dir",
    "get_feature_columns",
    "load_aligned_dev",
    "run_quick_logreg_baseline",
    "compute_calibration_metrics",
    "compute_cost_curve",
    "build_summary_report",
    "format_summary_tables",
    "save_json_report",
    "plot_evaluation_overview",
    "inspect_worst_errors",
    "evaluate_subgroups",
    "analyze_feature_residuals",
    "fit_surrogate_error_tree",
    "compare_oof_models",
]
