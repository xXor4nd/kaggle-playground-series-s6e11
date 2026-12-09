"""Two-tier ML version manager (Pipeline Releases + Modular Experiments) for Kaggle S6E11."""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PIPELINE_COLUMNS = [
    "version",
    "semver",
    "label",
    "date",
    "pooled_oof_auc",
    "fold_mean_auc",
    "fold_std_auc",
    "average_precision",
    "holdout_auc",
    "holdout_sealed",
    "experiments_included",
    "git_commit",
    "git_tag",
    "kaggle_url",
    "summary",
]

EXPERIMENT_COLUMNS = [
    "id",
    "stage",
    "name",
    "base_pipeline",
    "owner",
    "status",
    "date",
    "hypothesis",
    "pooled_oof_auc",
    "fold_mean_auc",
    "fold_std_auc",
    "average_precision",
    "delta_auc",
    "ks_statistic",
    "top1_recall",
    "top2_recall",
    "git_branch",
    "git_tag",
    "note",
]

SEMVER_RE = re.compile(r"^v\d+\.\d+\.\d+$")
SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def today_str() -> str:
    return datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d")


def format_float(value: float | None, digits: int = 5) -> str:
    if value is None:
        return ""
    return f"{value:.{digits}f}"


def parse_optional_float(raw: str | None) -> float | None:
    if raw is None or raw.strip() == "":
        return None
    return float(raw)


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)
        fh.write("\n")


def read_csv_rows(path: Path, expected_columns: list[str]) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != expected_columns:
            raise ValueError(
                f"Invalid CSV header in {path}: expected {expected_columns}, got {reader.fieldnames}"
            )
        return [dict(row) for row in reader]


def write_csv_rows(
    path: Path, columns: list[str], rows: list[dict[str, Any]]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in columns})


def run_git(root: Path, args: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        ["git", *args],
        cwd=str(root),
        text=True,
        capture_output=True,
        encoding="utf-8",
    )
    if check and result.returncode != 0:
        raise RuntimeError(
            f"Git command failed ({' '.join(['git', *args])}): {result.stderr.strip()}"
        )
    return result


def get_short_commit(root: Path) -> str:
    res = run_git(root, ["rev-parse", "--short", "HEAD"], check=False)
    if res.returncode == 0:
        return res.stdout.strip()
    return "uncommitted"


def load_contract(root: Path) -> dict[str, Any]:
    contract_path = root / "configs" / "project_contract.json"
    if not contract_path.exists():
        raise FileNotFoundError(f"Missing project contract: {contract_path}")
    return load_json(contract_path)


def validate_slug(value: str, field_name: str) -> str:
    if not SLUG_RE.match(value):
        raise ValueError(
            f"Invalid {field_name} '{value}': use lowercase letters, digits, '-' or '_'."
        )
    return value


def find_pipeline_row(
    pipelines: list[dict[str, str]], query: str
) -> dict[str, str] | None:
    for row in pipelines:
        if row["version"] == query or row["semver"] == query:
            return row
    return None


def next_experiment_id(experiments: list[dict[str, str]]) -> str:
    max_num = 0
    for row in experiments:
        match = re.match(r"^E(\d+)$", row["id"])
        if match:
            max_num = max(max_num, int(match.group(1)))
    return f"E{max_num + 1:03d}"


def resolve_experiment_dir(root: Path, row: dict[str, str]) -> Path:
    return root / "experiments" / row["stage"] / f"{row['id']}_{row['name']}"


def render_leaderboard_text(
    contract: dict[str, Any],
    pipelines: list[dict[str, str]],
    experiments: list[dict[str, str]],
) -> str:
    gates = contract["acceptance_gates"]
    anchor = contract["baseline_anchor"]

    lines: list[str] = [
        f"# Leaderboard & Version Registry — {contract['competition']}",
        "",
        f"> Anchor Baseline: `{anchor['version']}` (`{anchor['model']}`) | "
        f"Pooled OOF AUC = `{anchor['pooled_oof_auc']:.5f}` | "
        f"AP = `{anchor['average_precision']:.5f}`",
        "",
        "## Quy tắc Gate (Acceptance Rules)",
        "",
        f"- **Feature Engineering (`fe`) & Tuning (`tuning`)**: `delta_auc >= +{gates['fe']:.4f}`",
        f"- **Ensembling (`ensemble`)**: `delta_auc >= +{gates['ensemble']:.4f}`",
        f"- **Fold-to-OOF Gap Warning**: `fold_mean_auc - pooled_oof_auc > {gates['fold_oof_gap_warn']:.4f}`",
        f"- **Holdout Audit Max Gap (Tuần 4)**: `|holdout_auc - pooled_oof_auc| <= {gates['holdout_max_gap']:.4f}`",
        "",
        "## Kiểu 1 — Toàn bộ Pipeline (`pipelines/releases/`)",
        "",
        "| Version | Date | Pooled OOF AUC | Fold Mean AUC | AP | Holdout AUC | Sealed | Experiments | Git Tag | Summary |",
        "| --- | --- | ---: | ---: | ---: | ---: | :---: | --- | --- | --- |",
    ]

    if pipelines:
        for row in pipelines:
            holdout_disp = row["holdout_auc"] if row["holdout_auc"] else "—"
            exps_disp = row["experiments_included"] if row["experiments_included"] else "—"
            tag_disp = f"`{row['git_tag']}`" if row["git_tag"] else "—"
            lines.append(
                f"| `{row['version']}` | {row['date']} | {row['pooled_oof_auc']} | "
                f"{row['fold_mean_auc'] or '—'} | {row['average_precision']} | "
                f"{holdout_disp} | {row['holdout_sealed']} | {exps_disp} | "
                f"{tag_disp} | {row['summary']} |"
            )
    else:
        lines.append("| *(chưa có release)* | — | — | — | — | — | — | — | — | — |")

    lines.extend(
        [
            "",
            "## Kiểu 2 — Các phần thử nghiệm (`experiments/`)",
            "",
            "| ID | Stage | Name | Base Pipeline | Status | Pooled OOF AUC | Delta AUC | AP | Branch | Note |",
            "| --- | --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |",
        ]
    )

    if experiments:
        for row in experiments:
            auc_disp = row["pooled_oof_auc"] or "—"
            delta_disp = row["delta_auc"] or "—"
            ap_disp = row["average_precision"] or "—"
            branch_disp = f"`{row['git_branch']}`" if row["git_branch"] else "—"
            note_disp = row["note"] or row["hypothesis"]
            lines.append(
                f"| `{row['id']}` | `{row['stage']}` | {row['name']} | "
                f"`{row['base_pipeline']}` | **{row['status']}** | {auc_disp} | "
                f"{delta_disp} | {ap_disp} | {branch_disp} | {note_disp} |"
            )
    else:
        lines.append(
            "| *(chưa có experiment — dùng `python -m src.version_manager exp new ...`)* "
            "| — | — | — | — | — | — | — | — | — |"
        )

    lines.append("")
    return "\n".join(lines)


def write_leaderboard(root: Path) -> Path:
    contract = load_contract(root)
    pipelines = read_csv_rows(root / "registry" / "pipelines.csv", PIPELINE_COLUMNS)
    experiments = read_csv_rows(root / "registry" / "experiments.csv", EXPERIMENT_COLUMNS)
    leaderboard_path = root / "registry" / "LEADERBOARD.md"
    leaderboard_path.parent.mkdir(parents=True, exist_ok=True)
    leaderboard_path.write_text(
        render_leaderboard_text(contract, pipelines, experiments), encoding="utf-8"
    )
    return leaderboard_path


def cmd_exp_new(args: argparse.Namespace, root: Path) -> int:
    contract = load_contract(root)
    valid_stages = contract["stages"]
    if args.stage not in valid_stages:
        raise ValueError(f"Invalid stage '{args.stage}'. Choose from: {valid_stages}")

    slug = validate_slug(args.name, "experiment name")
    pipelines_path = root / "registry" / "pipelines.csv"
    experiments_path = root / "registry" / "experiments.csv"
    pipelines = read_csv_rows(pipelines_path, PIPELINE_COLUMNS)
    experiments = read_csv_rows(experiments_path, EXPERIMENT_COLUMNS)

    base_row = find_pipeline_row(pipelines, args.base_pipeline)
    if base_row is None:
        raise ValueError(
            f"Base pipeline '{args.base_pipeline}' not found in registry/pipelines.csv."
        )

    exp_id = next_experiment_id(experiments)
    branch_name = f"exp/{args.stage}/{exp_id}-{slug}"
    exp_dir = root / "experiments" / args.stage / f"{exp_id}_{slug}"
    if exp_dir.exists():
        raise FileExistsError(f"Experiment directory already exists: {exp_dir}")

    (exp_dir / "notebooks").mkdir(parents=True, exist_ok=True)
    (exp_dir / "notebooks" / ".gitkeep").write_text("", encoding="utf-8")

    created_at = now_iso()
    config_data = {
        "id": exp_id,
        "stage": args.stage,
        "name": slug,
        "base_pipeline": base_row["version"],
        "base_pooled_oof_auc": float(base_row["pooled_oof_auc"]),
        "owner": args.owner,
        "hypothesis": args.hypothesis,
        "created_at": created_at,
        "git_branch": branch_name,
        "contract": {
            "split_file": contract["validation"]["split_file"],
            "sort_by": contract["validation"]["sort_by"],
            "n_splits": contract["validation"]["n_splits"],
            "seed": contract["validation"]["seed"],
        },
    }
    write_json(exp_dir / "config.json", config_data)

    metrics_data = {
        "id": exp_id,
        "status": "running",
        "base_pipeline": base_row["version"],
        "base_pooled_oof_auc": float(base_row["pooled_oof_auc"]),
        "pooled_oof_auc": None,
        "fold_mean_auc": None,
        "fold_std_auc": None,
        "average_precision": None,
        "delta_auc": None,
        "ks_statistic": None,
        "top1_recall": None,
        "top2_recall": None,
        "logged_at": None,
        "note": "",
    }
    write_json(exp_dir / "metrics.json", metrics_data)

    notes_content = (
        f"# Experiment {exp_id}: {slug}\n\n"
        f"- **Stage**: `{args.stage}`\n"
        f"- **Base Pipeline**: `{base_row['version']}` (OOF AUC `{base_row['pooled_oof_auc']}`)\n"
        f"- **Owner**: {args.owner or 'team'}\n"
        f"- **Git Branch**: `{branch_name}`\n"
        f"- **Created**: {created_at}\n\n"
        f"## Hypothesis\n\n{args.hypothesis}\n\n"
        "## Zero-Leakage Checklist\n\n"
        "- [ ] Đọc `data_split.csv`, lọc `split == 'dev'` và chạy `.sort_values('id').reset_index(drop=True)`\n"
        "- [ ] Mọi phép `fit()` (scaler, encoder, target encoding, imputation) nằm bên trong từng fold\n"
        "- [ ] Không dùng tập `holdout` để chọn feature hay tham số\n\n"
        "## Results & Observations\n\n*(Cập nhật sau khi chạy `exp log`)*\n"
    )
    (exp_dir / "notes.md").write_text(notes_content, encoding="utf-8")

    experiments.append(
        {
            "id": exp_id,
            "stage": args.stage,
            "name": slug,
            "base_pipeline": base_row["version"],
            "owner": args.owner,
            "status": "running",
            "date": today_str(),
            "hypothesis": args.hypothesis,
            "pooled_oof_auc": "",
            "fold_mean_auc": "",
            "fold_std_auc": "",
            "average_precision": "",
            "delta_auc": "",
            "ks_statistic": "",
            "top1_recall": "",
            "top2_recall": "",
            "git_branch": branch_name,
            "git_tag": "",
            "note": "",
        }
    )
    write_csv_rows(experiments_path, EXPERIMENT_COLUMNS, experiments)
    write_leaderboard(root)

    if args.branch:
        run_git(root, ["checkout", "-b", branch_name])

    print(f"Created experiment {exp_id} at {exp_dir}")
    print(f"Base pipeline: {base_row['version']} (AUC={base_row['pooled_oof_auc']})")
    if args.branch:
        print(f"Checked out Git branch: {branch_name}")
    else:
        print(f"Recommended Git branch: git checkout -b {branch_name}")
    return 0


def evaluate_experiment_decision(
    stage: str, delta_auc: float, requested: str, gates: dict[str, Any]
) -> str:
    if requested != "auto":
        return requested
    if stage in ("fe", "tuning"):
        return "accepted" if delta_auc >= float(gates["fe"]) else "rejected"
    if stage == "ensemble":
        return "accepted" if delta_auc >= float(gates["ensemble"]) else "rejected"
    return "logged"


def cmd_exp_log(args: argparse.Namespace, root: Path) -> int:
    contract = load_contract(root)
    gates = contract["acceptance_gates"]
    anchor = contract["baseline_anchor"]

    pipelines = read_csv_rows(root / "registry" / "pipelines.csv", PIPELINE_COLUMNS)
    experiments_path = root / "registry" / "experiments.csv"
    experiments = read_csv_rows(experiments_path, EXPERIMENT_COLUMNS)

    target_row = None
    for row in experiments:
        if row["id"] == args.id:
            target_row = row
            break
    if target_row is None:
        raise ValueError(f"Experiment ID '{args.id}' not found in registry/experiments.csv.")

    base_row = find_pipeline_row(pipelines, target_row["base_pipeline"])
    if base_row is None:
        raise ValueError(
            f"Base pipeline '{target_row['base_pipeline']}' missing from registry/pipelines.csv."
        )

    base_auc = float(base_row["pooled_oof_auc"])
    delta_auc = args.pooled_auc - base_auc
    status = evaluate_experiment_decision(
        target_row["stage"], delta_auc, args.decision, gates
    )

    exp_dir = resolve_experiment_dir(root, target_row)
    if not exp_dir.exists():
        raise FileNotFoundError(f"Experiment directory missing: {exp_dir}")

    warnings: list[str] = []
    if args.fold_mean_auc is not None:
        fold_gap = args.fold_mean_auc - args.pooled_auc
        if fold_gap > float(gates["fold_oof_gap_warn"]):
            warnings.append(
                f"fold_mean_auc - pooled_oof_auc = {fold_gap:+.5f} > {gates['fold_oof_gap_warn']:.4f} "
                "(dấu hiệu lệch pha xác suất giữa các fold)."
            )
    if args.ap < float(anchor["average_precision"]):
        warnings.append(
            f"average_precision ({args.ap:.5f}) thấp hơn baseline anchor ({anchor['average_precision']:.5f})."
        )

    git_tag = f"exp-{args.id}-{status}" if args.tag else target_row.get("git_tag", "")
    logged_at = now_iso()

    metrics_data = {
        "id": args.id,
        "stage": target_row["stage"],
        "name": target_row["name"],
        "status": status,
        "base_pipeline": base_row["version"],
        "base_pooled_oof_auc": base_auc,
        "pooled_oof_auc": args.pooled_auc,
        "fold_mean_auc": args.fold_mean_auc,
        "fold_std_auc": args.fold_std_auc,
        "average_precision": args.ap,
        "delta_auc": round(delta_auc, 6),
        "ks_statistic": args.ks,
        "top1_recall": args.top1_recall,
        "top2_recall": args.top2_recall,
        "warnings": warnings,
        "logged_at": logged_at,
        "note": args.note,
    }
    write_json(exp_dir / "metrics.json", metrics_data)

    target_row["status"] = status
    target_row["date"] = today_str()
    target_row["pooled_oof_auc"] = format_float(args.pooled_auc)
    target_row["fold_mean_auc"] = format_float(args.fold_mean_auc)
    target_row["fold_std_auc"] = format_float(args.fold_std_auc)
    target_row["average_precision"] = format_float(args.ap)
    target_row["delta_auc"] = f"{delta_auc:+.5f}"
    target_row["ks_statistic"] = format_float(args.ks, 4)
    target_row["top1_recall"] = format_float(args.top1_recall, 4)
    target_row["top2_recall"] = format_float(args.top2_recall, 4)
    target_row["git_tag"] = git_tag
    target_row["note"] = args.note

    write_csv_rows(experiments_path, EXPERIMENT_COLUMNS, experiments)
    write_leaderboard(root)

    if args.tag:
        run_git(
            root,
            [
                "tag",
                "-a",
                git_tag,
                "-m",
                f"Experiment {args.id} ({status}): AUC={args.pooled_auc:.5f}, delta={delta_auc:+.5f}",
            ],
        )

    print(
        f"Logged {args.id} [{status.upper()}]: pooled_oof_auc={args.pooled_auc:.5f} "
        f"(delta={delta_auc:+.5f} vs {base_row['version']}), AP={args.ap:.5f}"
    )
    for warn in warnings:
        print(f"WARNING: {warn}", file=sys.stderr)
    return 0


def cmd_exp_list(args: argparse.Namespace, root: Path) -> int:
    experiments = read_csv_rows(root / "registry" / "experiments.csv", EXPERIMENT_COLUMNS)
    filtered = [
        row
        for row in experiments
        if (args.stage is None or row["stage"] == args.stage)
        and (args.status is None or row["status"] == args.status)
    ]
    if not filtered:
        print("No experiments matched.")
        return 0
    for row in filtered:
        auc = row["pooled_oof_auc"] or "—"
        delta = row["delta_auc"] or "—"
        ap = row["average_precision"] or "—"
        print(
            f"{row['id']} | {row['stage']:13s} | {row['status']:8s} | "
            f"AUC={auc:7s} (delta={delta:8s}) | AP={ap:7s} | {row['name']}"
        )
    return 0


def cmd_pipeline_release(args: argparse.Namespace, root: Path) -> int:
    contract = load_contract(root)
    gates = contract["acceptance_gates"]

    if not SEMVER_RE.match(args.version):
        raise ValueError(
            f"Invalid --version '{args.version}': expected semantic version like v0.2.0 or v1.0.0."
        )
    label = validate_slug(args.label, "pipeline label")
    full_version = f"{args.version}-{label}"

    pipelines_path = root / "registry" / "pipelines.csv"
    experiments_path = root / "registry" / "experiments.csv"
    pipelines = read_csv_rows(pipelines_path, PIPELINE_COLUMNS)
    experiments = read_csv_rows(experiments_path, EXPERIMENT_COLUMNS)

    for row in pipelines:
        if row["semver"] == args.version or row["version"] == full_version:
            raise ValueError(
                f"Pipeline version '{args.version}' / '{full_version}' already exists."
            )

    exp_ids: list[str] = []
    if args.experiments:
        known_ids = {row["id"] for row in experiments}
        exp_ids = [item.strip() for item in args.experiments.split(",") if item.strip()]
        unknown = [eid for eid in exp_ids if eid not in known_ids]
        if unknown:
            raise ValueError(f"Unknown experiment IDs in --experiments: {unknown}")

    release_dir = root / "pipelines" / "releases" / full_version
    if release_dir.exists():
        raise FileExistsError(f"Release directory already exists: {release_dir}")
    (release_dir / "notebooks").mkdir(parents=True, exist_ok=True)
    (release_dir / "notebooks" / ".gitkeep").write_text("", encoding="utf-8")

    copied_notebook: str | None = None
    if args.notebook:
        nb_src = Path(args.notebook)
        if not nb_src.is_absolute():
            nb_src = root / nb_src
        if not nb_src.exists():
            raise FileNotFoundError(f"Notebook not found: {nb_src}")
        nb_dst = release_dir / "notebooks" / nb_src.name
        shutil.copy2(nb_src, nb_dst)
        copied_notebook = str(nb_dst.relative_to(root)).replace("\\", "/")

    holdout_sealed = args.holdout_auc is None
    holdout_gap: float | None = None
    if args.holdout_auc is not None:
        holdout_gap = args.holdout_auc - args.pooled_auc
        if abs(holdout_gap) > float(gates["holdout_max_gap"]):
            print(
                f"WARNING: |holdout_auc - pooled_oof_auc| = {abs(holdout_gap):.5f} "
                f"> {gates['holdout_max_gap']:.4f} (dấu hiệu overfitting quy trình).",
                file=sys.stderr,
            )

    git_tag = f"pipeline-{full_version}"
    git_commit = get_short_commit(root)
    created_at = now_iso()

    manifest = {
        "version": full_version,
        "semver": args.version,
        "label": label,
        "created_at": created_at,
        "metrics": {
            "pooled_oof_auc": args.pooled_auc,
            "fold_mean_auc": args.fold_mean_auc,
            "fold_std_auc": args.fold_std_auc,
            "average_precision": args.ap,
            "holdout_auc": args.holdout_auc,
            "holdout_gap": round(holdout_gap, 6) if holdout_gap is not None else None,
        },
        "holdout_sealed": holdout_sealed,
        "experiments_included": exp_ids,
        "notebook": copied_notebook,
        "kaggle_url": args.kaggle_url,
        "git_tag": git_tag,
        "summary": args.summary,
    }
    write_json(release_dir / "manifest.json", manifest)

    config_snapshot = {
        "pipeline_version": full_version,
        "contract_snapshot": contract,
        "experiments_included": exp_ids,
    }
    write_json(release_dir / "config.json", config_snapshot)

    notes_text = (
        f"# Pipeline Release {full_version}\n\n"
        f"- **Date**: {today_str()}\n"
        f"- **Pooled OOF AUC**: `{args.pooled_auc:.5f}`\n"
        f"- **Average Precision**: `{args.ap:.5f}`\n"
        f"- **Holdout Sealed**: `{holdout_sealed}`\n"
        f"- **Holdout AUC**: `{f'{args.holdout_auc:.5f}' if args.holdout_auc is not None else 'SEALED'}`\n"
        f"- **Experiments Included**: {', '.join(exp_ids) if exp_ids else 'Baseline / Direct'}\n"
        f"- **Kaggle URL**: {args.kaggle_url or 'N/A'}\n"
        f"- **Git Tag**: `{git_tag}`\n\n"
        f"## Summary\n\n{args.summary or 'Milestone pipeline release.'}\n"
    )
    (release_dir / "notes.md").write_text(notes_text, encoding="utf-8")

    pipelines.append(
        {
            "version": full_version,
            "semver": args.version,
            "label": label,
            "date": today_str(),
            "pooled_oof_auc": format_float(args.pooled_auc),
            "fold_mean_auc": format_float(args.fold_mean_auc),
            "fold_std_auc": format_float(args.fold_std_auc),
            "average_precision": format_float(args.ap),
            "holdout_auc": format_float(args.holdout_auc),
            "holdout_sealed": str(holdout_sealed).lower(),
            "experiments_included": ";".join(exp_ids),
            "git_commit": git_commit,
            "git_tag": git_tag,
            "kaggle_url": args.kaggle_url,
            "summary": args.summary,
        }
    )
    write_csv_rows(pipelines_path, PIPELINE_COLUMNS, pipelines)
    write_leaderboard(root)

    if args.commit:
        run_git(
            root,
            [
                "add",
                str(release_dir.relative_to(root)),
                "registry/pipelines.csv",
                "registry/LEADERBOARD.md",
            ],
        )
        run_git(
            root,
            [
                "commit",
                "-m",
                f"release({args.version}): {label} (OOF AUC {args.pooled_auc:.5f}, AP {args.ap:.5f})",
            ],
        )
        # Update git_commit in CSV to match the release commit if committed
        pipelines[-1]["git_commit"] = get_short_commit(root)
        write_csv_rows(pipelines_path, PIPELINE_COLUMNS, pipelines)

    if args.tag:
        run_git(
            root,
            [
                "tag",
                "-a",
                git_tag,
                "-m",
                f"Pipeline {full_version}: OOF AUC {args.pooled_auc:.5f}, AP {args.ap:.5f}",
            ],
        )

    print(f"Released pipeline {full_version} at {release_dir}")
    print(f"Git tag target: {git_tag}")
    return 0


def cmd_pipeline_list(_args: argparse.Namespace, root: Path) -> int:
    pipelines = read_csv_rows(root / "registry" / "pipelines.csv", PIPELINE_COLUMNS)
    if not pipelines:
        print("No pipeline releases registered.")
        return 0
    for row in pipelines:
        holdout = row["holdout_auc"] if row["holdout_auc"] else "SEALED"
        print(
            f"{row['version']:22s} | {row['date']} | "
            f"AUC={row['pooled_oof_auc']} | AP={row['average_precision']} | "
            f"Holdout={holdout:8s} | tag={row['git_tag']}"
        )
    return 0


def cmd_render_leaderboard(_args: argparse.Namespace, root: Path) -> int:
    path = write_leaderboard(root)
    print(f"Updated {path}")
    return 0


def cmd_validate(_args: argparse.Namespace, root: Path) -> int:
    errors: list[str] = []

    try:
        contract = load_contract(root)
    except Exception as exc:
        print(f"VALIDATION ERROR (contract): {exc}", file=sys.stderr)
        return 1

    for required_key in (
        "competition",
        "target",
        "id_col",
        "features",
        "validation",
        "baseline_anchor",
        "acceptance_gates",
        "stages",
    ):
        if required_key not in contract:
            errors.append(f"project_contract.json missing key '{required_key}'.")

    pipelines_path = root / "registry" / "pipelines.csv"
    experiments_path = root / "registry" / "experiments.csv"

    try:
        pipelines = read_csv_rows(pipelines_path, PIPELINE_COLUMNS)
    except Exception as exc:
        errors.append(str(exc))
        pipelines = []

    try:
        experiments = read_csv_rows(experiments_path, EXPERIMENT_COLUMNS)
    except Exception as exc:
        errors.append(str(exc))
        experiments = []

    seen_versions: set[str] = set()
    seen_semvers: set[str] = set()
    for row in pipelines:
        ver = row["version"]
        sem = row["semver"]
        if ver in seen_versions:
            errors.append(f"Duplicate pipeline version '{ver}' in pipelines.csv.")
        if sem in seen_semvers:
            errors.append(f"Duplicate pipeline semver '{sem}' in pipelines.csv.")
        seen_versions.add(ver)
        seen_semvers.add(sem)

        if not SEMVER_RE.match(sem):
            errors.append(f"Invalid semver '{sem}' for pipeline '{ver}'.")

        rel_dir = root / "pipelines" / "releases" / ver
        manifest_path = rel_dir / "manifest.json"
        if not manifest_path.exists():
            errors.append(f"Missing manifest.json for pipeline '{ver}' at {manifest_path}.")
        else:
            try:
                manifest = load_json(manifest_path)
                if manifest.get("version") != ver:
                    errors.append(
                        f"Manifest version mismatch in {manifest_path}: {manifest.get('version')} != {ver}"
                    )
            except Exception as exc:
                errors.append(f"Invalid JSON in {manifest_path}: {exc}")

    seen_exp_ids: set[str] = set()
    valid_stages = set(contract.get("stages", []))
    for row in experiments:
        eid = row["id"]
        if eid in seen_exp_ids:
            errors.append(f"Duplicate experiment ID '{eid}' in experiments.csv.")
        seen_exp_ids.add(eid)

        if row["stage"] not in valid_stages:
            errors.append(f"Experiment '{eid}' has invalid stage '{row['stage']}'.")

        if find_pipeline_row(pipelines, row["base_pipeline"]) is None:
            errors.append(
                f"Experiment '{eid}' references unknown base_pipeline '{row['base_pipeline']}'."
            )

        exp_dir = resolve_experiment_dir(root, row)
        if not exp_dir.exists():
            errors.append(f"Missing experiment directory for '{eid}' at {exp_dir}.")
        else:
            for req_file in ("config.json", "metrics.json"):
                fpath = exp_dir / req_file
                if not fpath.exists():
                    errors.append(f"Missing {req_file} for experiment '{eid}' at {fpath}.")
                else:
                    try:
                        load_json(fpath)
                    except Exception as exc:
                        errors.append(f"Invalid JSON in {fpath}: {exc}")

    if not (root / "registry" / "LEADERBOARD.md").exists():
        errors.append("Missing registry/LEADERBOARD.md.")

    if errors:
        for err in errors:
            print(f"VALIDATION ERROR: {err}", file=sys.stderr)
        return 1

    print(
        f"Validation passed: {len(pipelines)} pipeline release(s), {len(experiments)} experiment(s)."
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.version_manager",
        description="Two-tier version manager for Kaggle S6E11 Credit Card Fraud.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root directory (defaults to project root).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # exp command group
    exp_parser = subparsers.add_parser("exp", help="Manage modular experiments (Kiểu 2).")
    exp_sub = exp_parser.add_subparsers(dest="exp_command", required=True)

    exp_new = exp_sub.add_parser("new", help="Create a new modular experiment.")
    exp_new.add_argument("--stage", required=True, help="Stage (eda, model_ladder, fe, tuning, ensemble, holdout_audit).")
    exp_new.add_argument("--name", required=True, help="Slug name (lowercase, digits, -, _).")
    exp_new.add_argument("--base-pipeline", required=True, help="Base pipeline version (e.g. v0.1.0-baseline).")
    exp_new.add_argument("--hypothesis", required=True, help="Hypothesis or purpose of the experiment.")
    exp_new.add_argument("--owner", default="", help="Team member owning this experiment.")
    exp_new.add_argument("--branch", action="store_true", help="Create and checkout Git branch exp/<stage>/<id>-<name>.")

    exp_log = exp_sub.add_parser("log", help="Log experiment metrics and evaluate acceptance gate.")
    exp_log.add_argument("--id", required=True, help="Experiment ID (e.g. E001).")
    exp_log.add_argument("--pooled-auc", type=float, required=True, help="Pooled OOF ROC-AUC.")
    exp_log.add_argument("--ap", type=float, required=True, help="Average Precision (step-wise).")
    exp_log.add_argument("--fold-mean-auc", type=float, default=None, help="Mean ROC-AUC across 5 folds.")
    exp_log.add_argument("--fold-std-auc", type=float, default=None, help="Std ROC-AUC across 5 folds.")
    exp_log.add_argument("--ks", type=float, default=None, help="KS statistic.")
    exp_log.add_argument("--top1-recall", type=float, default=None, help="Recall at Top 1%.")
    exp_log.add_argument("--top2-recall", type=float, default=None, help="Recall at Top 2%.")
    exp_log.add_argument(
        "--decision",
        choices=("auto", "accepted", "rejected", "logged"),
        default="auto",
        help="Override gate decision or auto-evaluate based on delta_auc.",
    )
    exp_log.add_argument("--note", default="", help="Result summary / insight note.")
    exp_log.add_argument("--tag", action="store_true", help="Create annotated Git tag exp-<id>-<status>.")

    exp_list = exp_sub.add_parser("list", help="List registered experiments.")
    exp_list.add_argument("--stage", default=None, help="Filter by stage.")
    exp_list.add_argument("--status", default=None, help="Filter by status.")

    # pipeline command group
    pipe_parser = subparsers.add_parser("pipeline", help="Manage full pipeline releases (Kiểu 1).")
    pipe_sub = pipe_parser.add_subparsers(dest="pipeline_command", required=True)

    pipe_rel = pipe_sub.add_parser("release", help="Freeze an immutable full-pipeline milestone.")
    pipe_rel.add_argument("--version", required=True, help="Semantic version (e.g. v0.2.0).")
    pipe_rel.add_argument("--label", required=True, help="Release label slug (e.g. fe-v1).")
    pipe_rel.add_argument("--pooled-auc", type=float, required=True, help="Pooled OOF ROC-AUC.")
    pipe_rel.add_argument("--ap", type=float, required=True, help="Average Precision.")
    pipe_rel.add_argument("--fold-mean-auc", type=float, default=None, help="Mean ROC-AUC across folds.")
    pipe_rel.add_argument("--fold-std-auc", type=float, default=None, help="Std ROC-AUC across folds.")
    pipe_rel.add_argument("--holdout-auc", type=float, default=None, help="Week 4 Holdout AUC (unseals holdout).")
    pipe_rel.add_argument("--experiments", default="", help="Comma-separated experiment IDs (e.g. E001,E003).")
    pipe_rel.add_argument("--notebook", default="", help="Optional .ipynb file path to snapshot.")
    pipe_rel.add_argument("--kaggle-url", default="", help="Kaggle notebook URL.")
    pipe_rel.add_argument("--summary", default="", help="Milestone summary.")
    pipe_rel.add_argument("--commit", action="store_true", help="Stage and commit release snapshot.")
    pipe_rel.add_argument("--tag", action="store_true", help="Create annotated Git tag pipeline-<version>-<label>.")

    pipe_sub.add_parser("list", help="List registered pipeline releases.")

    # standalone commands
    subparsers.add_parser("render-leaderboard", help="Regenerate registry/LEADERBOARD.md.")
    subparsers.add_parser("validate", help="Validate contract, registries, and folders.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    root = args.root.resolve()

    try:
        if args.command == "exp":
            if args.exp_command == "new":
                return cmd_exp_new(args, root)
            if args.exp_command == "log":
                return cmd_exp_log(args, root)
            if args.exp_command == "list":
                return cmd_exp_list(args, root)
        elif args.command == "pipeline":
            if args.pipeline_command == "release":
                return cmd_pipeline_release(args, root)
            if args.pipeline_command == "list":
                return cmd_pipeline_list(args, root)
        elif args.command == "render-leaderboard":
            return cmd_render_leaderboard(args, root)
        elif args.command == "validate":
            return cmd_validate(args, root)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())

