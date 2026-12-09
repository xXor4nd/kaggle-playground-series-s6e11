"""Unit tests for src.version_manager and project contract."""

from __future__ import annotations

import csv
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from src import contract, version_manager


REPO_ROOT = Path(__file__).resolve().parent.parent


class VersionManagerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

        # Build a clean isolated test repo (independent of live experiments in REPO_ROOT)
        shutil.copytree(REPO_ROOT / "configs", self.root / "configs")
        shutil.copytree(
            REPO_ROOT / "pipelines" / "releases" / "v0.1.0-baseline",
            self.root / "pipelines" / "releases" / "v0.1.0-baseline",
        )
        for stage in ("eda", "model_ladder", "fe", "tuning", "ensemble", "holdout_audit"):
            (self.root / "experiments" / stage).mkdir(parents=True, exist_ok=True)

        (self.root / "registry").mkdir(parents=True, exist_ok=True)
        version_manager.write_csv_rows(
            self.root / "registry" / "pipelines.csv",
            version_manager.PIPELINE_COLUMNS,
            [
                {
                    "version": "v0.1.0-baseline",
                    "semver": "v0.1.0",
                    "label": "baseline",
                    "date": "2026-12-03",
                    "pooled_oof_auc": "0.94257",
                    "fold_mean_auc": "",
                    "fold_std_auc": "",
                    "average_precision": "0.48892",
                    "holdout_auc": "",
                    "holdout_sealed": "true",
                    "experiments_included": "",
                    "git_commit": "initial",
                    "git_tag": "pipeline-v0.1.0-baseline",
                    "kaggle_url": "",
                    "summary": "Baseline anchor for unit tests",
                }
            ],
        )
        version_manager.write_csv_rows(
            self.root / "registry" / "experiments.csv",
            version_manager.EXPERIMENT_COLUMNS,
            [],
        )
        version_manager.write_leaderboard(self.root)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run_cli(self, *cli_args: str) -> int:
        return version_manager.main(["--root", str(self.root), *cli_args])

    def test_contract_loads_with_expected_anchor_and_features(self) -> None:
        cfg = contract.load_project_contract(self.root / "configs" / "project_contract.json")
        self.assertEqual(cfg["baseline_anchor"]["version"], "v0.1.0-baseline")
        self.assertAlmostEqual(cfg["baseline_anchor"]["pooled_oof_auc"], 0.94257)
        total_features = sum(len(cols) for cols in cfg["features"].values())
        self.assertEqual(total_features, 24)

    def test_exp_new_and_auto_gate_fe_and_ensemble(self) -> None:
        # E001: FE accepted (+0.00060 >= +0.00050)
        rc = self._run_cli(
            "exp",
            "new",
            "--stage",
            "fe",
            "--name",
            "age-target-enc",
            "--base-pipeline",
            "v0.1.0-baseline",
            "--owner",
            "duc",
            "--hypothesis",
            "In-fold TE by customer_age improves OOF AUC",
        )
        self.assertEqual(rc, 0)

        exp_dir = self.root / "experiments" / "fe" / "E001_age-target-enc"
        self.assertTrue((exp_dir / "config.json").exists())
        self.assertTrue((exp_dir / "metrics.json").exists())
        self.assertTrue((exp_dir / "notes.md").exists())

        rc_log1 = self._run_cli(
            "exp",
            "log",
            "--id",
            "E001",
            "--pooled-auc",
            "0.94317",
            "--ap",
            "0.49100",
            "--decision",
            "auto",
            "--note",
            "Passed FE gate",
        )
        self.assertEqual(rc_log1, 0)
        m1 = json.loads((exp_dir / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(m1["status"], "accepted")
        self.assertAlmostEqual(m1["delta_auc"], 0.0006, places=5)

        # E002: FE rejected (+0.00020 < +0.00050)
        self.assertEqual(
            self._run_cli(
                "exp",
                "new",
                "--stage",
                "fe",
                "--name",
                "count-encoding",
                "--base-pipeline",
                "v0.1.0-baseline",
                "--hypothesis",
                "Frequency encoding test (expected negative result)",
            ),
            0,
        )
        self.assertEqual(
            self._run_cli(
                "exp",
                "log",
                "--id",
                "E002",
                "--pooled-auc",
                "0.94277",
                "--ap",
                "0.48900",
                "--decision",
                "auto",
                "--note",
                "Negative result kept for ablation",
            ),
            0,
        )
        m2 = json.loads(
            (self.root / "experiments" / "fe" / "E002_count-encoding" / "metrics.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(m2["status"], "rejected")

        # E003: Ensemble gate requires +0.0010 (+0.00080 -> rejected; +0.00120 -> accepted)
        self.assertEqual(
            self._run_cli(
                "exp",
                "new",
                "--stage",
                "ensemble",
                "--name",
                "blend-test",
                "--base-pipeline",
                "v0.1.0-baseline",
                "--hypothesis",
                "Test ensemble gate +0.0010",
            ),
            0,
        )
        self.assertEqual(
            self._run_cli(
                "exp",
                "log",
                "--id",
                "E003",
                "--pooled-auc",
                "0.94337",
                "--ap",
                "0.49200",
                "--decision",
                "auto",
            ),
            0,
        )
        m3 = json.loads(
            (self.root / "experiments" / "ensemble" / "E003_blend-test" / "metrics.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(m3["status"], "rejected")

        # Re-log E003 with +0.00120 -> accepted
        self.assertEqual(
            self._run_cli(
                "exp",
                "log",
                "--id",
                "E003",
                "--pooled-auc",
                "0.94377",
                "--ap",
                "0.49500",
                "--decision",
                "auto",
            ),
            0,
        )
        m3_updated = json.loads(
            (self.root / "experiments" / "ensemble" / "E003_blend-test" / "metrics.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(m3_updated["status"], "accepted")

        # Verify experiments.csv has 3 rows
        with (self.root / "registry" / "experiments.csv").open(
            "r", encoding="utf-8", newline=""
        ) as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual([r["id"] for r in rows], ["E001", "E002", "E003"])
        self.assertEqual(self._run_cli("validate"), 0)

    def test_pipeline_release_and_duplicate_rejection(self) -> None:
        self.assertEqual(
            self._run_cli(
                "exp",
                "new",
                "--stage",
                "fe",
                "--name",
                "balance-te",
                "--base-pipeline",
                "v0.1.0-baseline",
                "--hypothesis",
                "Fine bin TE for account_balance_usd",
            ),
            0,
        )
        self.assertEqual(
            self._run_cli(
                "exp",
                "log",
                "--id",
                "E001",
                "--pooled-auc",
                "0.94810",
                "--ap",
                "0.55100",
                "--decision",
                "auto",
            ),
            0,
        )

        rc_rel = self._run_cli(
            "pipeline",
            "release",
            "--version",
            "v0.2.0",
            "--label",
            "fe-v1",
            "--pooled-auc",
            "0.94810",
            "--ap",
            "0.55100",
            "--experiments",
            "E001",
            "--summary",
            "Merged E001 balance TE",
        )
        self.assertEqual(rc_rel, 0)

        rel_dir = self.root / "pipelines" / "releases" / "v0.2.0-fe-v1"
        self.assertTrue((rel_dir / "manifest.json").exists())
        self.assertTrue((rel_dir / "config.json").exists())
        self.assertTrue((rel_dir / "notes.md").exists())

        leaderboard = (self.root / "registry" / "LEADERBOARD.md").read_text(encoding="utf-8")
        self.assertIn("v0.2.0-fe-v1", leaderboard)
        self.assertIn("E001", leaderboard)

        # Duplicate version must fail
        rc_dup = self._run_cli(
            "pipeline",
            "release",
            "--version",
            "v0.2.0",
            "--label",
            "fe-v1",
            "--pooled-auc",
            "0.94900",
            "--ap",
            "0.55200",
        )
        self.assertEqual(rc_dup, 1)
        self.assertEqual(self._run_cli("validate"), 0)

    def test_validate_fails_on_duplicate_pipeline_row(self) -> None:
        self.assertEqual(self._run_cli("validate"), 0)
        pipelines_csv = self.root / "registry" / "pipelines.csv"
        original_lines = pipelines_csv.read_text(encoding="utf-8").splitlines()
        # Duplicate baseline row
        pipelines_csv.write_text(
            "\n".join([original_lines[0], original_lines[1], original_lines[1]]) + "\n",
            encoding="utf-8",
        )
        self.assertEqual(self._run_cli("validate"), 1)


if __name__ == "__main__":
    unittest.main()

