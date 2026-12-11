"""Integration-style tests for the SLURM parton-classifier wrapper."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class RunPartonClassifierSlurmShellTest(unittest.TestCase):
    """Check local-only and sbatch dry-run behavior."""

    def test_local_only_dry_run_uses_local_wrapper(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            workdir = Path(tmpdir) / "work"

            result = subprocess.run(
                [
                    "bash",
                    str(PROJECT_ROOT / "run_parton_classifier_slurm.sh"),
                    "--workdir",
                    str(workdir),
                    "--local-only",
                    "--dry-run",
                    "--only-q2",
                    "10",
                    "--max-jets-per-q2",
                    "25",
                    "--gradient-accumulation-steps",
                    "3",
                    "--quiet",
                ],
                cwd=PROJECT_ROOT,
                check=True,
                capture_output=True,
                text=True,
            )

            command_line = result.stdout.strip()
            self.assertTrue(command_line.startswith("DRY RUN:"))
            self.assertIn("run_parton_classifier_training.sh", command_line)
            self.assertIn("--only-q2 10", command_line)
            self.assertIn("--max-jets-per-q2 25", command_line)
            self.assertIn("--gradient-accumulation-steps 3", command_line)

    def test_batch_dry_run_prints_sbatch_submission(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            workdir = Path(tmpdir) / "work"
            output_dir = Path(tmpdir) / "runs"

            result = subprocess.run(
                [
                    "bash",
                    str(PROJECT_ROOT / "run_parton_classifier_slurm.sh"),
                    "--workdir",
                    str(workdir),
                    "--output-dir",
                    str(output_dir),
                    "--dry-run",
                    "--quiet",
                ],
                cwd=PROJECT_ROOT,
                check=True,
                capture_output=True,
                text=True,
            )

            command_line = result.stdout.strip()
            self.assertTrue(command_line.startswith("DRY RUN: sbatch "))
            self.assertIn(str(output_dir / "run_parton_classifier.sbatch"), command_line)
            self.assertTrue((output_dir / "run_parton_classifier.sbatch").exists())


if __name__ == "__main__":
    unittest.main()
