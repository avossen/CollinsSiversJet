"""Integration-style tests for the local parton-classifier wrapper."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class RunPartonClassifierTrainingShellTest(unittest.TestCase):
    """Check command construction for the local training wrapper."""

    def test_dry_run_forwards_limit_flags(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            workdir = Path(tmpdir) / "work"
            output_dir = Path(tmpdir) / "runs"

            result = subprocess.run(
                [
                    "bash",
                    str(PROJECT_ROOT / "run_parton_classifier_training.sh"),
                    "--workdir",
                    str(workdir),
                    "--output-dir",
                    str(output_dir),
                    "--only-q2",
                    "100",
                    "--max-jets-per-q2",
                    "50",
                    "--epochs",
                    "3",
                    "--gradient-accumulation-steps",
                    "4",
                    "--dry-run",
                    "--quiet",
                ],
                cwd=PROJECT_ROOT,
                check=True,
                capture_output=True,
                text=True,
            )

            command_line = result.stdout.strip()
            self.assertTrue(command_line.startswith("DRY RUN:"))
            self.assertIn("train_parton_set_transformer.py", command_line)
            self.assertIn("--workdir", command_line)
            self.assertIn(str(workdir), command_line)
            self.assertIn("--output-dir", command_line)
            self.assertIn(str(output_dir), command_line)
            self.assertIn("--only-q2 100", command_line)
            self.assertIn("--max-jets-per-q2 50", command_line)
            self.assertIn("--epochs 3", command_line)
            self.assertIn("--gradient-accumulation-steps 4", command_line)


if __name__ == "__main__":
    unittest.main()
