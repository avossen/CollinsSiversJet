"""Integration-style tests for the combined SLURM shell wrapper."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class RunCollinsSiversSlurmShellTest(unittest.TestCase):
    """Check wrapper command construction for preprocess-only Q2 selection."""

    def test_local_only_dry_run_forwards_only_q2_to_preprocess(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            workdir = Path(tmpdir) / "work"

            result = subprocess.run(
                [
                    "bash",
                    str(PROJECT_ROOT / "run_collins_sivers_slurm.sh"),
                    "--workdir",
                    str(workdir),
                    "--local-only",
                    "--dry-run",
                    "--only-q2",
                    "1000",
                    "--quiet",
                ],
                cwd=PROJECT_ROOT,
                check=True,
                capture_output=True,
                text=True,
            )

            stdout_lines = [line for line in result.stdout.splitlines() if line.startswith("DRY RUN:")]
            self.assertEqual(len(stdout_lines), 2)
            preprocess_line, analysis_line = stdout_lines

            self.assertIn("run_collins_sivers_preprocess.sh", preprocess_line)
            self.assertIn("--only-q2 1000", preprocess_line)
            self.assertIn("run_collins_sivers_analysis.sh", analysis_line)
            self.assertNotIn("--only-q2", analysis_line)


if __name__ == "__main__":
    unittest.main()
