"""Integration-style tests for the analysis shell wrapper."""

from __future__ import annotations

import os
import stat
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class RunCollinsSiversAnalysisShellTest(unittest.TestCase):
    """Check shell-wrapper argument plumbing for the downstream workflow."""

    def test_local_only_forwards_q2_1000_skim_input(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            fake_bin = tmp_path / "bin"
            fake_bin.mkdir()
            workdir = tmp_path / "work"
            capture_path = tmp_path / "python-args.txt"

            python_path = fake_bin / "python"
            python_path.write_text(
                textwrap.dedent(
                    """\
                    #!/usr/bin/env bash
                    set -euo pipefail
                    printf '%s\n' "$@" > "$CAPTURE_FILE"
                    """
                ),
                encoding="utf-8",
            )
            python_path.chmod(python_path.stat().st_mode | stat.S_IXUSR)

            env = os.environ.copy()
            env["PATH"] = f"{fake_bin}:{env['PATH']}"
            env["CAPTURE_FILE"] = str(capture_path)

            subprocess.run(
                [
                    "bash",
                    str(PROJECT_ROOT / "run_collins_sivers_analysis.sh"),
                    "--workdir",
                    str(workdir),
                    "--local-only",
                    "--noLowQ2",
                    "--quiet",
                ],
                cwd=PROJECT_ROOT,
                env=env,
                check=True,
            )

            args = capture_path.read_text(encoding="utf-8").splitlines()
            self.assertIn("--q2-1000-input", args)
            self.assertEqual(args[args.index("--q2-1000-input") + 1], str(workdir / "q2_1000_skim.root"))

    def test_local_only_forwards_force_unity_download_coverage(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            fake_bin = tmp_path / "bin"
            fake_bin.mkdir()
            workdir = tmp_path / "work"
            capture_path = tmp_path / "python-args.txt"

            python_path = fake_bin / "python"
            python_path.write_text(
                textwrap.dedent(
                    """\
                    #!/usr/bin/env bash
                    set -euo pipefail
                    printf '%s\n' "$@" > "$CAPTURE_FILE"
                    """
                ),
                encoding="utf-8",
            )
            python_path.chmod(python_path.stat().st_mode | stat.S_IXUSR)

            env = os.environ.copy()
            env["PATH"] = f"{fake_bin}:{env['PATH']}"
            env["CAPTURE_FILE"] = str(capture_path)

            subprocess.run(
                [
                    "bash",
                    str(PROJECT_ROOT / "run_collins_sivers_analysis.sh"),
                    "--workdir",
                    str(workdir),
                    "--local-only",
                    "--noLowQ2",
                    "--force-unity-download-coverage",
                    "--quiet",
                ],
                cwd=PROJECT_ROOT,
                env=env,
                check=True,
            )

            args = capture_path.read_text(encoding="utf-8").splitlines()
            self.assertIn("--force-unity-download-coverage", args)


if __name__ == "__main__":
    unittest.main()
