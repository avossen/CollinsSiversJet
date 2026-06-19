"""Integration-style tests for the preprocessing shell wrapper."""

from __future__ import annotations

import os
import stat
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class RunCollinsSiversPreprocessShellTest(unittest.TestCase):
    """Check shell-wrapper argument plumbing around download coverage."""

    def test_test_files_coverage_fraction_uses_successful_over_total_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            fake_bin = tmp_path / "bin"
            fake_bin.mkdir()
            workdir = tmp_path / "work"
            capture_path = tmp_path / "python-args.txt"
            xrdcp_capture_path = tmp_path / "xrdcp-args.txt"

            rucio_path = fake_bin / "rucio"
            rucio_path.write_text(
                textwrap.dedent(
                    """\
                    #!/usr/bin/env bash
                    set -euo pipefail
                    command=$1
                    shift
                    case "$command" in
                      list-files)
                        printf '%s\n' \
                          '| epic:/mock/file1.root |' \
                          '| epic:/mock/file2.root |' \
                          '| epic:/mock/file3.root |' \
                          '| epic:/mock/file4.root |' \
                          '| epic:/mock/file5.root |'
                        ;;
                      replica)
                        did=${!#}
                        printf 'root://mock.example//store/%s\n' "${did##*/}"
                        ;;
                      download)
                        exit 99
                        ;;
                      *)
                        exit 2
                        ;;
                    esac
                    """
                ),
                encoding="utf-8",
            )
            rucio_path.chmod(rucio_path.stat().st_mode | stat.S_IXUSR)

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

            xrdcp_path = fake_bin / "xrdcp"
            xrdcp_path.write_text(
                textwrap.dedent(
                    """\
                    #!/usr/bin/env bash
                    set -euo pipefail
                    printf '%s\n' "$*" >> "$XRDCP_CAPTURE_FILE"
                    source_path=$2
                    target=${!#}
                    if [[ "$source_path" != *file1.root ]]; then
                      exit 1
                    fi
                    mkdir -p "$(dirname "$target")"
                    touch "$target"
                    """
                ),
                encoding="utf-8",
            )
            xrdcp_path.chmod(xrdcp_path.stat().st_mode | stat.S_IXUSR)

            env = os.environ.copy()
            env["PATH"] = f"{fake_bin}:{env['PATH']}"
            env["CAPTURE_FILE"] = str(capture_path)
            env["XRDCP_CAPTURE_FILE"] = str(xrdcp_capture_path)

            subprocess.run(
                [
                    "bash",
                    str(PROJECT_ROOT / "run_collins_sivers_preprocess.sh"),
                    "--workdir",
                    str(workdir),
                    "--local-only",
                    "--test",
                    "--test-files",
                    "2",
                    "--noLowQ2",
                    "--quiet",
                ],
                cwd=PROJECT_ROOT,
                env=env,
                check=True,
            )

            args = capture_path.read_text(encoding="utf-8").splitlines()
            self.assertIn("--q2-10-download-coverage", args)
            self.assertIn("--q2-100-download-coverage", args)
            self.assertIn("--q2-1000-download-coverage", args)
            self.assertIn("--training-output-template", args)
            self.assertIn("--only-q2", args)
            self.assertEqual(args[args.index("--q2-10-download-coverage") + 1], "0.2")
            self.assertEqual(args[args.index("--q2-100-download-coverage") + 1], "0.2")
            self.assertEqual(args[args.index("--q2-1000-download-coverage") + 1], "0.2")
            self.assertEqual(args[args.index("--training-output-template") + 1], str(workdir / "q2_{min_q2}_training.root"))
            self.assertIn("--q2-1000-input", args)
            self.assertEqual(args[args.index("--q2-1000-input") + 1], str(workdir / "q2_1000"))
            xrdcp_calls = xrdcp_capture_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(xrdcp_calls), 6)
            self.assertTrue(all(call.startswith("-f root://mock.example//store/file") for call in xrdcp_calls))

    def test_existing_files_in_workdir_contribute_to_coverage_fraction(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            fake_bin = tmp_path / "bin"
            fake_bin.mkdir()
            workdir = tmp_path / "work"
            capture_path = tmp_path / "python-args.txt"

            for q2_dir_name in ("q2_10", "q2_100", "q2_1000"):
                q2_dir = workdir / q2_dir_name
                q2_dir.mkdir(parents=True)
                for file_index in range(2, 6):
                    (q2_dir / f"file{file_index}.root").write_text("", encoding="utf-8")

            rucio_path = fake_bin / "rucio"
            rucio_path.write_text(
                textwrap.dedent(
                    """\
                    #!/usr/bin/env bash
                    set -euo pipefail
                    command=$1
                    shift
                    case "$command" in
                      list-files)
                        printf '%s\n' \
                          '| epic:/mock/file1.root |' \
                          '| epic:/mock/file2.root |' \
                          '| epic:/mock/file3.root |' \
                          '| epic:/mock/file4.root |' \
                          '| epic:/mock/file5.root |'
                        ;;
                      replica)
                        did=${!#}
                        printf 'root://mock.example//store/%s\n' "${did##*/}"
                        ;;
                      download)
                        exit 99
                        ;;
                      *)
                        exit 2
                        ;;
                    esac
                    """
                ),
                encoding="utf-8",
            )
            rucio_path.chmod(rucio_path.stat().st_mode | stat.S_IXUSR)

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

            xrdcp_path = fake_bin / "xrdcp"
            xrdcp_path.write_text(
                textwrap.dedent(
                    """\
                    #!/usr/bin/env bash
                    set -euo pipefail
                    target=${!#}
                    mkdir -p "$(dirname "$target")"
                    touch "$target"
                    """
                ),
                encoding="utf-8",
            )
            xrdcp_path.chmod(xrdcp_path.stat().st_mode | stat.S_IXUSR)

            env = os.environ.copy()
            env["PATH"] = f"{fake_bin}:{env['PATH']}"
            env["CAPTURE_FILE"] = str(capture_path)

            subprocess.run(
                [
                    "bash",
                    str(PROJECT_ROOT / "run_collins_sivers_preprocess.sh"),
                    "--workdir",
                    str(workdir),
                    "--local-only",
                    "--test",
                    "--test-files",
                    "2",
                    "--noLowQ2",
                    "--quiet",
                ],
                cwd=PROJECT_ROOT,
                env=env,
                check=True,
            )

            args = capture_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(args[args.index("--q2-10-download-coverage") + 1], "1")
            self.assertEqual(args[args.index("--q2-100-download-coverage") + 1], "1")
            self.assertEqual(args[args.index("--q2-1000-download-coverage") + 1], "1")
            self.assertEqual(args[args.index("--training-output-template") + 1], str(workdir / "q2_{min_q2}_training.root"))

    def test_only_q2_1000_runs_single_download_and_single_preprocess_input(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            fake_bin = tmp_path / "bin"
            fake_bin.mkdir()
            workdir = tmp_path / "work"
            capture_path = tmp_path / "python-args.txt"
            xrdcp_capture_path = tmp_path / "xrdcp-args.txt"

            rucio_path = fake_bin / "rucio"
            rucio_path.write_text(
                textwrap.dedent(
                    """\
                    #!/usr/bin/env bash
                    set -euo pipefail
                    command=$1
                    shift
                    case "$command" in
                      list-files)
                        printf '%s\n' \
                          '| epic:/mock/file1.root |' \
                          '| epic:/mock/file2.root |'
                        ;;
                      replica)
                        did=${!#}
                        printf 'root://mock.example//store/%s\n' "${did##*/}"
                        ;;
                      *)
                        exit 2
                        ;;
                    esac
                    """
                ),
                encoding="utf-8",
            )
            rucio_path.chmod(rucio_path.stat().st_mode | stat.S_IXUSR)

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

            xrdcp_path = fake_bin / "xrdcp"
            xrdcp_path.write_text(
                textwrap.dedent(
                    """\
                    #!/usr/bin/env bash
                    set -euo pipefail
                    printf '%s\n' "$*" >> "$XRDCP_CAPTURE_FILE"
                    target=${!#}
                    mkdir -p "$(dirname "$target")"
                    touch "$target"
                    """
                ),
                encoding="utf-8",
            )
            xrdcp_path.chmod(xrdcp_path.stat().st_mode | stat.S_IXUSR)

            env = os.environ.copy()
            env["PATH"] = f"{fake_bin}:{env['PATH']}"
            env["CAPTURE_FILE"] = str(capture_path)
            env["XRDCP_CAPTURE_FILE"] = str(xrdcp_capture_path)

            subprocess.run(
                [
                    "bash",
                    str(PROJECT_ROOT / "run_collins_sivers_preprocess.sh"),
                    "--workdir",
                    str(workdir),
                    "--local-only",
                    "--only-q2",
                    "1000",
                    "--quiet",
                ],
                cwd=PROJECT_ROOT,
                env=env,
                check=True,
            )

            args = capture_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(args.count("--only-q2"), 1)
            self.assertEqual(args[args.index("--only-q2") + 1], "1000")
            self.assertEqual(args[args.index("--training-output-template") + 1], str(workdir / "q2_{min_q2}_training.root"))
            self.assertIn("--q2-1000-input", args)
            self.assertNotIn("--q2-10-input", args)
            self.assertNotIn("--q2-100-input", args)
            self.assertNotIn("--q2-1-input", args)

            xrdcp_calls = xrdcp_capture_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(xrdcp_calls), 2)


if __name__ == "__main__":
    unittest.main()
