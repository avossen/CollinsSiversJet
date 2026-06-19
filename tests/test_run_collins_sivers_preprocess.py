"""Tests for the Collins/Sivers preprocessing workflow wrapper."""

from __future__ import annotations

import sys
import tempfile
import types
import unittest

from tests.helpers import fresh_import


class RunCollinsSiversPreprocessWorkflowTest(unittest.TestCase):
    """Ensure the skim-building wrapper invokes the Q² stages in order."""

    def test_run_preprocess_workflow_calls_build_skim_for_each_q2(self) -> None:
        call_log = []

        def build_skim(*args, **kwargs):
            call_log.append((args, kwargs))

        fake_modules = {
            "collinsSiversJetSkim": types.SimpleNamespace(build_skim=build_skim),
        }

        previous = {name: sys.modules.get(name) for name in fake_modules}
        sys.modules.update(fake_modules)
        try:
            module = fresh_import("run_collins_sivers_preprocess")
            with tempfile.TemporaryDirectory() as tmpdir:
                module.run_preprocess_workflow(
                    q2_inputs={1: "q2_1.root", 10: "q2_10.root", 100: "q2_100.root", 1000: "q2_1000.root"},
                    skim_output_template=f"{tmpdir}/q2_{{min_q2}}_skim.root",
                    training_output_template=f"{tmpdir}/q2_{{min_q2}}_training.root",
                    max_events=1234,
                    download_coverage_fractions={1: 0.9, 10: 0.8, 100: 0.7, 1000: 0.6},
                )

            self.assertEqual(
                call_log,
                [
                    (("q2_1.root", f"{tmpdir}/q2_1_skim.root", 1), {"training_output": f"{tmpdir}/q2_1_training.root", "max_events": 1234, "download_coverage_fraction": 0.9}),
                    (("q2_10.root", f"{tmpdir}/q2_10_skim.root", 10), {"training_output": f"{tmpdir}/q2_10_training.root", "max_events": 1234, "download_coverage_fraction": 0.8}),
                    (("q2_100.root", f"{tmpdir}/q2_100_skim.root", 100), {"training_output": f"{tmpdir}/q2_100_training.root", "max_events": 1234, "download_coverage_fraction": 0.7}),
                    (("q2_1000.root", f"{tmpdir}/q2_1000_skim.root", 1000), {"training_output": f"{tmpdir}/q2_1000_training.root", "max_events": 1234, "download_coverage_fraction": 0.6}),
                ],
            )
        finally:
            for name, old_module in previous.items():
                if old_module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = old_module

    def test_run_preprocess_workflow_skips_q2_1_when_requested(self) -> None:
        call_log = []

        def build_skim(*args, **kwargs):
            call_log.append((args, kwargs))

        fake_modules = {
            "collinsSiversJetSkim": types.SimpleNamespace(build_skim=build_skim),
        }

        previous = {name: sys.modules.get(name) for name in fake_modules}
        sys.modules.update(fake_modules)
        try:
            module = fresh_import("run_collins_sivers_preprocess")
            with tempfile.TemporaryDirectory() as tmpdir:
                module.run_preprocess_workflow(
                    q2_inputs={10: "q2_10.root", 100: "q2_100.root", 1000: "q2_1000.root"},
                    skim_output_template=f"{tmpdir}/q2_{{min_q2}}_skim.root",
                    training_output_template=f"{tmpdir}/q2_{{min_q2}}_training.root",
                )

            self.assertEqual(
                call_log,
                [
                    (("q2_10.root", f"{tmpdir}/q2_10_skim.root", 10), {"training_output": f"{tmpdir}/q2_10_training.root", "max_events": None, "download_coverage_fraction": 1.0}),
                    (("q2_100.root", f"{tmpdir}/q2_100_skim.root", 100), {"training_output": f"{tmpdir}/q2_100_training.root", "max_events": None, "download_coverage_fraction": 1.0}),
                    (("q2_1000.root", f"{tmpdir}/q2_1000_skim.root", 1000), {"training_output": f"{tmpdir}/q2_1000_training.root", "max_events": None, "download_coverage_fraction": 1.0}),
                ],
            )
        finally:
            for name, old_module in previous.items():
                if old_module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = old_module


class RunCollinsSiversPreprocessCliTest(unittest.TestCase):
    """Check CLI argument validation for subset runs."""

    def test_parse_args_allows_running_only_q2_1000(self) -> None:
        module = fresh_import("run_collins_sivers_preprocess")
        original_argv = sys.argv[:]
        try:
            sys.argv = [
                "run_collins_sivers_preprocess.py",
                "--only-q2",
                "1000",
                "--q2-1000-input",
                "q2_1000.root",
            ]
            args = module.parse_args()
        finally:
            sys.argv = original_argv

        self.assertEqual(args.selected_q2_values, [1000])
        self.assertEqual(args.q2_1000_input, "q2_1000.root")

    def test_parse_args_rejects_missing_selected_q2_input(self) -> None:
        module = fresh_import("run_collins_sivers_preprocess")
        original_argv = sys.argv[:]
        try:
            sys.argv = [
                "run_collins_sivers_preprocess.py",
                "--only-q2",
                "1000",
            ]
            with self.assertRaises(SystemExit):
                module.parse_args()
        finally:
            sys.argv = original_argv

    def test_parse_args_rejects_training_template_without_q2_placeholder(self) -> None:
        module = fresh_import("run_collins_sivers_preprocess")
        original_argv = sys.argv[:]
        try:
            sys.argv = [
                "run_collins_sivers_preprocess.py",
                "--only-q2",
                "1000",
                "--q2-1000-input",
                "q2_1000.root",
                "--training-output-template",
                "training.root",
            ]
            with self.assertRaises(ValueError):
                module.parse_args()
        finally:
            sys.argv = original_argv


if __name__ == "__main__":
    unittest.main()
