"""Tests for the combined Collins/Sivers workflow wrapper."""

from __future__ import annotations

import sys
import tempfile
import types
import unittest
from pathlib import Path

from tests.helpers import fresh_import


class RunCollinsSiversWorkflowTest(unittest.TestCase):
    """Ensure the wrapper invokes each analysis stage in the expected order."""

    def test_run_full_workflow_calls_all_stages_in_order(self) -> None:
        call_log = []

        def log(name):
            def inner(*args, **kwargs):
                call_log.append((name, args, kwargs))

            return inner

        fake_modules = {
            "collinsSiversJetQA": types.SimpleNamespace(run_analysis=log("run_analysis")),
            "combineCollinsSiversSimulation": types.SimpleNamespace(combine=log("combine")),
            "collins_asymmetry_common": types.SimpleNamespace(run_species=log("run_species")),
            "SiversJetAsymmetry_StatErr": types.SimpleNamespace(SiversJetAsymmetry_StatErr=log("sivers_asymmetry")),
            "makeStatErrPlots_piKP": types.SimpleNamespace(run_all_standard_plots=log("collins_plots")),
            "makeSiversStatErrPlots": types.SimpleNamespace(make_plot=log("sivers_plot")),
            "makeSiversThetaDebugPlots": types.SimpleNamespace(make_theta_debug_plot=log("theta_plot")),
            "makeResolutionPlots": types.SimpleNamespace(make_resolution_plots=log("resolution_plots")),
        }

        previous = {name: sys.modules.get(name) for name in fake_modules}
        sys.modules.update(fake_modules)
        try:
            module = fresh_import("run_collins_sivers_workflow")
            with tempfile.TemporaryDirectory() as tmpdir:
                asymmetry_dir = f"{tmpdir}/asymmetry"
                result_dir = f"{tmpdir}/resultPlots"
                module.run_full_workflow(
                    q2_inputs={1: "q2_1.root", 10: "q2_10.root", 100: "q2_100.root", 1000: "q2_1000.root"},
                    q2_output_template="sample_{min_q2}.root",
                    combined_output=f"{tmpdir}/Combined.root",
                    asymmetry_dir=asymmetry_dir,
                    result_dir=result_dir,
                    print_plots=False,
                )

                self.assertEqual(
                    [entry[0] for entry in call_log],
                    [
                        "run_analysis",
                        "run_analysis",
                        "run_analysis",
                        "run_analysis",
                        "combine",
                        "run_species",
                        "run_species",
                        "run_species",
                        "sivers_asymmetry",
                        "collins_plots",
                        "sivers_plot",
                        "theta_plot",
                        "resolution_plots",
                    ],
                )
                self.assertEqual(call_log[4][2]["projected_lumi_fb"], 10.0)
                self.assertEqual(call_log[4][2]["beam_config"], "10x130")
                self.assertNotIn("download_summary_path", call_log[4][2])
                self.assertEqual(call_log[9][2]["projected_lumi_fb"], 10.0)
                self.assertEqual(call_log[9][2]["beam_config"], "10x130")
                self.assertEqual(call_log[10][2]["projected_lumi_fb"], 10.0)
                self.assertEqual(call_log[10][2]["beam_config"], "10x130")
                self.assertTrue(Path(asymmetry_dir).is_dir())
                self.assertTrue(Path(result_dir).is_dir())
        finally:
            for name, old_module in previous.items():
                if old_module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = old_module

    def test_run_full_workflow_skips_q2_1_when_no_low_q2(self) -> None:
        call_log = []

        def log(name):
            def inner(*args, **kwargs):
                call_log.append((name, args, kwargs))

            return inner

        fake_modules = {
            "collinsSiversJetQA": types.SimpleNamespace(run_analysis=log("run_analysis")),
            "combineCollinsSiversSimulation": types.SimpleNamespace(combine=log("combine")),
            "collins_asymmetry_common": types.SimpleNamespace(run_species=log("run_species")),
            "SiversJetAsymmetry_StatErr": types.SimpleNamespace(SiversJetAsymmetry_StatErr=log("sivers_asymmetry")),
            "makeStatErrPlots_piKP": types.SimpleNamespace(run_all_standard_plots=log("collins_plots")),
            "makeSiversStatErrPlots": types.SimpleNamespace(make_plot=log("sivers_plot")),
            "makeSiversThetaDebugPlots": types.SimpleNamespace(make_theta_debug_plot=log("theta_plot")),
            "makeResolutionPlots": types.SimpleNamespace(make_resolution_plots=log("resolution_plots")),
        }

        previous = {name: sys.modules.get(name) for name in fake_modules}
        sys.modules.update(fake_modules)
        try:
            module = fresh_import("run_collins_sivers_workflow")
            with tempfile.TemporaryDirectory() as tmpdir:
                asymmetry_dir = f"{tmpdir}/asymmetry"
                result_dir = f"{tmpdir}/resultPlots"
                module.run_full_workflow(
                    q2_inputs={10: "q2_10.root", 100: "q2_100.root", 1000: "q2_1000.root"},
                    q2_output_template="sample_{min_q2}.root",
                    combined_output=f"{tmpdir}/Combined.root",
                    asymmetry_dir=asymmetry_dir,
                    result_dir=result_dir,
                    print_plots=False,
                )

                self.assertEqual(
                    [entry[0] for entry in call_log],
                    [
                        "run_analysis",
                        "run_analysis",
                        "run_analysis",
                        "combine",
                        "run_species",
                        "run_species",
                        "run_species",
                        "sivers_asymmetry",
                        "collins_plots",
                        "sivers_plot",
                        "theta_plot",
                        "resolution_plots",
                    ],
                )
                self.assertEqual(call_log[3][2]["projected_lumi_fb"], 10.0)
                self.assertEqual(call_log[3][2]["beam_config"], "10x130")
                self.assertNotIn("download_summary_path", call_log[3][2])
                self.assertTrue(Path(asymmetry_dir).is_dir())
                self.assertTrue(Path(result_dir).is_dir())
        finally:
            for name, old_module in previous.items():
                if old_module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = old_module

    def test_run_full_workflow_forwards_weighting_configuration_to_combine(self) -> None:
        call_log = []

        def log(name):
            def inner(*args, **kwargs):
                call_log.append((name, args, kwargs))

            return inner

        fake_modules = {
            "collinsSiversJetQA": types.SimpleNamespace(run_analysis=log("run_analysis")),
            "combineCollinsSiversSimulation": types.SimpleNamespace(combine=log("combine")),
            "collins_asymmetry_common": types.SimpleNamespace(run_species=log("run_species")),
            "SiversJetAsymmetry_StatErr": types.SimpleNamespace(SiversJetAsymmetry_StatErr=log("sivers_asymmetry")),
            "makeStatErrPlots_piKP": types.SimpleNamespace(run_all_standard_plots=log("collins_plots")),
            "makeSiversStatErrPlots": types.SimpleNamespace(make_plot=log("sivers_plot")),
            "makeSiversThetaDebugPlots": types.SimpleNamespace(make_theta_debug_plot=log("theta_plot")),
            "makeResolutionPlots": types.SimpleNamespace(make_resolution_plots=log("resolution_plots")),
        }

        previous = {name: sys.modules.get(name) for name in fake_modules}
        sys.modules.update(fake_modules)
        try:
            module = fresh_import("run_collins_sivers_workflow")
            with tempfile.TemporaryDirectory() as tmpdir:
                module.run_full_workflow(
                    q2_inputs={10: "q2_10.root", 100: "q2_100.root", 1000: "q2_1000.root"},
                    q2_output_template="sample_{min_q2}.root",
                    combined_output=f"{tmpdir}/Combined.root",
                    asymmetry_dir=f"{tmpdir}/asymmetry",
                    result_dir=f"{tmpdir}/resultPlots",
                    print_plots=False,
                    projected_lumi_fb=42.0,
                    beam_config="18x275",
                )

                self.assertEqual(call_log[3][0], "combine")
                self.assertEqual(call_log[3][2]["projected_lumi_fb"], 42.0)
                self.assertEqual(call_log[3][2]["beam_config"], "18x275")
                self.assertEqual(call_log[3][2]["min_q2_values"], [10, 100, 1000])
        finally:
            for name, old_module in previous.items():
                if old_module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = old_module

    def test_run_full_workflow_can_force_unity_download_coverage(self) -> None:
        call_log = []

        def log(name):
            def inner(*args, **kwargs):
                call_log.append((name, args, kwargs))

            return inner

        fake_modules = {
            "collinsSiversJetQA": types.SimpleNamespace(run_analysis=log("run_analysis")),
            "combineCollinsSiversSimulation": types.SimpleNamespace(combine=log("combine")),
            "collins_asymmetry_common": types.SimpleNamespace(run_species=log("run_species")),
            "SiversJetAsymmetry_StatErr": types.SimpleNamespace(SiversJetAsymmetry_StatErr=log("sivers_asymmetry")),
            "makeStatErrPlots_piKP": types.SimpleNamespace(run_all_standard_plots=log("collins_plots")),
            "makeSiversStatErrPlots": types.SimpleNamespace(make_plot=log("sivers_plot")),
            "makeSiversThetaDebugPlots": types.SimpleNamespace(make_theta_debug_plot=log("theta_plot")),
            "makeResolutionPlots": types.SimpleNamespace(make_resolution_plots=log("resolution_plots")),
        }

        previous = {name: sys.modules.get(name) for name in fake_modules}
        sys.modules.update(fake_modules)
        try:
            module = fresh_import("run_collins_sivers_workflow")
            with tempfile.TemporaryDirectory() as tmpdir:
                module.run_full_workflow(
                    q2_inputs={10: "q2_10.root", 100: "q2_100.root", 1000: "q2_1000.root"},
                    q2_output_template="sample_{min_q2}.root",
                    combined_output=f"{tmpdir}/Combined.root",
                    asymmetry_dir=f"{tmpdir}/asymmetry",
                    result_dir=f"{tmpdir}/resultPlots",
                    print_plots=False,
                    force_unity_download_coverage=True,
                )

                self.assertEqual(call_log[3][0], "combine")
                self.assertTrue(call_log[3][2]["force_unity_download_coverage"])
        finally:
            for name, old_module in previous.items():
                if old_module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = old_module


if __name__ == "__main__":
    unittest.main()
