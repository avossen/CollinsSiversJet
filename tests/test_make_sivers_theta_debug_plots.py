"""Tests for the theta debug plotting helper."""

from __future__ import annotations

import sys
import types
import unittest

from tests.helpers import FakeTCanvas, FakeTH3, fresh_import, install_fake_root


class MakeSiversThetaDebugPlotsTest(unittest.TestCase):
    """Check the theta debug plot skips under-populated bins."""

    def setUp(self) -> None:
        self.previous_root = sys.modules.get("ROOT")
        install_fake_root()
        for module_name in ("makeSiversThetaDebugPlots", "sivers_common", "analysis_binning", "luminosity_config"):
            sys.modules.pop(module_name, None)
        self.module = fresh_import("makeSiversThetaDebugPlots")

    def tearDown(self) -> None:
        sys.modules.pop("makeSiversThetaDebugPlots", None)
        if self.previous_root is None:
            sys.modules.pop("ROOT", None)
        else:
            sys.modules["ROOT"] = self.previous_root

    def test_should_draw_projection_requires_positive_content_and_ten_entries(self) -> None:
        projection = sys.modules["ROOT"].TH1D("theta", "", 0)
        projection.integral_value = 1.0
        projection.entries = 9.0
        self.assertFalse(self.module.should_draw_projection(projection))

        projection.entries = 10.0
        self.assertTrue(self.module.should_draw_projection(projection))

        projection.integral_value = 0.0
        self.assertFalse(self.module.should_draw_projection(projection))

    def test_make_theta_debug_plot_skips_empty_and_low_stat_bins(self) -> None:
        theta_hist = FakeTH3("thetaVsXQ2", "", 0)
        theta_hist.projection_integrals[((1, 1), (1, 1))] = 12.0
        theta_hist.projection_entries[((1, 1), (1, 1))] = 12.0
        theta_hist.projection_integrals[((2, 2), (1, 1))] = 9.0
        theta_hist.projection_entries[((2, 2), (1, 1))] = 9.0
        theta_hist.projection_integrals[((3, 3), (1, 1))] = 0.0
        theta_hist.projection_entries[((3, 3), (1, 1))] = 0.0

        fake_file = types.SimpleNamespace(
            Get=lambda name: theta_hist if name == "thetaVsXQ2" else None,
            Close=lambda: None,
            IsZombie=lambda: False,
            GetName=lambda: "theta.root",
        )
        sys.modules["ROOT"].TFile.Open = lambda *args, **kwargs: fake_file

        self.module.make_theta_debug_plot("theta.root", normalize=True, print_plot=False)

        projections_by_name = {projection.name: projection for projection in theta_hist.projection_history}
        self.assertEqual(projections_by_name["theta_x1_q21"].draw_calls, ["hist"])
        self.assertEqual(projections_by_name["theta_x2_q21"].draw_calls, [])
        self.assertEqual(projections_by_name["theta_x3_q21"].draw_calls, [])
        self.assertAlmostEqual(projections_by_name["theta_x1_q21"].scaled_by, 1.0 / 12.0)
        self.assertIsNone(projections_by_name["theta_x2_q21"].scaled_by)

    def test_make_theta_debug_plot_writes_pdf_and_root_canvas_outputs(self) -> None:
        theta_hist = FakeTH3("thetaVsXQ2", "", 0)
        theta_hist.projection_integrals[((1, 1), (1, 1))] = 12.0
        theta_hist.projection_entries[((1, 1), (1, 1))] = 12.0

        fake_file = types.SimpleNamespace(
            Get=lambda name: theta_hist if name == "thetaVsXQ2" else None,
            Close=lambda: None,
            IsZombie=lambda: False,
            GetName=lambda: "theta.root",
        )
        sys.modules["ROOT"].TFile.Open = lambda *args, **kwargs: fake_file

        self.module.make_theta_debug_plot("theta.root", output_dir="plots", normalize=False, print_plot=True)

        self.assertEqual(
            FakeTCanvas.last_created.print_calls,
            ["plots/SiversJetThetaDebugGrid.pdf", "plots/SiversJetThetaDebugGrid.root"],
        )


if __name__ == "__main__":
    unittest.main()
