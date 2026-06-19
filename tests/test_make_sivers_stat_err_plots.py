"""Tests for the Sivers stat-error plotting helpers."""

from __future__ import annotations

import math
import sys
import types
import unittest

from tests.helpers import FakeTCanvas, FakeTGraphErrors, fresh_import, install_fake_root


class MakeSiversStatErrPlotsTest(unittest.TestCase):
    """Cover the x-axis handling for the Sivers stat-error plots."""

    def setUp(self) -> None:
        self.previous_root = sys.modules.get("ROOT")
        install_fake_root()
        for module_name in ("makeSiversStatErrPlots", "sivers_asymmetry_common", "sivers_common", "luminosity_config", "collins_common"):
            sys.modules.pop(module_name, None)
        self.module = fresh_import("makeSiversStatErrPlots")

    def tearDown(self) -> None:
        sys.modules.pop("makeSiversStatErrPlots", None)
        if self.previous_root is None:
            sys.modules.pop("ROOT", None)
        else:
            sys.modules["ROOT"] = self.previous_root

    def test_log_x_display_positions_use_geometric_bin_centers(self) -> None:
        positions = self.module.display_positions(self.module.XRANGES, use_log_scale=True)
        self.assertAlmostEqual(positions[0], math.sqrt(self.module.XRANGES[0] * self.module.XRANGES[1]))

    def test_draw_graph_uses_log_x_for_x_observable(self) -> None:
        source_graph = FakeTGraphErrors()
        for point_index, x_val in enumerate((0.001, 0.01, 0.1)):
            source_graph.SetPoint(point_index, x_val, 0.2)
            source_graph.SetPointError(point_index, 0.0, 0.01)

        fake_file = types.SimpleNamespace(
            Get=lambda name: source_graph if name == "JetElectronAsymmetry" else None,
            Close=lambda: None,
        )
        sys.modules["ROOT"].TFile.Open = lambda *args, **kwargs: fake_file

        self.module.draw_graph(
            "dummy.root",
            "dummy.pdf",
            "x",
            "x",
            "Jet-electron Sivers asymmetry",
            10.0,
            "10x130",
        )

        self.assertTrue(FakeTCanvas.last_created.logx)
        self.assertEqual(FakeTCanvas.last_created.print_calls, ["dummy.pdf", "dummy.root"])

    def test_build_projected_graph_preserves_actual_bin_positions_when_bins_are_missing(self) -> None:
        source_graph = FakeTGraphErrors()
        x_value = 0.5 * (self.module.XRANGES[5] + self.module.XRANGES[6])
        source_graph.SetPoint(0, x_value, 0.2)
        source_graph.SetPointError(0, 0.0, 0.02)

        projected = self.module.build_projected_graph(
            source_graph,
            bins=self.module.XRANGES,
            use_log_scale=True,
        )

        expected_position = self.module.display_positions(
            self.module.XRANGES,
            use_log_scale=True,
        )[5]
        self.assertAlmostEqual(projected.points[0][0], expected_position)
        self.assertEqual(projected.points[0][1], 0.0)
        self.assertEqual(projected.errors[0], (0.0, 0.02))

    def test_capped_y_axis_limit_preserves_small_autoscaled_ranges(self) -> None:
        graph = FakeTGraphErrors()
        graph.SetPoint(0, 0.01, 0.0)
        graph.SetPointError(0, 0.0, 0.01)

        self.assertAlmostEqual(self.module.capped_y_axis_limit(graph), 0.02)

    def test_capped_y_axis_limit_stays_fixed_for_large_uncertainties(self) -> None:
        graph = FakeTGraphErrors()
        graph.SetPoint(0, 0.01, 0.0)
        graph.SetPointError(0, 0.0, 0.12)

        self.assertEqual(self.module.capped_y_axis_limit(graph), 0.02)


if __name__ == "__main__":
    unittest.main()
