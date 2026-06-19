"""Tests for the Collins stat-error plotting helpers."""

from __future__ import annotations

import math
import sys
import unittest

from tests.helpers import FakeTCanvas, fresh_import, install_fake_root


class MakeStatErrPlotsPiKPTest(unittest.TestCase):
    """Cover the display-position logic used by the combined Pi/K plots."""

    def setUp(self) -> None:
        self.previous_root = sys.modules.get("ROOT")
        install_fake_root()
        for module_name in ("makeStatErrPlots_piKP", "collins_common", "collins_asymmetry_common", "luminosity_config"):
            sys.modules.pop(module_name, None)
        self.module = fresh_import("makeStatErrPlots_piKP")

    def tearDown(self) -> None:
        sys.modules.pop("makeStatErrPlots_piKP", None)
        if self.previous_root is None:
            sys.modules.pop("ROOT", None)
        else:
            sys.modules["ROOT"] = self.previous_root

    def test_log_x_display_positions_use_geometric_bin_centers(self) -> None:
        positions = self.module.display_positions(self.module.XRANGES, use_log_scale=True)

        expected = math.sqrt(self.module.XRANGES[0] * self.module.XRANGES[1])
        self.assertAlmostEqual(positions[0], expected)

    def test_log_x_combined_offsets_stay_inside_each_bin_and_remain_ordered(self) -> None:
        positions = [
            self.module.display_positions(
                self.module.XRANGES,
                use_log_scale=True,
                offset_index=offset_index,
                n_offsets=4,
            )[0]
            for offset_index in range(4)
        ]

        self.assertEqual(positions, sorted(positions))
        self.assertGreater(positions[0], self.module.XRANGES[0])
        self.assertLess(positions[-1], self.module.XRANGES[1])

    def test_build_projected_graph_applies_requested_offset_positions(self) -> None:
        source_graph = sys.modules["ROOT"].TGraphErrors()
        for point_index in range(len(self.module.XRANGES) - 1):
            source_graph.SetPoint(point_index, float(point_index), 0.25)
            source_graph.SetPointError(point_index, 0.0, 0.01 * (point_index + 1))

        projected = self.module.build_projected_graph(
            source_graph,
            bins=self.module.XRANGES,
            use_log_scale=True,
            offset_index=2,
            n_offsets=4,
        )

        expected_positions = self.module.display_positions(
            self.module.XRANGES,
            use_log_scale=True,
            offset_index=2,
            n_offsets=4,
        )
        self.assertAlmostEqual(projected.points[0][0], expected_positions[0])
        self.assertEqual(projected.points[0][1], 0.0)
        self.assertEqual(projected.errors[0], (0.0, 0.01))

    def test_build_projected_graph_preserves_actual_bin_positions_when_bins_are_missing(self) -> None:
        source_graph = sys.modules["ROOT"].TGraphErrors()
        x_value = 0.5 * (self.module.XRANGES[3] + self.module.XRANGES[4])
        source_graph.SetPoint(0, x_value, 0.25)
        source_graph.SetPointError(0, 0.0, 0.03)

        projected = self.module.build_projected_graph(
            source_graph,
            bins=self.module.XRANGES,
            use_log_scale=True,
            offset_index=1,
            n_offsets=4,
        )

        expected_position = self.module.display_positions(
            self.module.XRANGES,
            use_log_scale=True,
            offset_index=1,
            n_offsets=4,
        )[3]
        self.assertAlmostEqual(projected.points[0][0], expected_position)
        self.assertEqual(projected.points[0][1], 0.0)
        self.assertEqual(projected.errors[0], (0.0, 0.03))

    def test_capped_y_axis_limit_preserves_small_autoscaled_ranges(self) -> None:
        graph = sys.modules["ROOT"].TGraphErrors()
        graph.SetPoint(0, 0.1, 0.0)
        graph.SetPointError(0, 0.0, 0.02)

        self.assertAlmostEqual(self.module.capped_y_axis_limit([graph]), 0.02)

    def test_capped_y_axis_limit_stays_fixed_for_large_uncertainties(self) -> None:
        graph = sys.modules["ROOT"].TGraphErrors()
        graph.SetPoint(0, 0.1, 0.0)
        graph.SetPointError(0, 0.0, 0.2)

        self.assertEqual(self.module.capped_y_axis_limit([graph]), 0.02)

    def test_save_canvas_outputs_writes_pdf_and_root(self) -> None:
        canvas = sys.modules["ROOT"].TCanvas("collins_plot", "collins_plot", 900, 700)
        self.module.save_canvas_outputs(canvas, "collins_plot.pdf")

        self.assertEqual(FakeTCanvas.last_created.print_calls, ["collins_plot.pdf", "collins_plot.root"])


if __name__ == "__main__":
    unittest.main()
