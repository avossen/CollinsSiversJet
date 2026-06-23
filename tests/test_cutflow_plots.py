"""Tests for cutflow percentage histogram helpers."""

from __future__ import annotations

import sys
import unittest

from tests.helpers import FakeTCanvas, fresh_import, install_fake_root


class _FakeFile:
    def __init__(self) -> None:
        self.cd_calls = 0

    def cd(self) -> None:
        self.cd_calls += 1


class CutflowPlotsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.previous_root = sys.modules.get("ROOT")
        install_fake_root()
        sys.modules.pop("cutflow_plots", None)
        self.module = fresh_import("cutflow_plots")

    def tearDown(self) -> None:
        sys.modules.pop("cutflow_plots", None)
        if self.previous_root is None:
            sys.modules.pop("ROOT", None)
        else:
            sys.modules["ROOT"] = self.previous_root

    def test_build_cut_percentage_histogram_records_labels_and_percentages(self) -> None:
        histogram = self.module.build_cut_percentage_histogram(
            "skimJetCutPercentages",
            "Skim jet cut rejections",
            [
                self.module.CutStepSummary("Jet E < 5", input_count=100, rejected_count=12),
                self.module.CutStepSummary("Jet pT range", input_count=88, rejected_count=8),
            ],
        )

        self.assertEqual(histogram.GetXaxis().labels, {1: "Jet E < 5", 2: "Jet pT range"})
        self.assertAlmostEqual(histogram.GetBinContent(1), 12.0)
        self.assertAlmostEqual(histogram.GetBinContent(2), 100.0 * 8.0 / 88.0)

    def test_write_cut_percentage_products_writes_histogram_and_canvas_outputs(self) -> None:
        output_file = _FakeFile()

        histogram = self.module.write_cut_percentage_products(
            output_file,
            "plots/skim_event_cut_percentages.pdf",
            "skimEventCutPercentages",
            "Skim event cut rejections",
            [self.module.CutStepSummary("Missing reco DIS", input_count=25, rejected_count=5)],
        )

        self.assertEqual(output_file.cd_calls, 1)
        self.assertEqual(histogram.GetName(), "skimEventCutPercentages")
        self.assertEqual(
            FakeTCanvas.last_created.print_calls,
            ["plots/skim_event_cut_percentages.pdf", "plots/skim_event_cut_percentages.root"],
        )


if __name__ == "__main__":
    unittest.main()
