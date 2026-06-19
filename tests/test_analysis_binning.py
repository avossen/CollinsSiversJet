"""Tests for the shared analysis bin definitions."""

from __future__ import annotations

import unittest

from analysis_binning import ANALYSIS_Q2_BINS, ANALYSIS_X_BINS, COLLINS_Z_BINS, QT_OVER_PT_E_BINS, find_bin


class AnalysisBinningTest(unittest.TestCase):
    """Check the halved binning scheme requested for the analysis."""

    def test_halved_edges_match_requested_scheme(self) -> None:
        self.assertEqual(
            list(ANALYSIS_X_BINS),
            [1.0e-4, 2.154e-4, 4.641e-4, 1.0e-3, 2.154e-3, 4.641e-3, 1.0e-2, 2.154e-2, 4.641e-2, 1.0e-1, 2.154e-1, 4.641e-1, 1.0],
        )
        self.assertEqual(list(ANALYSIS_Q2_BINS), [1.0, 10.0, 100.0, 1000.0, 10000.0])
        self.assertEqual(list(COLLINS_Z_BINS), [0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0])
        self.assertEqual(list(QT_OVER_PT_E_BINS), [0.0, 0.1, 0.2, 0.3, 1.0])

    def test_find_bin_uses_closed_open_intervals_with_last_edge_inclusive(self) -> None:
        self.assertEqual(find_bin(ANALYSIS_X_BINS, 1.0e-4), 0)
        self.assertEqual(find_bin(ANALYSIS_X_BINS, 2.154e-4), 1)
        self.assertEqual(find_bin(ANALYSIS_Q2_BINS, 10000.0), len(ANALYSIS_Q2_BINS) - 2)
        self.assertEqual(find_bin(COLLINS_Z_BINS, -0.1), -1)


if __name__ == "__main__":
    unittest.main()
