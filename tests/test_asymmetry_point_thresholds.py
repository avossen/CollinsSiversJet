"""Tests for the shared minimum-event filtering helpers."""

from __future__ import annotations

import sys
import unittest

from tests.helpers import fresh_import, install_fake_root


class IntegralOnlyHist:
    """Minimal histogram stub that only exposes ``Integral``."""

    def __init__(self, integral_value: float) -> None:
        self.integral_value = integral_value

    def Integral(self) -> float:
        return self.integral_value


class AsymmetryPointThresholdsTest(unittest.TestCase):
    """Validate the common projected-event threshold used by both asymmetries."""

    def setUp(self) -> None:
        self.previous_root = sys.modules.get("ROOT")
        install_fake_root()
        for module_name in (
            "collins_asymmetry_common",
            "sivers_asymmetry_common",
            "collins_common",
            "sivers_common",
            "analysis_binning",
            "luminosity_config",
        ):
            sys.modules.pop(module_name, None)
        self.collins = fresh_import("collins_asymmetry_common")
        self.sivers = fresh_import("sivers_asymmetry_common")

    def tearDown(self) -> None:
        sys.modules.pop("collins_asymmetry_common", None)
        sys.modules.pop("sivers_asymmetry_common", None)
        if self.previous_root is None:
            sys.modules.pop("ROOT", None)
        else:
            sys.modules["ROOT"] = self.previous_root

    def test_collins_threshold_requires_at_least_ten_projected_events(self) -> None:
        low_stats = [IntegralOnlyHist(value) for value in (2.0, 2.0, 2.0, 3.0)]
        enough_stats = [IntegralOnlyHist(value) for value in (2.0, 2.0, 2.0, 4.0)]

        self.assertFalse(self.collins.has_minimum_projected_events(*low_stats))
        self.assertTrue(self.collins.has_minimum_projected_events(*enough_stats))

    def test_sivers_threshold_requires_at_least_ten_projected_events(self) -> None:
        low_stats = [IntegralOnlyHist(value) for value in (1.5, 2.5, 2.0, 3.9)]
        enough_stats = [IntegralOnlyHist(value) for value in (1.5, 2.5, 2.0, 4.0)]

        self.assertFalse(self.sivers.has_minimum_projected_events(*low_stats))
        self.assertTrue(self.sivers.has_minimum_projected_events(*enough_stats))


if __name__ == "__main__":
    unittest.main()
