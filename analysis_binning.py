#!/usr/bin/env python3
"""Shared analysis bin definitions and lightweight binning helpers."""

from __future__ import annotations

from array import array


ANALYSIS_X_BINS = array(
    "d",
    [
        1.0e-4,
        2.154e-4,
        4.641e-4,
        1.0e-3,
        2.154e-3,
        4.641e-3,
        1.0e-2,
        2.154e-2,
        4.641e-2,
        1.0e-1,
        2.154e-1,
        4.641e-1,
        1.0,
    ],
)
ANALYSIS_Q2_BINS = array("d", [1.0, 10.0, 100.0, 1000.0, 10000.0])
COLLINS_Z_BINS = array("d", [0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0])
REFERENCE_PT_BINS = array("d", [0.0, 0.1, 0.3, 0.7, 1.2, 1.8, 4.0])
QT_OVER_PT_E_BINS = array("d", [0.0, 0.1, 0.2, 0.3, 1.0])


def midpoint(bins: array, index: int) -> float:
    """Return the center of the requested closed-open bin."""
    return 0.5 * (bins[index] + bins[index + 1])


def bin_label(bins: array, index: int, value_format: str = ".3g") -> str:
    """Format one bin as a human-readable range label."""
    return f"{bins[index]:{value_format}} to {bins[index + 1]:{value_format}}"


def find_bin(bins: array, value: float) -> int:
    """Return the closed-open bin index for ``value``, or ``-1`` when outside."""
    for index in range(len(bins) - 1):
        low = bins[index]
        high = bins[index + 1]
        is_last = index == len(bins) - 2
        if low <= value < high or (is_last and value == high):
            return index
    return -1
