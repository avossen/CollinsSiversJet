#!/usr/bin/env python3
"""Shared constants and small ROOT helpers for the Collins analysis scripts.

This module centralizes bin definitions, species metadata, and a few utility
functions used by the translated analysis, asymmetry, combination, and plotting
steps. Keeping these values in one place reduces the risk of the Python stages
drifting from one another.
"""

from __future__ import annotations

import math
from array import array

import ROOT

from analysis_binning import ANALYSIS_Q2_BINS, ANALYSIS_X_BINS, COLLINS_Z_BINS, find_bin, midpoint
from luminosity_config import DEFAULT_PROJECTED_LUMINOSITY_FB


PI = math.pi
MPOL = 0.6

ZBINS = COLLINS_Z_BINS
PTBINS = array("d", [5.0, 6.0, 7.1, 8.4, 9.9, 11.7, 13.8, 16.3, 19.2, 22.7, 26.8, 31.6, 37.3, 44.0, 51.9])
JTBINS = array("d", [0.05, 0.15, 0.25, 0.375, 0.5, 1.0, 4.5])
PLOT_JTBINS = array("d", [0.05, 0.125, 0.25, 0.375, 0.5, 1.0, 4.5])
XRANGES = ANALYSIS_X_BINS
Q2RANGES = ANALYSIS_Q2_BINS
PT_RANGES = array("d", [6.0, 8.4, 9.9, 11.7, 16.3, 19.2, 31.6])

CROSS_SECTION = [6.93087343e07, 3.36786349e06, 7.94668555e04]
NUM_EVENTS = [83261, 176722, 2.5e5]
MIN_Q2_VALUES = [1, 10, 100, 1000]
SCALE_LUMI = DEFAULT_PROJECTED_LUMINOSITY_FB

SPECIES_INFO = {
    "Pion": {"pdg": 211, "plot_color": 1},
    "Kaon": {"pdg": 321, "plot_color": 8},
    "Proton": {"pdg": 2212, "plot_color": 2},
}
DOWNLOAD_COVERAGE_HIST_NAME = "downloadCoverageFraction"

ROOT.gStyle.SetOptStat(0)


def open_root_file(path: str, mode: str = "READ") -> ROOT.TFile:
    """Open a ROOT file and fail loudly if ROOT reports an invalid handle."""
    root_file = ROOT.TFile.Open(path, mode)
    if not root_file or root_file.IsZombie():
        raise OSError(f"unable to open ROOT file: {path}")
    return root_file


def safe_get(root_file: ROOT.TFile, name: str):
    """Fetch an object from a ROOT file and raise if the lookup fails."""
    obj = root_file.Get(name)
    if not obj:
        raise KeyError(f"missing object '{name}' in {root_file.GetName()}")
    return obj


def create_download_coverage_hist(coverage_fraction: float) -> ROOT.TH1D:
    """Create the one-bin histogram used to persist dataset coverage metadata."""
    if coverage_fraction <= 0.0 or coverage_fraction > 1.0:
        raise ValueError(f"download coverage fraction must be in (0, 1], got {coverage_fraction}")
    hist = ROOT.TH1D(DOWNLOAD_COVERAGE_HIST_NAME, ";download coverage fraction", 1, 0.0, 1.0)
    hist.SetBinContent(1, coverage_fraction)
    hist.SetBinError(1, 0.0)
    return hist


def read_download_coverage_fraction(root_file: ROOT.TFile) -> float:
    """Read the persisted dataset coverage fraction, defaulting to 1 when absent."""
    hist = root_file.Get(DOWNLOAD_COVERAGE_HIST_NAME)
    if not hist:
        return 1.0
    coverage_fraction = float(hist.GetBinContent(1))
    if coverage_fraction <= 0.0 or coverage_fraction > 1.0:
        raise ValueError(
            f"invalid download coverage fraction in {root_file.GetName()}: {coverage_fraction}"
        )
    return coverage_fraction


def make_reader_array(cpp_type: str, reader: ROOT.TTreeReader, branch: str):
    """Construct a typed ``TTreeReaderArray`` for the requested branch."""
    return ROOT.TTreeReaderArray(cpp_type)(reader, branch)


def vector_equal(vec_a: ROOT.TVector3, vec_b: ROOT.TVector3) -> bool:
    """Compare two ``TVector3`` objects component-by-component."""
    return vec_a.X() == vec_b.X() and vec_a.Y() == vec_b.Y() and vec_a.Z() == vec_b.Z()


def charge_label(charge: int) -> str:
    """Map the particle charge sign to the histogram naming convention."""
    return "Pos" if charge > 0 else "Neg"


def spin_label(proton_spin: ROOT.TVector3, jet_phi: float) -> str:
    """Return the ROOT histogram prefix for spin and jet-hemisphere state."""
    is_top = jet_phi > 0.0
    is_up = proton_spin.Y() > 0.0
    if is_top and is_up:
        return "TopUp"
    if is_top and not is_up:
        return "TopDown"
    if not is_top and is_up:
        return "BottomUp"
    return "BottomDown"


def determine_analysis_bin(reco_x: float, reco_q2: float) -> tuple[int, int]:
    """Return the x and Q² bin indices for one event."""
    return find_bin(XRANGES, reco_x), find_bin(Q2RANGES, reco_q2)
