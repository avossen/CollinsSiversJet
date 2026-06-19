#!/usr/bin/env python3
"""Shared constants and ROOT helpers for the jet-electron Sivers workflow."""

from __future__ import annotations

import math
from array import array

import ROOT

from analysis_binning import ANALYSIS_Q2_BINS, ANALYSIS_X_BINS, QT_OVER_PT_E_BINS, bin_label, find_bin, midpoint
from luminosity_config import DEFAULT_PROJECTED_LUMINOSITY_FB


PI = math.pi
MPOL = 0.6
JET_ETA_CUT = 2.5

PTBINS = array("d", [5.0, 6.0, 7.1, 8.4, 9.9, 11.7, 13.8, 16.3, 19.2, 22.7, 26.8, 31.6, 37.3, 44.0, 51.9])
XRANGES = ANALYSIS_X_BINS
Q2RANGES = ANALYSIS_Q2_BINS
DEBUG_X_BINS = XRANGES
DEBUG_Q2_BINS = Q2RANGES
THETA_DEBUG_BINS = array("d", [PI * step / 90.0 for step in range(91)])
QT_OVER_PT_E_RANGES = QT_OVER_PT_E_BINS

CROSS_SECTION = [6.93087343e07, 3.36786349e06, 7.94668555e04]
NUM_EVENTS = [83261, 176722, 2.5e5]
MIN_Q2_VALUES = [1, 10, 100, 1000]
SCALE_LUMI = DEFAULT_PROJECTED_LUMINOSITY_FB

Y_AXIS = ROOT.TVector3(0.0, 1.0, 0.0)
NEG_Y_AXIS = ROOT.TVector3(0.0, -1.0, 0.0)
STATES = ("TopUp", "TopDown", "BottomUp", "BottomDown")

ROOT.gStyle.SetOptStat(0)


def open_root_file(path: str, mode: str = "READ") -> ROOT.TFile:
    """Open a ROOT file and fail loudly if the handle is invalid."""
    root_file = ROOT.TFile.Open(path, mode)
    if not root_file or root_file.IsZombie():
        raise OSError(f"unable to open ROOT file: {path}")
    return root_file


def safe_get(root_file: ROOT.TFile, name: str):
    """Fetch an object from a ROOT file and raise if it is missing."""
    obj = root_file.Get(name)
    if not obj:
        raise KeyError(f"missing object '{name}' in {root_file.GetName()}")
    return obj


def make_reader_array(cpp_type: str, reader: ROOT.TTreeReader, branch: str):
    """Construct a typed ``TTreeReaderArray`` for a tree branch."""
    return ROOT.TTreeReaderArray(cpp_type)(reader, branch)


def determine_analysis_bin(reco_x: float, reco_q2: float) -> tuple[int, int]:
    """Return the x and Q² bin indices for one event."""
    return find_bin(XRANGES, reco_x), find_bin(Q2RANGES, reco_q2)


def spin_label(proton_spin: ROOT.TVector3, jet_phi: float) -> str:
    """Return the spin/hemisphere label used by the square-root cross-ratio."""
    is_top = jet_phi > 0.0
    is_up = proton_spin.Y() > 0.0
    if is_top and is_up:
        return "TopUp"
    if is_top and not is_up:
        return "TopDown"
    if not is_top and is_up:
        return "BottomUp"
    return "BottomDown"
