#!/usr/bin/env python3
"""Shared asymmetry extraction code for the jet-electron Sivers observable."""

from __future__ import annotations

import math
from pathlib import Path

import ROOT

from collins_common import JTBINS
from sivers_common import MPOL, PI, Q2RANGES, QT_OVER_PT_E_RANGES, XRANGES, midpoint, open_root_file, safe_get


SIVERS_OBSERVABLES = {
    "q2": {
        "bins": Q2RANGES,
        "hist_prefix": "siversQ2",
        "output_suffix": "Q2",
        "graph_name": "JetElectronAsymmetry",
        "axis_title": "Q^{2} [GeV^{2}]",
    },
    "x": {
        "bins": XRANGES,
        "hist_prefix": "siversX",
        "output_suffix": "X",
        "graph_name": "JetElectronAsymmetry",
        "axis_title": "x",
    },
    "qt": {
        "bins": JTBINS,
        "hist_prefix": "siversQt",
        "output_suffix": "Qt",
        "graph_name": "JetElectronAsymmetry",
        "axis_title": "q_{T} [GeV]",
    },
    "qt_over_pt_e": {
        "bins": QT_OVER_PT_E_RANGES,
        "hist_prefix": "siversQtOverPtE",
        "output_suffix": "QtOverPtE",
        "graph_name": "JetElectronAsymmetry",
        "axis_title": "q_{T}/p_{T}^{e}",
    },
    "qt_over_pt_e_x": {
        "bins": QT_OVER_PT_E_RANGES,
        "hist_prefix": "siversQtOverPtE",
        "output_suffix": "QtOverPtE",
        "graph_name": "JetElectronAsymmetry",
        "axis_title": "q_{T}/p_{T}^{e}",
    },
}
CHOICE_TO_OBSERVABLE = {1: "q2", 2: "x", 3: "qt", 4: "qt_over_pt_e"}
STATES = ("TopUp", "TopDown", "BottomUp", "BottomDown")
MIN_EVENTS_PER_POINT = 10.0


def projected_event_count(*histograms: ROOT.TH1D) -> float:
    """Return the total projected yield contributing to one asymmetry point."""
    return sum(hist.Integral() for hist in histograms)


def has_minimum_projected_events(*histograms: ROOT.TH1D, minimum_events: float = MIN_EVENTS_PER_POINT) -> bool:
    """Return ``True`` when one projected point meets the minimum event threshold."""
    return projected_event_count(*histograms) >= minimum_events


def project_case(root_file: ROOT.TFile, observable: str, x_bin: int | None = None):
    """Load the four spin-separated yield histograms for one Sivers observable."""
    if observable not in SIVERS_OBSERVABLES:
        raise ValueError(f"unsupported Sivers observable: {observable}")
    if observable == "qt_over_pt_e_x" and x_bin is None:
        raise ValueError("qt_over_pt_e_x projections require an x_bin")

    hist_prefix = SIVERS_OBSERVABLES[observable]["hist_prefix"]
    suffix = f"_x{x_bin + 1}" if observable == "qt_over_pt_e_x" else ""
    return {
        "TopUp": safe_get(root_file, f"nTopUp_{hist_prefix}{suffix}"),
        "TopDown": safe_get(root_file, f"nTopDown_{hist_prefix}{suffix}"),
        "BottomUp": safe_get(root_file, f"nBottomUp_{hist_prefix}{suffix}"),
        "BottomDown": safe_get(root_file, f"nBottomDown_{hist_prefix}{suffix}"),
    }


def calculate_asymmetry(
    output_file: ROOT.TFile,
    histograms: dict[str, ROOT.TH2F],
    bins,
    graph: ROOT.TGraphErrors,
    graph_id: str,
) -> None:
    """Project one Sivers observable, fit the sine modulation, and store the graph."""
    ratio_hists = []
    for bin_index in range(len(bins) - 1):
        top_up = histograms["TopUp"].ProjectionX(f"nTopUp_{graph_id}_{bin_index}", bin_index + 1, bin_index + 1)
        top_down = histograms["TopDown"].ProjectionX(f"nTopDown_{graph_id}_{bin_index}", bin_index + 1, bin_index + 1)
        bottom_up = histograms["BottomUp"].ProjectionX(f"nBottomUp_{graph_id}_{bin_index}", bin_index + 1, bin_index + 1)
        bottom_down = histograms["BottomDown"].ProjectionX(f"nBottomDown_{graph_id}_{bin_index}", bin_index + 1, bin_index + 1)

        n_hist_bins = top_up.GetNbinsX()
        ratio_hist = ROOT.TH1D(f"ARatio_{graph_id}_{bin_index}", "", n_hist_bins, -PI, PI)
        if not has_minimum_projected_events(top_up, top_down, bottom_up, bottom_down):
            ratio_hists.append(ratio_hist)
            continue

        for hist_bin in range(1, n_hist_bins + 1):
            n_pup = top_up.GetBinContent(hist_bin)
            n_pdown = top_down.GetBinContent(hist_bin)
            n_mup = bottom_up.GetBinContent(hist_bin)
            n_mdown = bottom_down.GetBinContent(hist_bin)

            numerator = math.sqrt(n_pup * n_mdown) - math.sqrt(n_pdown * n_mup)
            denominator = math.sqrt(n_pup * n_mdown) + math.sqrt(n_pdown * n_mup)
            a_ratio = numerator / denominator if denominator != 0.0 else 0.0

            err_num = math.sqrt(n_pup * n_mdown * (n_pdown + n_mup) + n_pdown * n_mup * (n_pup + n_mdown))
            err_denom = denominator * denominator
            err_a_ratio = err_num / err_denom if err_denom != 0.0 else 0.0
            if denominator != 0.0:
                ratio_hist.SetBinContent(hist_bin, a_ratio)
                ratio_hist.SetBinError(hist_bin, err_a_ratio)

        asym_fit = ROOT.TF1(f"Asymmetry_{graph_id}_{bin_index}", "[0] + [1]*sin(x)", -PI, PI)
        ratio_hist.Fit(asym_fit, "RQ")
        epsilon = asym_fit.GetParameter(1)
        epsilon_error = asym_fit.GetParError(1)
        graph_point_index = graph.GetN()
        graph.SetPoint(graph_point_index, midpoint(bins, bin_index), epsilon / MPOL)
        graph.SetPointError(graph_point_index, 0.0, epsilon_error / MPOL)
        ratio_hists.append(ratio_hist)

    output_file.cd()
    for ratio_hist in ratio_hists:
        ratio_hist.Write()
    for hist in histograms.values():
        hist.Write()


def output_path(observable: str, output_dir: str, x_bin: int | None = None) -> str:
    """Return the output ROOT filename for one Sivers observable."""
    if observable == "qt_over_pt_e_x":
        return str(Path(output_dir) / f"SiversJetAsymmetry_QtOverPtE_x{x_bin + 1}.root")
    suffix = SIVERS_OBSERVABLES[observable]["output_suffix"]
    return str(Path(output_dir) / f"SiversJetAsymmetry_{suffix}.root")


def observables_for_choice(choice: int) -> list[str]:
    """Translate the legacy integer choice into observable keys."""
    if choice == 0:
        return ["q2", "x", "qt", "qt_over_pt_e"]
    if choice not in CHOICE_TO_OBSERVABLE:
        raise ValueError("choice must be 0, 1, 2, 3, or 4")
    return [CHOICE_TO_OBSERVABLE[choice]]


def run_x_bins(
    choice: int,
    combined_input: str = "./CombinedCollinsSiversJetSimulation.root",
    output_dir: str = "asymmetry",
) -> None:
    """Extract all requested Sivers asymmetry projections."""
    Path(output_dir).mkdir(exist_ok=True)
    root_file = open_root_file(combined_input)
    try:
        for observable in observables_for_choice(choice):
            bins = SIVERS_OBSERVABLES[observable]["bins"]
            graph = ROOT.TGraphErrors()
            graph.SetName(SIVERS_OBSERVABLES[observable]["graph_name"])
            output_file = ROOT.TFile.Open(output_path(observable, output_dir), "RECREATE")
            histograms = project_case(root_file, observable)
            calculate_asymmetry(output_file, histograms, bins, graph, observable)
            if graph.GetN() > 0:
                graph.Fit("pol0", "", "", bins[0], bins[-1])
            graph.Write()
            output_file.Close()

            if observable == "qt_over_pt_e":
                for x_bin in range(len(XRANGES) - 1):
                    graph = ROOT.TGraphErrors()
                    graph.SetName(SIVERS_OBSERVABLES["qt_over_pt_e_x"]["graph_name"])
                    output_file = ROOT.TFile.Open(output_path("qt_over_pt_e_x", output_dir, x_bin=x_bin), "RECREATE")
                    histograms = project_case(root_file, "qt_over_pt_e_x", x_bin=x_bin)
                    calculate_asymmetry(output_file, histograms, QT_OVER_PT_E_RANGES, graph, f"qt_over_pt_e_x{x_bin + 1}")
                    if graph.GetN() > 0:
                        graph.Fit("pol0", "", "", QT_OVER_PT_E_RANGES[0], QT_OVER_PT_E_RANGES[-1])
                    graph.Write()
                    output_file.Close()
    finally:
        root_file.Close()
