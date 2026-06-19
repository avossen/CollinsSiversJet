#!/usr/bin/env python3
"""Shared Collins asymmetry extraction helpers."""

from __future__ import annotations

import math
from pathlib import Path

import ROOT

from collins_common import JTBINS, MPOL, PI, Q2RANGES, SPECIES_INFO, XRANGES, ZBINS, midpoint, open_root_file, safe_get


COLLINS_OBSERVABLES = {
    "q2": {
        "bins": Q2RANGES,
        "hist_prefix": "q2Coll",
        "output_suffix": "Q2",
        "graph_name": "BeamAsymmetry",
        "axis_title": "Q^{2} [GeV^{2}]",
    },
    "x": {
        "bins": XRANGES,
        "hist_prefix": "xColl",
        "output_suffix": "X",
        "graph_name": "BeamAsymmetry",
        "axis_title": "x",
    },
    "z": {
        "bins": ZBINS,
        "hist_prefix": "zColl",
        "output_suffix": "Z",
        "graph_name": "BeamAsymmetry",
        "axis_title": "z",
    },
    "jt": {
        "bins": JTBINS,
        "hist_prefix": "jtColl",
        "output_suffix": "Jt",
        "graph_name": "BeamAsymmetry",
        "axis_title": "j_{T} [GeV]",
    },
    "z_x": {
        "bins": ZBINS,
        "hist_prefix": "zColl",
        "output_suffix": "Z",
        "graph_name": "BeamAsymmetry",
        "axis_title": "z",
    },
}
CHOICE_TO_OBSERVABLE = {1: "q2", 2: "x", 3: "z", 4: "jt"}
MIN_EVENTS_PER_POINT = 10.0


def projected_event_count(*histograms: ROOT.TH1D) -> float:
    """Return the total projected yield contributing to one asymmetry point."""
    return sum(hist.Integral() for hist in histograms)


def has_minimum_projected_events(*histograms: ROOT.TH1D, minimum_events: float = MIN_EVENTS_PER_POINT) -> bool:
    """Return ``True`` when one projected point meets the minimum event threshold."""
    return projected_event_count(*histograms) >= minimum_events


def project_case(root_file: ROOT.TFile, species: str, observable: str, charge: int, x_bin: int | None = None):
    """Load the four spin-separated yield histograms for one Collins observable."""
    if observable not in COLLINS_OBSERVABLES:
        raise ValueError(f"unsupported Collins observable: {observable}")
    if observable == "z_x" and x_bin is None:
        raise ValueError("z_x projections require an x_bin")

    sign = "Pos" if charge == 1 else "Neg"
    hist_prefix = COLLINS_OBSERVABLES[observable]["hist_prefix"]
    suffix = f"_x{x_bin + 1}" if observable == "z_x" else ""
    return {
        "TopUp": safe_get(root_file, f"nTopUp_{hist_prefix}{species}_{sign}{suffix}"),
        "TopDown": safe_get(root_file, f"nTopDown_{hist_prefix}{species}_{sign}{suffix}"),
        "BottomUp": safe_get(root_file, f"nBottomUp_{hist_prefix}{species}_{sign}{suffix}"),
        "BottomDown": safe_get(root_file, f"nBottomDown_{hist_prefix}{species}_{sign}{suffix}"),
    }


def calculate_asymmetry(
    output_file: ROOT.TFile,
    histograms: dict[str, ROOT.TH2F],
    bins,
    graph: ROOT.TGraphErrors,
    graph_id: str,
) -> None:
    """Project one observable, fit the Collins modulation, and store the graph."""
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


def output_path(species: str, observable: str, charge: int, output_dir: str, x_bin: int | None = None) -> str:
    """Build the ROOT output filename for one Collins observable."""
    charge_label = "Plus" if charge == 1 else "Minus"
    if observable == "z_x":
        return str(Path(output_dir) / f"CollinsAsymmetry{species}{charge_label}Z_x{x_bin + 1}.root")
    suffix = COLLINS_OBSERVABLES[observable]["output_suffix"]
    return str(Path(output_dir) / f"CollinsAsymmetry{species}{charge_label}{suffix}.root")


def observables_for_choice(choice: int) -> list[str]:
    """Translate the legacy integer choice into observable keys."""
    if choice == 0:
        return ["q2", "x", "z", "jt"]
    if choice not in CHOICE_TO_OBSERVABLE:
        raise ValueError("choice must be 0, 1, 2, 3, or 4")
    return [CHOICE_TO_OBSERVABLE[choice]]


def run_species(
    species: str,
    choice: int,
    combined_input: str = "./CombinedCollinsSiversJetSimulation.root",
    output_dir: str = "asymmetry",
) -> None:
    """Extract all requested Collins asymmetry projections for one hadron species."""
    if species not in SPECIES_INFO:
        raise ValueError(f"unsupported species: {species}")

    Path(output_dir).mkdir(exist_ok=True)
    root_file = open_root_file(combined_input)
    try:
        for observable in observables_for_choice(choice):
            bins = COLLINS_OBSERVABLES[observable]["bins"]
            fit_low = bins[0]
            fit_high = bins[-1]
            for charge in (0, 1):
                graph = ROOT.TGraphErrors()
                graph.SetName(COLLINS_OBSERVABLES[observable]["graph_name"])
                output_file = ROOT.TFile.Open(output_path(species, observable, charge, output_dir), "RECREATE")
                histograms = project_case(root_file, species, observable, charge)
                calculate_asymmetry(output_file, histograms, bins, graph, f"{species}_{observable}_{charge}")
                if graph.GetN() > 0:
                    graph.Fit("pol0", "", "", fit_low, fit_high)
                graph.Write()
                output_file.Close()

                if observable == "z":
                    for x_bin in range(len(XRANGES) - 1):
                        graph = ROOT.TGraphErrors()
                        graph.SetName(COLLINS_OBSERVABLES["z_x"]["graph_name"])
                        output_file = ROOT.TFile.Open(output_path(species, "z_x", charge, output_dir, x_bin=x_bin), "RECREATE")
                        histograms = project_case(root_file, species, "z_x", charge, x_bin=x_bin)
                        calculate_asymmetry(output_file, histograms, ZBINS, graph, f"{species}_z_x{x_bin + 1}_{charge}")
                        if graph.GetN() > 0:
                            graph.Fit("pol0", "", "", ZBINS[0], ZBINS[-1])
                        graph.Write()
                        output_file.Close()
    finally:
        root_file.Close()
