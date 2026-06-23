#!/usr/bin/env python3
"""Build Collins and Sivers histograms from reduced skim trees."""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import ROOT

from collins_common import (
    create_download_coverage_hist,
    determine_analysis_bin,
    JTBINS,
    PI,
    PTBINS,
    Q2RANGES,
    SPECIES_INFO,
    XRANGES,
    ZBINS,
    charge_label,
    open_root_file,
    read_download_coverage_fraction,
)
from collins_sivers_shared import (
    MAX_INELASTICITY,
    MIN_INELASTICITY,
    MIN_W_GEV,
    SKIM_CANDIDATE_JET_TREE_NAME,
    SKIM_EVENT_TREE_NAME,
    SKIM_HADRON_TREE_NAME,
    SKIM_PRECUT_JET_TREE_NAME,
    SKIM_SELECTED_JET_TREE_NAME,
    SPECIES_NAMES,
    add_inputs_to_chain,
    passes_analysis_kinematics,
    wrap_phi,
)
from cutflow_plots import CutStepSummary, write_cut_percentage_products
from sivers_common import DEBUG_Q2_BINS, DEBUG_X_BINS, QT_OVER_PT_E_RANGES, STATES, THETA_DEBUG_BINS


ROOT.TH1.SetDefaultSumw2(True)

COLLINS_STATES = ("TopUp", "TopDown", "BottomUp", "BottomDown")

COLLINS_ANALYSIS_BINS = {
    "q2": Q2RANGES,
    "x": XRANGES,
    "z": ZBINS,
    "jt": JTBINS,
}
COLLINS_HIST_PREFIX = {
    "q2": "q2Coll",
    "x": "xColl",
    "z": "zColl",
    "jt": "jtColl",
}
SIVERS_ANALYSIS_BINS = {
    "q2": Q2RANGES,
    "x": XRANGES,
    "qt": JTBINS,
    "qt_over_pt_e": QT_OVER_PT_E_RANGES,
}
SIVERS_HIST_PREFIX = {
    "q2": "siversQ2",
    "x": "siversX",
    "qt": "siversQt",
    "qt_over_pt_e": "siversQtOverPtE",
}
JET_RESOLUTION_ANALYSIS_BINS = SIVERS_ANALYSIS_BINS
COLLINS_RESOLUTION_ANALYSIS_BINS = COLLINS_ANALYSIS_BINS
JET_RESOLUTION_VARIABLES = {
    "jetPtResolution": {"title": ";(p_{T}^{reco} - p_{T}^{gen}) / p_{T}^{gen};", "nbins": 120, "low": -1.5, "high": 1.5},
    "jetEtaResolution": {"title": ";#eta^{reco} - #eta^{gen};", "nbins": 120, "low": -1.0, "high": 1.0},
    "jetPhiResolution": {"title": ";#phi^{reco} - #phi^{gen};", "nbins": 120, "low": -PI, "high": PI},
    "jetEnergyResolution": {"title": ";(E^{reco} - E^{gen}) / E^{gen};", "nbins": 120, "low": -1.5, "high": 1.5},
}
JET_DIFFERENCE_VARIABLES = {
    "jetPtDifference": {"title": ";p_{T}^{reco} - p_{T}^{gen} [GeV];", "nbins": 160, "low": -40.0, "high": 40.0},
    "jetEtaDifference": {"title": ";#eta^{reco} - #eta^{gen};", "nbins": 120, "low": -1.0, "high": 1.0},
    "jetPhiDifference": {"title": ";#phi^{reco} - #phi^{gen};", "nbins": 120, "low": -PI, "high": PI},
    "jetEnergyDifference": {"title": ";E^{reco} - E^{gen} [GeV];", "nbins": 160, "low": -80.0, "high": 80.0},
}
SIVERS_ANGLE_RESOLUTION_TITLE = ";#Delta#phi_{reco}(e, jet) - #Delta#phi_{truth}(e, jet);"
COLLINS_ANGLE_RESOLUTION_TITLE = ";#phi_{C}^{reco} - #phi_{C}^{truth};"


def create_resolution_histogram_family(
    prefix: str,
    observable_bins: dict[str, object],
    x_axis_title: str,
    *,
    nbins: int,
    low: float,
    high: float,
) -> dict[str, ROOT.TH2D]:
    """Allocate one family of resolution histograms indexed by observable name."""
    histograms = {}
    for observable, bins in observable_bins.items():
        histograms[f"{prefix}_{observable}"] = ROOT.TH2D(
            f"{prefix}_{observable}",
            f"{x_axis_title}{observable}",
            nbins,
            low,
            high,
            len(bins) - 1,
            bins,
        )
    return histograms


def create_difference_histograms(definitions: dict[str, dict[str, float]]) -> dict[str, ROOT.TH1D]:
    """Allocate one-dimensional truth-minus-reco histograms."""
    return {
        name: ROOT.TH1D(name, config["title"], config["nbins"], config["low"], config["high"])
        for name, config in definitions.items()
    }


def create_collins_qa_histograms() -> dict[str, ROOT.TObject]:
    """Allocate the Collins QA histograms written by the shared event loop."""
    histograms = {
        "recoPt": ROOT.TH1D("recoPt", ";Pt", len(PTBINS) - 1, PTBINS),
        "recoPt_preCut": ROOT.TH1D("recoPt_preCut", ";Pt (pre-cut)", len(PTBINS) - 1, PTBINS),
        "genPt": ROOT.TH1D("genPt", "", len(PTBINS) - 1, PTBINS),
        "recoEta": ROOT.TH1D("recoEta", ";Eta", 60, -3.0, 3.0),
        "recoEta_preCut": ROOT.TH1D("recoEta_preCut", ";Eta (pre-cut)", 60, -3.0, 3.0),
        "recoPhi": ROOT.TH1D("recoPhi", ";Phi", 12, -PI, PI),
        "recoPhi_preCut": ROOT.TH1D("recoPhi_preCut", ";Phi (pre-cut)", 12, -PI, PI),
        "recoNRG": ROOT.TH1D("recoNRG", ";Energy", 200, 0.0, 100.0),
        "recoEnergy": ROOT.TH1D("recoEnergy", ";Jet Energy", 200, 0.0, 100.0),
        "recoEnergy_preCut": ROOT.TH1D("recoEnergy_preCut", ";Jet Energy (pre-cut)", 200, 0.0, 100.0),
        "recoX": ROOT.TH1D("recoX", ";x", 100, 0.0, 1.0),
        "recoQ2": ROOT.TH1D("recoQ2", ";Q^{2}", 100, 0.0, 2000.0),
        "recoEnergyVsPt": ROOT.TH2D("recoEnergyVsPt", ";Jet Pt;Jet Energy", len(PTBINS) - 1, PTBINS, 200, 0.0, 100.0),
        "recoEnergyVsPt_preCut": ROOT.TH2D(
            "recoEnergyVsPt_preCut",
            ";Jet Pt;Jet Energy (pre-cut)",
            len(PTBINS) - 1,
            PTBINS,
            200,
            0.0,
            100.0,
        ),
        "recoEnergyVsEta": ROOT.TH2D("recoEnergyVsEta", ";Jet Eta;Jet Energy", 60, -3.0, 3.0, 200, 0.0, 100.0),
        "recoEnergyVsEta_preCut": ROOT.TH2D(
            "recoEnergyVsEta_preCut",
            ";Jet Eta;Jet Energy (pre-cut)",
            60,
            -3.0,
            3.0,
            200,
            0.0,
            100.0,
        ),
        "jetPhiS": ROOT.TH1D("jetPhiS", "", 6, -PI / 2.0, PI / 2.0),
        "qT_imbalance": ROOT.TH1D("qT_imbalance", "", 100, 0.0, 50.0),
        "genVsRecoPt": ROOT.TH2D("genVsRecoPt", "", len(PTBINS) - 1, PTBINS, len(PTBINS) - 1, PTBINS),
        "recoPhiVsEta": ROOT.TH2D("recoPhiVsEta", ";Eta;Phi", 100, -5.0, 5.0, 100, -PI, PI),
        "recoJt": ROOT.TH1D("recoJt", "", len(JTBINS) - 1, JTBINS),
        "recoPhiH": ROOT.TH1D("recoPhiH", "", 12, -PI, PI),
        "recoPhiC": ROOT.TH1D("recoPhiC", "", 12, -PI, PI),
        "recoZ": ROOT.TH1D("recoZ", "", 100, 0.0, 1.0),
        "recoZ_pion": ROOT.TH1D("recoZ_pion", "", 100, 0.0, 1.0),
        "recoZ_kaon": ROOT.TH1D("recoZ_kaon", "", 100, 0.0, 1.0),
        "recoZ_proton": ROOT.TH1D("recoZ_proton", "", 100, 0.0, 1.0),
        "qtX": ROOT.TH1D("qtX", "", 100, 0.0, 50.0),
        "qtY": ROOT.TH1D("qtY", "", 100, 0.0, 50.0),
        "recoElecMomX": ROOT.TH1D("recoElecMomX", "", 100, 0.0, 50.0),
        "recoElecMomY": ROOT.TH1D("recoElecMomY", "", 100, 0.0, 50.0),
        "recoJetMomX": ROOT.TH1D("recoJetMomX", "", 100, 0.0, 50.0),
        "recoJetMomY": ROOT.TH1D("recoJetMomY", "", 100, 0.0, 50.0),
    }
    for species in SPECIES_INFO:
        histograms.update(
            create_difference_histograms(
                {
                    f"collinsAngleDifference{species}": {
                        "title": COLLINS_ANGLE_RESOLUTION_TITLE,
                        "nbins": 120,
                        "low": -PI,
                        "high": PI,
                    }
                }
            )
        )
        histograms.update(
            create_resolution_histogram_family(
                f"collinsAngleResolution{species}",
                COLLINS_RESOLUTION_ANALYSIS_BINS,
                COLLINS_ANGLE_RESOLUTION_TITLE,
                nbins=120,
                low=-PI,
                high=PI,
            )
        )
    return histograms


def create_sivers_qa_histograms() -> dict[str, ROOT.TObject]:
    """Allocate the Sivers QA histograms written by the shared event loop."""
    histograms = {
        "recoJetPt": ROOT.TH1D("recoJetPt", ";Jet p_{T} [GeV]", len(PTBINS) - 1, PTBINS),
        "recoJetEta": ROOT.TH1D("recoJetEta", ";Jet #eta", 60, -3.0, 3.0),
        "recoJetPhi": ROOT.TH1D("recoJetPhi", ";Jet #phi", 12, -PI, PI),
        "recoJetEnergy": ROOT.TH1D("recoJetEnergy", ";Jet energy [GeV]", 200, 0.0, 100.0),
        "recoElectronPhi": ROOT.TH1D("recoElectronPhi", ";Electron #phi", 12, -PI, PI),
        "recoElectronPt": ROOT.TH1D("recoElectronPt", ";Electron p_{T} [GeV]", 100, 0.0, 50.0),
        "recoDeltaPhiJetElectron": ROOT.TH1D("recoDeltaPhiJetElectron", ";#Delta#phi(e, jet)", 12, -PI, PI),
        "sivers_qT_imbalance": ROOT.TH1D("sivers_qT_imbalance", ";q_{T} [GeV]", 100, 0.0, 50.0),
        "sivers_qtX": ROOT.TH1D("sivers_qtX", ";q_{T}^{x} [GeV]", 100, -50.0, 50.0),
        "sivers_qtY": ROOT.TH1D("sivers_qtY", ";q_{T}^{y} [GeV]", 100, -50.0, 50.0),
        "siversRecoPhiVsEta": ROOT.TH2D("siversRecoPhiVsEta", ";Jet #eta;Jet #phi", 100, -5.0, 5.0, 100, -PI, PI),
        "thetaVsXQ2": ROOT.TH3D(
            "thetaVsXQ2",
            ";#theta(e, jet) [rad];x;Q^{2} [GeV^{2}]",
            len(THETA_DEBUG_BINS) - 1,
            THETA_DEBUG_BINS,
            len(DEBUG_X_BINS) - 1,
            DEBUG_X_BINS,
            len(DEBUG_Q2_BINS) - 1,
            DEBUG_Q2_BINS,
        ),
    }
    histograms.update(create_difference_histograms(JET_DIFFERENCE_VARIABLES))
    histograms.update(
        create_difference_histograms(
            {
                "siversAngleDifference": {
                    "title": SIVERS_ANGLE_RESOLUTION_TITLE,
                    "nbins": 120,
                    "low": -PI,
                    "high": PI,
                }
            }
        )
    )
    for prefix, config in JET_RESOLUTION_VARIABLES.items():
        histograms.update(
            create_resolution_histogram_family(
                prefix,
                JET_RESOLUTION_ANALYSIS_BINS,
                config["title"],
                nbins=config["nbins"],
                low=config["low"],
                high=config["high"],
            )
        )
    histograms.update(
        create_resolution_histogram_family(
            "siversAngleResolution",
            SIVERS_ANALYSIS_BINS,
            SIVERS_ANGLE_RESOLUTION_TITLE,
            nbins=120,
            low=-PI,
            high=PI,
        )
    )
    return histograms


def create_shared_histograms() -> tuple[list[ROOT.TH1D], list[ROOT.TH1D]]:
    """Allocate the shared x/Q² histograms consumed by both analyses."""
    reco_electron_x_hists = [
        ROOT.TH1D(f"reconstructedElectronX_q2bin{q2_bin + 1}", "", len(XRANGES) - 1, XRANGES)
        for q2_bin in range(len(Q2RANGES) - 1)
    ]
    reco_electron_q2_hists = [
        ROOT.TH1D(f"reconstructedElectronQ2_xbin{x_bin + 1}", "", len(Q2RANGES) - 1, Q2RANGES)
        for x_bin in range(len(XRANGES) - 1)
    ]
    return reco_electron_x_hists, reco_electron_q2_hists


def create_collins_yields() -> dict[str, dict[str, dict[str, object]]]:
    """Allocate the Collins yield histograms written by the shared event loop."""
    yields: dict[str, dict[str, dict[str, object]]] = {observable: {} for observable in COLLINS_ANALYSIS_BINS}
    yields["z_x"] = {}
    for species in SPECIES_INFO:
        for observable in yields:
            yields[observable][species] = {}
        for sign in ("Pos", "Neg"):
            for observable in COLLINS_ANALYSIS_BINS:
                yields[observable][species][sign] = {}
            yields["z_x"][species][sign] = {state: [] for state in COLLINS_STATES}
            for state in COLLINS_STATES:
                for observable, bins in COLLINS_ANALYSIS_BINS.items():
                    hist_name = f"n{state}_{COLLINS_HIST_PREFIX[observable]}{species}_{sign}"
                    yields[observable][species][sign][state] = ROOT.TH2F(hist_name, "", 12, -PI, PI, len(bins) - 1, bins)
                for x_bin in range(len(XRANGES) - 1):
                    hist_name = f"n{state}_{COLLINS_HIST_PREFIX['z']}{species}_{sign}_x{x_bin + 1}"
                    yields["z_x"][species][sign][state].append(
                        ROOT.TH2F(hist_name, "", 12, -PI, PI, len(ZBINS) - 1, ZBINS)
                    )
    return yields


def create_sivers_yields() -> dict[str, object]:
    """Allocate the Sivers yield histograms written by the shared event loop."""
    yields = {observable: {} for observable in SIVERS_ANALYSIS_BINS}
    yields["qt_over_pt_e_x"] = {}
    for state in STATES:
        yields["qt_over_pt_e_x"][state] = []
        for observable, bins in SIVERS_ANALYSIS_BINS.items():
            hist_name = f"n{state}_{SIVERS_HIST_PREFIX[observable]}"
            yields[observable][state] = ROOT.TH2F(hist_name, "", 12, -PI, PI, len(bins) - 1, bins)
        for x_bin in range(len(XRANGES) - 1):
            hist_name = f"n{state}_{SIVERS_HIST_PREFIX['qt_over_pt_e']}_x{x_bin + 1}"
            yields["qt_over_pt_e_x"][state].append(
                ROOT.TH2F(hist_name, "", 12, -PI, PI, len(QT_OVER_PT_E_RANGES) - 1, QT_OVER_PT_E_RANGES)
            )
    return yields


def fill_collins(
    yields: dict[str, dict[str, dict[str, object]]],
    species: str,
    charge: int,
    state: str,
    reco_x: float,
    reco_q2: float,
    phi_c: float,
    z_val: float,
    jt_val: float,
    x_bin: int,
) -> None:
    """Fill species-specific Collins yield histograms for all requested observables."""
    sign = charge_label(charge)
    yields["q2"][species][sign][state].Fill(phi_c, reco_q2)
    yields["x"][species][sign][state].Fill(phi_c, reco_x)
    yields["z"][species][sign][state].Fill(phi_c, z_val)
    yields["jt"][species][sign][state].Fill(phi_c, jt_val)
    yields["z_x"][species][sign][state][x_bin].Fill(phi_c, z_val)


def write_all(
    output_file: ROOT.TFile,
    collins_qa: dict[str, ROOT.TObject],
    sivers_qa: dict[str, ROOT.TObject],
    reco_electron_x_hists: list[ROOT.TH1D],
    reco_electron_q2_hists: list[ROOT.TH1D],
    collins_yields: dict[str, dict[str, dict[str, object]]],
    sivers_yields: dict[str, object],
) -> None:
    """Persist the full combined histogram payload to the output ROOT file."""
    output_file.cd()
    for hist in collins_qa.values():
        hist.Write()
    for hist in sivers_qa.values():
        hist.Write()
    for hist in reco_electron_x_hists:
        hist.Write()
    for hist in reco_electron_q2_hists:
        hist.Write()
    for family in (*COLLINS_ANALYSIS_BINS.keys(), "z_x"):
        for species in SPECIES_INFO:
            for sign in ("Pos", "Neg"):
                for state in COLLINS_STATES:
                    hist_obj = collins_yields[family][species][sign][state]
                    if isinstance(hist_obj, list):
                        for hist in hist_obj:
                            hist.Write()
                    else:
                        hist_obj.Write()
    for family, family_hists in sivers_yields.items():
        for state in STATES:
            hist_obj = family_hists[state]
            if isinstance(hist_obj, list):
                for hist in hist_obj:
                    hist.Write()
            else:
                hist_obj.Write()


def make_reader_value(cpp_type: str, reader: ROOT.TTreeReader, branch: str):
    """Construct a typed ``TTreeReaderValue`` for a scalar branch."""
    return ROOT.TTreeReaderValue(cpp_type)(reader, branch)


def read_scalar(reader_value):
    """Return the current value from a ``TTreeReaderValue`` proxy."""
    return reader_value.Get()[0]


def build_chain(tree_name: str, infile: str) -> ROOT.TChain:
    """Build a ROOT chain for one skim tree across a file, wildcard, or directory."""
    chain = ROOT.TChain(tree_name)
    add_inputs_to_chain(chain, infile)
    return chain


def resolve_metadata_input_path(infile: str) -> str | None:
    """Resolve the skim path used to read persistent metadata from one ROOT file."""
    path = Path(infile)
    if path.is_file():
        return str(path)
    if path.is_dir():
        matches = sorted(path.glob("*.root"))
        return str(matches[0]) if matches else None
    matches = sorted(glob.glob(infile))
    return matches[0] if matches else None


def copy_download_coverage_metadata(infile: str, output_file: ROOT.TFile) -> float:
    """Copy the persisted download coverage fraction from skim input to QA output."""
    metadata_path = resolve_metadata_input_path(infile)
    if metadata_path is None:
        output_file.cd()
        create_download_coverage_hist(1.0).Write()
        return 1.0

    input_file = open_root_file(metadata_path)
    try:
        coverage_fraction = read_download_coverage_fraction(input_file)
    finally:
        input_file.Close()

    output_file.cd()
    create_download_coverage_hist(coverage_fraction).Write()
    return coverage_fraction


def run_analysis(infile: str, output: str, min_q2: int, max_events: int = 250000) -> None:
    """Read the reduced skim trees and persist the combined histogram payload."""
    print(infile)
    print(output)
    print(f"minQ2 = {min_q2}")
    if max_events != 250000:
        raise ValueError("--max-events now belongs to the preprocessing stage; analysis expects complete skim inputs.")

    output_file = ROOT.TFile.Open(output, "RECREATE")
    coverage_fraction = copy_download_coverage_metadata(infile, output_file)
    print(f"download coverage fraction = {coverage_fraction}")

    collins_qa = create_collins_qa_histograms()
    sivers_qa = create_sivers_qa_histograms()
    reco_electron_x_hists, reco_electron_q2_hists = create_shared_histograms()
    collins_yields = create_collins_yields()
    sivers_yields = create_sivers_yields()

    total_events = 0
    selected_events = 0
    selected_jets = 0
    selected_hadrons = {"Pion": 0, "Kaon": 0, "Proton": 0}
    event_cut_steps = [
        CutStepSummary("Fail y/W"),
        CutStepSummary("Outside x/Q2 bins"),
    ]
    jet_cut_steps = [CutStepSummary("Parent event fails y/W")]
    hadron_cut_steps = [CutStepSummary("Parent event fails y/W")]

    event_chain = build_chain(SKIM_EVENT_TREE_NAME, infile)
    print(f"DEBUG: selected event entries = {event_chain.GetEntries()}")
    event_reader = ROOT.TTreeReader(event_chain)
    reco_x_value = make_reader_value("float", event_reader, "reco_x")
    reco_q2_value = make_reader_value("float", event_reader, "reco_q2")
    reco_y_value = make_reader_value("float", event_reader, "reco_y")
    reco_w_value = make_reader_value("float", event_reader, "reco_w")
    reco_electron_mom_x = make_reader_value("float", event_reader, "reco_electron_mom_x")
    reco_electron_mom_y = make_reader_value("float", event_reader, "reco_electron_mom_y")
    reco_electron_mom_z = make_reader_value("float", event_reader, "reco_electron_mom_z")

    while event_reader.Next():
        total_events += 1
        reco_x = read_scalar(reco_x_value)
        reco_q2 = read_scalar(reco_q2_value)
        reco_y = read_scalar(reco_y_value)
        reco_w = read_scalar(reco_w_value)
        event_cut_steps[0].input_count += 1
        if not passes_analysis_kinematics(reco_y, reco_w):
            event_cut_steps[0].rejected_count += 1
            continue
        event_cut_steps[1].input_count += 1
        x_bin, q2_bin = determine_analysis_bin(reco_x, reco_q2)
        if x_bin == -1 or q2_bin == -1:
            event_cut_steps[1].rejected_count += 1
            continue

        reco_electron_momentum = ROOT.TVector3(
            read_scalar(reco_electron_mom_x),
            read_scalar(reco_electron_mom_y),
            read_scalar(reco_electron_mom_z),
        )

        selected_events += 1
        reco_electron_x_hists[q2_bin].Fill(reco_x)
        reco_electron_q2_hists[x_bin].Fill(reco_q2)
        collins_qa["recoX"].Fill(reco_x)
        collins_qa["recoQ2"].Fill(reco_q2)
        collins_qa["recoElecMomX"].Fill(reco_electron_momentum.X())
        collins_qa["recoElecMomY"].Fill(reco_electron_momentum.Y())
        sivers_qa["recoElectronPhi"].Fill(reco_electron_momentum.Phi())
        sivers_qa["recoElectronPt"].Fill(reco_electron_momentum.Perp())

    precut_jet_chain = build_chain(SKIM_PRECUT_JET_TREE_NAME, infile)
    print(f"DEBUG: pre-cut jet entries = {precut_jet_chain.GetEntries()}")
    precut_jet_reader = ROOT.TTreeReader(precut_jet_chain)
    precut_jet_pt = make_reader_value("float", precut_jet_reader, "jet_pt")
    precut_jet_eta = make_reader_value("float", precut_jet_reader, "jet_eta")
    precut_jet_phi = make_reader_value("float", precut_jet_reader, "jet_phi")
    precut_jet_energy = make_reader_value("float", precut_jet_reader, "jet_energy")
    precut_reco_y = make_reader_value("float", precut_jet_reader, "reco_y")
    precut_reco_w = make_reader_value("float", precut_jet_reader, "reco_w")

    while precut_jet_reader.Next():
        if not passes_analysis_kinematics(read_scalar(precut_reco_y), read_scalar(precut_reco_w)):
            continue
        jet_pt = read_scalar(precut_jet_pt)
        jet_eta = read_scalar(precut_jet_eta)
        jet_phi = read_scalar(precut_jet_phi)
        jet_energy = read_scalar(precut_jet_energy)
        collins_qa["recoPt_preCut"].Fill(jet_pt)
        collins_qa["recoEta_preCut"].Fill(jet_eta)
        collins_qa["recoPhi_preCut"].Fill(jet_phi)
        collins_qa["recoEnergy_preCut"].Fill(jet_energy)
        collins_qa["recoEnergyVsPt_preCut"].Fill(jet_pt, jet_energy)
        collins_qa["recoEnergyVsEta_preCut"].Fill(jet_eta, jet_energy)

    candidate_jet_chain = build_chain(SKIM_CANDIDATE_JET_TREE_NAME, infile)
    print(f"DEBUG: candidate jet entries = {candidate_jet_chain.GetEntries()}")
    candidate_jet_reader = ROOT.TTreeReader(candidate_jet_chain)
    candidate_qt_x = make_reader_value("float", candidate_jet_reader, "qt_x")
    candidate_qt_y = make_reader_value("float", candidate_jet_reader, "qt_y")
    candidate_qt_mag = make_reader_value("float", candidate_jet_reader, "qt_mag")
    candidate_reco_y = make_reader_value("float", candidate_jet_reader, "reco_y")
    candidate_reco_w = make_reader_value("float", candidate_jet_reader, "reco_w")

    while candidate_jet_reader.Next():
        if not passes_analysis_kinematics(read_scalar(candidate_reco_y), read_scalar(candidate_reco_w)):
            continue
        collins_qa["qtX"].Fill(read_scalar(candidate_qt_x))
        collins_qa["qtY"].Fill(read_scalar(candidate_qt_y))
        collins_qa["qT_imbalance"].Fill(read_scalar(candidate_qt_mag))

    selected_jet_chain = build_chain(SKIM_SELECTED_JET_TREE_NAME, infile)
    print(f"DEBUG: selected jet entries = {selected_jet_chain.GetEntries()}")
    selected_jet_reader = ROOT.TTreeReader(selected_jet_chain)
    selected_x_bin = make_reader_value("int", selected_jet_reader, "x_bin")
    selected_q2_bin = make_reader_value("int", selected_jet_reader, "q2_bin")
    selected_state = make_reader_value("int", selected_jet_reader, "state")
    selected_reco_x = make_reader_value("float", selected_jet_reader, "reco_x")
    selected_reco_q2 = make_reader_value("float", selected_jet_reader, "reco_q2")
    selected_reco_y = make_reader_value("float", selected_jet_reader, "reco_y")
    selected_reco_w = make_reader_value("float", selected_jet_reader, "reco_w")
    selected_jet_pt = make_reader_value("float", selected_jet_reader, "jet_pt")
    selected_jet_eta = make_reader_value("float", selected_jet_reader, "jet_eta")
    selected_jet_phi = make_reader_value("float", selected_jet_reader, "jet_phi")
    selected_jet_energy = make_reader_value("float", selected_jet_reader, "jet_energy")
    selected_jet_mom_x = make_reader_value("float", selected_jet_reader, "jet_mom_x")
    selected_jet_mom_y = make_reader_value("float", selected_jet_reader, "jet_mom_y")
    selected_qt_x = make_reader_value("float", selected_jet_reader, "qt_x")
    selected_qt_y = make_reader_value("float", selected_jet_reader, "qt_y")
    selected_qt_mag = make_reader_value("float", selected_jet_reader, "qt_mag")
    selected_qt_over_pt_e = make_reader_value("float", selected_jet_reader, "qt_over_pt_e")
    selected_delta_phi = make_reader_value("float", selected_jet_reader, "delta_phi")
    selected_theta = make_reader_value("float", selected_jet_reader, "theta")
    selected_matched_gen_pt = make_reader_value("float", selected_jet_reader, "matched_gen_pt")
    selected_matched_gen_eta = make_reader_value("float", selected_jet_reader, "matched_gen_eta")
    selected_matched_gen_phi = make_reader_value("float", selected_jet_reader, "matched_gen_phi")
    selected_matched_gen_energy = make_reader_value("float", selected_jet_reader, "matched_gen_energy")
    selected_truth_delta_phi = make_reader_value("float", selected_jet_reader, "truth_delta_phi")

    while selected_jet_reader.Next():
        x_bin = int(read_scalar(selected_x_bin))
        q2_bin = int(read_scalar(selected_q2_bin))
        state = STATES[int(read_scalar(selected_state))]
        reco_x = read_scalar(selected_reco_x)
        reco_q2 = read_scalar(selected_reco_q2)
        reco_y = read_scalar(selected_reco_y)
        reco_w = read_scalar(selected_reco_w)
        jet_cut_steps[0].input_count += 1
        if not passes_analysis_kinematics(reco_y, reco_w):
            jet_cut_steps[0].rejected_count += 1
            continue
        selected_jets += 1
        jet_pt = read_scalar(selected_jet_pt)
        jet_eta = read_scalar(selected_jet_eta)
        jet_phi = read_scalar(selected_jet_phi)
        jet_energy = read_scalar(selected_jet_energy)
        jet_mom_x = read_scalar(selected_jet_mom_x)
        jet_mom_y = read_scalar(selected_jet_mom_y)
        qt_x = read_scalar(selected_qt_x)
        qt_y = read_scalar(selected_qt_y)
        qt_mag = read_scalar(selected_qt_mag)
        qt_over_pt_e = read_scalar(selected_qt_over_pt_e)
        delta_phi = read_scalar(selected_delta_phi)
        theta = read_scalar(selected_theta)
        matched_gen_pt = read_scalar(selected_matched_gen_pt)
        matched_gen_eta = read_scalar(selected_matched_gen_eta)
        matched_gen_phi = read_scalar(selected_matched_gen_phi)
        matched_gen_energy = read_scalar(selected_matched_gen_energy)
        truth_delta_phi = read_scalar(selected_truth_delta_phi)

        if 0.0 < jet_phi < PI:
            phi_s = PI / 2.0 - jet_phi
        else:
            phi_s = -PI / 2.0 - jet_phi

        collins_qa["recoPt"].Fill(jet_pt)
        collins_qa["recoJetMomX"].Fill(jet_mom_x)
        collins_qa["recoJetMomY"].Fill(jet_mom_y)
        collins_qa["recoEta"].Fill(jet_eta)
        collins_qa["recoPhi"].Fill(jet_phi)
        collins_qa["recoNRG"].Fill(jet_energy)
        collins_qa["recoEnergy"].Fill(jet_energy)
        collins_qa["recoEnergyVsPt"].Fill(jet_pt, jet_energy)
        collins_qa["recoEnergyVsEta"].Fill(jet_eta, jet_energy)
        collins_qa["recoPhiVsEta"].Fill(jet_eta, jet_phi)
        collins_qa["jetPhiS"].Fill(phi_s)

        sivers_qa["recoJetPt"].Fill(jet_pt)
        sivers_qa["recoJetEta"].Fill(jet_eta)
        sivers_qa["recoJetPhi"].Fill(jet_phi)
        sivers_qa["recoJetEnergy"].Fill(jet_energy)
        sivers_qa["recoDeltaPhiJetElectron"].Fill(delta_phi)
        sivers_qa["sivers_qT_imbalance"].Fill(qt_mag)
        sivers_qa["sivers_qtX"].Fill(qt_x)
        sivers_qa["sivers_qtY"].Fill(qt_y)
        sivers_qa["siversRecoPhiVsEta"].Fill(jet_eta, jet_phi)
        sivers_qa["thetaVsXQ2"].Fill(theta, reco_x, reco_q2)
        sivers_yields["q2"][state].Fill(delta_phi, reco_q2)
        sivers_yields["x"][state].Fill(delta_phi, reco_x)
        sivers_yields["qt"][state].Fill(delta_phi, qt_mag)
        sivers_yields["qt_over_pt_e"][state].Fill(delta_phi, qt_over_pt_e)
        if x_bin >= 0:
            sivers_yields["qt_over_pt_e_x"][state][x_bin].Fill(delta_phi, qt_over_pt_e)

        if matched_gen_pt >= 0.0:
            collins_qa["genVsRecoPt"].Fill(jet_pt, matched_gen_pt)
            collins_qa["genPt"].Fill(matched_gen_pt)
            jet_resolution_observables = {
                "q2": reco_q2,
                "x": reco_x,
                "qt": qt_mag,
                "qt_over_pt_e": qt_over_pt_e,
            }
            jet_pt_resolution = (jet_pt - matched_gen_pt) / matched_gen_pt if matched_gen_pt > 0.0 else 0.0
            jet_eta_resolution = jet_eta - matched_gen_eta
            jet_phi_resolution = wrap_phi(jet_phi - matched_gen_phi)
            jet_energy_resolution = (jet_energy - matched_gen_energy) / matched_gen_energy if matched_gen_energy > 0.0 else 0.0
            sivers_qa["jetPtDifference"].Fill(jet_pt - matched_gen_pt)
            sivers_qa["jetEtaDifference"].Fill(jet_eta_resolution)
            sivers_qa["jetPhiDifference"].Fill(jet_phi_resolution)
            sivers_qa["jetEnergyDifference"].Fill(jet_energy - matched_gen_energy)
            for observable, observable_value in jet_resolution_observables.items():
                sivers_qa[f"jetPtResolution_{observable}"].Fill(jet_pt_resolution, observable_value)
                sivers_qa[f"jetEtaResolution_{observable}"].Fill(jet_eta_resolution, observable_value)
                sivers_qa[f"jetPhiResolution_{observable}"].Fill(jet_phi_resolution, observable_value)
                if matched_gen_energy > 0.0:
                    sivers_qa[f"jetEnergyResolution_{observable}"].Fill(jet_energy_resolution, observable_value)

        if truth_delta_phi > -900.0:
            sivers_angle_resolution = wrap_phi(delta_phi - truth_delta_phi)
            sivers_qa["siversAngleDifference"].Fill(sivers_angle_resolution)
            sivers_qa["siversAngleResolution_q2"].Fill(sivers_angle_resolution, reco_q2)
            sivers_qa["siversAngleResolution_x"].Fill(sivers_angle_resolution, reco_x)
            sivers_qa["siversAngleResolution_qt"].Fill(sivers_angle_resolution, qt_mag)
            sivers_qa["siversAngleResolution_qt_over_pt_e"].Fill(sivers_angle_resolution, qt_over_pt_e)

    hadron_chain = build_chain(SKIM_HADRON_TREE_NAME, infile)
    print(f"DEBUG: hadron entries = {hadron_chain.GetEntries()}")
    hadron_reader = ROOT.TTreeReader(hadron_chain)
    hadron_x_bin = make_reader_value("int", hadron_reader, "x_bin")
    hadron_state = make_reader_value("int", hadron_reader, "state")
    hadron_species = make_reader_value("int", hadron_reader, "species")
    hadron_charge = make_reader_value("int", hadron_reader, "charge")
    hadron_reco_x = make_reader_value("float", hadron_reader, "reco_x")
    hadron_reco_q2 = make_reader_value("float", hadron_reader, "reco_q2")
    hadron_reco_y = make_reader_value("float", hadron_reader, "reco_y")
    hadron_reco_w = make_reader_value("float", hadron_reader, "reco_w")
    hadron_phi_h = make_reader_value("float", hadron_reader, "phi_h")
    hadron_phi_c = make_reader_value("float", hadron_reader, "phi_c")
    hadron_truth_phi_c = make_reader_value("float", hadron_reader, "truth_phi_c")
    hadron_particle_z = make_reader_value("float", hadron_reader, "particle_z")
    hadron_particle_jt = make_reader_value("float", hadron_reader, "particle_jt")

    while hadron_reader.Next():
        x_bin = int(read_scalar(hadron_x_bin))
        state = STATES[int(read_scalar(hadron_state))]
        species = SPECIES_NAMES[int(read_scalar(hadron_species))]
        charge = int(read_scalar(hadron_charge))
        reco_x = read_scalar(hadron_reco_x)
        reco_q2 = read_scalar(hadron_reco_q2)
        reco_y = read_scalar(hadron_reco_y)
        reco_w = read_scalar(hadron_reco_w)
        hadron_cut_steps[0].input_count += 1
        if not passes_analysis_kinematics(reco_y, reco_w):
            hadron_cut_steps[0].rejected_count += 1
            continue
        phi_h = read_scalar(hadron_phi_h)
        phi_c = read_scalar(hadron_phi_c)
        truth_phi_c = read_scalar(hadron_truth_phi_c)
        particle_z = read_scalar(hadron_particle_z)
        particle_jt = read_scalar(hadron_particle_jt)

        collins_qa["recoZ"].Fill(particle_z)
        collins_qa["recoJt"].Fill(particle_jt)
        collins_qa["recoPhiH"].Fill(phi_h)
        collins_qa["recoPhiC"].Fill(phi_c)

        if species == "Pion":
            collins_qa["recoZ_pion"].Fill(particle_z)
        elif species == "Kaon":
            collins_qa["recoZ_kaon"].Fill(particle_z)
        elif species == "Proton":
            collins_qa["recoZ_proton"].Fill(particle_z)

        fill_collins(
            collins_yields,
            species,
            charge,
            state,
            reco_x,
            reco_q2,
            phi_c,
            particle_z,
            particle_jt,
            x_bin,
        )
        if truth_phi_c > -900.0:
            collins_angle_resolution = wrap_phi(phi_c - truth_phi_c)
            collins_qa[f"collinsAngleDifference{species}"].Fill(collins_angle_resolution)
            collins_qa[f"collinsAngleResolution{species}_q2"].Fill(collins_angle_resolution, reco_q2)
            collins_qa[f"collinsAngleResolution{species}_x"].Fill(collins_angle_resolution, reco_x)
            collins_qa[f"collinsAngleResolution{species}_z"].Fill(collins_angle_resolution, particle_z)
            collins_qa[f"collinsAngleResolution{species}_jt"].Fill(collins_angle_resolution, particle_jt)
        selected_hadrons[species] += 1

    print("DEBUG SUMMARY:")
    print(f"  total skim events processed: {total_events}")
    print(
        "  events inside explicit x/Q2 and y/W analysis cuts: "
        f"{selected_events} (with {MIN_INELASTICITY} < y < {MAX_INELASTICITY}, W > {MIN_W_GEV} GeV)"
    )
    print(f"  jets passing shared cuts after y/W selection: {selected_jets}")
    print(f"  selected hadron counts after y/W selection: {selected_hadrons}")

    write_all(
        output_file,
        collins_qa,
        sivers_qa,
        reco_electron_x_hists,
        reco_electron_q2_hists,
        collins_yields,
        sivers_yields,
    )
    output_stem = Path(output)
    write_cut_percentage_products(
        output_file,
        str(output_stem.with_name(f"{output_stem.stem}_eventCutPercentages.pdf")),
        "analysisEventCutPercentages",
        "Analysis event cut rejections",
        event_cut_steps,
    )
    write_cut_percentage_products(
        output_file,
        str(output_stem.with_name(f"{output_stem.stem}_jetCutPercentages.pdf")),
        "analysisJetCutPercentages",
        "Analysis jet cut rejections",
        jet_cut_steps,
    )
    write_cut_percentage_products(
        output_file,
        str(output_stem.with_name(f"{output_stem.stem}_hadronCutPercentages.pdf")),
        "analysisHadronCutPercentages",
        "Analysis hadron cut rejections",
        hadron_cut_steps,
    )
    output_file.Close()


def main() -> int:
    """Parse CLI arguments and execute the skim-based QA analysis stage."""
    parser = argparse.ArgumentParser(description="Build Collins and Sivers histograms from the reduced skim trees.")
    parser.add_argument("infile", help="Input skim ROOT file, wildcard, or directory containing skim ROOT files.")
    parser.add_argument("output", help="Output ROOT file for QA and yield histograms.")
    parser.add_argument("min_q2", type=int, help="Sample identifier: one of 1, 10, 100, 1000.")
    parser.add_argument(
        "--max-events",
        type=int,
        default=250000,
        help="Compatibility option. Event limits must now be applied during preprocessing.",
    )
    args = parser.parse_args()
    run_analysis(args.infile, args.output, args.min_q2, max_events=args.max_events)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
