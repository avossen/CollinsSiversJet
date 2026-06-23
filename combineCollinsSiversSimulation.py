#!/usr/bin/env python3
"""Combine weighted Q² outputs from the shared Collins/Sivers event loop."""

from __future__ import annotations

import argparse

import ROOT

from collins_common import (
    JTBINS,
    MIN_Q2_VALUES,
    PI,
    PTBINS,
    Q2RANGES,
    SPECIES_INFO,
    XRANGES,
    ZBINS,
    open_root_file,
    read_download_coverage_fraction,
    safe_get,
)
from luminosity_config import (
    DEFAULT_BEAM_CONFIG,
    DEFAULT_PROJECTED_LUMINOSITY_FB,
    format_luminosity_plain,
    get_generated_luminosity_fb,
)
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


def create_combined_histograms():
    """Allocate the histogram containers used by the weighted merge step."""
    collins_qa = {
        "combinedRecoPt": ROOT.TH1D("combinedRecoPt", ";Pt", len(PTBINS) - 1, PTBINS),
        "combinedGenPt": ROOT.TH1D("combinedGenPt", "", len(PTBINS) - 1, PTBINS),
        "combinedRecoEta": ROOT.TH1D("combinedRecoEta", ";Eta", 60, -3.0, 3.0),
        "combinedRecoPhi": ROOT.TH1D("combinedRecoPhi", ";Phi", 12, -3.141592653589793, 3.141592653589793),
        "combinedRecoNRG": ROOT.TH1D("combinedRecoNRG", ";Energy", 200, 0.0, 100.0),
        "combinedJetPhiS": ROOT.TH1D("combinedJetPhiS", "", 6, -1.5707963267948966, 1.5707963267948966),
        "combined_qT_imbalance": ROOT.TH1D("combined_qT_imbalance", "", 100, 0.0, 50.0),
        "combinedRecoJt": ROOT.TH1D("combinedRecoJt", "", len(JTBINS) - 1, JTBINS),
        "combinedRecoPhiH": ROOT.TH1D("combinedRecoPhiH", "", 12, -3.141592653589793, 3.141592653589793),
        "combinedRecoPhiC": ROOT.TH1D("combinedRecoPhiC", "", 12, -3.141592653589793, 3.141592653589793),
        "combinedRecoZ": ROOT.TH1D("combinedRecoZ", "", 100, 0.0, 1.0),
        "combinedRecoZ_pion": ROOT.TH1D("combinedRecoZ_pion", "", 100, 0.0, 1.0),
        "combinedRecoZ_kaon": ROOT.TH1D("combinedRecoZ_kaon", "", 100, 0.0, 1.0),
        "combinedRecoZ_proton": ROOT.TH1D("combinedRecoZ_proton", "", 100, 0.0, 1.0),
    }
    for species in SPECIES_INFO:
        collins_qa.update(
            create_difference_histograms(
                {
                    f"collinsAngleDifference{species}": {
                        "title": ";#phi_{C}^{reco} - #phi_{C}^{truth};",
                        "nbins": 120,
                        "low": -PI,
                        "high": PI,
                    }
                }
            )
        )
        collins_qa.update(
            create_resolution_histogram_family(
                f"collinsAngleResolution{species}",
                COLLINS_RESOLUTION_ANALYSIS_BINS,
                ";#phi_{C}^{reco} - #phi_{C}^{truth};",
                nbins=120,
                low=-PI,
                high=PI,
            )
        )

    sivers_qa = {
        "recoJetPt": ROOT.TH1D("recoJetPt", ";Jet p_{T} [GeV]", len(PTBINS) - 1, PTBINS),
        "recoJetEta": ROOT.TH1D("recoJetEta", ";Jet #eta", 60, -3.0, 3.0),
        "recoJetPhi": ROOT.TH1D("recoJetPhi", ";Jet #phi", 12, -3.141592653589793, 3.141592653589793),
        "recoJetEnergy": ROOT.TH1D("recoJetEnergy", ";Jet energy [GeV]", 200, 0.0, 100.0),
        "recoElectronPhi": ROOT.TH1D("recoElectronPhi", ";Electron #phi", 12, -3.141592653589793, 3.141592653589793),
        "recoElectronPt": ROOT.TH1D("recoElectronPt", ";Electron p_{T} [GeV]", 100, 0.0, 50.0),
        "recoDeltaPhiJetElectron": ROOT.TH1D("recoDeltaPhiJetElectron", ";#Delta#phi(e, jet)", 12, -3.141592653589793, 3.141592653589793),
        "sivers_qT_imbalance": ROOT.TH1D("sivers_qT_imbalance", ";q_{T} [GeV]", 100, 0.0, 50.0),
        "sivers_qtX": ROOT.TH1D("sivers_qtX", ";q_{T}^{x} [GeV]", 100, -50.0, 50.0),
        "sivers_qtY": ROOT.TH1D("sivers_qtY", ";q_{T}^{y} [GeV]", 100, -50.0, 50.0),
        "siversRecoPhiVsEta": ROOT.TH2D("siversRecoPhiVsEta", ";Jet #eta;Jet #phi", 100, -5.0, 5.0, 100, -3.141592653589793, 3.141592653589793),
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
    sivers_qa.update(create_difference_histograms(JET_DIFFERENCE_VARIABLES))
    sivers_qa.update(
        create_difference_histograms(
            {
                "siversAngleDifference": {
                    "title": ";#Delta#phi_{reco}(e, jet) - #Delta#phi_{truth}(e, jet);",
                    "nbins": 120,
                    "low": -PI,
                    "high": PI,
                }
            }
        )
    )
    for prefix, config in JET_RESOLUTION_VARIABLES.items():
        sivers_qa.update(
            create_resolution_histogram_family(
                prefix,
                JET_RESOLUTION_ANALYSIS_BINS,
                config["title"],
                nbins=config["nbins"],
                low=config["low"],
                high=config["high"],
            )
        )
    sivers_qa.update(
        create_resolution_histogram_family(
            "siversAngleResolution",
            SIVERS_ANALYSIS_BINS,
            ";#Delta#phi_{reco}(e, jet) - #Delta#phi_{truth}(e, jet);",
            nbins=120,
            low=-PI,
            high=PI,
        )
    )

    collins_yields = {observable: {} for observable in COLLINS_ANALYSIS_BINS}
    collins_yields["z_x"] = {}
    reco_electron_x_hists = [
        ROOT.TH1D(f"reconstructedElectronX_q2bin{q2_bin + 1}", "", len(XRANGES) - 1, XRANGES)
        for q2_bin in range(len(Q2RANGES) - 1)
    ]
    reco_electron_q2_hists = [
        ROOT.TH1D(f"reconstructedElectronQ2_xbin{x_bin + 1}", "", len(Q2RANGES) - 1, Q2RANGES)
        for x_bin in range(len(XRANGES) - 1)
    ]
    sivers_yields = {observable: {} for observable in SIVERS_ANALYSIS_BINS}
    sivers_yields["qt_over_pt_e_x"] = {}

    for state in STATES:
        sivers_yields["qt_over_pt_e_x"][state] = []
        for observable, bins in SIVERS_ANALYSIS_BINS.items():
            hist_name = f"n{state}_{SIVERS_HIST_PREFIX[observable]}"
            sivers_yields[observable][state] = ROOT.TH2F(hist_name, "", 12, -PI, PI, len(bins) - 1, bins)
        for x_bin in range(len(XRANGES) - 1):
            hist_name = f"n{state}_{SIVERS_HIST_PREFIX['qt_over_pt_e']}_x{x_bin + 1}"
            sivers_yields["qt_over_pt_e_x"][state].append(
                ROOT.TH2F(hist_name, "", 12, -PI, PI, len(QT_OVER_PT_E_RANGES) - 1, QT_OVER_PT_E_RANGES)
            )

    for species in SPECIES_INFO:
        for observable in collins_yields:
            collins_yields[observable][species] = {}
        for sign in ("Pos", "Neg"):
            for observable in COLLINS_ANALYSIS_BINS:
                collins_yields[observable][species][sign] = {}
            collins_yields["z_x"][species][sign] = {state: [] for state in COLLINS_STATES}
            for state in COLLINS_STATES:
                for observable, bins in COLLINS_ANALYSIS_BINS.items():
                    hist_name = f"n{state}_{COLLINS_HIST_PREFIX[observable]}{species}_{sign}"
                    collins_yields[observable][species][sign][state] = ROOT.TH2F(hist_name, "", 12, -PI, PI, len(bins) - 1, bins)
                for x_bin in range(len(XRANGES) - 1):
                    hist_name = f"n{state}_{COLLINS_HIST_PREFIX['z']}{species}_{sign}_x{x_bin + 1}"
                    collins_yields["z_x"][species][sign][state].append(
                        ROOT.TH2F(hist_name, "", 12, -PI, PI, len(ZBINS) - 1, ZBINS)
                    )

    return collins_qa, sivers_qa, reco_electron_x_hists, reco_electron_q2_hists, collins_yields, sivers_yields


def combine(
    input_template: str = "./Q2_{min_q2}.root",
    output_path: str = "./CombinedCollinsSiversJetSimulation.root",
    min_q2_values: list[int] | None = None,
    projected_lumi_fb: float = DEFAULT_PROJECTED_LUMINOSITY_FB,
    beam_config: str = DEFAULT_BEAM_CONFIG,
    force_unity_download_coverage: bool = False,
) -> None:
    """Load each per-Q² ROOT file, apply luminosity weights, and write the merge."""
    if min_q2_values is None:
        min_q2_values = MIN_Q2_VALUES

    output_file = ROOT.TFile.Open(output_path, "RECREATE")
    collins_qa, sivers_qa, reco_electron_x_hists, reco_electron_q2_hists, collins_yields, sivers_yields = create_combined_histograms()

    collins_qa_inputs = {
        "combinedRecoPt": "recoPt",
        "combinedGenPt": "genPt",
        "combinedRecoEta": "recoEta",
        "combinedRecoPhi": "recoPhi",
        "combinedRecoNRG": "recoNRG",
        "combinedJetPhiS": "jetPhiS",
        "combined_qT_imbalance": "qT_imbalance",
        "combinedRecoJt": "recoJt",
        "combinedRecoPhiH": "recoPhiH",
        "combinedRecoPhiC": "recoPhiC",
        "combinedRecoZ": "recoZ",
        "combinedRecoZ_pion": "recoZ_pion",
        "combinedRecoZ_kaon": "recoZ_kaon",
        "combinedRecoZ_proton": "recoZ_proton",
    }
    for hist_name in collins_qa:
        collins_qa_inputs.setdefault(hist_name, hist_name)

    for min_q2 in min_q2_values:
        if min_q2 not in MIN_Q2_VALUES:
            raise ValueError(f"unsupported min_q2 value: {min_q2}")
        bin_lumi = get_generated_luminosity_fb(min_q2, beam_config=beam_config)
        input_file = open_root_file(input_template.format(min_q2=min_q2))
        stored_coverage_fraction = read_download_coverage_fraction(input_file)
        coverage_fraction = 1.0 if force_unity_download_coverage else stored_coverage_fraction
        effective_bin_lumi = bin_lumi * coverage_fraction
        bin_weight = projected_lumi_fb / effective_bin_lumi
        print(
            f"minQ2={min_q2} "
            f"generated_lumi={format_luminosity_plain(bin_lumi)} "
            f"stored_download_coverage_fraction={stored_coverage_fraction} "
            f"download_coverage_fraction={coverage_fraction} "
            f"effective_generated_lumi={format_luminosity_plain(effective_bin_lumi)} "
            f"projected_lumi={format_luminosity_plain(projected_lumi_fb)} "
            f"weight={bin_weight}"
        )

        for output_name, input_name in collins_qa_inputs.items():
            collins_qa[output_name].Add(safe_get(input_file, input_name), bin_weight)

        for hist_name, hist in sivers_qa.items():
            hist.Add(safe_get(input_file, hist_name), bin_weight)

        for q2_bin in range(len(Q2RANGES) - 1):
            reco_electron_x_hists[q2_bin].Add(safe_get(input_file, f"reconstructedElectronX_q2bin{q2_bin + 1}"), bin_weight)
        for x_bin in range(len(XRANGES) - 1):
            reco_electron_q2_hists[x_bin].Add(safe_get(input_file, f"reconstructedElectronQ2_xbin{x_bin + 1}"), bin_weight)

        for family, token in COLLINS_HIST_PREFIX.items():
            for species in SPECIES_INFO:
                for sign in ("Pos", "Neg"):
                    for state in COLLINS_STATES:
                        collins_yields[family][species][sign][state].Add(
                            safe_get(input_file, f"n{state}_{token}{species}_{sign}"),
                            bin_weight,
                        )
                        if family == "z":
                            for x_bin in range(len(XRANGES) - 1):
                                collins_yields["z_x"][species][sign][state][x_bin].Add(
                                    safe_get(input_file, f"n{state}_{token}{species}_{sign}_x{x_bin + 1}"),
                                    bin_weight,
                                )

        for family, token in SIVERS_HIST_PREFIX.items():
            for state in STATES:
                sivers_yields[family][state].Add(safe_get(input_file, f"n{state}_{token}"), bin_weight)
                if family == "qt_over_pt_e":
                    for x_bin in range(len(XRANGES) - 1):
                        sivers_yields["qt_over_pt_e_x"][state][x_bin].Add(
                            safe_get(input_file, f"n{state}_{token}_x{x_bin + 1}"),
                            bin_weight,
                        )

        input_file.Close()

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
    output_file.Close()


def main() -> int:
    """Parse CLI arguments and execute the merge step."""
    parser = argparse.ArgumentParser(description="Combine the weighted shared Collins/Sivers Q² samples.")
    parser.add_argument(
        "--input-template",
        default="./Q2_{min_q2}.root",
        help="Template for the per-Q² ROOT files. Must contain {min_q2}.",
    )
    parser.add_argument(
        "--output",
        default="./CombinedCollinsSiversJetSimulation.root",
        help="Path for the merged ROOT file.",
    )
    parser.add_argument(
        "--projected-lumi-fb",
        type=float,
        default=DEFAULT_PROJECTED_LUMINOSITY_FB,
        help="Projected integrated luminosity used to scale the merged samples.",
    )
    parser.add_argument(
        "--beam-config",
        default=DEFAULT_BEAM_CONFIG,
        help="Beam-energy configuration used to select the generated-luminosity table.",
    )
    parser.add_argument(
        "--force-unity-download-coverage",
        action="store_true",
        help="Ignore persisted download coverage metadata and weight all Q2 samples as though coverage were 1.0.",
    )
    args = parser.parse_args()
    if "{min_q2}" not in args.input_template:
        raise ValueError("--input-template must contain '{min_q2}'")
    combine(
        input_template=args.input_template,
        output_path=args.output,
        projected_lumi_fb=args.projected_lumi_fb,
        beam_config=args.beam_config,
        force_unity_download_coverage=args.force_unity_download_coverage,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
