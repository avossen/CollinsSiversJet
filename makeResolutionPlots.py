#!/usr/bin/env python3
"""Render jet and angle resolution plots from the combined QA ROOT output."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import ROOT

from collins_common import JTBINS, PI, Q2RANGES, SPECIES_INFO, XRANGES, ZBINS, open_root_file, safe_get
from sivers_common import QT_OVER_PT_E_RANGES


ROOT.gStyle.SetOptDate(0)

MIN_PROJECTION_ENTRIES = 10.0
PEAK_FIT_WINDOW_SIGMAS = 1.5
MIN_FIT_WINDOW_BINS = 2.0
DEFAULT_OUTPUT_ROOT_NAME = "ResolutionHistograms.root"
JET_RESOLUTION_OBSERVABLES = {
    "q2": Q2RANGES,
    "x": XRANGES,
    "qt": JTBINS,
    "qt_over_pt_e": QT_OVER_PT_E_RANGES,
}
COLLINS_RESOLUTION_OBSERVABLES = {
    "q2": Q2RANGES,
    "x": XRANGES,
    "z": ZBINS,
    "jt": JTBINS,
}
JET_RESOLUTION_PLOTS = {
    "jetPtResolution": {"title": "Jet p_{T} resolution", "x_title": "(p_{T}^{reco} - p_{T}^{gen}) / p_{T}^{gen}"},
    "jetEtaResolution": {"title": "Jet #eta resolution", "x_title": "#eta^{reco} - #eta^{gen}"},
    "jetPhiResolution": {"title": "Jet #phi resolution", "x_title": "#phi^{reco} - #phi^{gen}"},
    "jetEnergyResolution": {"title": "Jet energy resolution", "x_title": "(E^{reco} - E^{gen}) / E^{gen}"},
    "siversAngleResolution": {
        "title": "Sivers angle resolution",
        "x_title": "#Delta#phi_{reco}(e, jet) - #Delta#phi_{truth}(e, jet)",
    },
}
ACTUAL_DIFFERENCE_HISTOGRAMS = {
    "jetPtDifference": {"x_title": "p_{T}^{reco} - p_{T}^{gen} [GeV]"},
    "jetEtaDifference": {"x_title": "#eta^{reco} - #eta^{gen}"},
    "jetPhiDifference": {"x_title": "#phi^{reco} - #phi^{gen}"},
    "jetEnergyDifference": {"x_title": "E^{reco} - E^{gen} [GeV]"},
    "siversAngleDifference": {"x_title": "#Delta#phi_{reco}(e, jet) - #Delta#phi_{truth}(e, jet)"},
}


def project_resolution(hist2d: ROOT.TH2D, bin_index: int):
    """Project one observable bin onto the resolution axis."""
    projection = hist2d.ProjectionX(f"{hist2d.GetName()}_bin{bin_index + 1}", bin_index + 1, bin_index + 1)
    projection.SetDirectory(0)
    return projection


def should_draw_projection(hist: ROOT.TH1D) -> bool:
    """Require non-empty projections with modest statistics before drawing them."""
    return hist.Integral() > 0.0 and hist.GetEntries() >= MIN_PROJECTION_ENTRIES


def projection_stddev(hist: ROOT.TH1D) -> float | None:
    """Return the histogram standard deviation when it is well defined."""
    stddev = float(hist.GetStdDev())
    if not math.isfinite(stddev) or stddev <= 0.0:
        return None
    return stddev


def fit_projection_peak(hist: ROOT.TH1D):
    """Fit the highest-count region with a Gaussian and return the fitted function."""
    stddev = projection_stddev(hist)
    if stddev is None:
        return None

    peak_bin = int(hist.GetMaximumBin())
    peak_center = float(hist.GetBinCenter(peak_bin))
    peak_width = max(float(hist.GetBinWidth(peak_bin)) * MIN_FIT_WINDOW_BINS, stddev * PEAK_FIT_WINDOW_SIGMAS)
    fit_low = peak_center - peak_width
    fit_high = peak_center + peak_width
    fit_function = ROOT.TF1(f"{hist.GetName()}_peakFit", "gaus", fit_low, fit_high)
    fit_function.SetParameters(float(hist.GetMaximum()), peak_center, stddev)
    fit_function.SetLineColor(632)
    fit_function.SetLineWidth(2)

    fit_result = hist.Fit(fit_function, "QRS0")
    fit_status = 0
    if hasattr(fit_result, "Status"):
        fit_status = int(fit_result.Status())
    elif fit_result is not None:
        fit_status = int(fit_result)
    if fit_status != 0:
        return None
    return fit_function


def save_canvas_outputs(canvas: ROOT.TCanvas, output_pdf: str) -> None:
    """Write one canvas as both PDF and ROOT."""
    output_root = str(Path(output_pdf).with_suffix(".root"))
    canvas.Print(output_pdf)
    canvas.Print(output_root)


def grid_shape(n_pads: int) -> tuple[int, int]:
    """Choose a compact square-ish canvas layout."""
    n_cols = math.ceil(math.sqrt(n_pads))
    n_rows = math.ceil(n_pads / n_cols)
    return n_cols, n_rows


def resolution_projection_name(hist_name: str, bin_index: int) -> str:
    """Build the stored projection name for one observable bin."""
    return f"{hist_name}_bin{bin_index + 1}"


def write_histogram(output_file: ROOT.TFile, hist) -> None:
    """Persist one histogram to the requested ROOT output."""
    output_file.cd()
    hist.Write()


def export_actual_difference_histograms(input_file: ROOT.TFile, output_file: ROOT.TFile) -> None:
    """Copy the stored truth-minus-reco histograms into one dedicated ROOT file."""
    for hist_name in ACTUAL_DIFFERENCE_HISTOGRAMS:
        write_histogram(output_file, safe_get(input_file, hist_name))
    for species in SPECIES_INFO:
        write_histogram(output_file, safe_get(input_file, f"collinsAngleDifference{species}"))


def export_resolution_projections(input_file: ROOT.TFile, output_file: ROOT.TFile) -> None:
    """Persist one raw-count projection per kinematic bin for every resolution histogram."""
    for prefix, config in JET_RESOLUTION_PLOTS.items():
        for observable, bins in JET_RESOLUTION_OBSERVABLES.items():
            hist_name = f"{prefix}_{observable}"
            hist2d = safe_get(input_file, hist_name)
            for bin_index in range(len(bins) - 1):
                projection = project_resolution(hist2d, bin_index)
                projection.GetXaxis().SetTitle(config["x_title"])
                projection.GetYaxis().SetTitle("Counts")
                write_histogram(output_file, projection)

    for species in SPECIES_INFO:
        for observable, bins in COLLINS_RESOLUTION_OBSERVABLES.items():
            hist_name = f"collinsAngleResolution{species}_{observable}"
            hist2d = safe_get(input_file, hist_name)
            for bin_index in range(len(bins) - 1):
                projection = project_resolution(hist2d, bin_index)
                projection.GetXaxis().SetTitle("#phi_{C}^{reco} - #phi_{C}^{truth}")
                projection.GetYaxis().SetTitle("Counts")
                write_histogram(output_file, projection)


def render_projection_grid(
    root_file: ROOT.TFile,
    hist_name: str,
    bins,
    output_pdf: str,
    *,
    plot_title: str,
    x_title: str,
    normalize: bool,
) -> None:
    """Render all per-bin projections for one stored resolution histogram."""
    hist2d = root_file.Get(hist_name)
    if not hist2d:
        raise KeyError(f"missing histogram '{hist_name}' in {root_file.GetName()}")

    n_pads = len(bins) - 1
    n_cols, n_rows = grid_shape(n_pads)
    canvas = ROOT.TCanvas(Path(output_pdf).stem, Path(output_pdf).stem, 1800, 1200)
    canvas.Divide(n_cols, n_rows)
    latex = ROOT.TLatex()
    latex.SetNDC()

    for bin_index in range(n_pads):
        projection = project_resolution(hist2d, bin_index)
        projection.SetName(resolution_projection_name(hist_name, bin_index))
        canvas.cd(bin_index + 1)
        if not should_draw_projection(projection):
            latex.DrawLatex(0.16, 0.78, "Insufficient entries")
            latex.DrawLatex(0.16, 0.68, f"{bins[bin_index]:.3g} to {bins[bin_index + 1]:.3g}")
            continue
        if normalize and projection.Integral() > 0.0:
            projection.Scale(1.0 / projection.Integral())
        projection.SetTitle("")
        projection.GetXaxis().SetTitle(x_title)
        projection.GetYaxis().SetTitle("Normalized counts" if normalize else "Counts")
        projection.Draw("hist")
        gaussian_fit = fit_projection_peak(projection)
        if gaussian_fit is not None:
            gaussian_fit.Draw("same")
        latex.DrawLatex(0.16, 0.88, plot_title)
        latex.DrawLatex(0.16, 0.78, f"{bins[bin_index]:.3g} to {bins[bin_index + 1]:.3g}")
        latex.DrawLatex(0.16, 0.68, f"Entries: {projection.GetEntries():.0f}")
        stddev = projection_stddev(projection)
        latex.DrawLatex(0.16, 0.58, f"Std. dev.: {stddev:.3g}" if stddev is not None else "Std. dev.: n/a")
        if gaussian_fit is None:
            latex.DrawLatex(0.16, 0.48, "Gaussian peak fit: unavailable")
        else:
            latex.DrawLatex(
                0.16,
                0.48,
                f"Gaussian peak fit: #mu = {gaussian_fit.GetParameter(1):.3g}, #sigma = {gaussian_fit.GetParameter(2):.3g}",
            )

    save_canvas_outputs(canvas, output_pdf)


def make_resolution_plots(
    input_root: str = "CombinedCollinsSiversJetSimulation.root",
    output_dir: str = "resultPlots",
    print_plots: bool = False,
    normalize: bool = True,
    output_root: str | None = None,
) -> None:
    """Generate PDF grids and a ROOT file of truth-minus-reco distributions."""
    Path(output_dir).mkdir(exist_ok=True)
    if output_root is None:
        output_root = str(Path(output_dir) / DEFAULT_OUTPUT_ROOT_NAME)

    root_file = open_root_file(input_root)
    export_file = open_root_file(output_root, "RECREATE")
    try:
        export_actual_difference_histograms(root_file, export_file)
        export_resolution_projections(root_file, export_file)
        if print_plots:
            for prefix, config in JET_RESOLUTION_PLOTS.items():
                for observable, bins in JET_RESOLUTION_OBSERVABLES.items():
                    render_projection_grid(
                        root_file,
                        f"{prefix}_{observable}",
                        bins,
                        str(Path(output_dir) / f"{prefix}_{observable}.pdf"),
                        plot_title=f"{config['title']} vs. {observable}",
                        x_title=config["x_title"],
                        normalize=normalize,
                    )

            for species in SPECIES_INFO:
                for observable, bins in COLLINS_RESOLUTION_OBSERVABLES.items():
                    render_projection_grid(
                        root_file,
                        f"collinsAngleResolution{species}_{observable}",
                        bins,
                        str(Path(output_dir) / f"collinsAngleResolution{species}_{observable}.pdf"),
                        plot_title=f"Collins angle resolution ({species}) vs. {observable}",
                        x_title="#phi_{C}^{reco} - #phi_{C}^{truth}",
                        normalize=normalize,
                    )
    finally:
        export_file.Close()
        root_file.Close()


def main() -> int:
    """Parse CLI arguments and generate the resolution plot set."""
    parser = argparse.ArgumentParser(description="Render jet and angle resolution plots from the combined QA output.")
    parser.add_argument("--input-root", default="CombinedCollinsSiversJetSimulation.root")
    parser.add_argument("--output-dir", default="resultPlots")
    parser.add_argument("--print-plots", action="store_true")
    parser.add_argument("--no-normalize", action="store_true")
    parser.add_argument("--output-root", default=None)
    args = parser.parse_args()
    make_resolution_plots(
        input_root=args.input_root,
        output_dir=args.output_dir,
        print_plots=args.print_plots,
        normalize=not args.no_normalize,
        output_root=args.output_root,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
