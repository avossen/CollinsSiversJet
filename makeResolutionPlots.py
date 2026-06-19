#!/usr/bin/env python3
"""Render jet and angle resolution plots from the combined QA ROOT output."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import ROOT

from collins_common import JTBINS, PI, Q2RANGES, SPECIES_INFO, XRANGES, ZBINS
from sivers_common import QT_OVER_PT_E_RANGES


ROOT.gStyle.SetOptDate(0)

MIN_PROJECTION_ENTRIES = 10.0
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


def project_resolution(hist2d: ROOT.TH2D, bin_index: int):
    """Project one observable bin onto the resolution axis."""
    projection = hist2d.ProjectionX(f"{hist2d.GetName()}_bin{bin_index + 1}", bin_index + 1, bin_index + 1)
    projection.SetDirectory(0)
    return projection


def should_draw_projection(hist: ROOT.TH1D) -> bool:
    """Require non-empty projections with modest statistics before drawing them."""
    return hist.Integral() > 0.0 and hist.GetEntries() >= MIN_PROJECTION_ENTRIES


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
        latex.DrawLatex(0.16, 0.88, plot_title)
        latex.DrawLatex(0.16, 0.78, f"{bins[bin_index]:.3g} to {bins[bin_index + 1]:.3g}")
        latex.DrawLatex(0.16, 0.68, f"Entries: {projection.GetEntries():.0f}")

    save_canvas_outputs(canvas, output_pdf)


def make_resolution_plots(
    input_root: str = "CombinedCollinsSiversJetSimulation.root",
    output_dir: str = "resultPlots",
    print_plots: bool = False,
    normalize: bool = True,
) -> None:
    """Generate the stored jet and angle resolution plot grids."""
    if not print_plots:
        return

    Path(output_dir).mkdir(exist_ok=True)
    root_file = ROOT.TFile.Open(input_root, "READ")
    if not root_file or root_file.IsZombie():
        raise OSError(f"unable to open ROOT file: {input_root}")
    try:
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
        root_file.Close()


def main() -> int:
    """Parse CLI arguments and generate the resolution plot set."""
    parser = argparse.ArgumentParser(description="Render jet and angle resolution plots from the combined QA output.")
    parser.add_argument("--input-root", default="CombinedCollinsSiversJetSimulation.root")
    parser.add_argument("--output-dir", default="resultPlots")
    parser.add_argument("--print-plots", action="store_true")
    parser.add_argument("--no-normalize", action="store_true")
    args = parser.parse_args()
    make_resolution_plots(
        input_root=args.input_root,
        output_dir=args.output_dir,
        print_plots=args.print_plots,
        normalize=not args.no_normalize,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
