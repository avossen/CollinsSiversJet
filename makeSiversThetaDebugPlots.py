#!/usr/bin/env python3
"""Plot debug theta(e, jet) distributions for x and Q² bins."""

from __future__ import annotations

import argparse
from pathlib import Path

import ROOT

from sivers_common import DEBUG_Q2_BINS, DEBUG_X_BINS, PI, bin_label, open_root_file, safe_get


ROOT.gStyle.SetOptStat(0)
MIN_THETA_DEBUG_ENTRIES = 10


def project_theta(hist3d: ROOT.TH3D, x_bin: int, q2_bin: int) -> ROOT.TH1D:
    """Project one theta distribution out of the combined theta(x, Q²) histogram."""
    hist3d.GetYaxis().SetRange(x_bin + 1, x_bin + 1)
    hist3d.GetZaxis().SetRange(q2_bin + 1, q2_bin + 1)
    projection = hist3d.ProjectionX(f"theta_x{x_bin + 1}_q2{q2_bin + 1}")
    projection.SetDirectory(0)
    hist3d.GetYaxis().SetRange(0, 0)
    hist3d.GetZaxis().SetRange(0, 0)
    return projection


def style_projection(hist: ROOT.TH1D, color: int) -> None:
    """Apply a consistent style to one theta projection."""
    hist.SetLineColor(color)
    hist.SetLineWidth(2)
    hist.SetMarkerColor(color)
    hist.SetMarkerStyle(20)
    hist.SetMarkerSize(0.6)


def should_draw_projection(hist: ROOT.TH1D) -> bool:
    """Return ``True`` when one theta projection has enough statistics to plot."""
    return hist.Integral() > 0.0 and hist.GetEntries() >= MIN_THETA_DEBUG_ENTRIES


def save_canvas_outputs(canvas: ROOT.TCanvas, output_pdf: str) -> None:
    """Write one plot canvas as both PDF and ROOT for later editing."""
    output_root = str(Path(output_pdf).with_suffix(".root"))
    canvas.Print(output_pdf)
    canvas.Print(output_root)


def make_theta_debug_plot(
    input_root: str = "CombinedCollinsSiversJetSimulation.root",
    output_dir: str = "resultPlots",
    normalize: bool = True,
    print_plot: bool = False,
) -> None:
    """Create a multi-pad debug canvas of theta(e, jet) across x and Q² bins."""
    Path(output_dir).mkdir(exist_ok=True)

    root_file = open_root_file(input_root)
    theta_vs_xq2 = safe_get(root_file, "thetaVsXQ2")

    n_x_bins = len(DEBUG_X_BINS) - 1
    n_q2_bins = len(DEBUG_Q2_BINS) - 1
    canvas = ROOT.TCanvas("thetaDebug", "thetaDebug", 1800, 1400)
    canvas.Divide(n_x_bins, n_q2_bins, 0.001, 0.001)

    colors = [4, 2, 8, 6, 46]
    projections = []
    for q2_bin in range(n_q2_bins):
        for x_bin in range(n_x_bins):
            pad_index = q2_bin * n_x_bins + x_bin + 1
            canvas.cd(pad_index)
            ROOT.gPad.SetLeftMargin(0.14)
            ROOT.gPad.SetRightMargin(0.04)
            ROOT.gPad.SetBottomMargin(0.14)
            ROOT.gPad.SetTopMargin(0.08)

            projection = project_theta(theta_vs_xq2, x_bin, q2_bin)
            projections.append(projection)
            if not should_draw_projection(projection):
                continue
            if normalize and projection.Integral() > 0.0:
                projection.Scale(1.0 / projection.Integral())

            style_projection(projection, colors[q2_bin % len(colors)])
            projection.SetTitle("")
            projection.GetXaxis().SetTitle("#theta(e, jet) [rad]")
            projection.GetYaxis().SetTitle("Normalized counts" if normalize else "Counts")
            projection.GetXaxis().SetRangeUser(0.0, PI)
            projection.Draw("hist")

            latex = ROOT.TLatex()
            latex.SetNDC()
            latex.SetTextSize(0.055)
            latex.DrawLatex(0.16, 0.90, f"x: {bin_label(DEBUG_X_BINS, x_bin)}")
            latex.DrawLatex(0.16, 0.82, f"Q^{{2}}: {bin_label(DEBUG_Q2_BINS, q2_bin, '.1f')}")
            latex.DrawLatex(0.16, 0.74, f"Entries: {projection.GetEntries():.0f}")

    if print_plot:
        suffix = "_normalized" if normalize else ""
        save_canvas_outputs(canvas, str(Path(output_dir) / f"SiversJetThetaDebugGrid{suffix}.pdf"))

    root_file.Close()


def main() -> int:
    """Parse CLI arguments and generate the theta debug plot."""
    parser = argparse.ArgumentParser(description="Plot theta(e, jet) debug distributions across x and Q² bins.")
    parser.add_argument(
        "--input",
        default="CombinedCollinsSiversJetSimulation.root",
        help="Combined ROOT file produced by combineSiversSimulation.py.",
    )
    parser.add_argument("--output-dir", default="resultPlots", help="Directory for the PDF output.")
    parser.add_argument(
        "--raw-counts",
        action="store_true",
        help="Draw raw counts instead of unit-normalized distributions.",
    )
    parser.add_argument("--print-plot", action="store_true", help="Write the PDF output.")
    args = parser.parse_args()
    make_theta_debug_plot(
        input_root=args.input,
        output_dir=args.output_dir,
        normalize=not args.raw_counts,
        print_plot=args.print_plot,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
