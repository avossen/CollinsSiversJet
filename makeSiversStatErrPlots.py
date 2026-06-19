#!/usr/bin/env python3
"""Render the Sivers asymmetry graphs produced by the extraction stage."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import ROOT

from luminosity_config import DEFAULT_BEAM_CONFIG, DEFAULT_PROJECTED_LUMINOSITY_FB, format_beam_label, format_luminosity_latex
from sivers_asymmetry_common import SIVERS_OBSERVABLES
from sivers_common import XRANGES


ROOT.gStyle.SetOptDate(0)

DEFAULT_Y_AXIS_HALF_RANGE = 0.02


def uses_log_scale(observable: str) -> bool:
    """Return ``True`` when the observable should use a logarithmic x-axis."""
    return observable == "x"


def display_positions(bins, *, use_log_scale: bool) -> list[float]:
    """Return the display x-positions used by the stat-error graphs."""
    positions = []
    for bin_index in range(len(bins) - 1):
        low_edge = bins[bin_index]
        high_edge = bins[bin_index + 1]
        if use_log_scale:
            if low_edge <= 0.0 or high_edge <= 0.0:
                raise ValueError("log-scale display positions require positive bin edges")
            positions.append(math.sqrt(low_edge * high_edge))
        else:
            positions.append(0.5 * (low_edge + high_edge))
    return positions


def bin_index_for_x_value(bins, x_value: float) -> int | None:
    """Return the bin index containing one graph x-value, or ``None`` when unknown."""
    for bin_index in range(len(bins) - 1):
        low_edge = bins[bin_index]
        high_edge = bins[bin_index + 1]
        is_last_bin = bin_index == len(bins) - 2
        if low_edge <= x_value < high_edge or (is_last_bin and x_value == high_edge):
            return bin_index
    return None


def build_projected_graph(
    graph: ROOT.TGraphErrors,
    *,
    bins=None,
    use_log_scale: bool = False,
) -> ROOT.TGraphErrors:
    """Return a zero-centered copy that retains only the statistical errors."""
    projected = ROOT.TGraphErrors()
    x_positions = display_positions(bins, use_log_scale=use_log_scale) if bins is not None else None
    for point in range(graph.GetN()):
        x_val = graph.GetPointX(point)
        if bins is not None and x_positions is not None:
            bin_index = bin_index_for_x_value(bins, x_val)
            if bin_index is None and point < len(bins) - 1:
                bin_index = point
            if bin_index is not None:
                x_val = x_positions[bin_index]
        y_err = graph.GetErrorY(point)
        projected.SetPoint(point, x_val, 0.0)
        projected.SetPointError(point, 0.0, y_err)
    return projected


def style_graph(graph: ROOT.TGraphErrors) -> None:
    """Apply a consistent style to one Sivers asymmetry graph."""
    graph.SetMarkerStyle(21)
    graph.SetMarkerColor(4)
    graph.SetMarkerSize(1.0)
    graph.SetLineWidth(2)
    graph.SetLineColor(4)


def graph_y_extent(graph: ROOT.TGraphErrors) -> float:
    """Return the largest absolute y-value spanned by one graph."""
    max_value = 0.0
    for point in range(graph.GetN()):
        max_value = max(max_value, abs(graph.GetPointY(point)) + graph.GetErrorY(point))
    return max_value


def capped_y_axis_limit(graph: ROOT.TGraphErrors) -> float:
    """Return the fixed symmetric y-axis half-range used by the projected plots."""
    return DEFAULT_Y_AXIS_HALF_RANGE


def save_canvas_outputs(canvas: ROOT.TCanvas, output_pdf: str) -> None:
    """Write one plot canvas as both PDF and ROOT for later editing."""
    output_root = str(Path(output_pdf).with_suffix(".root"))
    canvas.Print(output_pdf)
    canvas.Print(output_root)


def draw_graph(
    input_root: str,
    output_pdf: str,
    observable: str,
    x_title: str,
    plot_title: str,
    projected_lumi_fb: float,
    beam_config: str,
) -> None:
    """Render one stored Sivers asymmetry graph to PDF."""
    root_file = ROOT.TFile.Open(input_root, "READ")
    source_graph = root_file.Get("JetElectronAsymmetry")
    if not source_graph:
        root_file.Close()
        raise KeyError(f"missing JetElectronAsymmetry in {input_root}")
    bins = SIVERS_OBSERVABLES[observable]["bins"]
    graph = build_projected_graph(source_graph, bins=bins, use_log_scale=uses_log_scale(observable))

    style_graph(graph)
    canvas = ROOT.TCanvas("siversAsymmetry", "siversAsymmetry", 900, 700)
    if uses_log_scale(observable):
        canvas.SetLogx()
    graph.SetTitle("")
    graph.GetXaxis().SetLimits(bins[0], bins[-1])
    graph.GetXaxis().SetTitle(x_title)
    graph.GetYaxis().SetTitle("A_{UT}^{sin(#Delta#phi_{e,jet})}")
    graph.Draw("AP")
    y_limit = capped_y_axis_limit(graph)
    graph.GetYaxis().SetRangeUser(-y_limit, y_limit)

    zero_line = ROOT.TLine(bins[0], 0.0, bins[-1], 0.0)
    zero_line.SetLineStyle(2)
    zero_line.Draw()

    latex = ROOT.TLatex()
    latex.SetNDC()
    latex.DrawLatex(0.14, 0.93, plot_title)
    latex.DrawLatex(0.14, 0.88, f"{format_beam_label(beam_config)}, {format_luminosity_latex(projected_lumi_fb)}")
    save_canvas_outputs(canvas, output_pdf)
    root_file.Close()


def make_plot(
    asymmetry_dir: str = "asymmetry",
    output_dir: str = "resultPlots",
    print_plots: bool = False,
    projected_lumi_fb: float = DEFAULT_PROJECTED_LUMINOSITY_FB,
    beam_config: str = DEFAULT_BEAM_CONFIG,
) -> None:
    """Generate all requested Sivers asymmetry plots."""
    if not print_plots:
        return
    Path(output_dir).mkdir(exist_ok=True)

    for observable in ("q2", "x", "qt", "qt_over_pt_e"):
        input_root = Path(asymmetry_dir) / f"SiversJetAsymmetry_{SIVERS_OBSERVABLES[observable]['output_suffix']}.root"
        output_pdf = Path(output_dir) / f"{input_root.stem}.pdf"
        draw_graph(
            str(input_root),
            str(output_pdf),
            observable,
            SIVERS_OBSERVABLES[observable]["axis_title"],
            "Jet-electron Sivers asymmetry",
            projected_lumi_fb,
            beam_config,
        )

    for x_bin in range(len(XRANGES) - 1):
        input_root = Path(asymmetry_dir) / f"SiversJetAsymmetry_QtOverPtE_x{x_bin + 1}.root"
        output_pdf = Path(output_dir) / f"{input_root.stem}.pdf"
        x_low = XRANGES[x_bin]
        x_high = XRANGES[x_bin + 1]
        draw_graph(
            str(input_root),
            str(output_pdf),
            "qt_over_pt_e",
            SIVERS_OBSERVABLES["qt_over_pt_e"]["axis_title"],
            f"Jet-electron Sivers asymmetry, {x_low:.3g} < x < {x_high:.3g}",
            projected_lumi_fb,
            beam_config,
        )


def main() -> int:
    """Parse CLI arguments and generate the Sivers asymmetry plots."""
    parser = argparse.ArgumentParser(description="Render the Sivers asymmetry plots.")
    parser.add_argument("--asymmetry-dir", default="asymmetry")
    parser.add_argument("--output-dir", default="resultPlots")
    parser.add_argument("--print-plots", action="store_true")
    parser.add_argument("--projected-lumi-fb", type=float, default=DEFAULT_PROJECTED_LUMINOSITY_FB)
    parser.add_argument("--beam-config", default=DEFAULT_BEAM_CONFIG)
    args = parser.parse_args()
    make_plot(
        asymmetry_dir=args.asymmetry_dir,
        output_dir=args.output_dir,
        print_plots=args.print_plots,
        projected_lumi_fb=args.projected_lumi_fb,
        beam_config=args.beam_config,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
