#!/usr/bin/env python3
"""Render the Collins asymmetry graphs produced by the extraction stage."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import ROOT

from collins_asymmetry_common import COLLINS_OBSERVABLES
from collins_common import SPECIES_INFO, XRANGES
from luminosity_config import DEFAULT_BEAM_CONFIG, DEFAULT_PROJECTED_LUMINOSITY_FB, format_beam_label, format_luminosity_latex


ROOT.gStyle.SetOptDate(0)

Y_AXIS_TITLE = "A_{UT}^{sin(#phi_{S} - #phi_{H})}"
DEFAULT_Y_AXIS_HALF_RANGE = 0.02
DISPLAY_OFFSET_FRACTION = 0.12
PION_KAON_STYLE_SPECS = (
    {
        "species": "Pion",
        "charge_label": "Plus",
        "legend_label": "#pi^{+}",
        "color": getattr(ROOT, "kBlue", 4) + 1,
        "marker_style": 20,
    },
    {
        "species": "Pion",
        "charge_label": "Minus",
        "legend_label": "#pi^{-}",
        "color": getattr(ROOT, "kViolet", 880) + 1,
        "marker_style": 21,
    },
    {
        "species": "Kaon",
        "charge_label": "Plus",
        "legend_label": "K^{+}",
        "color": getattr(ROOT, "kRed", 2) + 1,
        "marker_style": 22,
    },
    {
        "species": "Kaon",
        "charge_label": "Minus",
        "legend_label": "K^{-}",
        "color": getattr(ROOT, "kBlack", 1),
        "marker_style": 23,
    },
)
DEFAULT_STYLE_SPECS = {
    ("Pion", "Plus"): {"color": getattr(ROOT, "kBlue", 4) + 1, "marker_style": 20},
    ("Pion", "Minus"): {"color": getattr(ROOT, "kViolet", 880) + 1, "marker_style": 21},
    ("Kaon", "Plus"): {"color": getattr(ROOT, "kRed", 2) + 1, "marker_style": 22},
    ("Kaon", "Minus"): {"color": getattr(ROOT, "kBlack", 1), "marker_style": 23},
    ("Proton", "Plus"): {"color": getattr(ROOT, "kGreen", 3) + 2, "marker_style": 24},
    ("Proton", "Minus"): {"color": getattr(ROOT, "kGray", 920) + 2, "marker_style": 25},
}


def uses_log_scale(observable: str) -> bool:
    """Return ``True`` when the observable should use a logarithmic x-axis."""
    return observable == "x"


def display_position(
    low_edge: float,
    high_edge: float,
    *,
    use_log_scale: bool,
    offset_index: int = 0,
    n_offsets: int = 1,
) -> float:
    """Return one display x-position inside a bin, with an optional visual offset."""
    shift = offset_index - 0.5 * (n_offsets - 1)
    if use_log_scale:
        if low_edge <= 0.0 or high_edge <= 0.0:
            raise ValueError("log-scale bin display positions require positive bin edges")
        log_low = math.log(low_edge)
        log_high = math.log(high_edge)
        log_center = 0.5 * (log_low + log_high)
        return math.exp(log_center + shift * DISPLAY_OFFSET_FRACTION * (log_high - log_low))
    center = 0.5 * (low_edge + high_edge)
    return center + shift * DISPLAY_OFFSET_FRACTION * (high_edge - low_edge)


def display_positions(
    bins,
    *,
    use_log_scale: bool,
    offset_index: int = 0,
    n_offsets: int = 1,
) -> list[float]:
    """Return the per-bin display x-positions used by the stat-error graphs."""
    return [
        display_position(
            bins[bin_index],
            bins[bin_index + 1],
            use_log_scale=use_log_scale,
            offset_index=offset_index,
            n_offsets=n_offsets,
        )
        for bin_index in range(len(bins) - 1)
    ]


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
    source_graph: ROOT.TGraphErrors,
    *,
    bins=None,
    use_log_scale: bool = False,
    offset_index: int = 0,
    n_offsets: int = 1,
) -> ROOT.TGraphErrors:
    """Return a zero-centered copy that retains only the statistical errors."""
    projected = ROOT.TGraphErrors()
    for point in range(source_graph.GetN()):
        x_val = source_graph.GetPointX(point)
        if bins is not None:
            bin_index = bin_index_for_x_value(bins, x_val)
            if bin_index is None and point < len(bins) - 1:
                bin_index = point
            if bin_index is not None:
                x_val = display_position(
                    bins[bin_index],
                    bins[bin_index + 1],
                    use_log_scale=use_log_scale,
                    offset_index=offset_index,
                    n_offsets=n_offsets,
                )
        y_err = source_graph.GetErrorY(point)
        projected.SetPoint(point, x_val, 0.0)
        projected.SetPointError(point, 0.0, y_err)
    return projected


def style_graph(graph: ROOT.TGraphErrors, color: int, marker_style: int) -> None:
    """Apply a consistent style to one asymmetry graph."""
    graph.SetMarkerStyle(marker_style)
    graph.SetMarkerColor(color)
    graph.SetMarkerSize(1.1)
    graph.SetLineWidth(2)
    graph.SetLineColor(color)


def graph_y_extent(graph: ROOT.TGraphErrors) -> float:
    """Return the largest absolute y-value spanned by one graph."""
    max_value = 0.0
    for point in range(graph.GetN()):
        max_value = max(max_value, abs(graph.GetPointY(point)) + graph.GetErrorY(point))
    return max_value


def capped_y_axis_limit(graphs: list[ROOT.TGraphErrors]) -> float:
    """Return the fixed symmetric y-axis half-range used by the projected plots."""
    return DEFAULT_Y_AXIS_HALF_RANGE


def input_root_path(asymmetry_dir: str, species: str, charge_label: str, observable: str, x_bin: int | None = None) -> Path:
    """Build the asymmetry ROOT input path for one species/observable/charge."""
    if observable == "z_x":
        return Path(asymmetry_dir) / f"CollinsAsymmetry{species}{charge_label}Z_x{x_bin + 1}.root"
    return Path(asymmetry_dir) / f"CollinsAsymmetry{species}{charge_label}{COLLINS_OBSERVABLES[observable]['output_suffix']}.root"


def output_pdf_path(result_dir: str, species: str, charge_label: str, observable: str, x_bin: int | None = None) -> Path:
    """Build the PDF output path for one species/observable/charge."""
    if observable == "z_x":
        return Path(result_dir) / f"CollinsAsymmetry{species}{charge_label}Z_x{x_bin + 1}.pdf"
    return Path(result_dir) / f"CollinsAsymmetry{species}{charge_label}{COLLINS_OBSERVABLES[observable]['output_suffix']}.pdf"


def combined_output_pdf_path(result_dir: str, observable: str, x_bin: int | None = None) -> Path:
    """Build the PDF output path for one combined pion/kaon overlay plot."""
    if observable == "z_x":
        return Path(result_dir) / f"CollinsAsymmetryPiKZ_x{x_bin + 1}.pdf"
    return Path(result_dir) / f"CollinsAsymmetryPiK{COLLINS_OBSERVABLES[observable]['output_suffix']}.pdf"


def save_canvas_outputs(canvas: ROOT.TCanvas, output_pdf: str) -> None:
    """Write one plot canvas as both PDF and ROOT for later editing."""
    output_root = str(Path(output_pdf).with_suffix(".root"))
    canvas.Print(output_pdf)
    canvas.Print(output_root)


def load_projected_graph(
    input_root: str,
    *,
    bins,
    use_log_scale: bool = False,
    offset_index: int = 0,
    n_offsets: int = 1,
) -> ROOT.TGraphErrors:
    """Load one stored Collins asymmetry graph and convert it to a stat-error graph."""
    root_file = ROOT.TFile.Open(input_root, "READ")
    source_graph = root_file.Get("BeamAsymmetry")
    if not source_graph:
        root_file.Close()
        raise KeyError(f"missing BeamAsymmetry in {input_root}")
    graph = build_projected_graph(
        source_graph,
        bins=bins,
        use_log_scale=use_log_scale,
        offset_index=offset_index,
        n_offsets=n_offsets,
    )
    root_file.Close()
    return graph


def draw_graphs(
    graphs: list[ROOT.TGraphErrors],
    labels: list[str],
    output_pdf: str,
    x_title: str,
    plot_title: str,
    projected_lumi_fb: float,
    beam_config: str,
    *,
    x_min: float,
    x_max: float,
    use_log_scale: bool = False,
) -> None:
    """Render one or more Collins stat-error graphs to a PDF."""
    if not graphs:
        raise ValueError("draw_graphs requires at least one graph")

    canvas = ROOT.TCanvas(Path(output_pdf).stem, Path(output_pdf).stem, 900, 700)
    if use_log_scale:
        canvas.SetLogx()

    multi_graph = ROOT.TMultiGraph()
    for graph in graphs:
        multi_graph.Add(graph, "P")

    y_limit = capped_y_axis_limit(graphs)

    multi_graph.SetTitle("")
    multi_graph.Draw("A")
    multi_graph.GetXaxis().SetTitle(x_title)
    multi_graph.GetYaxis().SetTitle(Y_AXIS_TITLE)
    multi_graph.GetXaxis().SetLimits(x_min, x_max)
    multi_graph.GetYaxis().SetRangeUser(-y_limit, y_limit)

    zero_line = ROOT.TLine(x_min, 0.0, x_max, 0.0)
    zero_line.SetLineStyle(2)
    zero_line.Draw()

    if len(graphs) > 1:
        legend = ROOT.TLegend(0.66, 0.66, 0.88, 0.87)
        legend.SetFillColor(0)
        legend.SetBorderSize(0)
        for graph, label in zip(graphs, labels):
            legend.AddEntry(graph, label, "lp")
        legend.Draw()

    latex = ROOT.TLatex()
    latex.SetNDC()
    latex.DrawLatex(0.14, 0.93, plot_title)
    latex.DrawLatex(0.14, 0.88, f"{format_beam_label(beam_config)}, {format_luminosity_latex(projected_lumi_fb)}")
    save_canvas_outputs(canvas, output_pdf)


def render_species_plot(
    asymmetry_dir: str,
    result_dir: str,
    species: str,
    charge_label: str,
    observable: str,
    plot_title: str,
    projected_lumi_fb: float,
    beam_config: str,
    *,
    x_bin: int | None = None,
) -> None:
    """Render one species/charge stat-error plot."""
    style = DEFAULT_STYLE_SPECS.get((species, charge_label), {"color": getattr(ROOT, "kBlack", 1), "marker_style": 21})
    bins = XRANGES if observable == "x" else COLLINS_OBSERVABLES[observable]["bins"]
    graph = load_projected_graph(
        str(input_root_path(asymmetry_dir, species, charge_label, observable, x_bin=x_bin)),
        bins=bins,
        use_log_scale=uses_log_scale(observable),
    )
    style_graph(graph, style["color"], style["marker_style"])
    draw_graphs(
        [graph],
        [],
        str(output_pdf_path(result_dir, species, charge_label, observable, x_bin=x_bin)),
        COLLINS_OBSERVABLES[observable]["axis_title"],
        plot_title,
        projected_lumi_fb,
        beam_config,
        x_min=bins[0],
        x_max=bins[-1],
        use_log_scale=uses_log_scale(observable),
    )


def render_combined_pion_kaon_plot(
    asymmetry_dir: str,
    result_dir: str,
    observable: str,
    plot_title: str,
    projected_lumi_fb: float,
    beam_config: str,
    *,
    x_bin: int | None = None,
) -> None:
    """Render one combined pion/kaon overlay plot."""
    bins = XRANGES if observable == "x" else COLLINS_OBSERVABLES[observable]["bins"]
    graphs = []
    labels = []
    for offset_index, style in enumerate(PION_KAON_STYLE_SPECS):
        graph = load_projected_graph(
            str(input_root_path(asymmetry_dir, style["species"], style["charge_label"], observable, x_bin=x_bin)),
            bins=bins,
            use_log_scale=uses_log_scale(observable),
            offset_index=offset_index,
            n_offsets=len(PION_KAON_STYLE_SPECS),
        )
        style_graph(graph, style["color"], style["marker_style"])
        graphs.append(graph)
        labels.append(style["legend_label"])

    draw_graphs(
        graphs,
        labels,
        str(combined_output_pdf_path(result_dir, observable, x_bin=x_bin)),
        COLLINS_OBSERVABLES[observable]["axis_title"],
        plot_title,
        projected_lumi_fb,
        beam_config,
        x_min=bins[0],
        x_max=bins[-1],
        use_log_scale=uses_log_scale(observable),
    )


def makeStatErrPlots_piKP(
    iCase: int,
    xRange: int,
    iPrint: int,
    asymmetry_dir: str = "asymmetry",
    result_dir: str = "resultPlots",
    projected_lumi_fb: float = DEFAULT_PROJECTED_LUMINOSITY_FB,
    beam_config: str = DEFAULT_BEAM_CONFIG,
) -> None:
    """Compatibility wrapper that renders the requested Collins plots."""
    if iPrint != 1:
        return
    Path(result_dir).mkdir(exist_ok=True)

    mapping = {1: "q2", 2: "x", 3: "jt", 4: "z"}
    observable = mapping.get(iCase, "z")
    for species in SPECIES_INFO:
        for charge_label in ("Plus", "Minus"):
            render_species_plot(
                asymmetry_dir,
                result_dir,
                species,
                charge_label,
                observable,
                f"{species} {charge_label} Collins asymmetry",
                projected_lumi_fb,
                beam_config,
            )

    render_combined_pion_kaon_plot(
        asymmetry_dir,
        result_dir,
        observable,
        "Pion and kaon Collins asymmetry",
        projected_lumi_fb,
        beam_config,
    )

    if observable == "z":
        x_low = XRANGES[xRange - 1]
        x_high = XRANGES[xRange]
        for species in SPECIES_INFO:
            for charge_label in ("Plus", "Minus"):
                render_species_plot(
                    asymmetry_dir,
                    result_dir,
                    species,
                    charge_label,
                    "z_x",
                    f"{species} {charge_label} Collins asymmetry, {x_low:.3g} < x < {x_high:.3g}",
                    projected_lumi_fb,
                    beam_config,
                    x_bin=xRange - 1,
                )
        render_combined_pion_kaon_plot(
            asymmetry_dir,
            result_dir,
            "z_x",
            f"Pion and kaon Collins asymmetry, {x_low:.3g} < x < {x_high:.3g}",
            projected_lumi_fb,
            beam_config,
            x_bin=xRange - 1,
        )


def run_all_standard_plots(
    print_flag: int = 1,
    asymmetry_dir: str = "asymmetry",
    result_dir: str = "resultPlots",
    projected_lumi_fb: float = DEFAULT_PROJECTED_LUMINOSITY_FB,
    beam_config: str = DEFAULT_BEAM_CONFIG,
) -> None:
    """Generate all requested Collins asymmetry plots."""
    if print_flag != 1:
        return
    Path(result_dir).mkdir(exist_ok=True)

    for observable in ("q2", "x", "z", "jt"):
        for species in SPECIES_INFO:
            for charge_label in ("Plus", "Minus"):
                render_species_plot(
                    asymmetry_dir,
                    result_dir,
                    species,
                    charge_label,
                    observable,
                    f"{species} {charge_label} Collins asymmetry",
                    projected_lumi_fb,
                    beam_config,
                )
        render_combined_pion_kaon_plot(
            asymmetry_dir,
            result_dir,
            observable,
            "Pion and kaon Collins asymmetry",
            projected_lumi_fb,
            beam_config,
        )

    for x_bin in range(len(XRANGES) - 1):
        x_low = XRANGES[x_bin]
        x_high = XRANGES[x_bin + 1]
        for species in SPECIES_INFO:
            for charge_label in ("Plus", "Minus"):
                render_species_plot(
                    asymmetry_dir,
                    result_dir,
                    species,
                    charge_label,
                    "z_x",
                    f"{species} {charge_label} Collins asymmetry, {x_low:.3g} < x < {x_high:.3g}",
                    projected_lumi_fb,
                    beam_config,
                    x_bin=x_bin,
                )
        render_combined_pion_kaon_plot(
            asymmetry_dir,
            result_dir,
            "z_x",
            f"Pion and kaon Collins asymmetry, {x_low:.3g} < x < {x_high:.3g}",
            projected_lumi_fb,
            beam_config,
            x_bin=x_bin,
        )


def main() -> int:
    """Parse CLI arguments and generate the requested Collins plots."""
    parser = argparse.ArgumentParser(description="Render the Collins asymmetry plots.")
    parser.add_argument("--asymmetry-dir", default="asymmetry")
    parser.add_argument("--result-dir", default="resultPlots")
    parser.add_argument("--projected-lumi-fb", type=float, default=DEFAULT_PROJECTED_LUMINOSITY_FB)
    parser.add_argument("--beam-config", default=DEFAULT_BEAM_CONFIG)
    parser.add_argument("--print-plots", action="store_true")
    args = parser.parse_args()
    run_all_standard_plots(
        print_flag=1 if args.print_plots else 0,
        asymmetry_dir=args.asymmetry_dir,
        result_dir=args.result_dir,
        projected_lumi_fb=args.projected_lumi_fb,
        beam_config=args.beam_config,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
