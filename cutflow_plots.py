#!/usr/bin/env python3
"""Helpers for writing cut-rejection summaries as ROOT histograms and plots."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import ROOT


@dataclass
class CutStepSummary:
    """Track how many entries reach and fail one sequential cut."""

    label: str
    input_count: int = 0
    rejected_count: int = 0

    @property
    def rejected_percentage(self) -> float:
        """Return the fraction rejected at this step in percent."""
        if self.input_count <= 0:
            return 0.0
        return 100.0 * self.rejected_count / self.input_count


def save_canvas_outputs(canvas: ROOT.TCanvas, output_pdf: str) -> None:
    """Persist one canvas to matching PDF and ROOT files."""
    output_root = str(Path(output_pdf).with_suffix(".root"))
    canvas.Print(output_pdf)
    canvas.Print(output_root)


def build_cut_percentage_histogram(
    hist_name: str,
    title: str,
    cut_steps: Sequence[CutStepSummary],
) -> ROOT.TH1D:
    """Create one bar-chart histogram of rejected percentages per cut."""
    histogram = ROOT.TH1D(
        hist_name,
        f"{title};Cut;Rejected [% of entries reaching cut]",
        len(cut_steps),
        0.0,
        float(len(cut_steps)),
    )
    histogram.SetStats(0)
    histogram.SetFillColor(600)
    histogram.SetLineColor(1)
    histogram.SetLineWidth(2)

    max_percentage = 0.0
    for bin_index, cut_step in enumerate(cut_steps, start=1):
        percentage = cut_step.rejected_percentage
        histogram.SetBinContent(bin_index, percentage)
        histogram.SetBinError(bin_index, 0.0)
        histogram.GetXaxis().SetBinLabel(bin_index, cut_step.label)
        max_percentage = max(max_percentage, percentage)

    histogram.SetMinimum(0.0)
    histogram.SetMaximum(max(12.0, min(110.0, max_percentage * 1.2 + 5.0)))
    return histogram


def render_cut_percentage_plot(histogram: ROOT.TH1D, output_pdf: str) -> ROOT.TCanvas:
    """Draw one cut-percentage histogram and save the resulting canvas."""
    canvas = ROOT.TCanvas(histogram.GetName(), histogram.GetName(), 1200, 700)
    if hasattr(ROOT, "gPad") and ROOT.gPad is not None:
        ROOT.gPad.SetLeftMargin(0.12)
        ROOT.gPad.SetRightMargin(0.05)
        ROOT.gPad.SetBottomMargin(0.28)
        ROOT.gPad.SetTopMargin(0.08)

    histogram.Draw("bar2")

    label = ROOT.TLatex()
    if hasattr(label, "SetTextAlign"):
        label.SetTextAlign(21)
    if hasattr(label, "SetTextSize"):
        label.SetTextSize(0.03)
    for bin_index in range(1, histogram.GetNbinsX() + 1):
        percentage = histogram.GetBinContent(bin_index)
        label.DrawLatex(histogram.GetBinCenter(bin_index), percentage + 1.0, f"{percentage:.1f}%")

    save_canvas_outputs(canvas, output_pdf)
    return canvas


def write_cut_percentage_products(
    output_file: ROOT.TFile,
    output_pdf: str,
    hist_name: str,
    title: str,
    cut_steps: Sequence[CutStepSummary],
) -> ROOT.TH1D:
    """Write one cut-percentage histogram to a ROOT file and save its plot."""
    histogram = build_cut_percentage_histogram(hist_name, title, cut_steps)
    output_file.cd()
    histogram.Write()
    render_cut_percentage_plot(histogram, output_pdf)
    return histogram
