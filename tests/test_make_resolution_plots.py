"""Tests for the resolution export helper."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

from tests.helpers import FakeTH1Base, FakeTH2, fresh_import, install_fake_root


class WritableHist(FakeTH1Base):
    """Histogram stub that records writes to the active fake ROOT file."""

    def GetName(self) -> str:
        return self.name

    def SetName(self, name: str) -> None:
        self.name = name

    def Write(self) -> None:
        FakeOutputFile.current.written.append(self.name)


class ProjectableHist2D(FakeTH2):
    """2D histogram stub with fixed projection content."""

    def __init__(self, name: str) -> None:
        super().__init__(name, "", 0)
        self.projection_history = []

    def GetName(self) -> str:
        return self.name

    def ProjectionX(self, name: str, low_bin: int, high_bin: int):
        projection = WritableHist(name, "", 0)
        projection.integral_value = 12.0
        projection.entries = 12.0
        projection.stddev_value = 0.24
        projection.maximum_bin = 3
        projection.maximum_value = 5.0
        projection.bin_centers = {3: 0.05}
        projection.bin_widths = {3: 0.1}
        projection.fit_parameters = (5.0, 0.04, 0.18)
        self.projection_history.append(projection)
        return projection


class FakeInputFile:
    """ROOT input-file stub backed by an in-memory object map."""

    def __init__(self, path: str, objects: dict[str, object]) -> None:
        self.path = path
        self.objects = objects

    def Get(self, name: str):
        return self.objects.get(name)

    def Close(self) -> None:
        return None

    def IsZombie(self) -> bool:
        return False

    def GetName(self) -> str:
        return self.path


class FakeOutputFile:
    """ROOT output-file stub that records written histogram names."""

    current = None

    def __init__(self, path: str) -> None:
        self.path = path
        self.written = []

    def cd(self) -> None:
        FakeOutputFile.current = self

    def Close(self) -> None:
        return None

    def IsZombie(self) -> bool:
        return False

    def GetName(self) -> str:
        return self.path


class MakeResolutionPlotsTest(unittest.TestCase):
    """Cover the histogram export and PDF rendering behavior."""

    def setUp(self) -> None:
        self.previous_root = sys.modules.get("ROOT")
        install_fake_root()
        for module_name in ("makeResolutionPlots", "collins_common", "sivers_common", "analysis_binning", "luminosity_config"):
            sys.modules.pop(module_name, None)
        self.module = fresh_import("makeResolutionPlots")

    def tearDown(self) -> None:
        sys.modules.pop("makeResolutionPlots", None)
        if self.previous_root is None:
            sys.modules.pop("ROOT", None)
        else:
            sys.modules["ROOT"] = self.previous_root

    def configure_minimal_resolution_inputs(self, tmpdir: str):
        """Shrink the tested observable set and prepare matching fake histograms."""
        self.module.JET_RESOLUTION_OBSERVABLES = {"q2": [0.0, 1.0, 2.0]}
        self.module.COLLINS_RESOLUTION_OBSERVABLES = {"x": [0.0, 1.0]}
        self.module.JET_RESOLUTION_PLOTS = {
            "jetPtResolution": {"title": "Jet p_{T} resolution", "x_title": "(p_{T}^{reco} - p_{T}^{gen}) / p_{T}^{gen}"},
            "siversAngleResolution": {
                "title": "Sivers angle resolution",
                "x_title": "#Delta#phi_{reco}(e, jet) - #Delta#phi_{truth}(e, jet)",
            },
        }
        self.module.ACTUAL_DIFFERENCE_HISTOGRAMS = {
            "jetPtDifference": {"x_title": "p_{T}^{reco} - p_{T}^{gen} [GeV]"},
            "siversAngleDifference": {"x_title": "#Delta#phi_{reco}(e, jet) - #Delta#phi_{truth}(e, jet)"},
        }
        self.module.SPECIES_INFO = {"Pion": {"pdg": 211}}

        input_objects = {
            "jetPtDifference": WritableHist("jetPtDifference", "", 0),
            "siversAngleDifference": WritableHist("siversAngleDifference", "", 0),
            "collinsAngleDifferencePion": WritableHist("collinsAngleDifferencePion", "", 0),
            "jetPtResolution_q2": ProjectableHist2D("jetPtResolution_q2"),
            "siversAngleResolution_q2": ProjectableHist2D("siversAngleResolution_q2"),
            "collinsAngleResolutionPion_x": ProjectableHist2D("collinsAngleResolutionPion_x"),
        }
        input_file = FakeInputFile(str(Path(tmpdir) / "Combined.root"), input_objects)
        output_file = FakeOutputFile(str(Path(tmpdir) / self.module.DEFAULT_OUTPUT_ROOT_NAME))
        return input_file, output_file

    def test_make_resolution_plots_exports_difference_hists_and_bin_projections(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            input_file, output_file = self.configure_minimal_resolution_inputs(tmpdir)
            sys.modules["ROOT"].TFile.Open = lambda path, mode="READ": input_file if mode == "READ" else output_file

            self.module.make_resolution_plots(input_root="Combined.root", output_dir=tmpdir, print_plots=False)

            self.assertEqual(
                output_file.written,
                [
                    "jetPtDifference",
                    "siversAngleDifference",
                    "collinsAngleDifferencePion",
                    "jetPtResolution_q2_bin1",
                    "jetPtResolution_q2_bin2",
                    "siversAngleResolution_q2_bin1",
                    "siversAngleResolution_q2_bin2",
                    "collinsAngleResolutionPion_x_bin1",
                ],
            )

    def test_make_resolution_plots_still_renders_requested_pdf_grids(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            input_file, output_file = self.configure_minimal_resolution_inputs(tmpdir)
            sys.modules["ROOT"].TFile.Open = lambda path, mode="READ": input_file if mode == "READ" else output_file
            save_calls = []
            self.module.save_canvas_outputs = lambda canvas, path: save_calls.append(path)

            self.module.make_resolution_plots(input_root="Combined.root", output_dir=tmpdir, print_plots=True)

            self.assertEqual(
                save_calls,
                [
                    str(Path(tmpdir) / "jetPtResolution_q2.pdf"),
                    str(Path(tmpdir) / "siversAngleResolution_q2.pdf"),
                    str(Path(tmpdir) / "collinsAngleResolutionPion_x.pdf"),
                ],
            )

    def test_render_projection_grid_annotates_stddev_and_gaussian_peak_fit(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            input_file, _ = self.configure_minimal_resolution_inputs(tmpdir)
            self.module.save_canvas_outputs = lambda canvas, path: None

            self.module.render_projection_grid(
                input_file,
                "jetPtResolution_q2",
                [0.0, 1.0, 2.0],
                str(Path(tmpdir) / "jetPtResolution_q2.pdf"),
                plot_title="Jet p_{T} resolution vs. q2",
                x_title="(p_{T}^{reco} - p_{T}^{gen}) / p_{T}^{gen}",
                normalize=True,
            )

            latex_lines = [text for _, _, text in sys.modules["ROOT"].TLatex.last_created.lines]
            self.assertIn("Std. dev.: 0.24", latex_lines)
            self.assertIn("Gaussian peak fit: #mu = 0.04, #sigma = 0.18", latex_lines)
            self.assertEqual(input_file.Get("jetPtResolution_q2").projection_history[0].fit_calls[0][1], "QRS0")


if __name__ == "__main__":
    unittest.main()
