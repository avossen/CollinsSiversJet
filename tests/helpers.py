"""Test helpers for the SiversJet unittest suite."""

from __future__ import annotations

import importlib
import math
import sys
import types
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class FakeAxis:
    """Minimal histogram axis stub used by the ROOT stand-in."""

    def __init__(self) -> None:
        self.range = (0, 0)
        self.title = None
        self.range_user = None
        self.limits = None
        self.ndivisions = None
        self.labels = {}

    def SetRange(self, low: int, high: int) -> None:
        self.range = (low, high)

    def SetTitle(self, title: str) -> None:
        self.title = title

    def SetRangeUser(self, low: float, high: float) -> None:
        self.range_user = (low, high)

    def SetLimits(self, low: float, high: float) -> None:
        self.limits = (low, high)

    def SetNdivisions(self, value: int) -> None:
        self.ndivisions = value

    def SetBinLabel(self, bin_index: int, label: str) -> None:
        self.labels[bin_index] = label

    def __getattr__(self, name: str):
        if name.startswith("Set") or name.startswith("Center"):
            return lambda *args, **kwargs: None
        raise AttributeError(name)


class FakeTH1Base:
    """Common histogram behavior for 1D projections and QA histograms."""

    def __init__(self, name: str, title: str, *args) -> None:
        self.name = name
        self.title = title
        self.args = args
        self.xaxis = FakeAxis()
        self.yaxis = FakeAxis()
        self.directory = None
        self.add_calls = []
        self.draw_calls = []
        self.line_color = None
        self.line_width = None
        self.marker_color = None
        self.marker_style = None
        self.marker_size = None
        self.integral_value = 0.0
        self.entries = 0.0
        self.scaled_by = None
        self.stddev_value = 0.0
        self.maximum_bin = 1
        self.maximum_value = 0.0
        self.bin_centers = {}
        self.bin_widths = {}
        self.fit_parameters = (0.0, 0.0, 0.0)
        self.fit_status = 0
        self.fit_calls = []
        self.bin_contents = {}
        self.bin_errors = {}
        self.minimum = None
        self.maximum = None

    @staticmethod
    def SetDefaultSumw2(*args, **kwargs) -> None:
        return None

    def Add(self, other, weight: float = 1.0) -> None:
        self.add_calls.append((other, weight))

    def Write(self) -> None:
        return None

    def SetDirectory(self, value) -> None:
        self.directory = value

    def SetLineColor(self, color: int) -> None:
        self.line_color = color

    def SetLineWidth(self, width: int) -> None:
        self.line_width = width

    def SetMarkerColor(self, color: int) -> None:
        self.marker_color = color

    def SetMarkerStyle(self, style: int) -> None:
        self.marker_style = style

    def SetMarkerSize(self, size: float) -> None:
        self.marker_size = size

    def SetTitle(self, title: str) -> None:
        self.title = title

    def GetName(self) -> str:
        return self.name

    def SetName(self, name: str) -> None:
        self.name = name

    def GetXaxis(self) -> FakeAxis:
        return self.xaxis

    def GetYaxis(self) -> FakeAxis:
        return self.yaxis

    def Integral(self) -> float:
        return self.integral_value

    def SetBinContent(self, bin_index: int, value: float) -> None:
        self.bin_contents[bin_index] = value

    def GetBinContent(self, bin_index: int) -> float:
        return self.bin_contents.get(bin_index, 0.0)

    def SetBinError(self, bin_index: int, value: float) -> None:
        self.bin_errors[bin_index] = value

    def Scale(self, factor: float) -> None:
        self.scaled_by = factor
        self.integral_value *= factor

    def Draw(self, mode: str = "") -> None:
        self.draw_calls.append(mode)

    def GetEntries(self) -> float:
        return self.entries

    def GetStdDev(self) -> float:
        return self.stddev_value

    def GetMaximumBin(self) -> int:
        return self.maximum_bin

    def GetMaximum(self) -> float:
        return self.maximum_value

    def GetBinCenter(self, bin_index: int) -> float:
        return self.bin_centers.get(bin_index, float(bin_index))

    def GetBinWidth(self, bin_index: int) -> float:
        return self.bin_widths.get(bin_index, 1.0)

    def GetNbinsX(self) -> int:
        if self.args:
            first_arg = self.args[0]
            if isinstance(first_arg, int):
                return first_arg
        return len(self.bin_contents)

    def SetMinimum(self, value: float) -> None:
        self.minimum = value

    def SetMaximum(self, value: float) -> None:
        self.maximum = value

    def Fit(self, function, options: str = "", *args):
        self.fit_calls.append((function, options, args))
        if hasattr(function, "SetParameters"):
            function.SetParameters(*self.fit_parameters)
        return types.SimpleNamespace(Status=lambda: self.fit_status)

    def __getattr__(self, name: str):
        if name.startswith("Set"):
            return lambda *args, **kwargs: None
        raise AttributeError(name)


class FakeTH2(FakeTH1Base):
    """Minimal 2D histogram stub."""


class FakeTH3(FakeTH1Base):
    """Minimal 3D histogram stub with projection support."""

    def __init__(self, name: str, title: str, *args) -> None:
        super().__init__(name, title, *args)
        self.zaxis = FakeAxis()
        self.projection_integrals = {}
        self.projection_entries = {}
        self.projection_history = []
        self.last_projection = None

    def GetZaxis(self) -> FakeAxis:
        return self.zaxis

    def ProjectionX(self, name: str):
        projection = FakeTH1Base(name, "", 0)
        key = (self.yaxis.range, self.zaxis.range)
        projection.integral_value = self.projection_integrals.get(key, 0.0)
        projection.entries = self.projection_entries.get(key, 0.0)
        self.projection_history.append(projection)
        self.last_projection = (name, key)
        return projection


class FakeTGraphErrors:
    """Minimal graph stub with point and error storage."""

    def __init__(self) -> None:
        self.points = []
        self.errors = []
        self.title = None
        self.xaxis = FakeAxis()
        self.yaxis = FakeAxis()
        self.marker_style = None
        self.marker_color = None
        self.marker_size = None
        self.line_width = None
        self.line_color = None

    def _ensure_index(self, index: int) -> None:
        while len(self.points) <= index:
            self.points.append((0.0, 0.0))
            self.errors.append((0.0, 0.0))

    def SetPoint(self, index: int, x_val: float, y_val: float) -> None:
        self._ensure_index(index)
        self.points[index] = (x_val, y_val)

    def SetPointError(self, index: int, x_err: float, y_err: float) -> None:
        self._ensure_index(index)
        self.errors[index] = (x_err, y_err)

    def GetN(self) -> int:
        return len(self.points)

    def GetPointX(self, index: int) -> float:
        return self.points[index][0]

    def GetPointY(self, index: int) -> float:
        return self.points[index][1]

    def GetErrorY(self, index: int) -> float:
        return self.errors[index][1]

    def GetXaxis(self) -> FakeAxis:
        return self.xaxis

    def GetYaxis(self) -> FakeAxis:
        return self.yaxis

    def SetMarkerStyle(self, style: int) -> None:
        self.marker_style = style

    def SetMarkerColor(self, color: int) -> None:
        self.marker_color = color

    def SetMarkerSize(self, size: float) -> None:
        self.marker_size = size

    def SetLineWidth(self, width: int) -> None:
        self.line_width = width

    def SetLineColor(self, color: int) -> None:
        self.line_color = color

    def SetTitle(self, title: str) -> None:
        self.title = title

    def Draw(self, mode: str = "") -> None:
        return None


class FakeTCanvas:
    """Canvas stub that records output file requests."""

    last_created = None

    def __init__(self, *args) -> None:
        self.args = args
        self.divide_args = None
        self.cd_calls = []
        self.print_calls = []
        self.logx = False
        FakeTCanvas.last_created = self

    def Divide(self, *args) -> None:
        self.divide_args = args

    def cd(self, pad_index: int) -> None:
        self.cd_calls.append(pad_index)

    def Print(self, path: str) -> None:
        self.print_calls.append(path)

    def SetLogx(self, value: bool = True) -> None:
        self.logx = value


class FakeTLegend:
    """Legend stub."""

    def __init__(self, *args) -> None:
        self.entries = []

    def SetFillColor(self, *args) -> None:
        return None

    def SetBorderSize(self, *args) -> None:
        return None

    def AddEntry(self, graph, label: str, option: str) -> None:
        self.entries.append((graph, label, option))

    def Draw(self) -> None:
        return None


class FakeTLatex:
    """Latex text stub."""

    last_created = None

    def __init__(self) -> None:
        self.lines = []
        FakeTLatex.last_created = self

    def SetNDC(self) -> None:
        return None

    def SetTextSize(self, *args) -> None:
        return None

    def SetTextAlign(self, *args) -> None:
        return None

    def DrawLatex(self, x_pos: float, y_pos: float, text: str) -> None:
        self.lines.append((x_pos, y_pos, text))


class FakeTLine:
    """Line stub."""

    def __init__(self, *args) -> None:
        self.args = args

    def SetLineStyle(self, *args) -> None:
        return None

    def SetLineWidth(self, *args) -> None:
        return None

    def SetLineColor(self, *args) -> None:
        return None

    def Draw(self) -> None:
        return None


class FakeTVector3:
    """Vector stub sufficient for the tested helper functions."""

    def __init__(self, x_val: float = 0.0, y_val: float = 0.0, z_val: float = 0.0) -> None:
        self.x = x_val
        self.y = y_val
        self.z = z_val

    def SetXYZ(self, x_val: float, y_val: float, z_val: float) -> None:
        self.x = x_val
        self.y = y_val
        self.z = z_val

    def X(self) -> float:
        return self.x

    def Y(self) -> float:
        return self.y

    def Z(self) -> float:
        return self.z

    def Mag(self) -> float:
        return math.sqrt(self.x * self.x + self.y * self.y + self.z * self.z)


class FakePad:
    """Global pad stub."""

    def SetLeftMargin(self, *args) -> None:
        return None

    def SetRightMargin(self, *args) -> None:
        return None

    def SetBottomMargin(self, *args) -> None:
        return None

    def SetTopMargin(self, *args) -> None:
        return None


class FakeReaderArrayFactory:
    """Stand-in for ``ROOT.TTreeReaderArray``."""

    def __init__(self, cpp_type: str) -> None:
        self.cpp_type = cpp_type

    def __call__(self, reader, branch: str):
        return {"cpp_type": self.cpp_type, "reader": reader, "branch": branch}


class FakeTFile:
    """TFile stub."""

    @classmethod
    def Open(cls, *args, **kwargs):
        return types.SimpleNamespace(
            args=args,
            kwargs=kwargs,
            cd=lambda: None,
            Close=lambda: None,
            IsZombie=lambda: False,
            GetName=lambda: args[0] if args else "fake.root",
        )


class FakeTF1:
    """Minimal fitted-function stub."""

    def __init__(self, name: str, formula: str, low: float, high: float) -> None:
        self.name = name
        self.formula = formula
        self.range = (low, high)
        self.parameters = [0.0, 0.0, 0.0]
        self.line_color = None
        self.line_width = None
        self.draw_calls = []

    def SetParameters(self, *parameters: float) -> None:
        self.parameters = list(parameters)

    def GetParameter(self, index: int) -> float:
        return self.parameters[index]

    def SetLineColor(self, color: int) -> None:
        self.line_color = color

    def SetLineWidth(self, width: int) -> None:
        self.line_width = width

    def Draw(self, option: str = "") -> None:
        self.draw_calls.append(option)


class FakeStyle:
    """ROOT style stub."""

    def SetOptStat(self, *args) -> None:
        return None

    def SetOptDate(self, *args) -> None:
        return None


def install_fake_root():
    """Install a fake ROOT module into ``sys.modules``."""
    fake_root = types.SimpleNamespace(
        gStyle=FakeStyle(),
        gPad=FakePad(),
        TH1=FakeTH1Base,
        TH1D=FakeTH1Base,
        TH2D=FakeTH2,
        TH2F=FakeTH2,
        TH3D=FakeTH3,
        TGraphErrors=FakeTGraphErrors,
        TCanvas=FakeTCanvas,
        TLegend=FakeTLegend,
        TLatex=FakeTLatex,
        TLine=FakeTLine,
        TVector3=FakeTVector3,
        TTreeReaderArray=FakeReaderArrayFactory,
        TFile=FakeTFile,
        TF1=FakeTF1,
    )
    sys.modules["ROOT"] = fake_root
    return fake_root


def fresh_import(module_name: str):
    """Import a module after removing any cached copy."""
    sys.modules.pop(module_name, None)
    return importlib.import_module(module_name)


class FakeArray:
    """Simple array-like wrapper that mimics ROOT reader arrays."""

    def __init__(self, values) -> None:
        self.values = list(values)

    def GetSize(self) -> int:
        return len(self.values)

    def __getitem__(self, index: int):
        return self.values[index]
