"""Tests for coverage-aware luminosity weighting in the combine step."""

from __future__ import annotations

import sys
import types
import unittest

from luminosity_config import get_generated_luminosity_fb
from tests.helpers import FakeTH1Base, install_fake_root


class CombineCollinsSiversSimulationTest(unittest.TestCase):
    """Check that persisted coverage fractions rescale the luminosity weights."""

    def test_combine_scales_weight_by_inverse_download_coverage_fraction(self) -> None:
        install_fake_root()
        sys.modules.pop("combineCollinsSiversSimulation", None)
        import combineCollinsSiversSimulation as module

        captured = {}

        def fake_create_combined_histograms():
            collins_qa = {
                "combinedRecoPt": FakeTH1Base("combinedRecoPt", "", 0),
                "combinedGenPt": FakeTH1Base("combinedGenPt", "", 0),
                "combinedRecoEta": FakeTH1Base("combinedRecoEta", "", 0),
                "combinedRecoPhi": FakeTH1Base("combinedRecoPhi", "", 0),
                "combinedRecoNRG": FakeTH1Base("combinedRecoNRG", "", 0),
                "combinedJetPhiS": FakeTH1Base("combinedJetPhiS", "", 0),
                "combined_qT_imbalance": FakeTH1Base("combined_qT_imbalance", "", 0),
                "combinedRecoJt": FakeTH1Base("combinedRecoJt", "", 0),
                "combinedRecoPhiH": FakeTH1Base("combinedRecoPhiH", "", 0),
                "combinedRecoPhiC": FakeTH1Base("combinedRecoPhiC", "", 0),
                "combinedRecoZ": FakeTH1Base("combinedRecoZ", "", 0),
                "combinedRecoZ_pion": FakeTH1Base("combinedRecoZ_pion", "", 0),
                "combinedRecoZ_kaon": FakeTH1Base("combinedRecoZ_kaon", "", 0),
                "combinedRecoZ_proton": FakeTH1Base("combinedRecoZ_proton", "", 0),
            }
            sivers_qa = {
                "recoJetPt": FakeTH1Base("recoJetPt", "", 0),
                "recoJetEta": FakeTH1Base("recoJetEta", "", 0),
                "recoJetPhi": FakeTH1Base("recoJetPhi", "", 0),
                "recoJetEnergy": FakeTH1Base("recoJetEnergy", "", 0),
                "recoElectronPhi": FakeTH1Base("recoElectronPhi", "", 0),
                "recoElectronPt": FakeTH1Base("recoElectronPt", "", 0),
                "recoDeltaPhiJetElectron": FakeTH1Base("recoDeltaPhiJetElectron", "", 0),
                "sivers_qT_imbalance": FakeTH1Base("sivers_qT_imbalance", "", 0),
                "sivers_qtX": FakeTH1Base("sivers_qtX", "", 0),
                "sivers_qtY": FakeTH1Base("sivers_qtY", "", 0),
                "siversRecoPhiVsEta": FakeTH1Base("siversRecoPhiVsEta", "", 0),
                "thetaVsXQ2": FakeTH1Base("thetaVsXQ2", "", 0),
            }
            reco_electron_x_hists = [
                FakeTH1Base(f"x_q2_{q2_bin}", "", 0) for q2_bin in range(len(module.Q2RANGES) - 1)
            ]
            reco_electron_q2_hists = [
                FakeTH1Base(f"q2_x_{x_bin}", "", 0) for x_bin in range(len(module.XRANGES) - 1)
            ]
            collins_yields = {family: {} for family in ("q2", "x", "z", "jt", "z_x")}
            for family in ("q2", "x", "z", "jt", "z_x"):
                for species in module.SPECIES_INFO:
                    collins_yields[family][species] = {}
                    for sign in ("Pos", "Neg"):
                        collins_yields[family][species][sign] = {}
                        for state in module.COLLINS_STATES:
                            if family == "z_x":
                                collins_yields[family][species][sign][state] = [
                                    FakeTH1Base(f"{family}_{species}_{sign}_{state}_{x_bin}", "", 0)
                                    for x_bin in range(len(module.XRANGES) - 1)
                                ]
                            else:
                                collins_yields[family][species][sign][state] = FakeTH1Base(
                                    f"{family}_{species}_{sign}_{state}", "", 0
                                )
            sivers_yields = {family: {} for family in ("q2", "x", "qt", "qt_over_pt_e", "qt_over_pt_e_x")}
            for family in ("q2", "x", "qt", "qt_over_pt_e", "qt_over_pt_e_x"):
                for state in module.STATES:
                    if family == "qt_over_pt_e_x":
                        sivers_yields[family][state] = [
                            FakeTH1Base(f"{family}_{state}_{x_bin}", "", 0)
                            for x_bin in range(len(module.XRANGES) - 1)
                        ]
                    else:
                        sivers_yields[family][state] = FakeTH1Base(f"{family}_{state}", "", 0)
            captured["collins_qa"] = collins_qa
            return (
                collins_qa,
                sivers_qa,
                reco_electron_x_hists,
                reco_electron_q2_hists,
                collins_yields,
                sivers_yields,
            )

        module.create_combined_histograms = fake_create_combined_histograms
        module.open_root_file = lambda path: types.SimpleNamespace(Close=lambda: None)
        module.safe_get = lambda input_file, name: name
        module.read_download_coverage_fraction = lambda input_file: 0.8
        module.combine(
            input_template="sample_{min_q2}.root",
            output_path="combined.root",
            min_q2_values=[10],
            projected_lumi_fb=10.0,
        )

        expected_weight = 10.0 / (get_generated_luminosity_fb(10) * 0.8)
        self.assertAlmostEqual(captured["collins_qa"]["combinedRecoPt"].add_calls[0][1], expected_weight)

    def test_combine_can_force_unity_download_coverage(self) -> None:
        install_fake_root()
        sys.modules.pop("combineCollinsSiversSimulation", None)
        import combineCollinsSiversSimulation as module

        captured = {}

        def fake_create_combined_histograms():
            collins_qa = {
                "combinedRecoPt": FakeTH1Base("combinedRecoPt", "", 0),
                "combinedGenPt": FakeTH1Base("combinedGenPt", "", 0),
                "combinedRecoEta": FakeTH1Base("combinedRecoEta", "", 0),
                "combinedRecoPhi": FakeTH1Base("combinedRecoPhi", "", 0),
                "combinedRecoNRG": FakeTH1Base("combinedRecoNRG", "", 0),
                "combinedJetPhiS": FakeTH1Base("combinedJetPhiS", "", 0),
                "combined_qT_imbalance": FakeTH1Base("combined_qT_imbalance", "", 0),
                "combinedRecoJt": FakeTH1Base("combinedRecoJt", "", 0),
                "combinedRecoPhiH": FakeTH1Base("combinedRecoPhiH", "", 0),
                "combinedRecoPhiC": FakeTH1Base("combinedRecoPhiC", "", 0),
                "combinedRecoZ": FakeTH1Base("combinedRecoZ", "", 0),
                "combinedRecoZ_pion": FakeTH1Base("combinedRecoZ_pion", "", 0),
                "combinedRecoZ_kaon": FakeTH1Base("combinedRecoZ_kaon", "", 0),
                "combinedRecoZ_proton": FakeTH1Base("combinedRecoZ_proton", "", 0),
            }
            sivers_qa = {
                "recoJetPt": FakeTH1Base("recoJetPt", "", 0),
                "recoJetEta": FakeTH1Base("recoJetEta", "", 0),
                "recoJetPhi": FakeTH1Base("recoJetPhi", "", 0),
                "recoJetEnergy": FakeTH1Base("recoJetEnergy", "", 0),
                "recoElectronPhi": FakeTH1Base("recoElectronPhi", "", 0),
                "recoElectronPt": FakeTH1Base("recoElectronPt", "", 0),
                "recoDeltaPhiJetElectron": FakeTH1Base("recoDeltaPhiJetElectron", "", 0),
                "sivers_qT_imbalance": FakeTH1Base("sivers_qT_imbalance", "", 0),
                "sivers_qtX": FakeTH1Base("sivers_qtX", "", 0),
                "sivers_qtY": FakeTH1Base("sivers_qtY", "", 0),
                "siversRecoPhiVsEta": FakeTH1Base("siversRecoPhiVsEta", "", 0),
                "thetaVsXQ2": FakeTH1Base("thetaVsXQ2", "", 0),
            }
            reco_electron_x_hists = [
                FakeTH1Base(f"x_q2_{q2_bin}", "", 0) for q2_bin in range(len(module.Q2RANGES) - 1)
            ]
            reco_electron_q2_hists = [
                FakeTH1Base(f"q2_x_{x_bin}", "", 0) for x_bin in range(len(module.XRANGES) - 1)
            ]
            collins_yields = {family: {} for family in ("q2", "x", "z", "jt", "z_x")}
            for family in ("q2", "x", "z", "jt", "z_x"):
                for species in module.SPECIES_INFO:
                    collins_yields[family][species] = {}
                    for sign in ("Pos", "Neg"):
                        collins_yields[family][species][sign] = {}
                        for state in module.COLLINS_STATES:
                            if family == "z_x":
                                collins_yields[family][species][sign][state] = [
                                    FakeTH1Base(f"{family}_{species}_{sign}_{state}_{x_bin}", "", 0)
                                    for x_bin in range(len(module.XRANGES) - 1)
                                ]
                            else:
                                collins_yields[family][species][sign][state] = FakeTH1Base(
                                    f"{family}_{species}_{sign}_{state}", "", 0
                                )
            sivers_yields = {family: {} for family in ("q2", "x", "qt", "qt_over_pt_e", "qt_over_pt_e_x")}
            for family in ("q2", "x", "qt", "qt_over_pt_e", "qt_over_pt_e_x"):
                for state in module.STATES:
                    if family == "qt_over_pt_e_x":
                        sivers_yields[family][state] = [
                            FakeTH1Base(f"{family}_{state}_{x_bin}", "", 0)
                            for x_bin in range(len(module.XRANGES) - 1)
                        ]
                    else:
                        sivers_yields[family][state] = FakeTH1Base(f"{family}_{state}", "", 0)
            captured["collins_qa"] = collins_qa
            return (
                collins_qa,
                sivers_qa,
                reco_electron_x_hists,
                reco_electron_q2_hists,
                collins_yields,
                sivers_yields,
            )

        module.create_combined_histograms = fake_create_combined_histograms
        module.open_root_file = lambda path: types.SimpleNamespace(Close=lambda: None)
        module.safe_get = lambda input_file, name: name
        module.read_download_coverage_fraction = lambda input_file: 0.2
        module.combine(
            input_template="sample_{min_q2}.root",
            output_path="combined.root",
            min_q2_values=[10],
            projected_lumi_fb=10.0,
            force_unity_download_coverage=True,
        )

        expected_weight = 10.0 / get_generated_luminosity_fb(10)
        self.assertAlmostEqual(captured["collins_qa"]["combinedRecoPt"].add_calls[0][1], expected_weight)


if __name__ == "__main__":
    unittest.main()
