"""Tests for shared Collins/Sivers helper utilities."""

from __future__ import annotations

import sys
import tempfile
import unittest
import math
from pathlib import Path

from tests.helpers import FakeArray, fresh_import, install_fake_root


class CollinsSiversSharedTest(unittest.TestCase):
    """Check helpers shared by the skim and analysis stages."""

    @staticmethod
    def _rotate_y(vector: tuple[float, float, float], angle: float) -> tuple[float, float, float]:
        cos_angle = math.cos(angle)
        sin_angle = math.sin(angle)
        return (
            cos_angle * vector[0] + sin_angle * vector[2],
            vector[1],
            -sin_angle * vector[0] + cos_angle * vector[2],
        )

    @staticmethod
    def _boost(vector: tuple[float, float, float], energy: float, beta: tuple[float, float, float]) -> tuple[tuple[float, float, float], float]:
        beta2 = sum(component * component for component in beta)
        if beta2 == 0.0:
            return vector, energy
        gamma = 1.0 / math.sqrt(1.0 - beta2)
        bp = sum(component * momentum for component, momentum in zip(beta, vector))
        factor = ((gamma - 1.0) * bp / beta2) - gamma * energy
        return (
            (
                vector[0] + factor * beta[0],
                vector[1] + factor * beta[1],
                vector[2] + factor * beta[2],
            ),
            gamma * (energy - bp),
        )

    def setUp(self) -> None:
        self.previous_root = sys.modules.get("ROOT")
        install_fake_root()
        for module_name in ("collins_sivers_shared", "collins_common", "sivers_common", "analysis_binning", "luminosity_config"):
            sys.modules.pop(module_name, None)
        self.module = fresh_import("collins_sivers_shared")

    def tearDown(self) -> None:
        for module_name in ("collins_sivers_shared", "collins_common", "sivers_common", "analysis_binning", "luminosity_config"):
            sys.modules.pop(module_name, None)
        if self.previous_root is None:
            sys.modules.pop("ROOT", None)
        else:
            sys.modules["ROOT"] = self.previous_root

    def test_build_reconstructed_particle_momentum_uses_constituent_components(self) -> None:
        reco_part_mom_x = FakeArray([91.0, 1.25])
        reco_part_mom_y = FakeArray([92.0, -2.5])
        reco_part_mom_z = FakeArray([93.0, 3.75])

        particle_momentum = self.module.build_reconstructed_particle_momentum(
            1,
            reco_part_mom_x,
            reco_part_mom_y,
            reco_part_mom_z,
        )

        self.assertEqual(particle_momentum.X(), 1.25)
        self.assertEqual(particle_momentum.Y(), -2.5)
        self.assertEqual(particle_momentum.Z(), 3.75)

    def test_build_reco_to_sim_association_map_tracks_reconstructed_particle_links(self) -> None:
        association_map = self.module.build_reco_to_sim_association_map(
            FakeArray([7, 9]),
            FakeArray([2, 4]),
        )

        self.assertEqual(association_map, {2: 7, 4: 9})

    def test_is_initial_parton_pdg_accepts_light_quarks_and_gluons_only(self) -> None:
        self.assertTrue(self.module.is_initial_parton_pdg(1))
        self.assertTrue(self.module.is_initial_parton_pdg(-3))
        self.assertTrue(self.module.is_initial_parton_pdg(21))
        self.assertFalse(self.module.is_initial_parton_pdg(4))
        self.assertFalse(self.module.is_initial_parton_pdg(11))

    def test_is_reconstructed_hadron_pdg_requires_hadronic_pdg_codes(self) -> None:
        self.assertTrue(self.module.is_reconstructed_hadron_pdg(211))
        self.assertTrue(self.module.is_reconstructed_hadron_pdg(-321))
        self.assertTrue(self.module.is_reconstructed_hadron_pdg(2212))
        self.assertFalse(self.module.is_reconstructed_hadron_pdg(0))
        self.assertFalse(self.module.is_reconstructed_hadron_pdg(11))
        self.assertFalse(self.module.is_reconstructed_hadron_pdg(21))

    def test_massless_energy_from_momentum_uses_vector_magnitude(self) -> None:
        momentum = self.module.ROOT.TVector3(3.0, 4.0, 12.0)

        self.assertEqual(self.module.massless_energy_from_momentum(momentum), 13.0)

    def test_find_generated_scattered_electron_returns_status_one_truth_electron(self) -> None:
        electron_index, electron_momentum = self.module.find_generated_scattered_electron(
            FakeArray([2, 1, 1]),
            FakeArray([211, 11, -11]),
            FakeArray([1.0, 2.0, 3.0]),
            FakeArray([4.0, 5.0, 6.0]),
            FakeArray([7.0, 8.0, 9.0]),
        )

        self.assertEqual(electron_index, 1)
        self.assertEqual(electron_momentum.X(), 2.0)
        self.assertEqual(electron_momentum.Y(), 5.0)
        self.assertEqual(electron_momentum.Z(), 8.0)

    def test_find_first_mc_particle_returns_the_first_matching_beam_particle(self) -> None:
        proton_index, proton_momentum = self.module.find_first_mc_particle(
            FakeArray([11, 2212, 11, 2212]),
            FakeArray([1.0, 2.0, 3.0, 4.0]),
            FakeArray([5.0, 6.0, 7.0, 8.0]),
            FakeArray([9.0, 10.0, 11.0, 12.0]),
            2212,
        )

        self.assertEqual(proton_index, 1)
        self.assertEqual(proton_momentum.X(), 2.0)
        self.assertEqual(proton_momentum.Y(), 6.0)
        self.assertEqual(proton_momentum.Z(), 10.0)

    def test_passes_analysis_kinematics_enforces_strict_y_bounds_and_w_floor(self) -> None:
        self.assertTrue(self.module.passes_analysis_kinematics(0.5, 10.1))
        self.assertFalse(self.module.passes_analysis_kinematics(0.05, 10.1))
        self.assertFalse(self.module.passes_analysis_kinematics(0.95, 10.1))
        self.assertFalse(self.module.passes_analysis_kinematics(0.5, 10.0))

    def test_calculate_head_on_delta_phi_matches_lab_when_beams_are_already_head_on(self) -> None:
        head_on_frame = self.module.build_head_on_frame((0.0, 0.0, -10.0), (0.0, 0.0, 100.0))
        delta_phi = self.module.calculate_head_on_delta_phi(
            (2.0, 1.0, -4.0),
            (-1.0, 3.0, 5.0),
            head_on_frame,
        )

        self.assertAlmostEqual(delta_phi, self.module.wrap_phi(math.atan2(3.0, -1.0) - math.atan2(1.0, 2.0)))

    def test_calculate_head_on_delta_phi_recovers_head_on_angle_for_crossed_beams(self) -> None:
        beam_electron_head_on = (0.0, 0.0, -10.0)
        beam_proton_head_on = (0.0, 0.0, 100.0)
        scattered_electron_head_on = (2.5, 1.5, -4.0)
        jet_head_on = (-3.0, 2.0, 6.0)
        expected_delta_phi = self.module.wrap_phi(
            math.atan2(jet_head_on[1], jet_head_on[0]) - math.atan2(scattered_electron_head_on[1], scattered_electron_head_on[0])
        )

        rotation_angle = 0.035
        beta = (-0.08, 0.0, 0.0)

        beam_electron_lab_rotated = self._rotate_y(beam_electron_head_on, rotation_angle)
        beam_proton_lab_rotated = self._rotate_y(beam_proton_head_on, rotation_angle)
        scattered_electron_lab_rotated = self._rotate_y(scattered_electron_head_on, rotation_angle)
        jet_lab_rotated = self._rotate_y(jet_head_on, rotation_angle)

        beam_electron_lab, _ = self._boost(
            beam_electron_lab_rotated,
            self.module.energy_from_momentum(beam_electron_lab_rotated, self.module.ELECTRON_MASS_GEV),
            beta,
        )
        beam_proton_lab, _ = self._boost(
            beam_proton_lab_rotated,
            self.module.energy_from_momentum(beam_proton_lab_rotated, self.module.PROTON_MASS_GEV),
            beta,
        )
        scattered_electron_lab, _ = self._boost(
            scattered_electron_lab_rotated,
            self.module.energy_from_momentum(scattered_electron_lab_rotated, self.module.ELECTRON_MASS_GEV),
            beta,
        )
        jet_lab, jet_energy_lab = self._boost(
            jet_lab_rotated,
            self.module.energy_from_momentum(jet_lab_rotated),
            beta,
        )

        head_on_frame = self.module.build_head_on_frame(beam_electron_lab, beam_proton_lab)
        delta_phi = self.module.calculate_head_on_delta_phi(
            scattered_electron_lab,
            jet_lab,
            head_on_frame,
            lepton_energy=self.module.energy_from_momentum(scattered_electron_lab, self.module.ELECTRON_MASS_GEV),
            jet_energy=jet_energy_lab,
        )

        self.assertAlmostEqual(delta_phi, expected_delta_phi, places=10)

    def test_resolve_root_inputs_accepts_flat_q2_directory_layout(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            q2_dir = Path(tmpdir) / "q2_100"
            q2_dir.mkdir()
            (q2_dir / "file_b.root").write_text("", encoding="utf-8")
            (q2_dir / "file_a.root").write_text("", encoding="utf-8")

            resolved = self.module.resolve_root_inputs(str(q2_dir))

            self.assertEqual(
                resolved,
                [
                    str(q2_dir / "file_a.root"),
                    str(q2_dir / "file_b.root"),
                ],
            )

    def test_resolve_root_inputs_still_accepts_nested_rucio_directory_layout(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            q2_dir = Path(tmpdir) / "q2_100"
            nested_dir = q2_dir / "epic" / "RECO" / "sample"
            nested_dir.mkdir(parents=True)
            (nested_dir / "file_b.root").write_text("", encoding="utf-8")
            (nested_dir / "file_a.root").write_text("", encoding="utf-8")

            resolved = self.module.resolve_root_inputs(str(q2_dir))

            self.assertEqual(
                resolved,
                [
                    str(nested_dir / "file_a.root"),
                    str(nested_dir / "file_b.root"),
                ],
            )


if __name__ == "__main__":
    unittest.main()
