#!/usr/bin/env python3
"""Shared helpers for the Collins/Sivers skim and analysis stages."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import ROOT

from collins_common import PI, determine_analysis_bin
from sivers_common import STATES


SKIM_EVENT_TREE_NAME = "selectedEvents"
SKIM_PRECUT_JET_TREE_NAME = "preCutJets"
SKIM_CANDIDATE_JET_TREE_NAME = "candidateJets"
SKIM_SELECTED_JET_TREE_NAME = "selectedJets"
SKIM_HADRON_TREE_NAME = "selectedHadrons"
SKIM_TRAINING_JET_TREE_NAME = "trainingJets"
SKIM_TRAINING_CONSTITUENT_TREE_NAME = "trainingJetConstituents"
SKIM_TRAINING_EVENT_HADRON_TREE_NAME = "trainingEventHadrons"

JET_ETA_CUT = 2.5
DEFAULT_PARTON_MAX_DELTA_ETA = 0.7
DEFAULT_PARTON_MAX_DELTA_PHI = 0.7
DEFAULT_PARTON_MIN_JET_MOMENTUM_FRACTION = 0.5
DEFAULT_GEN_JET_MAX_DELTA_ETA = 0.7
DEFAULT_GEN_JET_MAX_DELTA_PHI = 0.7
DEFAULT_GEN_JET_MIN_ENERGY_FRACTION = 0.5
SPECIES_IDS = {"Pion": 0, "Kaon": 1, "Proton": 2}
SPECIES_NAMES = {species_id: name for name, species_id in SPECIES_IDS.items()}
STATE_TO_ID = {state: index for index, state in enumerate(STATES)}

Y_AXIS = ROOT.TVector3(0.0, 1.0, 0.0)
NEG_Y_AXIS = ROOT.TVector3(0.0, -1.0, 0.0)
Z_AXIS = ROOT.TVector3(0.0, 0.0, 1.0)
MIN_INELASTICITY = 0.05
MAX_INELASTICITY = 0.95
MIN_W_GEV = 10.0
ELECTRON_MASS_GEV = 0.00051099895
PROTON_MASS_GEV = 0.93827208816
HEAD_ON_EPSILON = 1.0e-12


def _momentum_components(momentum: ROOT.TVector3 | Sequence[float]) -> tuple[float, float, float]:
    """Return ``(px, py, pz)`` for either a ROOT vector or a 3-sequence."""
    if hasattr(momentum, "X"):
        return float(momentum.X()), float(momentum.Y()), float(momentum.Z())
    return float(momentum[0]), float(momentum[1]), float(momentum[2])


def _dot(vec_a: tuple[float, float, float], vec_b: tuple[float, float, float]) -> float:
    """Return the Euclidean dot product between two 3-vectors."""
    return vec_a[0] * vec_b[0] + vec_a[1] * vec_b[1] + vec_a[2] * vec_b[2]


def _cross(vec_a: tuple[float, float, float], vec_b: tuple[float, float, float]) -> tuple[float, float, float]:
    """Return the Euclidean cross product between two 3-vectors."""
    return (
        vec_a[1] * vec_b[2] - vec_a[2] * vec_b[1],
        vec_a[2] * vec_b[0] - vec_a[0] * vec_b[2],
        vec_a[0] * vec_b[1] - vec_a[1] * vec_b[0],
    )


def _scale(vec: tuple[float, float, float], factor: float) -> tuple[float, float, float]:
    """Return one 3-vector scaled by ``factor``."""
    return vec[0] * factor, vec[1] * factor, vec[2] * factor


def _add(vec_a: tuple[float, float, float], vec_b: tuple[float, float, float]) -> tuple[float, float, float]:
    """Return the element-wise sum of two 3-vectors."""
    return vec_a[0] + vec_b[0], vec_a[1] + vec_b[1], vec_a[2] + vec_b[2]


def _magnitude(vec: tuple[float, float, float]) -> float:
    """Return the Euclidean magnitude of one 3-vector."""
    return math.sqrt(_dot(vec, vec))


def resolve_root_inputs(path_str: str) -> list[str]:
    """Resolve a file, wildcard, or directory path into ROOT inputs."""
    path = Path(path_str)
    if path.is_dir():
        files = sorted(path.rglob("*.root"))
        if not files:
            raise FileNotFoundError(f"No ROOT files found under {path}")
        return [str(file) for file in files]
    return [path_str]


def add_inputs_to_chain(chain: ROOT.TChain, path_str: str) -> None:
    """Add one file, wildcard, or directory worth of ROOT inputs to a chain."""
    for input_file in resolve_root_inputs(path_str):
        chain.Add(input_file)


def delta_r(vec_a: ROOT.TVector3, vec_b: ROOT.TVector3) -> float:
    """Return the angular separation between two three-vectors."""
    d_eta = vec_a.PseudoRapidity() - vec_b.PseudoRapidity()
    d_phi = wrap_phi(vec_a.Phi() - vec_b.Phi())
    return math.sqrt(d_eta * d_eta + d_phi * d_phi)


def wrap_phi(phi_value: float) -> float:
    """Wrap one azimuthal angle into ``[-pi, pi]``."""
    return math.atan2(math.sin(phi_value), math.cos(phi_value))


def delta_eta_phi(vec_a: ROOT.TVector3, vec_b: ROOT.TVector3) -> tuple[float, float]:
    """Return the signed ``(delta_eta, delta_phi)`` pair between two vectors."""
    return vec_a.PseudoRapidity() - vec_b.PseudoRapidity(), wrap_phi(vec_a.Phi() - vec_b.Phi())


def build_reco_to_sim_association_map(assoc_ch_sim_id, assoc_ch_rec_id) -> dict[int, int]:
    """Build the reconstructed-track to MC-particle index map used throughout the skim."""
    return {
        int(assoc_ch_rec_id[index]): int(assoc_ch_sim_id[index])
        for index in range(int(assoc_ch_sim_id.GetSize()))
    }


def is_initial_parton_pdg(pdg: int) -> bool:
    """Return ``True`` for light-flavor quarks and gluons used in the parton match."""
    abs_pdg = abs(int(pdg))
    return abs_pdg in (1, 2, 3, 21)


def is_reconstructed_hadron_pdg(pdg: int) -> bool:
    """Return ``True`` for reconstructed charged hadrons identified by PDG code."""
    return abs(int(pdg)) >= 100


def massless_energy_from_momentum(momentum: ROOT.TVector3) -> float:
    """Return the energy implied by a massless particle with the given momentum."""
    return energy_from_momentum(momentum)


def energy_from_momentum(momentum: ROOT.TVector3 | Sequence[float], mass: float = 0.0) -> float:
    """Return the relativistic energy for one 3-momentum and rest mass."""
    px, py, pz = _momentum_components(momentum)
    return math.sqrt(px * px + py * py + pz * pz + mass * mass)


def find_first_mc_particle(mc_part_pdg, mc_part_mom_x, mc_part_mom_y, mc_part_mom_z, pdg_code: int) -> tuple[int, ROOT.TVector3]:
    """Return the first particle with the requested PDG code from ``MCParticles``."""
    for mc_index in range(int(mc_part_pdg.GetSize())):
        if int(mc_part_pdg[mc_index]) != int(pdg_code):
            continue
        return mc_index, ROOT.TVector3(mc_part_mom_x[mc_index], mc_part_mom_y[mc_index], mc_part_mom_z[mc_index])
    return -1, ROOT.TVector3()


def _boost_momentum(
    momentum: ROOT.TVector3 | Sequence[float],
    energy: float,
    beta: tuple[float, float, float],
) -> tuple[tuple[float, float, float], float]:
    """Boost one four-momentum by the velocity vector ``beta``."""
    beta2 = _dot(beta, beta)
    px, py, pz = _momentum_components(momentum)
    if beta2 <= HEAD_ON_EPSILON:
        return (px, py, pz), energy

    gamma = 1.0 / math.sqrt(1.0 - beta2)
    bp = beta[0] * px + beta[1] * py + beta[2] * pz
    factor = ((gamma - 1.0) * bp / beta2) - gamma * energy
    boosted_momentum = (
        px + factor * beta[0],
        py + factor * beta[1],
        pz + factor * beta[2],
    )
    boosted_energy = gamma * (energy - bp)
    return boosted_momentum, boosted_energy


def _rotate_vector_to_z_axis(
    momentum: tuple[float, float, float],
    beam_axis: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Rotate one vector so that ``beam_axis`` maps onto ``+z``."""
    beam_magnitude = _magnitude(beam_axis)
    if beam_magnitude <= HEAD_ON_EPSILON:
        return momentum

    unit_axis = _scale(beam_axis, 1.0 / beam_magnitude)
    cos_theta = max(-1.0, min(1.0, unit_axis[2]))
    if 1.0 - cos_theta <= HEAD_ON_EPSILON:
        return momentum
    if 1.0 + cos_theta <= HEAD_ON_EPSILON:
        return (-momentum[0], momentum[1], -momentum[2])

    rotation_axis = _cross(unit_axis, (0.0, 0.0, 1.0))
    rotation_axis_magnitude = _magnitude(rotation_axis)
    if rotation_axis_magnitude <= HEAD_ON_EPSILON:
        return momentum
    unit_rotation_axis = _scale(rotation_axis, 1.0 / rotation_axis_magnitude)
    sin_theta = rotation_axis_magnitude
    term_parallel = _scale(momentum, cos_theta)
    term_perpendicular = _scale(_cross(unit_rotation_axis, momentum), sin_theta)
    term_axis = _scale(unit_rotation_axis, _dot(unit_rotation_axis, momentum) * (1.0 - cos_theta))
    return _add(_add(term_parallel, term_perpendicular), term_axis)


def build_head_on_frame(
    beam_electron_momentum: ROOT.TVector3 | Sequence[float],
    beam_proton_momentum: ROOT.TVector3 | Sequence[float],
) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
    """Return the COM boost and post-boost proton axis for the beam head-on frame."""
    beam_electron_energy = energy_from_momentum(beam_electron_momentum, ELECTRON_MASS_GEV)
    beam_proton_energy = energy_from_momentum(beam_proton_momentum, PROTON_MASS_GEV)
    beam_electron_xyz = _momentum_components(beam_electron_momentum)
    beam_proton_xyz = _momentum_components(beam_proton_momentum)
    total_energy = beam_electron_energy + beam_proton_energy
    if total_energy <= HEAD_ON_EPSILON:
        return None

    beta = (
        (beam_electron_xyz[0] + beam_proton_xyz[0]) / total_energy,
        (beam_electron_xyz[1] + beam_proton_xyz[1]) / total_energy,
        (beam_electron_xyz[2] + beam_proton_xyz[2]) / total_energy,
    )
    beta2 = _dot(beta, beta)
    if beta2 >= 1.0:
        return None

    boosted_proton_momentum, _ = _boost_momentum(beam_proton_xyz, beam_proton_energy, beta)
    return beta, boosted_proton_momentum


def transform_momentum_to_head_on_frame(
    momentum: ROOT.TVector3 | Sequence[float],
    energy: float,
    head_on_frame: tuple[tuple[float, float, float], tuple[float, float, float]] | None,
) -> tuple[float, float, float]:
    """Boost one momentum into the beam COM frame and align the proton beam with ``+z``."""
    if head_on_frame is None:
        return _momentum_components(momentum)
    beta, beam_axis = head_on_frame
    boosted_momentum, _ = _boost_momentum(momentum, energy, beta)
    return _rotate_vector_to_z_axis(boosted_momentum, beam_axis)


def calculate_head_on_delta_phi(
    lepton_momentum: ROOT.TVector3 | Sequence[float],
    jet_momentum: ROOT.TVector3 | Sequence[float],
    head_on_frame: tuple[tuple[float, float, float], tuple[float, float, float]] | None,
    lepton_energy: float | None = None,
    jet_energy: float | None = None,
) -> float:
    """Return ``phi_jet - phi_lepton`` after boosting into the beam head-on frame."""
    lepton_energy_value = energy_from_momentum(lepton_momentum, ELECTRON_MASS_GEV) if lepton_energy is None else lepton_energy
    jet_energy_value = energy_from_momentum(jet_momentum) if jet_energy is None else jet_energy
    head_on_lepton = transform_momentum_to_head_on_frame(lepton_momentum, lepton_energy_value, head_on_frame)
    head_on_jet = transform_momentum_to_head_on_frame(jet_momentum, jet_energy_value, head_on_frame)
    lepton_phi = math.atan2(head_on_lepton[1], head_on_lepton[0])
    jet_phi = math.atan2(head_on_jet[1], head_on_jet[0])
    return wrap_phi(jet_phi - lepton_phi)


def calc_nls(jet_mom: ROOT.TVector3, particle_mom: ROOT.TVector3) -> tuple[float, float]:
    """Compute the hadron Collins angle ``phi_h`` and transverse momentum ``jT``."""
    n_vec = Z_AXIS.Cross(jet_mom)
    s_vec = n_vec.Cross(jet_mom)
    unit_n = n_vec.Unit()
    unit_s = s_vec.Unit()
    particle_n = particle_mom.Dot(unit_n)
    particle_s = particle_mom.Dot(unit_s)
    particle_t = particle_n * unit_n + particle_s * unit_s
    jt = particle_t.Mag()
    phi_h = particle_t.Angle(s_vec)
    if particle_t.Dot(unit_n) < 0.0:
        phi_h *= -1.0
    if phi_h < -PI:
        phi_h += 2.0 * PI
    if phi_h > PI:
        phi_h -= 2.0 * PI
    return phi_h, jt


def build_reconstructed_particle_momentum(part_index: int, reco_part_mom_x, reco_part_mom_y, reco_part_mom_z) -> ROOT.TVector3:
    """Build a constituent momentum vector from charged-particle component branches."""
    return ROOT.TVector3(
        reco_part_mom_x[part_index],
        reco_part_mom_y[part_index],
        reco_part_mom_z[part_index],
    )


def determine_kinematic_bins(reco_x: float, reco_q2: float) -> tuple[int, int]:
    """Assign one event to the explicit x and Q² analysis bins."""
    return determine_analysis_bin(reco_x, reco_q2)


def passes_analysis_kinematics(reco_y: float, reco_w: float) -> bool:
    """Return ``True`` when the event passes the downstream y and W cuts."""
    return MIN_INELASTICITY < reco_y < MAX_INELASTICITY and reco_w > MIN_W_GEV


def find_reconstructed_electron(
    association_map: dict[int, int],
    mc_part_gen_status,
    mc_part_pdg,
    reco_part_mom_x,
    reco_part_mom_y,
    reco_part_mom_z,
) -> tuple[int, ROOT.TVector3]:
    """Return the reconstructed track index and momentum for the scattered electron."""
    electron_index = -1
    electron_momentum = ROOT.TVector3()
    for reco_index in range(int(reco_part_mom_x.GetSize())):
        sim_part_id = association_map.get(reco_index, -1)
        if sim_part_id < 0:
            continue
        if mc_part_gen_status[sim_part_id] != 1 or mc_part_pdg[sim_part_id] != 11:
            continue
        electron_index = reco_index
        electron_momentum.SetXYZ(reco_part_mom_x[reco_index], reco_part_mom_y[reco_index], reco_part_mom_z[reco_index])
        break

    return electron_index, electron_momentum


def find_generated_scattered_electron(mc_part_gen_status, mc_part_pdg, mc_part_mom_x, mc_part_mom_y, mc_part_mom_z) -> tuple[int, ROOT.TVector3]:
    """Return the generated scattered-electron index and momentum from ``MCParticles``."""
    for mc_index in range(int(mc_part_pdg.GetSize())):
        if mc_part_gen_status[mc_index] != 1 or mc_part_pdg[mc_index] != 11:
            continue
        return mc_index, ROOT.TVector3(mc_part_mom_x[mc_index], mc_part_mom_y[mc_index], mc_part_mom_z[mc_index])
    return -1, ROOT.TVector3()


def jet_contains_electron(reco_electron_index: int, reco_parts_begin, reco_parts_end, reco_part_index, jet_index: int) -> bool:
    """Return ``True`` when the reconstructed electron is one of the jet constituents."""
    for constituent_index in range(int(reco_parts_begin[jet_index]), int(reco_parts_end[jet_index])):
        if int(reco_part_index[constituent_index]) == reco_electron_index:
            return True
    return False
