#!/usr/bin/env python3
"""Build reduced skim trees for the shared Collins/Sivers workflow."""

from __future__ import annotations

import argparse
import random
from array import array
from pathlib import Path

import ROOT

from collins_common import PI, SPECIES_INFO, create_download_coverage_hist, make_reader_array, spin_label
from collins_sivers_shared import (
    DEFAULT_GEN_JET_MAX_DELTA_ETA,
    DEFAULT_GEN_JET_MAX_DELTA_PHI,
    DEFAULT_GEN_JET_MIN_ENERGY_FRACTION,
    DEFAULT_PARTON_MAX_DELTA_ETA,
    DEFAULT_PARTON_MAX_DELTA_PHI,
    DEFAULT_PARTON_MIN_JET_MOMENTUM_FRACTION,
    ELECTRON_MASS_GEV,
    JET_ETA_CUT,
    NEG_Y_AXIS,
    SKIM_CANDIDATE_JET_TREE_NAME,
    SKIM_EVENT_TREE_NAME,
    SKIM_HADRON_TREE_NAME,
    SKIM_PRECUT_JET_TREE_NAME,
    SKIM_SELECTED_JET_TREE_NAME,
    SKIM_TRAINING_CONSTITUENT_TREE_NAME,
    SKIM_TRAINING_EVENT_HADRON_TREE_NAME,
    SKIM_TRAINING_JET_TREE_NAME,
    SPECIES_IDS,
    STATE_TO_ID,
    Y_AXIS,
    add_inputs_to_chain,
    build_head_on_frame,
    build_reco_to_sim_association_map,
    build_reconstructed_particle_momentum,
    calculate_head_on_delta_phi,
    calc_nls,
    determine_kinematic_bins,
    delta_eta_phi,
    delta_r,
    energy_from_momentum,
    find_generated_scattered_electron,
    find_first_mc_particle,
    find_reconstructed_electron,
    is_initial_parton_pdg,
    is_reconstructed_hadron_pdg,
    jet_contains_electron,
    massless_energy_from_momentum,
    wrap_phi,
)
from cutflow_plots import CutStepSummary, write_cut_percentage_products


def create_scalar_tree(
    tree_name: str,
    title: str,
    schema: dict[str, tuple[str, str]],
    directory=None,
) -> tuple[ROOT.TTree, dict[str, array]]:
    """Create a scalar-only ROOT tree backed by Python ``array`` buffers."""
    if directory is not None:
        directory.cd()
    tree = ROOT.TTree(tree_name, title)
    if directory is not None and hasattr(tree, "SetDirectory"):
        tree.SetDirectory(directory)
    buffers = {}
    for branch_name, (type_code, leaf_code) in schema.items():
        if type_code == "f":
            buffers[branch_name] = array(type_code, [0.0])
        else:
            buffers[branch_name] = array(type_code, [0])
        tree.Branch(branch_name, buffers[branch_name], f"{branch_name}/{leaf_code}")
    return tree, buffers


def fill_scalar_tree(tree: ROOT.TTree, buffers: dict[str, array], **values) -> None:
    """Assign scalar branch values and fill one tree entry."""
    for branch_name, buffer in buffers.items():
        buffer[0] = values[branch_name]
    tree.Fill()


def calc_phi_s(jet_phi: float) -> float:
    """Return the Sivers spin angle built from one jet azimuth."""
    if 0.0 < jet_phi < PI:
        return PI / 2.0 - jet_phi
    return -PI / 2.0 - jet_phi


def build_skim(
    infile: str,
    output: str,
    min_q2: int,
    training_output: str | None = None,
    max_events: int | None = None,
    download_coverage_fraction: float = 1.0,
    parton_max_delta_eta: float = DEFAULT_PARTON_MAX_DELTA_ETA,
    parton_max_delta_phi: float = DEFAULT_PARTON_MAX_DELTA_PHI,
    parton_min_jet_momentum_fraction: float = DEFAULT_PARTON_MIN_JET_MOMENTUM_FRACTION,
    gen_jet_max_delta_eta: float = DEFAULT_GEN_JET_MAX_DELTA_ETA,
    gen_jet_max_delta_phi: float = DEFAULT_GEN_JET_MAX_DELTA_PHI,
    gen_jet_min_energy_fraction: float = DEFAULT_GEN_JET_MIN_ENERGY_FRACTION,
) -> None:
    """Apply the shared selections once and write a compact skim ROOT file."""
    print(infile)
    print(output)
    if training_output:
        print(f"training output = {training_output}")
    else:
        print("training output = embedded in main skim output")
    print(f"minQ2 = {min_q2}")
    print(f"download coverage fraction = {download_coverage_fraction}")
    print(
        "parton match cuts: "
        f"|delta_eta| < {parton_max_delta_eta}, "
        f"|delta_phi| < {parton_max_delta_phi}, "
        f"jet/parton |p| >= {parton_min_jet_momentum_fraction}"
    )
    print(
        "generated-jet match cuts: "
        f"|delta_eta| < {gen_jet_max_delta_eta}, "
        f"|delta_phi| < {gen_jet_max_delta_phi}, "
        f"reco/gen energy >= {gen_jet_min_energy_fraction}"
    )

    chain = ROOT.TChain("events")
    add_inputs_to_chain(chain, infile)
    print(f"DEBUG: chain entries = {chain.GetEntries()}")

    output_file = ROOT.TFile.Open(output, "RECREATE")
    training_file = output_file
    if training_output and training_output != output:
        training_file = ROOT.TFile.Open(training_output, "RECREATE")
    reader = ROOT.TTreeReader(chain)

    reco_electron_x = make_reader_array("float", reader, "InclusiveKinematicsElectron.x")
    reco_electron_q2 = make_reader_array("float", reader, "InclusiveKinematicsElectron.Q2")
    reco_electron_y = make_reader_array("float", reader, "InclusiveKinematicsElectron.y")
    reco_electron_w = make_reader_array("float", reader, "InclusiveKinematicsElectron.W")

    mc_part_gen_status = make_reader_array("int", reader, "MCParticles.generatorStatus")
    mc_part_pdg = make_reader_array("int", reader, "MCParticles.PDG")
    mc_part_mom_x = make_reader_array("double", reader, "MCParticles.momentum.x")
    mc_part_mom_y = make_reader_array("double", reader, "MCParticles.momentum.y")
    mc_part_mom_z = make_reader_array("double", reader, "MCParticles.momentum.z")

    assoc_ch_sim_id = make_reader_array("int", reader, "_ReconstructedChargedParticleAssociations_sim.index")
    assoc_ch_rec_id = make_reader_array("int", reader, "_ReconstructedChargedParticleAssociations_rec.index")

    mc_type = make_reader_array("int", reader, "GeneratedChargedJets.type")
    mc_jet_mom_x = make_reader_array("float", reader, "GeneratedChargedJets.momentum.x")
    mc_jet_mom_y = make_reader_array("float", reader, "GeneratedChargedJets.momentum.y")
    mc_jet_mom_z = make_reader_array("float", reader, "GeneratedChargedJets.momentum.z")
    mc_jet_energy = make_reader_array("float", reader, "GeneratedChargedJets.energy")

    reco_type = make_reader_array("int", reader, "ReconstructedChargedJets.type")
    reco_mom_x = make_reader_array("float", reader, "ReconstructedChargedJets.momentum.x")
    reco_mom_y = make_reader_array("float", reader, "ReconstructedChargedJets.momentum.y")
    reco_mom_z = make_reader_array("float", reader, "ReconstructedChargedJets.momentum.z")
    reco_e = make_reader_array("float", reader, "ReconstructedChargedJets.energy")
    reco_parts_begin = make_reader_array("unsigned int", reader, "ReconstructedChargedJets.particles_begin")
    reco_parts_end = make_reader_array("unsigned int", reader, "ReconstructedChargedJets.particles_end")
    reco_part_index = make_reader_array("int", reader, "_ReconstructedChargedJets_particles.index")

    reco_part_mom_x = make_reader_array("float", reader, "ReconstructedChargedParticles.momentum.x")
    reco_part_mom_y = make_reader_array("float", reader, "ReconstructedChargedParticles.momentum.y")
    reco_part_mom_z = make_reader_array("float", reader, "ReconstructedChargedParticles.momentum.z")
    reco_part_energy = make_reader_array("float", reader, "ReconstructedChargedParticles.energy")
    reco_part_pdg = make_reader_array("int", reader, "ReconstructedChargedParticles.PDG")

    event_tree, event_buffers = create_scalar_tree(
        SKIM_EVENT_TREE_NAME,
        "Selected event-level quantities",
        {
            "event_id": ("i", "I"),
            "reco_x": ("f", "F"),
            "reco_q2": ("f", "F"),
            "reco_y": ("f", "F"),
            "reco_w": ("f", "F"),
            "reco_electron_mom_x": ("f", "F"),
            "reco_electron_mom_y": ("f", "F"),
            "reco_electron_mom_z": ("f", "F"),
            "gen_electron_index": ("i", "I"),
            "gen_electron_mom_x": ("f", "F"),
            "gen_electron_mom_y": ("f", "F"),
            "gen_electron_mom_z": ("f", "F"),
            "n_selected_jets": ("i", "I"),
            "n_selected_hadrons": ("i", "I"),
        },
        directory=output_file,
    )
    precut_jet_tree, precut_jet_buffers = create_scalar_tree(
        SKIM_PRECUT_JET_TREE_NAME,
        "Jets before the shared jet selection",
        {
            "event_id": ("i", "I"),
            "source_jet_index": ("i", "I"),
            "reco_y": ("f", "F"),
            "reco_w": ("f", "F"),
            "jet_pt": ("f", "F"),
            "jet_eta": ("f", "F"),
            "jet_phi": ("f", "F"),
            "jet_energy": ("f", "F"),
        },
        directory=output_file,
    )
    candidate_jet_tree, candidate_jet_buffers = create_scalar_tree(
        SKIM_CANDIDATE_JET_TREE_NAME,
        "Jets after the basic jet cuts and before the qT/pT cut",
        {
            "event_id": ("i", "I"),
            "source_jet_index": ("i", "I"),
            "reco_y": ("f", "F"),
            "reco_w": ("f", "F"),
            "qt_x": ("f", "F"),
            "qt_y": ("f", "F"),
            "qt_mag": ("f", "F"),
        },
        directory=output_file,
    )
    selected_jet_tree, selected_jet_buffers = create_scalar_tree(
        SKIM_SELECTED_JET_TREE_NAME,
        "Jets passing the shared jet selection",
        {
            "event_id": ("i", "I"),
            "jet_id": ("i", "I"),
            "source_jet_index": ("i", "I"),
            "x_bin": ("i", "I"),
            "q2_bin": ("i", "I"),
            "state": ("i", "I"),
            "reco_x": ("f", "F"),
            "reco_q2": ("f", "F"),
            "reco_y": ("f", "F"),
            "reco_w": ("f", "F"),
            "jet_pt": ("f", "F"),
            "jet_eta": ("f", "F"),
            "jet_phi": ("f", "F"),
            "jet_energy": ("f", "F"),
            "jet_mom_x": ("f", "F"),
            "jet_mom_y": ("f", "F"),
            "qt_x": ("f", "F"),
            "qt_y": ("f", "F"),
            "qt_mag": ("f", "F"),
            "qt_over_pt_e": ("f", "F"),
            "delta_phi": ("f", "F"),
            "theta": ("f", "F"),
            "matched_gen_pt": ("f", "F"),
            "matched_gen_eta": ("f", "F"),
            "matched_gen_phi": ("f", "F"),
            "matched_gen_energy": ("f", "F"),
            "matched_gen_mom_x": ("f", "F"),
            "matched_gen_mom_y": ("f", "F"),
            "matched_gen_mom_z": ("f", "F"),
            "matched_gen_delta_eta": ("f", "F"),
            "matched_gen_delta_phi": ("f", "F"),
            "matched_gen_delta_r": ("f", "F"),
            "matched_gen_energy_fraction": ("f", "F"),
            "truth_delta_phi": ("f", "F"),
            "truth_jet_phi_s": ("f", "F"),
            "parton_index": ("i", "I"),
            "parton_pdg": ("i", "I"),
            "parton_pt": ("f", "F"),
            "parton_eta": ("f", "F"),
            "parton_phi": ("f", "F"),
            "parton_momentum": ("f", "F"),
            "parton_mom_x": ("f", "F"),
            "parton_mom_y": ("f", "F"),
            "parton_mom_z": ("f", "F"),
            "parton_delta_eta": ("f", "F"),
            "parton_delta_phi": ("f", "F"),
            "parton_delta_r": ("f", "F"),
            "parton_jet_momentum_fraction": ("f", "F"),
            "n_selected_hadrons": ("i", "I"),
        },
        directory=output_file,
    )
    hadron_tree, hadron_buffers = create_scalar_tree(
        SKIM_HADRON_TREE_NAME,
        "Selected hadrons within selected jets",
        {
            "event_id": ("i", "I"),
            "jet_id": ("i", "I"),
            "hadron_id": ("i", "I"),
            "source_jet_index": ("i", "I"),
            "reco_particle_index": ("i", "I"),
            "truth_particle_index": ("i", "I"),
            "x_bin": ("i", "I"),
            "q2_bin": ("i", "I"),
            "state": ("i", "I"),
            "species": ("i", "I"),
            "charge": ("i", "I"),
            "reco_x": ("f", "F"),
            "reco_q2": ("f", "F"),
            "reco_y": ("f", "F"),
            "reco_w": ("f", "F"),
            "phi_h": ("f", "F"),
            "phi_c": ("f", "F"),
            "truth_phi_h": ("f", "F"),
            "truth_phi_c": ("f", "F"),
            "jet_pt": ("f", "F"),
            "particle_z": ("f", "F"),
            "particle_jt": ("f", "F"),
            "truth_particle_z": ("f", "F"),
            "truth_particle_jt": ("f", "F"),
            "truth_particle_pdg": ("i", "I"),
        },
        directory=output_file,
    )
    training_jet_tree, training_jet_buffers = create_scalar_tree(
        SKIM_TRAINING_JET_TREE_NAME,
        "Training labels and reconstructed kinematics for selected jets",
        {
            "event_id": ("i", "I"),
            "jet_id": ("i", "I"),
            "source_jet_index": ("i", "I"),
            "x_bin": ("i", "I"),
            "q2_bin": ("i", "I"),
            "initiating_parton_index": ("i", "I"),
            "initiating_parton_pdg": ("i", "I"),
            "jet_eta": ("f", "F"),
            "jet_phi": ("f", "F"),
            "jet_energy": ("f", "F"),
            "initiating_parton_eta": ("f", "F"),
            "initiating_parton_phi": ("f", "F"),
            "initiating_parton_energy": ("f", "F"),
            "parton_delta_eta": ("f", "F"),
            "parton_delta_phi": ("f", "F"),
            "parton_delta_energy": ("f", "F"),
            "parton_delta_r": ("f", "F"),
            "parton_jet_momentum_fraction": ("f", "F"),
        },
        directory=training_file,
    )
    training_constituent_tree, training_constituent_buffers = create_scalar_tree(
        SKIM_TRAINING_CONSTITUENT_TREE_NAME,
        "Reconstructed constituents of each selected jet for training",
        {
            "event_id": ("i", "I"),
            "jet_id": ("i", "I"),
            "source_jet_index": ("i", "I"),
            "reco_particle_index": ("i", "I"),
            "constituent_pdg": ("i", "I"),
            "constituent_eta": ("f", "F"),
            "constituent_phi": ("f", "F"),
            "constituent_energy": ("f", "F"),
            "constituent_energy_fraction": ("f", "F"),
            "constituent_delta_eta": ("f", "F"),
            "constituent_delta_phi": ("f", "F"),
            "constituent_delta_r": ("f", "F"),
        },
        directory=training_file,
    )
    training_event_hadron_tree, training_event_hadron_buffers = create_scalar_tree(
        SKIM_TRAINING_EVENT_HADRON_TREE_NAME,
        "Reconstructed event hadrons stored relative to each selected jet",
        {
            "event_id": ("i", "I"),
            "jet_id": ("i", "I"),
            "source_jet_index": ("i", "I"),
            "reco_particle_index": ("i", "I"),
            "hadron_pdg": ("i", "I"),
            "hadron_eta": ("f", "F"),
            "hadron_phi": ("f", "F"),
            "hadron_energy": ("f", "F"),
            "hadron_delta_eta": ("f", "F"),
            "hadron_delta_phi": ("f", "F"),
            "hadron_delta_r": ("f", "F"),
            "is_jet_constituent": ("i", "I"),
        },
        directory=training_file,
    )

    total_events = 0
    selected_events = 0
    selected_jets = 0
    selected_hadrons = {"Pion": 0, "Kaon": 0, "Proton": 0}
    event_count = 0
    global_jet_id = 0
    global_hadron_id = 0
    event_cut_steps = [
        CutStepSummary("Missing reco DIS"),
        CutStepSummary("Outside x/Q2 bins"),
        CutStepSummary("No reco electron"),
    ]
    jet_cut_steps = [
        CutStepSummary("Jet E < 5"),
        CutStepSummary("Jet pT range"),
        CutStepSummary("|eta| > 2.5"),
        CutStepSummary("Electron in jet"),
        CutStepSummary("qT/pT > 0.3"),
    ]
    hadron_cut_steps = [
        CutStepSummary("Zero momentum"),
        CutStepSummary("DeltaR < 0.05"),
        CutStepSummary("jT outside range"),
        CutStepSummary("z outside range"),
        CutStepSummary("Not pi/K/p"),
    ]

    while reader.Next():
        total_events += 1
        if event_count % 1000 == 0:
            print(f"Events Processed: {event_count}")
        if max_events is not None and event_count == max_events:
            break

        proton_spin = Y_AXIS if random.random() < 0.5 else NEG_Y_AXIS

        if reco_electron_x.GetSize() > 0:
            reco_x = reco_electron_x[0]
            reco_q2 = reco_electron_q2[0]
            reco_y = reco_electron_y[0]
            reco_w = reco_electron_w[0]
        else:
            reco_x = -999.0
            reco_q2 = -999.0
            reco_y = -999.0
            reco_w = -999.0

        event_cut_steps[0].input_count += 1
        if reco_x == -999.0 and reco_q2 == -999.0 and reco_y == -999.0 and reco_w == -999.0:
            event_cut_steps[0].rejected_count += 1
            event_count += 1
            continue

        event_cut_steps[1].input_count += 1
        x_bin, q2_bin = determine_kinematic_bins(reco_x, reco_q2)
        if x_bin == -1 or q2_bin == -1:
            event_cut_steps[1].rejected_count += 1
            event_count += 1
            continue

        association_map = build_reco_to_sim_association_map(assoc_ch_sim_id, assoc_ch_rec_id)
        event_cut_steps[2].input_count += 1
        reco_electron_index, reco_electron_momentum = find_reconstructed_electron(
            association_map,
            mc_part_gen_status,
            mc_part_pdg,
            reco_part_mom_x,
            reco_part_mom_y,
            reco_part_mom_z,
        )
        if reco_electron_index < 0 or reco_electron_momentum.Mag() == 0.0:
            event_cut_steps[2].rejected_count += 1
            event_count += 1
            continue

        gen_electron_index, gen_electron_momentum = find_generated_scattered_electron(
            mc_part_gen_status,
            mc_part_pdg,
            mc_part_mom_x,
            mc_part_mom_y,
            mc_part_mom_z,
        )
        beam_electron_index, beam_electron_momentum = find_first_mc_particle(
            mc_part_pdg,
            mc_part_mom_x,
            mc_part_mom_y,
            mc_part_mom_z,
            11,
        )
        beam_proton_index, beam_proton_momentum = find_first_mc_particle(
            mc_part_pdg,
            mc_part_mom_x,
            mc_part_mom_y,
            mc_part_mom_z,
            2212,
        )
        head_on_frame = None
        if (
            beam_electron_index >= 0
            and beam_proton_index >= 0
            and beam_electron_momentum.Mag() > 0.0
            and beam_proton_momentum.Mag() > 0.0
        ):
            head_on_frame = build_head_on_frame(beam_electron_momentum, beam_proton_momentum)

        selected_events += 1
        reco_electron_pt = reco_electron_momentum.Perp()
        event_selected_jets = 0
        event_selected_hadrons = 0

        for jet_index in range(int(reco_type.GetSize())):
            reco_jet_momentum = ROOT.TVector3(reco_mom_x[jet_index], reco_mom_y[jet_index], reco_mom_z[jet_index])
            jet_phi = wrap_phi(reco_jet_momentum.Phi())
            jet_eta = reco_jet_momentum.PseudoRapidity()
            jet_pt = reco_jet_momentum.Perp()
            jet_energy = reco_e[jet_index]

            fill_scalar_tree(
                precut_jet_tree,
                precut_jet_buffers,
                event_id=event_count,
                source_jet_index=jet_index,
                reco_y=reco_y,
                reco_w=reco_w,
                jet_pt=jet_pt,
                jet_eta=jet_eta,
                jet_phi=jet_phi,
                jet_energy=jet_energy,
            )

            jet_cut_steps[0].input_count += 1
            if jet_energy < 5.0:
                jet_cut_steps[0].rejected_count += 1
                continue
            jet_cut_steps[1].input_count += 1
            if jet_pt < 5.0 or jet_pt > 51.9:
                jet_cut_steps[1].rejected_count += 1
                continue
            jet_cut_steps[2].input_count += 1
            if abs(jet_eta) > JET_ETA_CUT:
                jet_cut_steps[2].rejected_count += 1
                continue
            jet_cut_steps[3].input_count += 1
            if jet_contains_electron(reco_electron_index, reco_parts_begin, reco_parts_end, reco_part_index, jet_index):
                jet_cut_steps[3].rejected_count += 1
                continue

            qt_vector = reco_jet_momentum.XYvector() + reco_electron_momentum.XYvector()
            qt_mag = qt_vector.Mod()
            fill_scalar_tree(
                candidate_jet_tree,
                candidate_jet_buffers,
                event_id=event_count,
                source_jet_index=jet_index,
                reco_y=reco_y,
                reco_w=reco_w,
                qt_x=qt_vector.X(),
                qt_y=qt_vector.Y(),
                qt_mag=qt_mag,
            )
            jet_cut_steps[4].input_count += 1
            if jet_pt == 0.0 or qt_mag / jet_pt > 0.3:
                jet_cut_steps[4].rejected_count += 1
                continue
            qt_over_pt_e = qt_mag / reco_electron_pt if reco_electron_pt > 0.0 else -1.0

            delta_phi = calculate_head_on_delta_phi(
                reco_electron_momentum,
                reco_jet_momentum,
                head_on_frame,
                lepton_energy=energy_from_momentum(reco_electron_momentum, ELECTRON_MASS_GEV),
                jet_energy=jet_energy,
            )
            theta = reco_jet_momentum.Angle(reco_electron_momentum)
            state = spin_label(proton_spin, jet_phi)
            state_id = STATE_TO_ID[state]
            phi_s = calc_phi_s(jet_phi)

            matched_gen_index = -1
            matched_gen_dr = 999.0
            matched_gen_pt = -1.0
            matched_gen_eta = -999.0
            matched_gen_phi = -999.0
            matched_gen_energy_value = -1.0
            matched_gen_delta_eta = 999.0
            matched_gen_delta_phi = 999.0
            matched_gen_energy_fraction = -1.0
            matched_gen_momentum = ROOT.TVector3()
            truth_delta_phi = -999.0
            truth_jet_phi_s = -999.0
            for gen_index in range(int(mc_jet_mom_x.GetSize())):
                if mc_type[gen_index] != 0:
                    continue
                mc_jet_momentum = ROOT.TVector3(mc_jet_mom_x[gen_index], mc_jet_mom_y[gen_index], mc_jet_mom_z[gen_index])
                delta_eta_value, delta_phi_value = delta_eta_phi(reco_jet_momentum, mc_jet_momentum)
                if abs(delta_eta_value) > gen_jet_max_delta_eta or abs(delta_phi_value) > gen_jet_max_delta_phi:
                    continue
                gen_energy_value = mc_jet_energy[gen_index]
                energy_fraction = jet_energy / gen_energy_value if gen_energy_value > 0.0 else -1.0
                if energy_fraction < gen_jet_min_energy_fraction:
                    continue
                dr_val = delta_r(reco_jet_momentum, mc_jet_momentum)
                if dr_val < matched_gen_dr:
                    matched_gen_index = gen_index
                    matched_gen_dr = dr_val
                    matched_gen_pt = mc_jet_momentum.Perp()
                    matched_gen_eta = mc_jet_momentum.PseudoRapidity()
                    matched_gen_phi = wrap_phi(mc_jet_momentum.Phi())
                    matched_gen_energy_value = gen_energy_value
                    matched_gen_delta_eta = delta_eta_value
                    matched_gen_delta_phi = delta_phi_value
                    matched_gen_energy_fraction = energy_fraction
                    matched_gen_momentum = mc_jet_momentum

            if matched_gen_index >= 0 and gen_electron_index >= 0 and gen_electron_momentum.Mag() > 0.0:
                truth_delta_phi = calculate_head_on_delta_phi(
                    gen_electron_momentum,
                    matched_gen_momentum,
                    head_on_frame,
                    lepton_energy=energy_from_momentum(gen_electron_momentum, ELECTRON_MASS_GEV),
                    jet_energy=matched_gen_energy_value,
                )
                truth_jet_phi_s = calc_phi_s(matched_gen_phi)

            matched_parton_index = -1
            matched_parton_pdg = 0
            matched_parton_dr = 999.0
            matched_parton_delta_eta = 999.0
            matched_parton_delta_phi = 999.0
            matched_parton_momentum_fraction = -1.0
            matched_parton_momentum = ROOT.TVector3()
            matched_parton_pt = -1.0
            matched_parton_eta = -999.0
            matched_parton_phi = -999.0
            matched_parton_energy = -1.0
            matched_parton_delta_energy = -999.0
            for mc_index in range(int(mc_part_pdg.GetSize())):
                if not is_initial_parton_pdg(mc_part_pdg[mc_index]):
                    continue
                mc_parton_momentum = ROOT.TVector3(mc_part_mom_x[mc_index], mc_part_mom_y[mc_index], mc_part_mom_z[mc_index])
                parton_magnitude = mc_parton_momentum.Mag()
                if parton_magnitude <= 0.0:
                    continue
                momentum_fraction = reco_jet_momentum.Mag() / parton_magnitude
                if momentum_fraction < parton_min_jet_momentum_fraction:
                    continue
                delta_eta_value, delta_phi_value = delta_eta_phi(reco_jet_momentum, mc_parton_momentum)
                if abs(delta_eta_value) > parton_max_delta_eta or abs(delta_phi_value) > parton_max_delta_phi:
                    continue
                dr_val = delta_r(reco_jet_momentum, mc_parton_momentum)
                if dr_val < matched_parton_dr:
                    matched_parton_index = mc_index
                    matched_parton_pdg = int(mc_part_pdg[mc_index])
                    matched_parton_dr = dr_val
                    matched_parton_delta_eta = delta_eta_value
                    matched_parton_delta_phi = delta_phi_value
                    matched_parton_momentum_fraction = momentum_fraction
                    matched_parton_momentum = mc_parton_momentum
                    matched_parton_pt = mc_parton_momentum.Perp()
                    matched_parton_eta = mc_parton_momentum.PseudoRapidity()
                    matched_parton_phi = wrap_phi(mc_parton_momentum.Phi())
                    matched_parton_energy = massless_energy_from_momentum(mc_parton_momentum)
                    matched_parton_delta_energy = jet_energy - matched_parton_energy

            selected_jets += 1
            jet_id = global_jet_id
            global_jet_id += 1
            event_selected_jets += 1
            jet_selected_hadrons = 0
            jet_constituent_indices = set()

            for particle_slot in range(int(reco_parts_begin[jet_index]), int(reco_parts_end[jet_index])):
                part_index = int(reco_part_index[particle_slot])
                jet_constituent_indices.add(part_index)
                reco_particle_momentum = build_reconstructed_particle_momentum(
                    part_index,
                    reco_part_mom_x,
                    reco_part_mom_y,
                    reco_part_mom_z,
                )
                hadron_cut_steps[0].input_count += 1
                if reco_particle_momentum.Mag() <= 0.0:
                    hadron_cut_steps[0].rejected_count += 1
                    continue

                constituent_delta_eta, constituent_delta_phi = delta_eta_phi(reco_particle_momentum, reco_jet_momentum)
                fill_scalar_tree(
                    training_constituent_tree,
                    training_constituent_buffers,
                    event_id=event_count,
                    jet_id=jet_id,
                    source_jet_index=jet_index,
                    reco_particle_index=part_index,
                    constituent_pdg=int(reco_part_pdg[part_index]),
                    constituent_eta=reco_particle_momentum.PseudoRapidity(),
                    constituent_phi=wrap_phi(reco_particle_momentum.Phi()),
                    constituent_energy=reco_part_energy[part_index],
                    constituent_energy_fraction=(
                        reco_part_energy[part_index] / jet_energy if jet_energy > 0.0 else -1.0
                    ),
                    constituent_delta_eta=constituent_delta_eta,
                    constituent_delta_phi=constituent_delta_phi,
                    constituent_delta_r=delta_r(reco_particle_momentum, reco_jet_momentum),
                )
                hadron_cut_steps[1].input_count += 1
                if delta_r(reco_jet_momentum, reco_particle_momentum) < 0.05:
                    hadron_cut_steps[1].rejected_count += 1
                    continue

                phi_h, particle_jt = calc_nls(reco_jet_momentum, reco_particle_momentum)
                particle_z = reco_particle_momentum.Dot(reco_jet_momentum) / reco_jet_momentum.Mag2()
                hadron_cut_steps[2].input_count += 1
                if particle_jt < 0.05 or particle_jt > 4.5:
                    hadron_cut_steps[2].rejected_count += 1
                    continue
                hadron_cut_steps[3].input_count += 1
                if particle_z < 0.1 or particle_z > 0.8:
                    hadron_cut_steps[3].rejected_count += 1
                    continue

                phi_c = wrap_phi(phi_s - phi_h)

                pdg = reco_part_pdg[part_index]
                abs_pdg = abs(pdg)
                charge = 1 if pdg > 0 else -1

                hadron_cut_steps[4].input_count += 1
                if abs_pdg == SPECIES_INFO["Pion"]["pdg"]:
                    species = "Pion"
                elif abs_pdg == SPECIES_INFO["Kaon"]["pdg"]:
                    species = "Kaon"
                elif abs_pdg == SPECIES_INFO["Proton"]["pdg"]:
                    species = "Proton"
                else:
                    hadron_cut_steps[4].rejected_count += 1
                    continue

                truth_particle_index = association_map.get(part_index, -1)
                truth_phi_h = -999.0
                truth_phi_c = -999.0
                truth_particle_z = -1.0
                truth_particle_jt = -1.0
                truth_particle_pdg = 0
                if (
                    matched_gen_index >= 0
                    and truth_particle_index >= 0
                    and truth_particle_index < int(mc_part_pdg.GetSize())
                    and matched_gen_momentum.Mag2() > 0.0
                ):
                    truth_particle_momentum = ROOT.TVector3(
                        mc_part_mom_x[truth_particle_index],
                        mc_part_mom_y[truth_particle_index],
                        mc_part_mom_z[truth_particle_index],
                    )
                    if truth_particle_momentum.Mag() > 0.0:
                        truth_phi_h, truth_particle_jt = calc_nls(matched_gen_momentum, truth_particle_momentum)
                        truth_phi_c = wrap_phi(truth_jet_phi_s - truth_phi_h)
                        truth_particle_z = truth_particle_momentum.Dot(matched_gen_momentum) / matched_gen_momentum.Mag2()
                        truth_particle_pdg = int(mc_part_pdg[truth_particle_index])

                fill_scalar_tree(
                    hadron_tree,
                    hadron_buffers,
                    event_id=event_count,
                    jet_id=jet_id,
                    hadron_id=global_hadron_id,
                    source_jet_index=jet_index,
                    reco_particle_index=part_index,
                    truth_particle_index=truth_particle_index,
                    x_bin=x_bin,
                    q2_bin=q2_bin,
                    state=state_id,
                    species=SPECIES_IDS[species],
                    charge=charge,
                    reco_x=reco_x,
                    reco_q2=reco_q2,
                    reco_y=reco_y,
                    reco_w=reco_w,
                    phi_h=phi_h,
                    phi_c=phi_c,
                    truth_phi_h=truth_phi_h,
                    truth_phi_c=truth_phi_c,
                    jet_pt=jet_pt,
                    particle_z=particle_z,
                    particle_jt=particle_jt,
                    truth_particle_z=truth_particle_z,
                    truth_particle_jt=truth_particle_jt,
                    truth_particle_pdg=truth_particle_pdg,
                )
                selected_hadrons[species] += 1
                event_selected_hadrons += 1
                jet_selected_hadrons += 1
                global_hadron_id += 1

            for part_index in range(int(reco_part_pdg.GetSize())):
                hadron_pdg = int(reco_part_pdg[part_index])
                if not is_reconstructed_hadron_pdg(hadron_pdg):
                    continue
                reco_particle_momentum = build_reconstructed_particle_momentum(
                    part_index,
                    reco_part_mom_x,
                    reco_part_mom_y,
                    reco_part_mom_z,
                )
                if reco_particle_momentum.Mag() <= 0.0:
                    continue
                hadron_delta_eta, hadron_delta_phi = delta_eta_phi(reco_particle_momentum, reco_jet_momentum)
                fill_scalar_tree(
                    training_event_hadron_tree,
                    training_event_hadron_buffers,
                    event_id=event_count,
                    jet_id=jet_id,
                    source_jet_index=jet_index,
                    reco_particle_index=part_index,
                    hadron_pdg=hadron_pdg,
                    hadron_eta=reco_particle_momentum.PseudoRapidity(),
                    hadron_phi=wrap_phi(reco_particle_momentum.Phi()),
                    hadron_energy=reco_part_energy[part_index],
                    hadron_delta_eta=hadron_delta_eta,
                    hadron_delta_phi=hadron_delta_phi,
                    hadron_delta_r=delta_r(reco_particle_momentum, reco_jet_momentum),
                    is_jet_constituent=1 if part_index in jet_constituent_indices else 0,
                )

            fill_scalar_tree(
                selected_jet_tree,
                selected_jet_buffers,
                event_id=event_count,
                jet_id=jet_id,
                source_jet_index=jet_index,
                x_bin=x_bin,
                q2_bin=q2_bin,
                state=state_id,
                reco_x=reco_x,
                reco_q2=reco_q2,
                reco_y=reco_y,
                reco_w=reco_w,
                jet_pt=jet_pt,
                jet_eta=jet_eta,
                jet_phi=jet_phi,
                jet_energy=jet_energy,
                jet_mom_x=reco_jet_momentum.X(),
                jet_mom_y=reco_jet_momentum.Y(),
                qt_x=qt_vector.X(),
                qt_y=qt_vector.Y(),
                qt_mag=qt_mag,
                qt_over_pt_e=qt_over_pt_e,
                delta_phi=delta_phi,
                theta=theta,
                matched_gen_pt=matched_gen_pt,
                matched_gen_eta=matched_gen_eta,
                matched_gen_phi=matched_gen_phi,
                matched_gen_energy=matched_gen_energy_value,
                matched_gen_mom_x=matched_gen_momentum.X(),
                matched_gen_mom_y=matched_gen_momentum.Y(),
                matched_gen_mom_z=matched_gen_momentum.Z(),
                matched_gen_delta_eta=matched_gen_delta_eta,
                matched_gen_delta_phi=matched_gen_delta_phi,
                matched_gen_delta_r=matched_gen_dr,
                matched_gen_energy_fraction=matched_gen_energy_fraction,
                truth_delta_phi=truth_delta_phi,
                truth_jet_phi_s=truth_jet_phi_s,
                parton_index=matched_parton_index,
                parton_pdg=matched_parton_pdg,
                parton_pt=matched_parton_pt,
                parton_eta=matched_parton_eta,
                parton_phi=matched_parton_phi,
                parton_momentum=matched_parton_momentum.Mag(),
                parton_mom_x=matched_parton_momentum.X(),
                parton_mom_y=matched_parton_momentum.Y(),
                parton_mom_z=matched_parton_momentum.Z(),
                parton_delta_eta=matched_parton_delta_eta,
                parton_delta_phi=matched_parton_delta_phi,
                parton_delta_r=matched_parton_dr,
                parton_jet_momentum_fraction=matched_parton_momentum_fraction,
                n_selected_hadrons=jet_selected_hadrons,
            )
            fill_scalar_tree(
                training_jet_tree,
                training_jet_buffers,
                event_id=event_count,
                jet_id=jet_id,
                source_jet_index=jet_index,
                x_bin=x_bin,
                q2_bin=q2_bin,
                initiating_parton_index=matched_parton_index,
                initiating_parton_pdg=matched_parton_pdg,
                jet_eta=jet_eta,
                jet_phi=jet_phi,
                jet_energy=jet_energy,
                initiating_parton_eta=matched_parton_eta,
                initiating_parton_phi=matched_parton_phi,
                initiating_parton_energy=matched_parton_energy,
                parton_delta_eta=matched_parton_delta_eta,
                parton_delta_phi=matched_parton_delta_phi,
                parton_delta_energy=matched_parton_delta_energy,
                parton_delta_r=matched_parton_dr,
                parton_jet_momentum_fraction=matched_parton_momentum_fraction,
            )

        fill_scalar_tree(
            event_tree,
            event_buffers,
            event_id=event_count,
            reco_x=reco_x,
            reco_q2=reco_q2,
            reco_y=reco_y,
            reco_w=reco_w,
            reco_electron_mom_x=reco_electron_momentum.X(),
            reco_electron_mom_y=reco_electron_momentum.Y(),
            reco_electron_mom_z=reco_electron_momentum.Z(),
            gen_electron_index=gen_electron_index,
            gen_electron_mom_x=gen_electron_momentum.X(),
            gen_electron_mom_y=gen_electron_momentum.Y(),
            gen_electron_mom_z=gen_electron_momentum.Z(),
            n_selected_jets=event_selected_jets,
            n_selected_hadrons=event_selected_hadrons,
        )
        event_count += 1

    print("DEBUG SUMMARY:")
    print(f"  total events processed: {total_events}")
    print(f"  events passing shared x/Q2 + electron selection: {selected_events}")
    print(f"  jets passing shared cuts: {selected_jets}")
    print(f"  selected hadron counts: {selected_hadrons}")

    output_file.cd()
    event_tree.Write()
    precut_jet_tree.Write()
    candidate_jet_tree.Write()
    selected_jet_tree.Write()
    hadron_tree.Write()
    create_download_coverage_hist(download_coverage_fraction).Write()
    output_stem = Path(output)
    write_cut_percentage_products(
        output_file,
        str(output_stem.with_name(f"{output_stem.stem}_eventCutPercentages.pdf")),
        "skimEventCutPercentages",
        "Skim event cut rejections",
        event_cut_steps,
    )
    write_cut_percentage_products(
        output_file,
        str(output_stem.with_name(f"{output_stem.stem}_jetCutPercentages.pdf")),
        "skimJetCutPercentages",
        "Skim jet cut rejections",
        jet_cut_steps,
    )
    write_cut_percentage_products(
        output_file,
        str(output_stem.with_name(f"{output_stem.stem}_hadronCutPercentages.pdf")),
        "skimHadronCutPercentages",
        "Skim hadron cut rejections",
        hadron_cut_steps,
    )

    training_file.cd()
    training_jet_tree.Write()
    training_constituent_tree.Write()
    training_event_hadron_tree.Write()
    if training_file is not output_file:
        create_download_coverage_hist(download_coverage_fraction).Write()

    if training_file is not output_file:
        training_file.Close()
    output_file.Close()


def main() -> int:
    """Parse CLI arguments and build one skim file."""
    parser = argparse.ArgumentParser(description="Build reduced Collins/Sivers skim trees from the raw event tree.")
    parser.add_argument("infile", help="Input ROOT file, wildcard, or directory containing raw ROOT files.")
    parser.add_argument("output", help="Output ROOT file containing the reduced skim trees.")
    parser.add_argument("min_q2", type=int, help="Sample identifier: one of 1, 10, 100, 1000.")
    parser.add_argument(
        "--training-output",
        default=None,
        help="Optional separate ROOT file for the training trees. Defaults to embedding them in the main skim output.",
    )
    parser.add_argument("--max-events", type=int, default=None, help="Maximum number of raw events to process. Defaults to no limit.")
    parser.add_argument(
        "--download-coverage-fraction",
        type=float,
        default=1.0,
        help="Fraction of the total dataset represented by the downloaded inputs.",
    )
    parser.add_argument(
        "--parton-max-delta-eta",
        type=float,
        default=DEFAULT_PARTON_MAX_DELTA_ETA,
        help="Maximum |delta_eta| allowed for the closest light-parton/gluon to be stored for one reconstructed jet.",
    )
    parser.add_argument(
        "--parton-max-delta-phi",
        type=float,
        default=DEFAULT_PARTON_MAX_DELTA_PHI,
        help="Maximum |delta_phi| allowed for the closest light-parton/gluon to be stored for one reconstructed jet.",
    )
    parser.add_argument(
        "--parton-min-jet-momentum-fraction",
        type=float,
        default=DEFAULT_PARTON_MIN_JET_MOMENTUM_FRACTION,
        help="Minimum reconstructed-jet to parton momentum fraction required for a stored parton match.",
    )
    parser.add_argument(
        "--gen-jet-max-delta-eta",
        type=float,
        default=DEFAULT_GEN_JET_MAX_DELTA_ETA,
        help="Maximum |delta_eta| allowed for the closest generated charged jet to be stored for one reconstructed jet.",
    )
    parser.add_argument(
        "--gen-jet-max-delta-phi",
        type=float,
        default=DEFAULT_GEN_JET_MAX_DELTA_PHI,
        help="Maximum |delta_phi| allowed for the closest generated charged jet to be stored for one reconstructed jet.",
    )
    parser.add_argument(
        "--gen-jet-min-energy-fraction",
        type=float,
        default=DEFAULT_GEN_JET_MIN_ENERGY_FRACTION,
        help="Minimum reconstructed-jet to generated-jet energy fraction required for a stored generated-jet match.",
    )
    args = parser.parse_args()
    build_skim(
        args.infile,
        args.output,
        args.min_q2,
        training_output=args.training_output,
        max_events=args.max_events,
        download_coverage_fraction=args.download_coverage_fraction,
        parton_max_delta_eta=args.parton_max_delta_eta,
        parton_max_delta_phi=args.parton_max_delta_phi,
        parton_min_jet_momentum_fraction=args.parton_min_jet_momentum_fraction,
        gen_jet_max_delta_eta=args.gen_jet_max_delta_eta,
        gen_jet_max_delta_phi=args.gen_jet_max_delta_phi,
        gen_jet_min_energy_fraction=args.gen_jet_min_energy_fraction,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
