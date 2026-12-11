#!/usr/bin/env python3
"""Data loading and preprocessing for the jet-parton set-transformer pipeline."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import uproot
from uproot.source.file import MemmapSource

from parton_classifier_common import build_q2_sample_weight


SKIM_TRAINING_JET_TREE_NAME = "trainingJets"
SKIM_TRAINING_CONSTITUENT_TREE_NAME = "trainingJetConstituents"
SKIM_TRAINING_EVENT_HADRON_TREE_NAME = "trainingEventHadrons"
UPROOT_READ_OPTIONS = {"handler": MemmapSource, "use_threads": False}

JET_RAW_FEATURES = (
    "event_id",
    "jet_id",
    "x_bin",
    "q2_bin",
    "jet_eta",
    "jet_phi",
    "jet_energy",
    "initiating_parton_pdg",
)
JET_FEATURE_NAMES = (
    "x_bin",
    "q2_bin",
    "jet_eta",
    "jet_energy",
    "sin_jet_phi",
    "cos_jet_phi",
)

CONSTITUENT_RAW_FEATURES = (
    "event_id",
    "jet_id",
    "constituent_pdg",
    "constituent_eta",
    "constituent_phi",
    "constituent_energy",
    "constituent_energy_fraction",
    "constituent_delta_eta",
    "constituent_delta_phi",
    "constituent_delta_r",
)
CONSTITUENT_FEATURE_NAMES = (
    "constituent_eta",
    "constituent_energy",
    "constituent_energy_fraction",
    "constituent_delta_eta",
    "constituent_delta_r",
    "sin_constituent_phi",
    "cos_constituent_phi",
    "sin_constituent_delta_phi",
    "cos_constituent_delta_phi",
)

EVENT_HADRON_RAW_FEATURES = (
    "event_id",
    "jet_id",
    "hadron_pdg",
    "hadron_eta",
    "hadron_phi",
    "hadron_energy",
    "hadron_delta_eta",
    "hadron_delta_phi",
    "hadron_delta_r",
    "is_jet_constituent",
)
EVENT_HADRON_FEATURE_NAMES = (
    "hadron_eta",
    "hadron_energy",
    "hadron_delta_eta",
    "hadron_delta_r",
    "is_jet_constituent",
    "sin_hadron_phi",
    "cos_hadron_phi",
    "sin_hadron_delta_phi",
    "cos_hadron_delta_phi",
)


@dataclass
class LoadedJetDataset:
    """In-memory representation of the fused jet-level training dataset."""

    jet_features: np.ndarray
    constituent_features: list[np.ndarray]
    constituent_pdg: list[np.ndarray]
    event_hadron_features: list[np.ndarray]
    event_hadron_pdg: list[np.ndarray]
    labels: np.ndarray
    q2_values: np.ndarray
    sample_weights: np.ndarray
    source_files: list[str]
    source_keys: list[str]
    dropped_unmatched_jets: int


@dataclass
class LoadedPredictionDataset:
    """In-memory representation of the fused jet dataset for inference."""

    jet_features: np.ndarray
    constituent_features: list[np.ndarray]
    constituent_pdg: list[np.ndarray]
    event_hadron_features: list[np.ndarray]
    event_hadron_pdg: list[np.ndarray]
    q2_values: np.ndarray
    source_files: list[str]
    source_keys: list[str]
    labels: np.ndarray | None = None


def _as_float(array) -> np.ndarray:
    return np.asarray(array, dtype=np.float32)


def _as_int(array) -> np.ndarray:
    return np.asarray(array, dtype=np.int64)


def _compound_keys(event_ids: np.ndarray, jet_ids: np.ndarray) -> np.ndarray:
    return (event_ids.astype(np.int64) << 32) + jet_ids.astype(np.int64)


def _read_tree_arrays(path: str, tree_name: str, branches: tuple[str, ...]) -> dict[str, np.ndarray]:
    with uproot.open(path, **UPROOT_READ_OPTIONS) as root_file:
        arrays = root_file[tree_name].arrays(list(branches), library="np")
    return {name: np.asarray(values) for name, values in arrays.items()}


def _read_limited_jet_tree_arrays(
    path: str,
    branches: tuple[str, ...],
    label_field: str,
    max_matched_jets: int,
    step_size: str = "8 MB",
) -> dict[str, np.ndarray]:
    """Read jet rows until the requested number of matched jets is accumulated."""
    chunk_parts = {branch: [] for branch in branches}
    selected_count = 0
    tree_path = f"{path}:{SKIM_TRAINING_JET_TREE_NAME}"
    for chunk in uproot.iterate(tree_path, list(branches), library="np", step_size=step_size, **UPROOT_READ_OPTIONS):
        labels = np.asarray(chunk[label_field], dtype=np.int64)
        matched_indices = np.flatnonzero(labels != 0)
        if len(matched_indices) == 0:
            continue
        remaining = max_matched_jets - selected_count
        if remaining <= 0:
            break
        matched_indices = matched_indices[:remaining]
        for branch in branches:
            chunk_parts[branch].append(np.asarray(chunk[branch])[matched_indices])
        selected_count += len(matched_indices)
        if selected_count >= max_matched_jets:
            break

    return {
        branch: np.concatenate(chunk_parts[branch], axis=0) if chunk_parts[branch] else np.asarray([], dtype=np.int64)
        for branch in branches
    }


def _read_limited_tree_arrays(
    path: str,
    tree_name: str,
    branches: tuple[str, ...],
    max_entries: int,
    step_size: str = "8 MB",
) -> dict[str, np.ndarray]:
    """Read the first ``max_entries`` rows from one tree."""
    chunk_parts = {branch: [] for branch in branches}
    selected_count = 0
    tree_path = f"{path}:{tree_name}"
    for chunk in uproot.iterate(tree_path, list(branches), library="np", step_size=step_size, **UPROOT_READ_OPTIONS):
        remaining = max_entries - selected_count
        if remaining <= 0:
            break
        stop = min(len(next(iter(chunk.values()))), remaining)
        for branch in branches:
            chunk_parts[branch].append(np.asarray(chunk[branch])[:stop])
        selected_count += stop
        if selected_count >= max_entries:
            break

    return {
        branch: np.concatenate(chunk_parts[branch], axis=0) if chunk_parts[branch] else np.asarray([], dtype=np.int64)
        for branch in branches
    }


def _filter_tree_arrays(
    path: str,
    tree_name: str,
    branches: tuple[str, ...],
    selected_keys: np.ndarray,
    step_size: str = "32 MB",
) -> dict[str, np.ndarray]:
    """Read only rows whose ``(event_id, jet_id)`` key is selected."""
    chunk_parts = {branch: [] for branch in branches}
    key_set = selected_keys.astype(np.int64, copy=False)
    tree_path = f"{path}:{tree_name}"
    for chunk in uproot.iterate(tree_path, list(branches), library="np", step_size=step_size, **UPROOT_READ_OPTIONS):
        chunk_keys = _compound_keys(
            np.asarray(chunk["event_id"], dtype=np.int64),
            np.asarray(chunk["jet_id"], dtype=np.int64),
        )
        mask = np.isin(chunk_keys, key_set, assume_unique=False)
        if not np.any(mask):
            continue
        for branch in branches:
            chunk_parts[branch].append(np.asarray(chunk[branch])[mask])

    filtered_arrays: dict[str, np.ndarray] = {}
    for branch in branches:
        if chunk_parts[branch]:
            filtered_arrays[branch] = np.concatenate(chunk_parts[branch], axis=0)
        else:
            dtype = np.int64 if branch.endswith("_pdg") or branch in ("event_id", "jet_id", "source_jet_index", "reco_particle_index", "is_jet_constituent") else np.float32
            filtered_arrays[branch] = np.asarray([], dtype=dtype)
    return filtered_arrays


def _transform_jet_features(jet_arrays: dict[str, np.ndarray]) -> np.ndarray:
    jet_phi = jet_arrays["jet_phi"]
    return np.column_stack(
        (
            jet_arrays["x_bin"].astype(np.float32),
            jet_arrays["q2_bin"].astype(np.float32),
            jet_arrays["jet_eta"],
            jet_arrays["jet_energy"],
            np.sin(jet_phi),
            np.cos(jet_phi),
        )
    ).astype(np.float32, copy=False)


def _transform_constituent_features(arrays: dict[str, np.ndarray]) -> np.ndarray:
    phi = arrays["constituent_phi"]
    delta_phi = arrays["constituent_delta_phi"]
    return np.column_stack(
        (
            arrays["constituent_eta"],
            arrays["constituent_energy"],
            arrays["constituent_energy_fraction"],
            arrays["constituent_delta_eta"],
            arrays["constituent_delta_r"],
            np.sin(phi),
            np.cos(phi),
            np.sin(delta_phi),
            np.cos(delta_phi),
        )
    ).astype(np.float32, copy=False)


def _transform_event_hadron_features(arrays: dict[str, np.ndarray]) -> np.ndarray:
    phi = arrays["hadron_phi"]
    delta_phi = arrays["hadron_delta_phi"]
    return np.column_stack(
        (
            arrays["hadron_eta"],
            arrays["hadron_energy"],
            arrays["hadron_delta_eta"],
            arrays["hadron_delta_r"],
            arrays["is_jet_constituent"].astype(np.float32),
            np.sin(phi),
            np.cos(phi),
            np.sin(delta_phi),
            np.cos(delta_phi),
        )
    ).astype(np.float32, copy=False)


def _slice_scalar_tree(tree_arrays: dict[str, np.ndarray], selected_indices: np.ndarray) -> dict[str, np.ndarray]:
    return {
        field: np.asarray(tree_arrays[field][selected_indices])
        for field in tree_arrays
    }


def _group_set_features(
    selected_keys: np.ndarray,
    tree_arrays: dict[str, np.ndarray],
    pdg_field: str,
    numeric_builder,
    max_items_per_jet: int | None,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    if not tree_arrays or len(next(iter(tree_arrays.values()))) == 0:
        feature_fields = tuple(tree_arrays) if tree_arrays else ()
        numeric_width = len(numeric_builder({field: np.zeros(1, dtype=np.float32) for field in feature_fields})[0])
        empty_numeric = [np.zeros((0, numeric_width), dtype=np.float32) for _ in selected_keys]
        empty_pdg = [np.zeros((0,), dtype=np.int64) for _ in selected_keys]
        return empty_numeric, empty_pdg

    entry_keys = _compound_keys(
        tree_arrays["event_id"].astype(np.int64, copy=False),
        tree_arrays["jet_id"].astype(np.int64, copy=False),
    )
    sort_indices = np.argsort(entry_keys, kind="mergesort")
    sorted_keys = entry_keys[sort_indices]
    unique_keys, group_starts, group_counts = np.unique(sorted_keys, return_index=True, return_counts=True)
    group_lookup = {int(key): (int(start), int(count)) for key, start, count in zip(unique_keys, group_starts, group_counts)}

    numeric_arrays = {
        field: tree_arrays[field][sort_indices].astype(np.float32, copy=False)
        if field != pdg_field
        else tree_arrays[field][sort_indices].astype(np.int64, copy=False)
        for field in tree_arrays
    }
    transformed_numeric = numeric_builder(numeric_arrays)
    transformed_pdg = numeric_arrays[pdg_field]

    grouped_numeric: list[np.ndarray] = []
    grouped_pdg: list[np.ndarray] = []
    for key in selected_keys:
        start_count = group_lookup.get(int(key))
        if start_count is None:
            grouped_numeric.append(np.zeros((0, transformed_numeric.shape[1]), dtype=np.float32))
            grouped_pdg.append(np.zeros((0,), dtype=np.int64))
            continue
        start, count = start_count
        stop = start + count
        numeric_slice = transformed_numeric[start:stop]
        pdg_slice = transformed_pdg[start:stop]
        if max_items_per_jet is not None:
            numeric_slice = numeric_slice[:max_items_per_jet]
            pdg_slice = pdg_slice[:max_items_per_jet]
        grouped_numeric.append(numeric_slice.astype(np.float32, copy=False))
        grouped_pdg.append(pdg_slice.astype(np.int64, copy=False))
    return grouped_numeric, grouped_pdg


def load_training_dataset(
    training_files: dict[int, str],
    projected_lumi_fb: float,
    beam_config: str,
    max_jets_per_q2: int | None,
    max_constituents_per_jet: int | None,
    max_event_hadrons_per_jet: int | None,
    seed: int,
) -> LoadedJetDataset:
    """Load all requested training ROOT files into one merged jet dataset."""
    jet_feature_parts: list[np.ndarray] = []
    constituent_feature_parts: list[np.ndarray] = []
    constituent_pdg_parts: list[np.ndarray] = []
    event_hadron_feature_parts: list[np.ndarray] = []
    event_hadron_pdg_parts: list[np.ndarray] = []
    label_parts: list[np.ndarray] = []
    q2_parts: list[np.ndarray] = []
    weight_parts: list[np.ndarray] = []
    source_files: list[str] = []
    source_keys: list[str] = []
    dropped_unmatched_jets = 0

    for min_q2, path in training_files.items():
        if max_jets_per_q2 is not None:
            sliced_jet_arrays = _read_limited_jet_tree_arrays(
                path,
                JET_RAW_FEATURES,
                label_field="initiating_parton_pdg",
                max_matched_jets=max_jets_per_q2,
            )
        else:
            jet_tree_arrays = _read_tree_arrays(path, SKIM_TRAINING_JET_TREE_NAME, JET_RAW_FEATURES)
            labels = _as_int(jet_tree_arrays["initiating_parton_pdg"])
            matched_mask = labels != 0
            dropped_unmatched_jets += int((~matched_mask).sum())
            matched_indices = np.flatnonzero(matched_mask)
            sliced_jet_arrays = _slice_scalar_tree(jet_tree_arrays, matched_indices)
        selected_keys = _compound_keys(
            sliced_jet_arrays["event_id"].astype(np.int64, copy=False),
            sliced_jet_arrays["jet_id"].astype(np.int64, copy=False),
        )
        if len(selected_keys) == 0:
            continue

        selected_key_mask = np.isin
        constituent_selected = _filter_tree_arrays(
            path,
            SKIM_TRAINING_CONSTITUENT_TREE_NAME,
            CONSTITUENT_RAW_FEATURES,
            selected_keys,
        )
        event_hadron_selected = _filter_tree_arrays(
            path,
            SKIM_TRAINING_EVENT_HADRON_TREE_NAME,
            EVENT_HADRON_RAW_FEATURES,
            selected_keys,
        )

        grouped_constituent_features, grouped_constituent_pdg = _group_set_features(
            selected_keys,
            constituent_selected,
            "constituent_pdg",
            _transform_constituent_features,
            max_constituents_per_jet,
        )
        grouped_event_hadron_features, grouped_event_hadron_pdg = _group_set_features(
            selected_keys,
            event_hadron_selected,
            "hadron_pdg",
            _transform_event_hadron_features,
            max_event_hadrons_per_jet,
        )

        sample_weight = build_q2_sample_weight(
            min_q2=min_q2,
            training_file=path,
            projected_lumi_fb=projected_lumi_fb,
            beam_config=beam_config,
        )

        jet_feature_parts.append(_transform_jet_features(sliced_jet_arrays))
        constituent_feature_parts.extend(grouped_constituent_features)
        constituent_pdg_parts.extend(grouped_constituent_pdg)
        event_hadron_feature_parts.extend(grouped_event_hadron_features)
        event_hadron_pdg_parts.extend(grouped_event_hadron_pdg)
        label_parts.append(sliced_jet_arrays["initiating_parton_pdg"].astype(np.int64, copy=False))
        q2_parts.append(np.full(len(selected_keys), int(min_q2), dtype=np.int64))
        weight_parts.append(np.full(len(selected_keys), sample_weight, dtype=np.float32))
        source_files.extend([path] * len(selected_keys))
        source_keys.extend(
            f"{int(event_id)}:{int(jet_id)}"
            for event_id, jet_id in zip(sliced_jet_arrays["event_id"], sliced_jet_arrays["jet_id"])
        )

    if not jet_feature_parts:
        raise ValueError("no matched jets available after applying the requested limits")

    return LoadedJetDataset(
        jet_features=np.concatenate(jet_feature_parts, axis=0).astype(np.float32, copy=False),
        constituent_features=constituent_feature_parts,
        constituent_pdg=constituent_pdg_parts,
        event_hadron_features=event_hadron_feature_parts,
        event_hadron_pdg=event_hadron_pdg_parts,
        labels=np.concatenate(label_parts, axis=0).astype(np.int64, copy=False),
        q2_values=np.concatenate(q2_parts, axis=0).astype(np.int64, copy=False),
        sample_weights=np.concatenate(weight_parts, axis=0).astype(np.float32, copy=False),
        source_files=source_files,
        source_keys=source_keys,
        dropped_unmatched_jets=dropped_unmatched_jets,
    )


def load_prediction_dataset(
    training_files: dict[int, str],
    max_jets_per_q2: int | None,
    max_constituents_per_jet: int | None,
    max_event_hadrons_per_jet: int | None,
    include_labels: bool = False,
) -> LoadedPredictionDataset:
    """Load fresh training-tree ROOT files for inference."""
    jet_feature_parts: list[np.ndarray] = []
    constituent_feature_parts: list[np.ndarray] = []
    constituent_pdg_parts: list[np.ndarray] = []
    event_hadron_feature_parts: list[np.ndarray] = []
    event_hadron_pdg_parts: list[np.ndarray] = []
    q2_parts: list[np.ndarray] = []
    source_files: list[str] = []
    source_keys: list[str] = []
    label_parts: list[np.ndarray] = []

    for min_q2, path in training_files.items():
        with uproot.open(path, **UPROOT_READ_OPTIONS) as root_file:
            jet_tree = root_file[SKIM_TRAINING_JET_TREE_NAME]
            available_branches = set(jet_tree.keys())
        jet_branches = list(JET_RAW_FEATURES[:-1])
        label_is_available = "initiating_parton_pdg" in available_branches
        if include_labels and label_is_available:
            jet_branches.append("initiating_parton_pdg")
        jet_branch_tuple = tuple(jet_branches)

        if max_jets_per_q2 is not None:
            sliced_jet_arrays = _read_limited_tree_arrays(
                path,
                SKIM_TRAINING_JET_TREE_NAME,
                jet_branch_tuple,
                max_entries=max_jets_per_q2,
            )
        else:
            sliced_jet_arrays = _read_tree_arrays(path, SKIM_TRAINING_JET_TREE_NAME, jet_branch_tuple)

        selected_keys = _compound_keys(
            sliced_jet_arrays["event_id"].astype(np.int64, copy=False),
            sliced_jet_arrays["jet_id"].astype(np.int64, copy=False),
        )
        if len(selected_keys) == 0:
            continue

        constituent_selected = _filter_tree_arrays(
            path,
            SKIM_TRAINING_CONSTITUENT_TREE_NAME,
            CONSTITUENT_RAW_FEATURES,
            selected_keys,
        )
        event_hadron_selected = _filter_tree_arrays(
            path,
            SKIM_TRAINING_EVENT_HADRON_TREE_NAME,
            EVENT_HADRON_RAW_FEATURES,
            selected_keys,
        )

        grouped_constituent_features, grouped_constituent_pdg = _group_set_features(
            selected_keys,
            constituent_selected,
            "constituent_pdg",
            _transform_constituent_features,
            max_constituents_per_jet,
        )
        grouped_event_hadron_features, grouped_event_hadron_pdg = _group_set_features(
            selected_keys,
            event_hadron_selected,
            "hadron_pdg",
            _transform_event_hadron_features,
            max_event_hadrons_per_jet,
        )

        jet_feature_parts.append(_transform_jet_features(sliced_jet_arrays))
        constituent_feature_parts.extend(grouped_constituent_features)
        constituent_pdg_parts.extend(grouped_constituent_pdg)
        event_hadron_feature_parts.extend(grouped_event_hadron_features)
        event_hadron_pdg_parts.extend(grouped_event_hadron_pdg)
        q2_parts.append(np.full(len(selected_keys), int(min_q2), dtype=np.int64))
        source_files.extend([path] * len(selected_keys))
        source_keys.extend(
            f"{int(event_id)}:{int(jet_id)}"
            for event_id, jet_id in zip(sliced_jet_arrays["event_id"], sliced_jet_arrays["jet_id"])
        )
        if include_labels and label_is_available:
            label_parts.append(sliced_jet_arrays["initiating_parton_pdg"].astype(np.int64, copy=False))

    if not jet_feature_parts:
        raise ValueError("no jets available after applying the requested prediction limits")

    labels = None
    if label_parts:
        labels = np.concatenate(label_parts, axis=0).astype(np.int64, copy=False)

    return LoadedPredictionDataset(
        jet_features=np.concatenate(jet_feature_parts, axis=0).astype(np.float32, copy=False),
        constituent_features=constituent_feature_parts,
        constituent_pdg=constituent_pdg_parts,
        event_hadron_features=event_hadron_feature_parts,
        event_hadron_pdg=event_hadron_pdg_parts,
        q2_values=np.concatenate(q2_parts, axis=0).astype(np.int64, copy=False),
        source_files=source_files,
        source_keys=source_keys,
        labels=labels,
    )


def build_numeric_normalizer(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(mean, std)`` with zero-safe standard deviations."""
    mean = values.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = values.std(axis=0, dtype=np.float64).astype(np.float32)
    std = np.where(std > 1.0e-6, std, 1.0).astype(np.float32)
    return mean, std


def build_sequence_normalizer(sequences: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Return normalization statistics for one ragged list of numeric feature arrays."""
    flattened = [sequence for sequence in sequences if len(sequence) > 0]
    if not flattened:
        if not sequences:
            raise ValueError("cannot build a sequence normalizer from an empty collection")
        feature_dim = sequences[0].shape[1]
        return np.zeros(feature_dim, dtype=np.float32), np.ones(feature_dim, dtype=np.float32)
    return build_numeric_normalizer(np.concatenate(flattened, axis=0))


def build_pdg_vocab(sequences: list[np.ndarray]) -> dict[int, int]:
    """Build a stable integer vocabulary for one PDG-code sequence field."""
    observed = sorted({int(value) for sequence in sequences for value in sequence.tolist()})
    return {pdg: index + 1 for index, pdg in enumerate(observed)}


def build_preprocessing_bundle(
    loaded_dataset: LoadedJetDataset,
    train_indices: list[int],
) -> dict[str, object]:
    """Build the normalization and categorical-encoding bundle from the train split."""
    jet_mean, jet_std = build_numeric_normalizer(loaded_dataset.jet_features[train_indices])
    constituent_mean, constituent_std = build_sequence_normalizer(
        [loaded_dataset.constituent_features[index] for index in train_indices]
    )
    event_hadron_mean, event_hadron_std = build_sequence_normalizer(
        [loaded_dataset.event_hadron_features[index] for index in train_indices]
    )
    constituent_vocab = build_pdg_vocab([loaded_dataset.constituent_pdg[index] for index in train_indices])
    event_hadron_vocab = build_pdg_vocab([loaded_dataset.event_hadron_pdg[index] for index in train_indices])
    return {
        "jet_feature_names": list(JET_FEATURE_NAMES),
        "constituent_feature_names": list(CONSTITUENT_FEATURE_NAMES),
        "event_hadron_feature_names": list(EVENT_HADRON_FEATURE_NAMES),
        "jet_mean": jet_mean.tolist(),
        "jet_std": jet_std.tolist(),
        "constituent_mean": constituent_mean.tolist(),
        "constituent_std": constituent_std.tolist(),
        "event_hadron_mean": event_hadron_mean.tolist(),
        "event_hadron_std": event_hadron_std.tolist(),
        "constituent_vocab": {str(key): int(value) for key, value in constituent_vocab.items()},
        "event_hadron_vocab": {str(key): int(value) for key, value in event_hadron_vocab.items()},
    }


def apply_preprocessing_bundle(
    loaded_dataset: LoadedPredictionDataset | LoadedJetDataset,
    preprocessing_bundle: dict[str, object],
) -> dict[str, object]:
    """Normalize numeric features and encode PDG sequences using one saved bundle."""
    jet_mean = np.asarray(preprocessing_bundle["jet_mean"], dtype=np.float32)
    jet_std = np.asarray(preprocessing_bundle["jet_std"], dtype=np.float32)
    constituent_mean = np.asarray(preprocessing_bundle["constituent_mean"], dtype=np.float32)
    constituent_std = np.asarray(preprocessing_bundle["constituent_std"], dtype=np.float32)
    event_hadron_mean = np.asarray(preprocessing_bundle["event_hadron_mean"], dtype=np.float32)
    event_hadron_std = np.asarray(preprocessing_bundle["event_hadron_std"], dtype=np.float32)
    constituent_vocab = {int(key): int(value) for key, value in dict(preprocessing_bundle["constituent_vocab"]).items()}
    event_hadron_vocab = {int(key): int(value) for key, value in dict(preprocessing_bundle["event_hadron_vocab"]).items()}

    def encode_sequence(sequence: np.ndarray, vocab: dict[int, int]) -> list[int]:
        return [int(vocab.get(int(value), 0)) for value in sequence.tolist()]

    return {
        "jet_features": ((loaded_dataset.jet_features - jet_mean) / jet_std).astype(np.float32, copy=False),
        "constituent_features": [
            ((sequence - constituent_mean) / constituent_std).astype(np.float32, copy=False)
            if len(sequence)
            else sequence
            for sequence in loaded_dataset.constituent_features
        ],
        "constituent_pdg": [encode_sequence(sequence, constituent_vocab) for sequence in loaded_dataset.constituent_pdg],
        "event_hadron_features": [
            ((sequence - event_hadron_mean) / event_hadron_std).astype(np.float32, copy=False)
            if len(sequence)
            else sequence
            for sequence in loaded_dataset.event_hadron_features
        ],
        "event_hadron_pdg": [encode_sequence(sequence, event_hadron_vocab) for sequence in loaded_dataset.event_hadron_pdg],
    }
