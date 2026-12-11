#!/usr/bin/env python3
"""Shared helpers for the jet-parton set-transformer training pipeline."""

from __future__ import annotations

import math
import random
import re
from collections import defaultdict
from pathlib import Path

from uproot.source.file import MemmapSource

from luminosity_config import DEFAULT_BEAM_CONFIG, DEFAULT_PROJECTED_LUMINOSITY_FB, get_generated_luminosity_fb


TRAIN_SPLIT = "train"
VAL_SPLIT = "val"
TEST_SPLIT = "test"
SPLIT_NAMES = (TRAIN_SPLIT, VAL_SPLIT, TEST_SPLIT)
DEFAULT_SPLIT_RATIOS = (0.70, 0.15, 0.15)
DEFAULT_Q2_VALUES = (1, 10, 100, 1000)
TRAINING_FILE_PATTERN = re.compile(r"q2_(\d+)_training\.root$")
DOWNLOAD_COVERAGE_HIST_NAME = "downloadCoverageFraction"
UPROOT_READ_OPTIONS = {"handler": MemmapSource, "use_threads": False}


def parse_min_q2_from_path(path: str | Path) -> int:
    """Extract the Q2 lower bound from one training filename."""
    match = TRAINING_FILE_PATTERN.search(Path(path).name)
    if not match:
        raise ValueError(f"unable to infer min_q2 from training filename: {path}")
    return int(match.group(1))


def discover_training_files(workdir: str | Path) -> dict[int, str]:
    """Discover the standard training ROOT files under one work directory."""
    workdir_path = Path(workdir)
    resolved: dict[int, str] = {}
    for path in sorted(workdir_path.glob("q2_*_training.root")):
        min_q2 = parse_min_q2_from_path(path)
        resolved[min_q2] = str(path)
    return resolved


def resolve_training_files(
    workdir: str | Path,
    explicit_inputs: list[str] | None = None,
    only_q2_values: list[int] | None = None,
) -> dict[int, str]:
    """Resolve the training files to use, optionally filtering to selected Q2 bins."""
    if explicit_inputs:
        resolved = {parse_min_q2_from_path(path): str(Path(path)) for path in explicit_inputs}
    else:
        resolved = discover_training_files(workdir)
    if not resolved:
        raise FileNotFoundError(f"no q2_*_training.root files found under {workdir}")

    if only_q2_values:
        requested = sorted(set(int(value) for value in only_q2_values))
        missing = [value for value in requested if value not in resolved]
        if missing:
            missing_text = ", ".join(str(value) for value in missing)
            raise FileNotFoundError(f"missing training ROOT files for min_q2 values: {missing_text}")
        return {value: resolved[value] for value in requested}

    return {value: resolved[value] for value in sorted(resolved)}


def read_training_download_coverage_fraction(path: str) -> float:
    """Read the persisted download-coverage metadata from one training ROOT file."""
    import uproot

    with uproot.open(path, **UPROOT_READ_OPTIONS) as root_file:
        hist = root_file.get(DOWNLOAD_COVERAGE_HIST_NAME)
        if hist is None:
            return 1.0
        values, _ = hist.to_numpy()
        coverage_fraction = float(values[0])
        if coverage_fraction <= 0.0 or coverage_fraction > 1.0:
            raise ValueError(f"invalid download coverage fraction in {path}: {coverage_fraction}")
        return coverage_fraction


def build_q2_sample_weight(
    min_q2: int,
    training_file: str,
    projected_lumi_fb: float = DEFAULT_PROJECTED_LUMINOSITY_FB,
    beam_config: str = DEFAULT_BEAM_CONFIG,
) -> float:
    """Return the analysis-normalized weight assigned to all jets from one Q2 sample."""
    generated_lumi_fb = get_generated_luminosity_fb(min_q2, beam_config=beam_config)
    coverage_fraction = read_training_download_coverage_fraction(training_file)
    effective_generated_lumi = generated_lumi_fb * coverage_fraction
    if effective_generated_lumi <= 0.0:
        raise ValueError(
            f"non-positive effective generated luminosity for min_q2={min_q2}: "
            f"generated={generated_lumi_fb}, coverage={coverage_fraction}"
        )
    return projected_lumi_fb / effective_generated_lumi


def stratified_split_indices(
    labels: list[int],
    q2_values: list[int],
    seed: int,
    split_ratios: tuple[float, float, float] = DEFAULT_SPLIT_RATIOS,
) -> dict[str, list[int]]:
    """Build an approximate label-and-Q2 stratified train/val/test split."""
    train_ratio, val_ratio, test_ratio = split_ratios
    if not math.isclose(train_ratio + val_ratio + test_ratio, 1.0, rel_tol=0.0, abs_tol=1.0e-9):
        raise ValueError(f"split ratios must sum to 1.0, got {split_ratios}")
    if len(labels) != len(q2_values):
        raise ValueError("labels and q2_values must have the same length")

    groups: dict[tuple[int, int], list[int]] = defaultdict(list)
    for index, label in enumerate(labels):
        groups[(int(label), int(q2_values[index]))].append(index)

    rng = random.Random(seed)
    split_indices = {TRAIN_SPLIT: [], VAL_SPLIT: [], TEST_SPLIT: []}
    for group_indices in groups.values():
        shuffled = list(group_indices)
        rng.shuffle(shuffled)
        group_count = len(shuffled)
        for offset, sample_index in enumerate(shuffled):
            position = (offset + 0.5) / group_count
            if position < train_ratio:
                split_indices[TRAIN_SPLIT].append(sample_index)
            elif position < train_ratio + val_ratio:
                split_indices[VAL_SPLIT].append(sample_index)
            else:
                split_indices[TEST_SPLIT].append(sample_index)

    for split_name in SPLIT_NAMES:
        split_indices[split_name].sort()
    return split_indices


def summarize_split_counts(split_indices: dict[str, list[int]]) -> dict[str, int]:
    """Return the number of samples in each split."""
    return {split_name: len(split_indices[split_name]) for split_name in SPLIT_NAMES}


def summarize_label_counts(labels: list[int], indices: list[int]) -> dict[int, int]:
    """Count labels inside one subset of indices."""
    counts: dict[int, int] = defaultdict(int)
    for index in indices:
        counts[int(labels[index])] += 1
    return dict(sorted(counts.items()))
