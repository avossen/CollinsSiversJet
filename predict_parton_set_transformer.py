#!/usr/bin/env python3
"""Run fresh-data inference with a trained set-transformer parton classifier."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from parton_classifier_common import resolve_training_files
from parton_classifier_data import (
    CONSTITUENT_FEATURE_NAMES,
    EVENT_HADRON_FEATURE_NAMES,
    apply_preprocessing_bundle,
    load_prediction_dataset,
)
from parton_classifier_model import JetPartonSetTransformer, ModelConfig


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for prediction."""
    parser = argparse.ArgumentParser(
        description="Preprocess fresh training-tree ROOT files and predict initiating parton PDG values."
    )
    parser.add_argument("--checkpoint", required=True, help="Path to best_model.pt.")
    parser.add_argument(
        "--workdir",
        default=".",
        help="Directory containing q2_*_training.root files when --training-input is not provided.",
    )
    parser.add_argument(
        "--training-input",
        action="append",
        default=None,
        help="Explicit q2_*_training.root input. Repeat to override discovery.",
    )
    parser.add_argument(
        "--only-q2",
        dest="only_q2_values",
        action="append",
        type=int,
        default=None,
        help="Restrict prediction to one or more min_q2 samples.",
    )
    parser.add_argument("--output", required=True, help="CSV file where predictions will be written.")
    parser.add_argument("--batch-size", type=int, default=256, help="Inference batch size.")
    parser.add_argument("--max-jets-per-q2", type=int, default=None, help="Optional per-file cap for prediction jobs.")
    parser.add_argument("--max-constituents-per-jet", type=int, default=None, help="Optional cap on constituents per jet.")
    parser.add_argument("--max-event-hadrons-per-jet", type=int, default=None, help="Optional cap on event hadrons per jet.")
    parser.add_argument("--device", default="auto", help="Inference device: auto, cpu, or cuda.")
    return parser.parse_args()


def load_preprocessing_bundle(checkpoint: dict[str, object], checkpoint_path: Path) -> dict[str, object]:
    """Load the preprocessing bundle from the checkpoint or sibling JSON file."""
    preprocessing = checkpoint.get("preprocessing")
    if preprocessing is not None:
        return dict(preprocessing)
    preprocessing_path = checkpoint_path.with_name("preprocessing.json")
    if not preprocessing_path.exists():
        raise FileNotFoundError(
            "No preprocessing bundle found in the checkpoint or alongside it as preprocessing.json"
        )
    return json.loads(preprocessing_path.read_text(encoding="utf-8"))


def build_batch(
    prepared_dataset: dict[str, object],
    start: int,
    stop: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Convert one slice of the prepared dataset into model-ready tensors."""
    jet_features = torch.from_numpy(
        np.asarray(prepared_dataset["jet_features"][start:stop], dtype=np.float32)
    ).to(device)

    constituent_sequences = prepared_dataset["constituent_features"][start:stop]
    constituent_pdg_sequences = prepared_dataset["constituent_pdg"][start:stop]
    event_sequences = prepared_dataset["event_hadron_features"][start:stop]
    event_pdg_sequences = prepared_dataset["event_hadron_pdg"][start:stop]

    def pad_numeric_sequences(sequences: list[np.ndarray], feature_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = len(sequences)
        max_length = max(max(len(sequence), 1) for sequence in sequences)
        padded = torch.zeros((batch_size, max_length, feature_dim), dtype=torch.float32, device=device)
        mask = torch.zeros((batch_size, max_length), dtype=torch.bool, device=device)
        for row_index, sequence in enumerate(sequences):
            if len(sequence) == 0:
                mask[row_index, 0] = True
                continue
            sequence_tensor = torch.from_numpy(np.asarray(sequence, dtype=np.float32)).to(device)
            padded[row_index, : len(sequence)] = sequence_tensor
            mask[row_index, : len(sequence)] = True
        return padded, mask

    def pad_integer_sequences(sequences: list[list[int]]) -> torch.Tensor:
        batch_size = len(sequences)
        max_length = max(max(len(sequence), 1) for sequence in sequences)
        padded = torch.zeros((batch_size, max_length), dtype=torch.long, device=device)
        for row_index, sequence in enumerate(sequences):
            if not sequence:
                continue
            padded[row_index, : len(sequence)] = torch.tensor(sequence, dtype=torch.long, device=device)
        return padded

    constituent_features, constituent_mask = pad_numeric_sequences(
        constituent_sequences,
        len(CONSTITUENT_FEATURE_NAMES),
    )
    constituent_pdg = pad_integer_sequences(constituent_pdg_sequences)
    event_hadron_features, event_hadron_mask = pad_numeric_sequences(
        event_sequences,
        len(EVENT_HADRON_FEATURE_NAMES),
    )
    event_hadron_pdg = pad_integer_sequences(event_pdg_sequences)

    return {
        "jet_features": jet_features,
        "constituent_features": constituent_features,
        "constituent_mask": constituent_mask,
        "constituent_pdg": constituent_pdg,
        "event_hadron_features": event_hadron_features,
        "event_hadron_mask": event_hadron_mask,
        "event_hadron_pdg": event_hadron_pdg,
    }


def main() -> int:
    """Load the checkpoint, preprocess fresh data, and write predictions."""
    args = parse_args()
    checkpoint_path = Path(args.checkpoint)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    preprocessing_bundle = load_preprocessing_bundle(checkpoint, checkpoint_path)

    config = ModelConfig(**checkpoint["model_config"])
    model = JetPartonSetTransformer(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    if args.device == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device_name = args.device
    device = torch.device(device_name)
    model.to(device)
    model.eval()

    training_files = resolve_training_files(
        workdir=args.workdir,
        explicit_inputs=args.training_input,
        only_q2_values=args.only_q2_values,
    )
    loaded_dataset = load_prediction_dataset(
        training_files=training_files,
        max_jets_per_q2=args.max_jets_per_q2,
        max_constituents_per_jet=args.max_constituents_per_jet,
        max_event_hadrons_per_jet=args.max_event_hadrons_per_jet,
        include_labels=True,
    )
    prepared_dataset = apply_preprocessing_bundle(loaded_dataset, preprocessing_bundle)

    index_to_label = {int(key): int(value) for key, value in dict(checkpoint["index_to_label"]).items()}
    label_indices = sorted(index_to_label)
    probability_columns = [f"prob_pdg_{index_to_label[index]}" for index in label_indices]

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        header = [
            "source_file",
            "event_id",
            "jet_id",
            "min_q2",
            "predicted_class_index",
            "predicted_pdg",
            "predicted_probability",
        ]
        if loaded_dataset.labels is not None:
            header.append("truth_pdg")
        header.extend(probability_columns)
        writer.writerow(header)

        with torch.no_grad():
            for start in range(0, len(loaded_dataset.source_keys), args.batch_size):
                stop = min(start + args.batch_size, len(loaded_dataset.source_keys))
                batch = build_batch(prepared_dataset, start, stop, device)
                logits = model(batch)
                probabilities = torch.softmax(logits, dim=1).cpu().numpy()
                predicted_indices = probabilities.argmax(axis=1)

                for row_offset, predicted_index in enumerate(predicted_indices):
                    source_index = start + row_offset
                    event_id, jet_id = loaded_dataset.source_keys[source_index].split(":", maxsplit=1)
                    row = [
                        loaded_dataset.source_files[source_index],
                        int(event_id),
                        int(jet_id),
                        int(loaded_dataset.q2_values[source_index]),
                        int(predicted_index),
                        index_to_label[int(predicted_index)],
                        float(probabilities[row_offset, predicted_index]),
                    ]
                    if loaded_dataset.labels is not None:
                        row.append(int(loaded_dataset.labels[source_index]))
                    row.extend(float(probabilities[row_offset, index]) for index in label_indices)
                    writer.writerow(row)

    print(f"wrote {len(loaded_dataset.source_keys)} predictions to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
