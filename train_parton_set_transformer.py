#!/usr/bin/env python3
"""Train, validate, and test a set-transformer classifier for jet parton labels."""

from __future__ import annotations

import argparse
import importlib
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from luminosity_config import DEFAULT_BEAM_CONFIG, DEFAULT_PROJECTED_LUMINOSITY_FB
from parton_classifier_common import (
    DEFAULT_SPLIT_RATIOS,
    resolve_training_files,
    stratified_split_indices,
    summarize_label_counts,
    summarize_split_counts,
)


def import_training_dependencies():
    """Import the optional ML dependencies and fail with one concise message."""
    try:
        np = importlib.import_module("numpy")
        torch = importlib.import_module("torch")
        dataset_module = importlib.import_module("parton_classifier_data")
        model_module = importlib.import_module("parton_classifier_model")
        from torch.utils.data import DataLoader, Dataset
    except ModuleNotFoundError as exc:
        missing_name = exc.name or "unknown"
        raise SystemExit(
            "Missing training dependency "
            f"'{missing_name}'. Install numpy, awkward, uproot, torch, and tensorboard in the training environment."
        ) from exc
    SummaryWriter = resolve_summary_writer()
    return np, torch, dataset_module, model_module, DataLoader, Dataset, SummaryWriter


def resolve_summary_writer():
    """Return a TensorBoard-compatible summary writer class."""
    try:
        from torch.utils.tensorboard import SummaryWriter

        return SummaryWriter
    except Exception:
        from tensorboard.compat.proto import event_pb2, summary_pb2
        from tensorboard.summary.writer.event_file_writer import EventFileWriter

        class MinimalSummaryWriter:
            """Small scalar-only TensorBoard writer backed by tensorboard directly."""

            def __init__(self, log_dir: str) -> None:
                self._writer = EventFileWriter(log_dir)

            def add_scalar(self, tag: str, scalar_value: float, global_step: int) -> None:
                summary = summary_pb2.Summary(
                    value=[summary_pb2.Summary.Value(tag=tag, simple_value=float(scalar_value))]
                )
                event = event_pb2.Event(
                    wall_time=datetime.now().timestamp(),
                    step=int(global_step),
                    summary=summary,
                )
                self._writer.add_event(event)

            def flush(self) -> None:
                self._writer.flush()

            def close(self) -> None:
                self._writer.close()

        return MinimalSummaryWriter


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the classifier training pipeline."""
    parser = argparse.ArgumentParser(
        description="Train a three-branch set-transformer model to predict initiating_parton_pdg."
    )
    parser.add_argument(
        "--workdir",
        default=".",
        help="Directory containing q2_*_training.root files when --training-input is not provided.",
    )
    parser.add_argument(
        "--training-input",
        action="append",
        default=None,
        help="Explicit q2_*_training.root file. Repeat to override auto-discovery.",
    )
    parser.add_argument(
        "--only-q2",
        dest="only_q2_values",
        action="append",
        type=int,
        default=None,
        help="Restrict training to the selected min_q2 sample. Repeat to use multiple samples.",
    )
    parser.add_argument("--output-dir", default="parton_classifier_runs", help="Directory where run outputs will be written.")
    parser.add_argument("--run-name", default=None, help="Optional name for the run directory. Defaults to a timestamp.")
    parser.add_argument("--epochs", type=int, default=40, help="Maximum number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=128, help="Mini-batch size.")
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=1,
        help="Number of micro-batches to accumulate before each optimizer step.",
    )
    parser.add_argument("--learning-rate", type=float, default=1.0e-3, help="Adam learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1.0e-4, help="Adam weight decay.")
    parser.add_argument("--early-stopping-patience", type=int, default=8, help="Stop after this many epochs without val-loss improvement.")
    parser.add_argument("--num-workers", type=int, default=0, help="PyTorch DataLoader worker count.")
    parser.add_argument("--seed", type=int, default=1337, help="Random seed for limits, splitting, and training.")
    parser.add_argument("--model-dim", type=int, default=128, help="Hidden width used in each branch.")
    parser.add_argument("--num-heads", type=int, default=4, help="Attention heads per set-transformer block.")
    parser.add_argument("--num-sab-layers", type=int, default=2, help="Self-attention blocks per branch.")
    parser.add_argument("--dropout", type=float, default=0.1, help="Dropout rate used throughout the model.")
    parser.add_argument("--pdg-embedding-dim", type=int, default=16, help="Embedding width for constituent and event-hadron PDG codes.")
    parser.add_argument(
        "--projected-lumi-fb",
        type=float,
        default=DEFAULT_PROJECTED_LUMINOSITY_FB,
        help="Projected luminosity in fb^-1 used to build the per-Q2 sample weights.",
    )
    parser.add_argument(
        "--beam-config",
        default=DEFAULT_BEAM_CONFIG,
        help="Generated-luminosity table key used for Q2 sample weights.",
    )
    parser.add_argument("--max-jets-per-q2", type=int, default=None, help="Optional cap on matched jets loaded from each q2_*_training.root file.")
    parser.add_argument("--max-constituents-per-jet", type=int, default=None, help="Optional cap on constituents kept per jet.")
    parser.add_argument("--max-event-hadrons-per-jet", type=int, default=None, help="Optional cap on event hadrons kept per jet.")
    parser.add_argument("--device", default="auto", help="Training device: auto, cpu, or cuda.")
    args = parser.parse_args()
    if args.epochs <= 0:
        raise ValueError("--epochs must be positive")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    if args.gradient_accumulation_steps <= 0:
        raise ValueError("--gradient-accumulation-steps must be positive")
    return args


def make_run_name(args: argparse.Namespace) -> str:
    """Build a stable default run name when none is provided."""
    if args.run_name:
        return args.run_name
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    q2_suffix = "all" if not args.only_q2_values else "-".join(str(value) for value in sorted(set(args.only_q2_values)))
    return f"set_transformer_q2_{q2_suffix}_{timestamp}"


def build_label_mapping(np_module, labels):
    """Return stable PDG label <-> class-index mappings."""
    unique_labels = sorted(int(value) for value in np_module.unique(labels).tolist())
    return (
        {label: index for index, label in enumerate(unique_labels)},
        {index: label for index, label in enumerate(unique_labels)},
    )


def encode_pdg_sequence(vocab: dict[int, int], sequence) -> list[int]:
    """Map one integer PDG sequence onto a training vocabulary with zero as UNK."""
    return [int(vocab.get(int(value), 0)) for value in sequence]


def encode_labels(label_to_index: dict[int, int], labels) -> list[int]:
    """Convert raw PDG targets into contiguous class indices."""
    return [int(label_to_index[int(label)]) for label in labels]


def normalize_numeric_array(array, mean, std):
    """Apply zero-safe standardization to one dense numeric array."""
    return ((array - mean) / std).astype(array.dtype, copy=False)


def normalize_sequence_list(sequences, mean, std):
    """Apply the same normalization to every sequence in one ragged list."""
    return [normalize_numeric_array(sequence, mean, std) if len(sequence) else sequence for sequence in sequences]


def build_weighted_confusion_matrix(np_module, targets, predictions, weights, num_classes: int):
    """Accumulate a weighted confusion matrix for one set of predictions."""
    confusion = np_module.zeros((num_classes, num_classes), dtype=np_module.float64)
    np_module.add.at(
        confusion,
        (
            np_module.asarray(targets, dtype=np_module.int64),
            np_module.asarray(predictions, dtype=np_module.int64),
        ),
        np_module.asarray(weights, dtype=np_module.float64),
    )
    return confusion


def weighted_macro_f1_from_confusion(np_module, confusion) -> float:
    """Compute the sample-weighted macro F1 score from a confusion matrix."""
    f1_scores = []
    for class_index in range(confusion.shape[0]):
        true_positive = confusion[class_index, class_index]
        predicted_positive = confusion[:, class_index].sum()
        actual_positive = confusion[class_index, :].sum()
        if actual_positive <= 0.0:
            continue
        if predicted_positive <= 0.0:
            f1_scores.append(0.0)
            continue
        precision = true_positive / predicted_positive
        recall = true_positive / actual_positive
        if precision + recall <= 0.0:
            f1_scores.append(0.0)
            continue
        f1_scores.append((2.0 * precision * recall) / (precision + recall))
    if not f1_scores:
        return 0.0
    return float(np_module.mean(np_module.asarray(f1_scores, dtype=np_module.float64)))


def weighted_accuracy_from_confusion(np_module, confusion) -> float:
    """Compute sample-weighted accuracy from a confusion matrix."""
    total_weight = float(confusion.sum(dtype=np_module.float64))
    if total_weight <= 0.0:
        return 0.0
    correct = float(np_module.trace(confusion, dtype=np_module.float64))
    return float(correct / total_weight)


def build_dataset_class(torch, Dataset):  # noqa: N803
    """Create the PyTorch Dataset class after optional imports succeed."""

    class JetSplitDataset(Dataset):
        """Lazy split view that shares one loaded dataset across train/val/test."""

        def __init__(
            self,
            indices,
            loaded_dataset,
            jet_stats,
            constituent_stats,
            event_hadron_stats,
            constituent_vocab,
            event_hadron_vocab,
            label_to_index,
        ) -> None:
            self.indices = tuple(int(index) for index in indices)
            self.loaded_dataset = loaded_dataset
            self.jet_stats = jet_stats
            self.constituent_stats = constituent_stats
            self.event_hadron_stats = event_hadron_stats
            self.constituent_vocab = constituent_vocab
            self.event_hadron_vocab = event_hadron_vocab
            self.label_to_index = label_to_index

        def __len__(self) -> int:
            return len(self.indices)

        def __getitem__(self, item_index: int):
            source_index = self.indices[item_index]
            return {
                "jet_features": normalize_numeric_array(
                    self.loaded_dataset.jet_features[source_index],
                    self.jet_stats[0],
                    self.jet_stats[1],
                ),
                "constituent_features": normalize_numeric_array(
                    self.loaded_dataset.constituent_features[source_index],
                    self.constituent_stats[0],
                    self.constituent_stats[1],
                )
                if len(self.loaded_dataset.constituent_features[source_index])
                else self.loaded_dataset.constituent_features[source_index],
                "constituent_pdg": encode_pdg_sequence(
                    self.constituent_vocab,
                    self.loaded_dataset.constituent_pdg[source_index],
                ),
                "event_hadron_features": normalize_numeric_array(
                    self.loaded_dataset.event_hadron_features[source_index],
                    self.event_hadron_stats[0],
                    self.event_hadron_stats[1],
                )
                if len(self.loaded_dataset.event_hadron_features[source_index])
                else self.loaded_dataset.event_hadron_features[source_index],
                "event_hadron_pdg": encode_pdg_sequence(
                    self.event_hadron_vocab,
                    self.loaded_dataset.event_hadron_pdg[source_index],
                ),
                "target": int(self.label_to_index[int(self.loaded_dataset.labels[source_index])]),
                "weight": float(self.loaded_dataset.sample_weights[source_index]),
            }

    return JetSplitDataset


def build_collate_fn(torch, np_module, constituent_dim: int, event_hadron_dim: int):
    """Create the batch collation function with padding and masks."""

    def _pad_numeric_sequences(sequences, feature_dim: int):
        batch_size = len(sequences)
        max_length = max(max(len(sequence), 1) for sequence in sequences)
        padded = torch.zeros((batch_size, max_length, feature_dim), dtype=torch.float32)
        mask = torch.zeros((batch_size, max_length), dtype=torch.bool)
        for row_index, sequence in enumerate(sequences):
            if len(sequence) == 0:
                mask[row_index, 0] = True
                continue
            tensor = torch.from_numpy(np_module.asarray(sequence, dtype=np_module.float32))
            padded[row_index, : len(sequence)] = tensor
            mask[row_index, : len(sequence)] = True
        return padded, mask

    def _pad_integer_sequences(sequences):
        batch_size = len(sequences)
        max_length = max(max(len(sequence), 1) for sequence in sequences)
        padded = torch.zeros((batch_size, max_length), dtype=torch.long)
        for row_index, sequence in enumerate(sequences):
            if len(sequence) == 0:
                continue
            padded[row_index, : len(sequence)] = torch.tensor(sequence, dtype=torch.long)
        return padded

    def collate_fn(batch):
        jet_features = torch.from_numpy(
            np_module.asarray([sample["jet_features"] for sample in batch], dtype=np_module.float32)
        )
        constituent_features, constituent_mask = _pad_numeric_sequences(
            [sample["constituent_features"] for sample in batch],
            constituent_dim,
        )
        constituent_pdg = _pad_integer_sequences([sample["constituent_pdg"] for sample in batch])
        event_hadron_features, event_hadron_mask = _pad_numeric_sequences(
            [sample["event_hadron_features"] for sample in batch],
            event_hadron_dim,
        )
        event_hadron_pdg = _pad_integer_sequences([sample["event_hadron_pdg"] for sample in batch])
        targets = torch.tensor([sample["target"] for sample in batch], dtype=torch.long)
        weights = torch.tensor([sample["weight"] for sample in batch], dtype=torch.float32)
        return {
            "jet_features": jet_features,
            "constituent_features": constituent_features,
            "constituent_mask": constituent_mask,
            "constituent_pdg": constituent_pdg,
            "event_hadron_features": event_hadron_features,
            "event_hadron_mask": event_hadron_mask,
            "event_hadron_pdg": event_hadron_pdg,
            "targets": targets,
            "weights": weights,
        }

    return collate_fn


def move_batch_to_device(batch, device):
    """Move one batch dict onto the requested device."""
    return {name: value.to(device) for name, value in batch.items()}


def flush_accumulated_gradients(model, optimizer, accumulated_weight: float) -> None:
    """Scale accumulated gradients to the weighted-average loss before stepping."""
    scale = max(float(accumulated_weight), 1.0e-12)
    for parameter in model.parameters():
        if parameter.grad is not None:
            parameter.grad.div_(scale)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)


def run_epoch(
    torch,
    np_module,
    model,
    dataloader,
    optimizer,
    device,
    training: bool,
    gradient_accumulation_steps: int = 1,
):
    """Run one full pass over a split and aggregate weighted metrics."""
    loss_function = torch.nn.CrossEntropyLoss(reduction="none")
    total_weight = 0.0
    weighted_loss_sum = 0.0
    confusion = np_module.zeros((model.classifier[-1].out_features, model.classifier[-1].out_features), dtype=np_module.float64)
    accumulated_weight = 0.0
    accumulated_microbatches = 0

    if training:
        model.train()
        optimizer.zero_grad(set_to_none=True)
    else:
        model.eval()

    for batch in dataloader:
        batch = move_batch_to_device(batch, device)
        with torch.set_grad_enabled(training):
            logits = model(batch)
            per_sample_loss = loss_function(logits, batch["targets"])
            batch_weight_sum = batch["weights"].sum().clamp_min(1.0e-12)
            weighted_batch_loss_sum = (per_sample_loss * batch["weights"]).sum()
            if training:
                weighted_batch_loss_sum.backward()
                accumulated_weight += float(batch_weight_sum.detach().item())
                accumulated_microbatches += 1
                if accumulated_microbatches >= gradient_accumulation_steps:
                    flush_accumulated_gradients(model, optimizer, accumulated_weight)
                    accumulated_weight = 0.0
                    accumulated_microbatches = 0
        predictions = torch.argmax(logits, dim=1)
        targets_cpu = batch["targets"].detach().cpu().numpy()
        predictions_cpu = predictions.detach().cpu().numpy()
        weights_cpu = batch["weights"].detach().cpu().numpy()
        losses_cpu = per_sample_loss.detach().cpu().numpy()
        weighted_loss_sum += float((losses_cpu * weights_cpu).sum())
        total_weight += float(weights_cpu.sum())
        confusion += build_weighted_confusion_matrix(
            np_module,
            targets=targets_cpu,
            predictions=predictions_cpu,
            weights=weights_cpu,
            num_classes=confusion.shape[0],
        )

    if training and accumulated_microbatches > 0:
        flush_accumulated_gradients(model, optimizer, accumulated_weight)

    return {
        "loss": weighted_loss_sum / max(total_weight, 1.0e-12),
        "accuracy": weighted_accuracy_from_confusion(np_module, confusion),
        "macro_f1": weighted_macro_f1_from_confusion(np_module, confusion),
    }


def set_random_seed(torch, seed: int) -> None:
    """Set the PyTorch random seed for deterministic initialization."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> int:
    """Train the model, track validation performance, and evaluate on the held-out test split."""
    args = parse_args()
    np, torch, dataset_module, model_module, DataLoader, Dataset, SummaryWriter = import_training_dependencies()
    set_random_seed(torch, args.seed)

    training_files = resolve_training_files(
        workdir=args.workdir,
        explicit_inputs=args.training_input,
        only_q2_values=args.only_q2_values,
    )
    loaded_dataset = dataset_module.load_training_dataset(
        training_files=training_files,
        projected_lumi_fb=args.projected_lumi_fb,
        beam_config=args.beam_config,
        max_jets_per_q2=args.max_jets_per_q2,
        max_constituents_per_jet=args.max_constituents_per_jet,
        max_event_hadrons_per_jet=args.max_event_hadrons_per_jet,
        seed=args.seed,
    )

    split_indices = stratified_split_indices(
        labels=loaded_dataset.labels.tolist(),
        q2_values=loaded_dataset.q2_values.tolist(),
        seed=args.seed,
        split_ratios=DEFAULT_SPLIT_RATIOS,
    )
    split_counts = summarize_split_counts(split_indices)
    if 0 in split_counts.values():
        raise ValueError(
            "one of the train/val/test splits is empty after applying the requested limits; "
            "increase --max-jets-per-q2 or use more q2 files"
        )

    train_indices = split_indices["train"]
    label_to_index, index_to_label = build_label_mapping(np, loaded_dataset.labels)
    preprocessing_bundle = dataset_module.build_preprocessing_bundle(loaded_dataset, train_indices)
    jet_stats = (
        np.asarray(preprocessing_bundle["jet_mean"], dtype=np.float32),
        np.asarray(preprocessing_bundle["jet_std"], dtype=np.float32),
    )
    constituent_stats = (
        np.asarray(preprocessing_bundle["constituent_mean"], dtype=np.float32),
        np.asarray(preprocessing_bundle["constituent_std"], dtype=np.float32),
    )
    event_hadron_stats = (
        np.asarray(preprocessing_bundle["event_hadron_mean"], dtype=np.float32),
        np.asarray(preprocessing_bundle["event_hadron_std"], dtype=np.float32),
    )
    constituent_vocab = {
        int(key): int(value) for key, value in dict(preprocessing_bundle["constituent_vocab"]).items()
    }
    event_hadron_vocab = {
        int(key): int(value) for key, value in dict(preprocessing_bundle["event_hadron_vocab"]).items()
    }

    JetSplitDataset = build_dataset_class(torch, Dataset)
    collate_fn = build_collate_fn(
        torch,
        np,
        constituent_dim=len(dataset_module.CONSTITUENT_FEATURE_NAMES),
        event_hadron_dim=len(dataset_module.EVENT_HADRON_FEATURE_NAMES),
    )
    datasets = {
        split_name: JetSplitDataset(
            indices=indices,
            loaded_dataset=loaded_dataset,
            jet_stats=jet_stats,
            constituent_stats=constituent_stats,
            event_hadron_stats=event_hadron_stats,
            constituent_vocab=constituent_vocab,
            event_hadron_vocab=event_hadron_vocab,
            label_to_index=label_to_index,
        )
        for split_name, indices in split_indices.items()
    }
    dataloaders = {
        "train": DataLoader(
            datasets["train"],
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            collate_fn=collate_fn,
        ),
        "val": DataLoader(
            datasets["val"],
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=collate_fn,
        ),
        "test": DataLoader(
            datasets["test"],
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=collate_fn,
        ),
    }

    model_config = model_module.ModelConfig(
        jet_feature_dim=loaded_dataset.jet_features.shape[1],
        constituent_feature_dim=len(dataset_module.CONSTITUENT_FEATURE_NAMES),
        event_hadron_feature_dim=len(dataset_module.EVENT_HADRON_FEATURE_NAMES),
        constituent_vocab_size=len(constituent_vocab) + 1,
        event_hadron_vocab_size=len(event_hadron_vocab) + 1,
        num_classes=len(label_to_index),
        model_dim=args.model_dim,
        num_heads=args.num_heads,
        num_sab_layers=args.num_sab_layers,
        pdg_embedding_dim=args.pdg_embedding_dim,
        dropout=args.dropout,
    )
    model = model_module.JetPartonSetTransformer(model_config)
    if args.device == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device_name = args.device
    device = torch.device(device_name)
    model.to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2,
    )

    run_dir = Path(args.output_dir) / make_run_name(args)
    run_dir.mkdir(parents=True, exist_ok=True)
    tensorboard_dir = run_dir / "tensorboard"
    writer = SummaryWriter(log_dir=str(tensorboard_dir))
    checkpoint_path = run_dir / "best_model.pt"
    metadata_path = run_dir / "run_metadata.json"
    metrics_path = run_dir / "metrics.json"
    preprocessing_path = run_dir / "preprocessing.json"

    metadata = {
        "training_files": training_files,
        "projected_lumi_fb": args.projected_lumi_fb,
        "beam_config": args.beam_config,
        "limits": {
            "max_jets_per_q2": args.max_jets_per_q2,
            "max_constituents_per_jet": args.max_constituents_per_jet,
            "max_event_hadrons_per_jet": args.max_event_hadrons_per_jet,
        },
        "split_counts": split_counts,
        "split_label_counts": {
            split_name: summarize_label_counts(loaded_dataset.labels.tolist(), indices)
            for split_name, indices in split_indices.items()
        },
        "dropped_unmatched_jets": loaded_dataset.dropped_unmatched_jets,
        "label_to_index": label_to_index,
        "index_to_label": index_to_label,
        "jet_feature_names": dataset_module.JET_FEATURE_NAMES,
        "constituent_feature_names": dataset_module.CONSTITUENT_FEATURE_NAMES,
        "event_hadron_feature_names": dataset_module.EVENT_HADRON_FEATURE_NAMES,
        "model_config": asdict(model_config),
        "seed": args.seed,
        "device": device_name,
        "batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "effective_batch_size": args.batch_size * args.gradient_accumulation_steps,
        "preprocessing_file": str(preprocessing_path),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    preprocessing_path.write_text(json.dumps(preprocessing_bundle, indent=2, sort_keys=True), encoding="utf-8")

    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    train_history = []
    val_history = []

    try:
        for epoch in range(1, args.epochs + 1):
            train_metrics = run_epoch(
                torch,
                np,
                model,
                dataloaders["train"],
                optimizer,
                device,
                training=True,
                gradient_accumulation_steps=args.gradient_accumulation_steps,
            )
            val_metrics = run_epoch(torch, np, model, dataloaders["val"], optimizer, device, training=False)
            scheduler.step(val_metrics["loss"])
            train_history.append(train_metrics)
            val_history.append(val_metrics)

            writer.add_scalar("loss/train", train_metrics["loss"], epoch)
            writer.add_scalar("loss/val", val_metrics["loss"], epoch)
            writer.add_scalar("lr", optimizer.param_groups[0]["lr"], epoch)
            writer.add_scalar("metrics/train_accuracy", train_metrics["accuracy"], epoch)
            writer.add_scalar("metrics/val_accuracy", val_metrics["accuracy"], epoch)
            writer.add_scalar("metrics/train_macro_f1", train_metrics["macro_f1"], epoch)
            writer.add_scalar("metrics/val_macro_f1", val_metrics["macro_f1"], epoch)

            print(
                f"epoch={epoch:03d} "
                f"train_loss={train_metrics['loss']:.6f} "
                f"val_loss={val_metrics['loss']:.6f} "
                f"train_acc={train_metrics['accuracy']:.4f} "
                f"val_acc={val_metrics['accuracy']:.4f} "
                f"val_macro_f1={val_metrics['macro_f1']:.4f} "
                f"lr={optimizer.param_groups[0]['lr']:.3e}"
            )

            if val_metrics["loss"] < best_val_loss - 1.0e-6:
                best_val_loss = val_metrics["loss"]
                best_epoch = epoch
                epochs_without_improvement = 0
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "model_config": asdict(model_config),
                        "label_to_index": label_to_index,
                        "index_to_label": index_to_label,
                        "preprocessing": preprocessing_bundle,
                    },
                    checkpoint_path,
                )
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= args.early_stopping_patience:
                    print(f"early stopping at epoch {epoch} after {epochs_without_improvement} non-improving validation epochs")
                    break
    finally:
        writer.flush()

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics = run_epoch(torch, np, model, dataloaders["test"], optimizer, device, training=False)
    writer.add_scalar("metrics/test_accuracy", test_metrics["accuracy"], best_epoch)
    writer.add_scalar("metrics/test_macro_f1", test_metrics["macro_f1"], best_epoch)
    writer.add_scalar("loss/test", test_metrics["loss"], best_epoch)
    writer.flush()
    writer.close()

    metrics_payload = {
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "train_at_best_epoch": train_history[best_epoch - 1],
        "val_at_best_epoch": val_history[best_epoch - 1],
        "test": test_metrics,
    }
    metrics_path.write_text(json.dumps(metrics_payload, indent=2, sort_keys=True), encoding="utf-8")

    print(
        f"best_epoch={best_epoch} "
        f"best_val_loss={best_val_loss:.6f} "
        f"test_loss={test_metrics['loss']:.6f} "
        f"test_acc={test_metrics['accuracy']:.4f} "
        f"test_macro_f1={test_metrics['macro_f1']:.4f}"
    )
    print(f"artifacts written to {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
