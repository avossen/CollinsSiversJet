#!/usr/bin/env python3
"""Evaluate a trained parton classifier and write weighted performance plots."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from analysis_binning import ANALYSIS_X_BINS
from luminosity_config import DEFAULT_BEAM_CONFIG, DEFAULT_PROJECTED_LUMINOSITY_FB
from parton_classifier_common import resolve_training_files
from parton_classifier_data import apply_preprocessing_bundle, load_training_dataset
from parton_classifier_model import JetPartonSetTransformer, ModelConfig
from predict_parton_set_transformer import build_batch, load_preprocessing_bundle
from train_parton_set_transformer import (
    build_weighted_confusion_matrix,
    weighted_accuracy_from_confusion,
    weighted_macro_f1_from_confusion,
)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for performance plotting."""
    parser = argparse.ArgumentParser(
        description=(
            "Run inference with a trained parton classifier, then write weighted "
            "overall and per-x-bin ROC/PR/confusion-matrix plots."
        )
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
        help="Restrict evaluation to one or more min_q2 samples.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory where plots and summaries will be written. Defaults to <checkpoint_dir>/performance_plots.",
    )
    parser.add_argument("--batch-size", type=int, default=256, help="Inference batch size.")
    parser.add_argument(
        "--projected-lumi-fb",
        type=float,
        default=DEFAULT_PROJECTED_LUMINOSITY_FB,
        help="Projected luminosity in fb^-1 used to build per-Q2 sample weights.",
    )
    parser.add_argument(
        "--beam-config",
        default=DEFAULT_BEAM_CONFIG,
        help="Generated-luminosity table key used for per-Q2 sample weights.",
    )
    parser.add_argument("--max-jets-per-q2", type=int, default=None, help="Optional per-file cap for evaluation jobs.")
    parser.add_argument("--max-constituents-per-jet", type=int, default=None, help="Optional cap on constituents per jet.")
    parser.add_argument("--max-event-hadrons-per-jet", type=int, default=None, help="Optional cap on event hadrons per jet.")
    parser.add_argument("--device", default="auto", help="Inference device: auto, cpu, or cuda.")
    return parser.parse_args()


def import_plotting_modules():
    """Import matplotlib lazily and fail with one concise message."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        missing_name = exc.name or "unknown"
        raise SystemExit(
            "Missing plotting dependency "
            f"'{missing_name}'. Install matplotlib in the evaluation environment."
        ) from exc
    return plt


def x_bin_range_label(x_bin_index: int) -> str:
    """Return the physical x-range label for one zero-based bin index."""
    if 0 <= x_bin_index < len(ANALYSIS_X_BINS) - 1:
        low_edge = ANALYSIS_X_BINS[x_bin_index]
        high_edge = ANALYSIS_X_BINS[x_bin_index + 1]
        return f"{low_edge:.3g} < x < {high_edge:.3g}"
    return f"x bin {x_bin_index}"


def x_bin_file_tag(x_bin_index: int) -> str:
    """Return the filesystem-safe directory name for one x bin."""
    return f"x_bin_{x_bin_index:02d}"


def weighted_roc_curve(
    truth_mask: np.ndarray,
    scores: np.ndarray,
    sample_weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Return weighted (FPR, TPR, AUC) for one binary one-vs-rest view."""
    positive_weight = float(sample_weights[truth_mask].sum(dtype=np.float64))
    negative_weight = float(sample_weights[~truth_mask].sum(dtype=np.float64))
    if positive_weight <= 0.0 or negative_weight <= 0.0:
        return None

    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_truth = truth_mask[order]
    sorted_weights = sample_weights[order].astype(np.float64, copy=False)

    true_positive_cumsum = np.cumsum(sorted_weights * sorted_truth, dtype=np.float64)
    false_positive_cumsum = np.cumsum(sorted_weights * (~sorted_truth), dtype=np.float64)
    threshold_indices = np.flatnonzero(np.diff(sorted_scores)) if len(sorted_scores) > 1 else np.asarray([], dtype=np.int64)
    threshold_indices = np.concatenate((threshold_indices, np.asarray([len(sorted_scores) - 1], dtype=np.int64)))

    true_positive = np.concatenate(([0.0], true_positive_cumsum[threshold_indices]))
    false_positive = np.concatenate(([0.0], false_positive_cumsum[threshold_indices]))
    true_positive_rate = true_positive / positive_weight
    false_positive_rate = false_positive / negative_weight
    auc_value = float(np.trapz(true_positive_rate, false_positive_rate))
    return false_positive_rate, true_positive_rate, auc_value


def weighted_precision_recall_curve(
    truth_mask: np.ndarray,
    scores: np.ndarray,
    sample_weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Return weighted (recall, precision, AP) for one binary one-vs-rest view."""
    positive_weight = float(sample_weights[truth_mask].sum(dtype=np.float64))
    if positive_weight <= 0.0:
        return None
    if not np.any(~truth_mask):
        return None

    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_truth = truth_mask[order]
    sorted_weights = sample_weights[order].astype(np.float64, copy=False)

    true_positive_cumsum = np.cumsum(sorted_weights * sorted_truth, dtype=np.float64)
    false_positive_cumsum = np.cumsum(sorted_weights * (~sorted_truth), dtype=np.float64)
    threshold_indices = np.flatnonzero(np.diff(sorted_scores)) if len(sorted_scores) > 1 else np.asarray([], dtype=np.int64)
    threshold_indices = np.concatenate((threshold_indices, np.asarray([len(sorted_scores) - 1], dtype=np.int64)))

    true_positive = true_positive_cumsum[threshold_indices]
    false_positive = false_positive_cumsum[threshold_indices]
    precision = true_positive / np.maximum(true_positive + false_positive, 1.0e-12)
    recall = true_positive / positive_weight
    precision = np.concatenate(([1.0], precision))
    recall = np.concatenate(([0.0], recall))
    average_precision = float(np.sum((recall[1:] - recall[:-1]) * precision[1:], dtype=np.float64))
    return recall, precision, average_precision


def make_placeholder_plot(plt, output_path: Path, title: str, message: str) -> None:
    """Write a small placeholder plot when one metric view is undefined."""
    figure, axis = plt.subplots(figsize=(7.0, 5.0))
    axis.axis("off")
    axis.text(0.5, 0.5, message, ha="center", va="center", fontsize=12, wrap=True)
    axis.set_title(title)
    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def plot_roc_curves(
    plt,
    *,
    targets: np.ndarray,
    probabilities: np.ndarray,
    sample_weights: np.ndarray,
    index_to_label: dict[int, int],
    output_path: Path,
    title: str,
) -> dict[str, float]:
    """Write one weighted one-vs-rest ROC plot and return per-class AUC values."""
    figure, axis = plt.subplots(figsize=(7.5, 6.5))
    auc_by_label: dict[str, float] = {}
    curve_count = 0
    for class_index in sorted(index_to_label):
        roc_data = weighted_roc_curve(
            truth_mask=targets == class_index,
            scores=probabilities[:, class_index],
            sample_weights=sample_weights,
        )
        if roc_data is None:
            continue
        false_positive_rate, true_positive_rate, auc_value = roc_data
        label = index_to_label[class_index]
        auc_by_label[str(label)] = auc_value
        axis.plot(false_positive_rate, true_positive_rate, linewidth=2.0, label=f"PDG {label} (AUC={auc_value:.3f})")
        curve_count += 1

    if curve_count == 0:
        plt.close(figure)
        make_placeholder_plot(plt, output_path, title, "ROC curves require both positive and negative weighted samples.")
        return auc_by_label

    axis.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="black", alpha=0.5, linewidth=1.0)
    axis.set_xlabel("False positive rate")
    axis.set_ylabel("True positive rate")
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 1.0)
    axis.set_title(title)
    axis.grid(alpha=0.25)
    axis.legend(loc="lower right", fontsize=9)
    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)
    return auc_by_label


def plot_precision_recall_curves(
    plt,
    *,
    targets: np.ndarray,
    probabilities: np.ndarray,
    sample_weights: np.ndarray,
    index_to_label: dict[int, int],
    output_path: Path,
    title: str,
) -> dict[str, float]:
    """Write one weighted one-vs-rest precision-recall plot and return per-class AP values."""
    figure, axis = plt.subplots(figsize=(7.5, 6.5))
    average_precision_by_label: dict[str, float] = {}
    curve_count = 0
    for class_index in sorted(index_to_label):
        curve_data = weighted_precision_recall_curve(
            truth_mask=targets == class_index,
            scores=probabilities[:, class_index],
            sample_weights=sample_weights,
        )
        if curve_data is None:
            continue
        recall, precision, average_precision = curve_data
        label = index_to_label[class_index]
        average_precision_by_label[str(label)] = average_precision
        axis.plot(recall, precision, linewidth=2.0, label=f"PDG {label} (AP={average_precision:.3f})")
        curve_count += 1

    if curve_count == 0:
        plt.close(figure)
        make_placeholder_plot(
            plt,
            output_path,
            title,
            "Precision-recall curves require both positive and negative weighted samples.",
        )
        return average_precision_by_label

    axis.set_xlabel("Recall")
    axis.set_ylabel("Precision")
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 1.0)
    axis.set_title(title)
    axis.grid(alpha=0.25)
    axis.legend(loc="lower left", fontsize=9)
    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)
    return average_precision_by_label


def plot_confusion_matrix(
    plt,
    *,
    confusion: np.ndarray,
    index_to_label: dict[int, int],
    output_path: Path,
    title: str,
) -> None:
    """Write one row-normalized weighted confusion matrix plot."""
    label_indices = sorted(index_to_label)
    display_labels = [str(index_to_label[index]) for index in label_indices]
    row_sums = confusion.sum(axis=1, keepdims=True, dtype=np.float64)
    normalized = np.zeros_like(confusion, dtype=np.float64)
    np.divide(confusion, row_sums, out=normalized, where=row_sums > 0.0)

    figure, axis = plt.subplots(figsize=(7.0, 6.0))
    image = axis.imshow(normalized, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    axis.set_title(title)
    axis.set_xlabel("Predicted PDG")
    axis.set_ylabel("True PDG")
    axis.set_xticks(range(len(display_labels)))
    axis.set_xticklabels(display_labels, rotation=45, ha="right")
    axis.set_yticks(range(len(display_labels)))
    axis.set_yticklabels(display_labels)

    threshold = 0.5
    for row_index in range(normalized.shape[0]):
        for column_index in range(normalized.shape[1]):
            axis.text(
                column_index,
                row_index,
                f"{normalized[row_index, column_index]:.2f}\n({confusion[row_index, column_index]:.1f})",
                ha="center",
                va="center",
                color="white" if normalized[row_index, column_index] > threshold else "black",
                fontsize=8,
            )

    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04, label="Row-normalized weight")
    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def plot_x_bin_metric_summary(
    plt,
    *,
    x_bin_summaries: list[dict[str, object]],
    output_path: Path,
) -> None:
    """Write a compact summary plot of weighted accuracy and macro-F1 by x bin."""
    if not x_bin_summaries:
        make_placeholder_plot(plt, output_path, "Per-x-bin weighted metrics", "No x-bin summaries were available.")
        return

    positions = np.arange(len(x_bin_summaries), dtype=np.float64)
    labels = [summary["short_label"] for summary in x_bin_summaries]
    accuracy = [float(summary["accuracy"]) for summary in x_bin_summaries]
    macro_f1 = [float(summary["macro_f1"]) for summary in x_bin_summaries]

    figure, axis = plt.subplots(figsize=(max(8.0, 1.1 * len(labels)), 5.5))
    axis.plot(positions, accuracy, marker="o", linewidth=2.0, label="Weighted accuracy")
    axis.plot(positions, macro_f1, marker="s", linewidth=2.0, label="Weighted macro F1")
    axis.set_ylim(0.0, 1.0)
    axis.set_xticks(positions)
    axis.set_xticklabels(labels, rotation=45, ha="right")
    axis.set_ylabel("Metric value")
    axis.set_title("Weighted performance by x bin")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def build_predictions_table(
    *,
    output_path: Path,
    loaded_dataset,
    probabilities: np.ndarray,
    predicted_indices: np.ndarray,
    predicted_labels: np.ndarray,
    index_to_label: dict[int, int],
    sample_weights: np.ndarray,
    targets: np.ndarray,
) -> None:
    """Write a CSV with probabilities, labels, x bins, and sample weights."""
    label_indices = sorted(index_to_label)
    probability_columns = [f"prob_pdg_{index_to_label[index]}" for index in label_indices]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        header = [
            "source_file",
            "event_id",
            "jet_id",
            "min_q2",
            "x_bin",
            "x_low",
            "x_high",
            "sample_weight",
            "truth_class_index",
            "truth_pdg",
            "predicted_class_index",
            "predicted_pdg",
            "predicted_probability",
        ]
        header.extend(probability_columns)
        writer.writerow(header)

        x_bins = np.rint(loaded_dataset.jet_features[:, 0]).astype(np.int64)
        for row_index in range(len(predicted_indices)):
            event_id, jet_id = loaded_dataset.source_keys[row_index].split(":", maxsplit=1)
            x_bin_index = int(x_bins[row_index])
            row = [
                loaded_dataset.source_files[row_index],
                int(event_id),
                int(jet_id),
                int(loaded_dataset.q2_values[row_index]),
                x_bin_index,
                float(ANALYSIS_X_BINS[x_bin_index]) if 0 <= x_bin_index < len(ANALYSIS_X_BINS) - 1 else "",
                float(ANALYSIS_X_BINS[x_bin_index + 1]) if 0 <= x_bin_index < len(ANALYSIS_X_BINS) - 1 else "",
                float(sample_weights[row_index]),
                int(targets[row_index]),
                int(loaded_dataset.labels[row_index]),
                int(predicted_indices[row_index]),
                int(predicted_labels[row_index]),
                float(probabilities[row_index, predicted_indices[row_index]]),
            ]
            row.extend(float(probabilities[row_index, class_index]) for class_index in label_indices)
            writer.writerow(row)


def evaluate_subset(
    *,
    subset_name: str,
    subset_title: str,
    subset_output_dir: Path,
    targets: np.ndarray,
    probabilities: np.ndarray,
    sample_weights: np.ndarray,
    index_to_label: dict[int, int],
    plt,
) -> dict[str, object]:
    """Write plots and return one weighted metric summary for the requested subset."""
    subset_output_dir.mkdir(parents=True, exist_ok=True)
    predicted_indices = probabilities.argmax(axis=1)
    confusion = build_weighted_confusion_matrix(
        np_module=np,
        targets=targets,
        predictions=predicted_indices,
        weights=sample_weights,
        num_classes=len(index_to_label),
    )
    accuracy = weighted_accuracy_from_confusion(np, confusion)
    macro_f1 = weighted_macro_f1_from_confusion(np, confusion)
    auc_by_label = plot_roc_curves(
        plt,
        targets=targets,
        probabilities=probabilities,
        sample_weights=sample_weights,
        index_to_label=index_to_label,
        output_path=subset_output_dir / "roc_curves.png",
        title=f"{subset_title} ROC curves",
    )
    average_precision_by_label = plot_precision_recall_curves(
        plt,
        targets=targets,
        probabilities=probabilities,
        sample_weights=sample_weights,
        index_to_label=index_to_label,
        output_path=subset_output_dir / "precision_recall_curves.png",
        title=f"{subset_title} precision-recall curves",
    )
    plot_confusion_matrix(
        plt,
        confusion=confusion,
        index_to_label=index_to_label,
        output_path=subset_output_dir / "confusion_matrix.png",
        title=f"{subset_title} weighted confusion matrix",
    )

    unique_targets, target_counts = np.unique(targets, return_counts=True)
    class_counts = {
        str(index_to_label[int(class_index)]): int(count)
        for class_index, count in zip(unique_targets.tolist(), target_counts.tolist())
    }
    class_weight_sums = {
        str(index_to_label[class_index]): float(sample_weights[targets == class_index].sum(dtype=np.float64))
        for class_index in sorted(index_to_label)
        if np.any(targets == class_index)
    }
    return {
        "name": subset_name,
        "num_samples": int(len(targets)),
        "total_sample_weight": float(sample_weights.sum(dtype=np.float64)),
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "class_counts": class_counts,
        "class_weight_sums": class_weight_sums,
        "auc_by_pdg": auc_by_label,
        "average_precision_by_pdg": average_precision_by_label,
    }


def main() -> int:
    """Run weighted evaluation overall and by x bin."""
    args = parse_args()
    plt = import_plotting_modules()

    checkpoint_path = Path(args.checkpoint)
    output_dir = Path(args.output_dir) if args.output_dir else checkpoint_path.resolve().parent / "performance_plots"
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    preprocessing_bundle = load_preprocessing_bundle(checkpoint, checkpoint_path)
    config = ModelConfig(**checkpoint["model_config"])
    model = JetPartonSetTransformer(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    label_to_index = {int(key): int(value) for key, value in dict(checkpoint["label_to_index"]).items()}
    index_to_label = {int(key): int(value) for key, value in dict(checkpoint["index_to_label"]).items()}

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
    loaded_dataset = load_training_dataset(
        training_files=training_files,
        projected_lumi_fb=args.projected_lumi_fb,
        beam_config=args.beam_config,
        max_jets_per_q2=args.max_jets_per_q2,
        max_constituents_per_jet=args.max_constituents_per_jet,
        max_event_hadrons_per_jet=args.max_event_hadrons_per_jet,
        seed=0,
    )
    prepared_dataset = apply_preprocessing_bundle(loaded_dataset, preprocessing_bundle)

    probabilities_parts: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(loaded_dataset.source_keys), args.batch_size):
            stop = min(start + args.batch_size, len(loaded_dataset.source_keys))
            batch = build_batch(prepared_dataset, start, stop, device)
            logits = model(batch)
            probabilities_parts.append(torch.softmax(logits, dim=1).cpu().numpy())
    probabilities = np.concatenate(probabilities_parts, axis=0).astype(np.float64, copy=False)

    targets = np.asarray(
        [label_to_index[int(label)] for label in loaded_dataset.labels.tolist()],
        dtype=np.int64,
    )
    predicted_indices = probabilities.argmax(axis=1).astype(np.int64, copy=False)
    predicted_labels = np.asarray([index_to_label[int(index)] for index in predicted_indices], dtype=np.int64)
    sample_weights = loaded_dataset.sample_weights.astype(np.float64, copy=False)
    x_bin_indices = np.rint(loaded_dataset.jet_features[:, 0]).astype(np.int64)

    predictions_csv_path = output_dir / "evaluation_predictions.csv"
    build_predictions_table(
        output_path=predictions_csv_path,
        loaded_dataset=loaded_dataset,
        probabilities=probabilities,
        predicted_indices=predicted_indices,
        predicted_labels=predicted_labels,
        index_to_label=index_to_label,
        sample_weights=sample_weights,
        targets=targets,
    )

    overall_summary = evaluate_subset(
        subset_name="overall",
        subset_title="Overall",
        subset_output_dir=output_dir / "overall",
        targets=targets,
        probabilities=probabilities,
        sample_weights=sample_weights,
        index_to_label=index_to_label,
        plt=plt,
    )

    x_bin_summaries: list[dict[str, object]] = []
    for x_bin_index in sorted(np.unique(x_bin_indices).tolist()):
        subset_mask = x_bin_indices == x_bin_index
        subset_probabilities = probabilities[subset_mask]
        subset_targets = targets[subset_mask]
        subset_weights = sample_weights[subset_mask]
        if len(subset_targets) == 0:
            continue
        short_label = f"x{int(x_bin_index)}"
        subset_summary = evaluate_subset(
            subset_name=x_bin_file_tag(int(x_bin_index)),
            subset_title=x_bin_range_label(int(x_bin_index)),
            subset_output_dir=output_dir / x_bin_file_tag(int(x_bin_index)),
            targets=subset_targets,
            probabilities=subset_probabilities,
            sample_weights=subset_weights,
            index_to_label=index_to_label,
            plt=plt,
        )
        subset_summary["x_bin_index"] = int(x_bin_index)
        subset_summary["x_range_label"] = x_bin_range_label(int(x_bin_index))
        subset_summary["short_label"] = short_label
        x_bin_summaries.append(subset_summary)

    plot_x_bin_metric_summary(
        plt,
        x_bin_summaries=x_bin_summaries,
        output_path=output_dir / "x_bin_metric_summary.png",
    )

    summary_payload = {
        "checkpoint": str(checkpoint_path),
        "output_dir": str(output_dir),
        "device": device_name,
        "projected_lumi_fb": args.projected_lumi_fb,
        "beam_config": args.beam_config,
        "training_files": training_files,
        "num_classes": len(index_to_label),
        "predictions_csv": str(predictions_csv_path),
        "overall": overall_summary,
        "x_bins": [
            {
                key: value
                for key, value in summary.items()
                if key != "short_label"
            }
            for summary in x_bin_summaries
        ],
    }
    summary_path = output_dir / "performance_summary.json"
    summary_path.write_text(json.dumps(summary_payload, indent=2, sort_keys=True), encoding="utf-8")

    print(f"wrote evaluation CSV to {predictions_csv_path}")
    print(f"wrote performance summary to {summary_path}")
    print(f"wrote plots under {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
