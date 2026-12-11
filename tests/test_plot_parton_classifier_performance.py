"""Integration-style test for weighted parton-classifier performance plotting."""

from __future__ import annotations

import csv
import importlib.util
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import uproot

from parton_classifier_model import JetPartonSetTransformer, ModelConfig


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MATPLOTLIB_AVAILABLE = importlib.util.find_spec("matplotlib") is not None


def write_training_file(path: Path, jet_rows: dict[str, np.ndarray]) -> None:
    """Create one synthetic training ROOT file with the required trees."""
    event_ids = jet_rows["event_id"]
    jet_ids = jet_rows["jet_id"]
    repeated_event_ids = np.repeat(event_ids, 1)
    repeated_jet_ids = np.repeat(jet_ids, 1)

    with uproot.recreate(path) as root_file:
        root_file.mktree(
            "trainingJets",
            {
                "event_id": np.int32,
                "jet_id": np.int32,
                "x_bin": np.int32,
                "q2_bin": np.int32,
                "jet_eta": np.float32,
                "jet_phi": np.float32,
                "jet_energy": np.float32,
                "initiating_parton_pdg": np.int32,
            },
        )
        root_file["trainingJets"].extend(jet_rows)

        root_file.mktree(
            "trainingJetConstituents",
            {
                "event_id": np.int32,
                "jet_id": np.int32,
                "constituent_pdg": np.int32,
                "constituent_eta": np.float32,
                "constituent_phi": np.float32,
                "constituent_energy": np.float32,
                "constituent_energy_fraction": np.float32,
                "constituent_delta_eta": np.float32,
                "constituent_delta_phi": np.float32,
                "constituent_delta_r": np.float32,
            },
        )
        root_file["trainingJetConstituents"].extend(
            {
                "event_id": repeated_event_ids.astype(np.int32),
                "jet_id": repeated_jet_ids.astype(np.int32),
                "constituent_pdg": np.asarray([211] * len(event_ids), dtype=np.int32),
                "constituent_eta": np.asarray([0.1] * len(event_ids), dtype=np.float32),
                "constituent_phi": np.asarray([0.2] * len(event_ids), dtype=np.float32),
                "constituent_energy": np.asarray([1.5] * len(event_ids), dtype=np.float32),
                "constituent_energy_fraction": np.asarray([0.3] * len(event_ids), dtype=np.float32),
                "constituent_delta_eta": np.asarray([0.01] * len(event_ids), dtype=np.float32),
                "constituent_delta_phi": np.asarray([0.02] * len(event_ids), dtype=np.float32),
                "constituent_delta_r": np.asarray([0.03] * len(event_ids), dtype=np.float32),
            }
        )

        root_file.mktree(
            "trainingEventHadrons",
            {
                "event_id": np.int32,
                "jet_id": np.int32,
                "hadron_pdg": np.int32,
                "hadron_eta": np.float32,
                "hadron_phi": np.float32,
                "hadron_energy": np.float32,
                "hadron_delta_eta": np.float32,
                "hadron_delta_phi": np.float32,
                "hadron_delta_r": np.float32,
                "is_jet_constituent": np.int32,
            },
        )
        root_file["trainingEventHadrons"].extend(
            {
                "event_id": repeated_event_ids.astype(np.int32),
                "jet_id": repeated_jet_ids.astype(np.int32),
                "hadron_pdg": np.asarray([321] * len(event_ids), dtype=np.int32),
                "hadron_eta": np.asarray([-0.1] * len(event_ids), dtype=np.float32),
                "hadron_phi": np.asarray([-0.2] * len(event_ids), dtype=np.float32),
                "hadron_energy": np.asarray([2.0] * len(event_ids), dtype=np.float32),
                "hadron_delta_eta": np.asarray([0.02] * len(event_ids), dtype=np.float32),
                "hadron_delta_phi": np.asarray([0.01] * len(event_ids), dtype=np.float32),
                "hadron_delta_r": np.asarray([0.04] * len(event_ids), dtype=np.float32),
                "is_jet_constituent": np.asarray([1] * len(event_ids), dtype=np.int32),
            }
        )


@unittest.skipUnless(MATPLOTLIB_AVAILABLE, "matplotlib not installed")
class PlotPartonClassifierPerformanceTest(unittest.TestCase):
    """Check that the plotting script writes weighted overall and per-x-bin outputs."""

    def test_plotting_script_writes_overall_and_per_x_bin_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)
            checkpoint_path = tmpdir_path / "best_model.pt"
            output_dir = tmpdir_path / "performance"
            input_q2_10 = tmpdir_path / "q2_10_training.root"
            input_q2_100 = tmpdir_path / "q2_100_training.root"

            write_training_file(
                input_q2_10,
                {
                    "event_id": np.asarray([1, 2], dtype=np.int32),
                    "jet_id": np.asarray([10, 20], dtype=np.int32),
                    "x_bin": np.asarray([0, 1], dtype=np.int32),
                    "q2_bin": np.asarray([1, 2], dtype=np.int32),
                    "jet_eta": np.asarray([0.1, -0.2], dtype=np.float32),
                    "jet_phi": np.asarray([0.2, -0.4], dtype=np.float32),
                    "jet_energy": np.asarray([12.0, 18.0], dtype=np.float32),
                    "initiating_parton_pdg": np.asarray([1, 21], dtype=np.int32),
                },
            )
            write_training_file(
                input_q2_100,
                {
                    "event_id": np.asarray([3, 4], dtype=np.int32),
                    "jet_id": np.asarray([30, 40], dtype=np.int32),
                    "x_bin": np.asarray([0, 1], dtype=np.int32),
                    "q2_bin": np.asarray([2, 3], dtype=np.int32),
                    "jet_eta": np.asarray([0.3, -0.1], dtype=np.float32),
                    "jet_phi": np.asarray([0.5, -0.6], dtype=np.float32),
                    "jet_energy": np.asarray([15.0, 20.0], dtype=np.float32),
                    "initiating_parton_pdg": np.asarray([21, 1], dtype=np.int32),
                },
            )

            model = JetPartonSetTransformer(
                ModelConfig(
                    jet_feature_dim=6,
                    constituent_feature_dim=9,
                    event_hadron_feature_dim=9,
                    constituent_vocab_size=4,
                    event_hadron_vocab_size=4,
                    num_classes=2,
                    model_dim=16,
                    num_heads=4,
                    num_sab_layers=1,
                    pdg_embedding_dim=4,
                    dropout=0.0,
                )
            )
            preprocessing = {
                "jet_feature_names": ["x_bin", "q2_bin", "jet_eta", "jet_energy", "sin_jet_phi", "cos_jet_phi"],
                "constituent_feature_names": [
                    "constituent_eta",
                    "constituent_energy",
                    "constituent_energy_fraction",
                    "constituent_delta_eta",
                    "constituent_delta_r",
                    "sin_constituent_phi",
                    "cos_constituent_phi",
                    "sin_constituent_delta_phi",
                    "cos_constituent_delta_phi",
                ],
                "event_hadron_feature_names": [
                    "hadron_eta",
                    "hadron_energy",
                    "hadron_delta_eta",
                    "hadron_delta_r",
                    "is_jet_constituent",
                    "sin_hadron_phi",
                    "cos_hadron_phi",
                    "sin_hadron_delta_phi",
                    "cos_hadron_delta_phi",
                ],
                "jet_mean": [0.0] * 6,
                "jet_std": [1.0] * 6,
                "constituent_mean": [0.0] * 9,
                "constituent_std": [1.0] * 9,
                "event_hadron_mean": [0.0] * 9,
                "event_hadron_std": [1.0] * 9,
                "constituent_vocab": {"211": 1, "321": 2},
                "event_hadron_vocab": {"211": 1, "321": 2},
            }
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": {
                        "jet_feature_dim": 6,
                        "constituent_feature_dim": 9,
                        "event_hadron_feature_dim": 9,
                        "constituent_vocab_size": 4,
                        "event_hadron_vocab_size": 4,
                        "num_classes": 2,
                        "model_dim": 16,
                        "num_heads": 4,
                        "num_sab_layers": 1,
                        "pdg_embedding_dim": 4,
                        "dropout": 0.0,
                    },
                    "label_to_index": {1: 0, 21: 1},
                    "index_to_label": {0: 1, 1: 21},
                    "preprocessing": preprocessing,
                },
                checkpoint_path,
            )

            subprocess.run(
                [
                    "python",
                    str(PROJECT_ROOT / "plot_parton_classifier_performance.py"),
                    "--checkpoint",
                    str(checkpoint_path),
                    "--training-input",
                    str(input_q2_10),
                    "--training-input",
                    str(input_q2_100),
                    "--output-dir",
                    str(output_dir),
                    "--batch-size",
                    "2",
                    "--device",
                    "cpu",
                ],
                cwd=PROJECT_ROOT,
                check=True,
                capture_output=True,
                text=True,
            )

            self.assertTrue((output_dir / "evaluation_predictions.csv").exists())
            self.assertTrue((output_dir / "performance_summary.json").exists())
            self.assertTrue((output_dir / "overall" / "roc_curves.png").exists())
            self.assertTrue((output_dir / "overall" / "precision_recall_curves.png").exists())
            self.assertTrue((output_dir / "overall" / "confusion_matrix.png").exists())
            self.assertTrue((output_dir / "x_bin_00" / "roc_curves.png").exists())
            self.assertTrue((output_dir / "x_bin_01" / "roc_curves.png").exists())
            self.assertTrue((output_dir / "x_bin_metric_summary.png").exists())

            with (output_dir / "performance_summary.json").open("r", encoding="utf-8") as handle:
                summary = json.load(handle)
            self.assertEqual(summary["overall"]["num_samples"], 4)
            self.assertEqual(len(summary["x_bins"]), 2)
            self.assertGreater(summary["overall"]["total_sample_weight"], 4.0)

            with (output_dir / "evaluation_predictions.csv").open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 4)
            unique_weights = {row["sample_weight"] for row in rows}
            self.assertEqual(len(unique_weights), 2)
            self.assertIn("prob_pdg_1", rows[0])
            self.assertIn("prob_pdg_21", rows[0])


if __name__ == "__main__":
    unittest.main()
