"""Integration-style test for fresh-data parton-classifier inference."""

from __future__ import annotations

import csv
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import uproot

from parton_classifier_model import JetPartonSetTransformer, ModelConfig


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class PredictPartonSetTransformerTest(unittest.TestCase):
    """Check that prediction preprocessing and CSV output work on fresh data."""

    def test_predict_script_runs_on_synthetic_training_trees(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)
            input_path = tmpdir_path / "q2_10_training.root"
            output_path = tmpdir_path / "predictions.csv"
            checkpoint_path = tmpdir_path / "best_model.pt"

            with uproot.recreate(input_path) as root_file:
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
                root_file["trainingJets"].extend(
                    {
                        "event_id": np.asarray([1, 2], dtype=np.int32),
                        "jet_id": np.asarray([10, 20], dtype=np.int32),
                        "x_bin": np.asarray([0, 1], dtype=np.int32),
                        "q2_bin": np.asarray([1, 2], dtype=np.int32),
                        "jet_eta": np.asarray([0.1, -0.2], dtype=np.float32),
                        "jet_phi": np.asarray([0.3, -0.4], dtype=np.float32),
                        "jet_energy": np.asarray([12.0, 18.0], dtype=np.float32),
                        "initiating_parton_pdg": np.asarray([1, 21], dtype=np.int32),
                    }
                )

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
                        "event_id": np.asarray([1, 1, 2], dtype=np.int32),
                        "jet_id": np.asarray([10, 10, 20], dtype=np.int32),
                        "constituent_pdg": np.asarray([211, 321, 211], dtype=np.int32),
                        "constituent_eta": np.asarray([0.1, 0.2, -0.1], dtype=np.float32),
                        "constituent_phi": np.asarray([0.0, 0.1, -0.2], dtype=np.float32),
                        "constituent_energy": np.asarray([2.0, 3.0, 4.0], dtype=np.float32),
                        "constituent_energy_fraction": np.asarray([0.2, 0.3, 0.4], dtype=np.float32),
                        "constituent_delta_eta": np.asarray([0.01, 0.02, -0.01], dtype=np.float32),
                        "constituent_delta_phi": np.asarray([0.03, 0.04, -0.02], dtype=np.float32),
                        "constituent_delta_r": np.asarray([0.05, 0.06, 0.03], dtype=np.float32),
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
                        "event_id": np.asarray([1, 2, 2], dtype=np.int32),
                        "jet_id": np.asarray([10, 20, 20], dtype=np.int32),
                        "hadron_pdg": np.asarray([211, 321, 2212], dtype=np.int32),
                        "hadron_eta": np.asarray([0.0, -0.1, 0.2], dtype=np.float32),
                        "hadron_phi": np.asarray([0.2, -0.3, 0.4], dtype=np.float32),
                        "hadron_energy": np.asarray([1.0, 2.0, 1.5], dtype=np.float32),
                        "hadron_delta_eta": np.asarray([0.01, -0.02, 0.03], dtype=np.float32),
                        "hadron_delta_phi": np.asarray([0.02, -0.03, 0.04], dtype=np.float32),
                        "hadron_delta_r": np.asarray([0.03, 0.04, 0.05], dtype=np.float32),
                        "is_jet_constituent": np.asarray([1, 0, 1], dtype=np.int32),
                    }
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
                "constituent_vocab": {"211": 1, "321": 2, "2212": 3},
                "event_hadron_vocab": {"211": 1, "321": 2, "2212": 3},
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
                    str(PROJECT_ROOT / "predict_parton_set_transformer.py"),
                    "--checkpoint",
                    str(checkpoint_path),
                    "--training-input",
                    str(input_path),
                    "--output",
                    str(output_path),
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

            with output_path.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))

            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["event_id"], "1")
            self.assertEqual(rows[0]["jet_id"], "10")
            self.assertIn(rows[0]["predicted_pdg"], {"1", "21"})
            self.assertEqual(rows[0]["truth_pdg"], "1")
            self.assertIn("prob_pdg_1", rows[0])
            self.assertIn("prob_pdg_21", rows[0])


if __name__ == "__main__":
    unittest.main()
