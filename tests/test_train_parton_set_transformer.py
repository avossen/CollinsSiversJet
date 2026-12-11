"""Unit tests for the set-transformer training helpers."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import Dataset

import train_parton_set_transformer as module


class TrainPartonSetTransformerTest(unittest.TestCase):
    """Exercise the memory-sensitive training helper paths."""

    def test_split_dataset_is_lazy_view_over_shared_loaded_dataset(self) -> None:
        loaded_dataset = SimpleNamespace(
            jet_features=np.asarray([[2.0, 4.0], [6.0, 10.0]], dtype=np.float32),
            constituent_features=[
                np.asarray([[1.0, 3.0]], dtype=np.float32),
                np.asarray([[5.0, 7.0], [9.0, 11.0]], dtype=np.float32),
            ],
            constituent_pdg=[
                np.asarray([211], dtype=np.int64),
                np.asarray([321, 999], dtype=np.int64),
            ],
            event_hadron_features=[
                np.asarray([[2.0, 6.0]], dtype=np.float32),
                np.asarray([[10.0, 14.0]], dtype=np.float32),
            ],
            event_hadron_pdg=[
                np.asarray([211], dtype=np.int64),
                np.asarray([2212], dtype=np.int64),
            ],
            labels=np.asarray([1, 21], dtype=np.int64),
            sample_weights=np.asarray([0.5, 2.0], dtype=np.float32),
        )
        dataset_class = module.build_dataset_class(torch, Dataset)
        split_dataset = dataset_class(
            indices=[1],
            loaded_dataset=loaded_dataset,
            jet_stats=(
                np.asarray([2.0, 2.0], dtype=np.float32),
                np.asarray([2.0, 4.0], dtype=np.float32),
            ),
            constituent_stats=(
                np.asarray([1.0, 3.0], dtype=np.float32),
                np.asarray([2.0, 4.0], dtype=np.float32),
            ),
            event_hadron_stats=(
                np.asarray([2.0, 6.0], dtype=np.float32),
                np.asarray([4.0, 8.0], dtype=np.float32),
            ),
            constituent_vocab={321: 3},
            event_hadron_vocab={2212: 4},
            label_to_index={1: 0, 21: 1},
        )

        self.assertIs(split_dataset.loaded_dataset, loaded_dataset)
        self.assertFalse(hasattr(split_dataset, "jet_features"))

        sample = split_dataset[0]

        np.testing.assert_allclose(sample["jet_features"], np.asarray([2.0, 2.0], dtype=np.float32))
        np.testing.assert_allclose(
            sample["constituent_features"],
            np.asarray([[2.0, 1.0], [4.0, 2.0]], dtype=np.float32),
        )
        self.assertEqual(sample["constituent_pdg"], [3, 0])
        np.testing.assert_allclose(
            sample["event_hadron_features"],
            np.asarray([[2.0, 1.0]], dtype=np.float32),
        )
        self.assertEqual(sample["event_hadron_pdg"], [4])
        self.assertEqual(sample["target"], 1)
        self.assertEqual(sample["weight"], 2.0)

    def test_run_epoch_aggregates_metrics_without_storing_full_predictions(self) -> None:
        class DummyModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.classifier = torch.nn.Sequential(torch.nn.Identity(), torch.nn.Linear(2, 2, bias=False))

            def forward(self, batch):
                return batch["jet_features"]

        model = DummyModel()
        batch = {
            "jet_features": torch.tensor([[3.0, 1.0], [0.5, 2.0], [1.0, 4.0]], dtype=torch.float32),
            "constituent_features": torch.zeros((3, 1, 1), dtype=torch.float32),
            "constituent_mask": torch.ones((3, 1), dtype=torch.bool),
            "constituent_pdg": torch.zeros((3, 1), dtype=torch.long),
            "event_hadron_features": torch.zeros((3, 1, 1), dtype=torch.float32),
            "event_hadron_mask": torch.ones((3, 1), dtype=torch.bool),
            "event_hadron_pdg": torch.zeros((3, 1), dtype=torch.long),
            "targets": torch.tensor([0, 1, 0], dtype=torch.long),
            "weights": torch.tensor([1.0, 2.0, 1.0], dtype=torch.float32),
        }

        metrics = module.run_epoch(
            torch=torch,
            np_module=np,
            model=model,
            dataloader=[batch],
            optimizer=None,
            device=torch.device("cpu"),
            training=False,
        )

        self.assertAlmostEqual(metrics["accuracy"], 0.75)
        self.assertAlmostEqual(metrics["macro_f1"], (2.0 / 3.0 + 0.8) / 2.0)
        self.assertGreater(metrics["loss"], 0.0)

    def test_run_epoch_gradient_accumulation_matches_combined_batch_update(self) -> None:
        class LinearModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.classifier = torch.nn.Sequential(torch.nn.Identity(), torch.nn.Linear(2, 2, bias=False))

            def forward(self, batch):
                return self.classifier(batch["jet_features"])

        initial_weight = torch.tensor([[0.4, -0.2], [-0.1, 0.3]], dtype=torch.float32)

        def make_model() -> LinearModel:
            model = LinearModel()
            with torch.no_grad():
                model.classifier[-1].weight.copy_(initial_weight)
            return model

        full_batch = {
            "jet_features": torch.tensor(
                [[1.0, 0.0], [0.5, 1.5], [1.5, -0.5], [-0.5, 2.0]],
                dtype=torch.float32,
            ),
            "constituent_features": torch.zeros((4, 1, 1), dtype=torch.float32),
            "constituent_mask": torch.ones((4, 1), dtype=torch.bool),
            "constituent_pdg": torch.zeros((4, 1), dtype=torch.long),
            "event_hadron_features": torch.zeros((4, 1, 1), dtype=torch.float32),
            "event_hadron_mask": torch.ones((4, 1), dtype=torch.bool),
            "event_hadron_pdg": torch.zeros((4, 1), dtype=torch.long),
            "targets": torch.tensor([0, 1, 0, 1], dtype=torch.long),
            "weights": torch.tensor([1.0, 2.0, 3.0, 5.0], dtype=torch.float32),
        }
        microbatches = [
            {
                key: value[:2].clone()
                for key, value in full_batch.items()
            },
            {
                key: value[2:].clone()
                for key, value in full_batch.items()
            },
        ]

        combined_model = make_model()
        accumulated_model = make_model()
        combined_optimizer = torch.optim.SGD(combined_model.parameters(), lr=0.05)
        accumulated_optimizer = torch.optim.SGD(accumulated_model.parameters(), lr=0.05)

        combined_metrics = module.run_epoch(
            torch=torch,
            np_module=np,
            model=combined_model,
            dataloader=[full_batch],
            optimizer=combined_optimizer,
            device=torch.device("cpu"),
            training=True,
            gradient_accumulation_steps=1,
        )
        accumulated_metrics = module.run_epoch(
            torch=torch,
            np_module=np,
            model=accumulated_model,
            dataloader=microbatches,
            optimizer=accumulated_optimizer,
            device=torch.device("cpu"),
            training=True,
            gradient_accumulation_steps=2,
        )

        self.assertAlmostEqual(accumulated_metrics["loss"], combined_metrics["loss"], places=6)
        self.assertAlmostEqual(accumulated_metrics["accuracy"], combined_metrics["accuracy"], places=6)
        self.assertAlmostEqual(accumulated_metrics["macro_f1"], combined_metrics["macro_f1"], places=6)
        self.assertTrue(
            torch.allclose(
                accumulated_model.classifier[-1].weight.detach(),
                combined_model.classifier[-1].weight.detach(),
                atol=1.0e-6,
            )
        )


if __name__ == "__main__":
    unittest.main()
