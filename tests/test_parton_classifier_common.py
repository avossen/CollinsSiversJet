"""Unit tests for the set-transformer classifier helper utilities."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import parton_classifier_common as module


class PartonClassifierCommonTest(unittest.TestCase):
    """Check file discovery and split helper behavior."""

    def test_resolve_training_files_filters_requested_q2_values(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            workdir = Path(tmpdir)
            for min_q2 in (1, 10, 100):
                (workdir / f"q2_{min_q2}_training.root").write_text("", encoding="utf-8")

            resolved = module.resolve_training_files(workdir=workdir, only_q2_values=[10, 100])

            self.assertEqual(
                resolved,
                {
                    10: str(workdir / "q2_10_training.root"),
                    100: str(workdir / "q2_100_training.root"),
                },
            )

    def test_stratified_split_indices_covers_all_samples(self) -> None:
        labels = [-1] * 21 + [1] * 21 + [21] * 21
        q2_values = [10] * 7 + [100] * 7 + [1000] * 7
        q2_values = q2_values * 3

        split_indices = module.stratified_split_indices(labels=labels, q2_values=q2_values, seed=123)

        flattened = split_indices[module.TRAIN_SPLIT] + split_indices[module.VAL_SPLIT] + split_indices[module.TEST_SPLIT]
        self.assertEqual(sorted(flattened), list(range(len(labels))))
        self.assertGreater(len(split_indices[module.TRAIN_SPLIT]), 0)
        self.assertGreater(len(split_indices[module.VAL_SPLIT]), 0)
        self.assertGreater(len(split_indices[module.TEST_SPLIT]), 0)


if __name__ == "__main__":
    unittest.main()
