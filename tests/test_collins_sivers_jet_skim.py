"""Regression tests for the skim builder."""

from __future__ import annotations

import sys
import types
import unittest

from tests.helpers import fresh_import, install_fake_root


class _FakeFile:
    def __init__(self, path: str) -> None:
        self.path = path
        self.cd_calls = 0
        self.closed = False

    def cd(self) -> None:
        self.cd_calls += 1

    def Close(self) -> None:
        self.closed = True


class _FakeTree:
    def __init__(self, name: str) -> None:
        self.name = name
        self.write_calls = 0

    def Write(self) -> None:
        self.write_calls += 1


class _RecordingTree:
    def __init__(self, name: str, title: str) -> None:
        self.name = name
        self.title = title
        self.directory = None
        self.branches = []

    def Branch(self, branch_name, buffer, leaf_spec: str) -> None:
        self.branches.append((branch_name, leaf_spec))

    def SetDirectory(self, directory) -> None:
        self.directory = directory


class _FakeHistogram:
    def __init__(self) -> None:
        self.write_calls = 0

    def Write(self) -> None:
        self.write_calls += 1


class _FakeChain:
    def __init__(self, name: str) -> None:
        self.name = name
        self.added = []

    def Add(self, path: str) -> None:
        self.added.append(path)

    def GetEntries(self) -> int:
        return 0


class _FakeReader:
    def __init__(self, chain) -> None:
        self.chain = chain

    def Next(self) -> bool:
        return False


class CollinsSiversJetSkimTest(unittest.TestCase):
    def setUp(self) -> None:
        self.previous_root = sys.modules.get("ROOT")
        install_fake_root()
        for module_name in (
            "collinsSiversJetSkim",
            "collins_common",
            "collins_sivers_shared",
            "sivers_common",
            "analysis_binning",
            "luminosity_config",
        ):
            sys.modules.pop(module_name, None)
        self.module = fresh_import("collinsSiversJetSkim")

    def tearDown(self) -> None:
        for module_name in (
            "collinsSiversJetSkim",
            "collins_common",
            "collins_sivers_shared",
            "sivers_common",
            "analysis_binning",
            "luminosity_config",
        ):
            sys.modules.pop(module_name, None)
        if self.previous_root is None:
            sys.modules.pop("ROOT", None)
        else:
            sys.modules["ROOT"] = self.previous_root

    def test_build_skim_routes_analysis_and_training_trees_to_separate_files(self) -> None:
        output_file = _FakeFile("skim.root")
        training_file = _FakeFile("training.root")
        opened_files = {
            "skim.root": output_file,
            "training.root": training_file,
        }
        self.module.ROOT.TFile.Open = lambda path, mode="READ": opened_files[path]
        self.module.ROOT.TChain = _FakeChain
        self.module.ROOT.TTreeReader = _FakeReader
        self.module.add_inputs_to_chain = lambda chain, infile: None
        self.module.make_reader_array = lambda *args, **kwargs: types.SimpleNamespace()
        self.module.create_download_coverage_hist = lambda fraction: _FakeHistogram()

        created_trees = []

        def fake_create_scalar_tree(tree_name, title, schema, directory=None):
            created_trees.append((tree_name, directory))
            return _FakeTree(tree_name), {}

        self.module.create_scalar_tree = fake_create_scalar_tree

        self.module.build_skim(
            "input.root",
            "skim.root",
            10,
            training_output="training.root",
        )

        expected_directories = {
            self.module.SKIM_EVENT_TREE_NAME: output_file,
            self.module.SKIM_PRECUT_JET_TREE_NAME: output_file,
            self.module.SKIM_CANDIDATE_JET_TREE_NAME: output_file,
            self.module.SKIM_SELECTED_JET_TREE_NAME: output_file,
            self.module.SKIM_HADRON_TREE_NAME: output_file,
            self.module.SKIM_TRAINING_JET_TREE_NAME: training_file,
            self.module.SKIM_TRAINING_CONSTITUENT_TREE_NAME: training_file,
            self.module.SKIM_TRAINING_EVENT_HADRON_TREE_NAME: training_file,
        }
        self.assertEqual(dict(created_trees), expected_directories)

    def test_create_scalar_tree_binds_new_tree_to_requested_directory(self) -> None:
        directory = _FakeFile("skim.root")
        self.module.ROOT.TTree = _RecordingTree

        tree, buffers = self.module.create_scalar_tree(
            "selectedJets",
            "Selected jets",
            {"event_id": ("i", "I"), "jet_pt": ("f", "F")},
            directory=directory,
        )

        self.assertEqual(directory.cd_calls, 1)
        self.assertIs(tree.directory, directory)
        self.assertEqual(tree.branches, [("event_id", "event_id/I"), ("jet_pt", "jet_pt/F")])
        self.assertEqual(set(buffers), {"event_id", "jet_pt"})


if __name__ == "__main__":
    unittest.main()
