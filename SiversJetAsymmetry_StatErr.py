#!/usr/bin/env python3
"""CLI entrypoint for the jet-electron Sivers statistical-uncertainty extraction."""

from __future__ import annotations

import argparse

from sivers_asymmetry_common import run_x_bins


def SiversJetAsymmetry_StatErr(iChoice: int, combined_input: str, output_dir: str) -> None:
    """Run the requested Sivers observable, or all observables when ``iChoice`` is zero."""
    run_x_bins(iChoice, combined_input=combined_input, output_dir=output_dir)


def main() -> int:
    """Parse CLI arguments and dispatch to the asymmetry driver."""
    parser = argparse.ArgumentParser(description="Extract the jet-electron Sivers asymmetry statistical uncertainty.")
    parser.add_argument("choice", type=int, help="0 for all observables, otherwise one of 1, 2, 3, 4.")
    parser.add_argument(
        "--input",
        default="./CombinedCollinsSiversJetSimulation.root",
        help="Combined ROOT file produced by combineSiversSimulation.py.",
    )
    parser.add_argument(
        "--output-dir",
        default="asymmetry",
        help="Directory where asymmetry ROOT outputs will be written.",
    )
    args = parser.parse_args()
    SiversJetAsymmetry_StatErr(args.choice, args.input, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
