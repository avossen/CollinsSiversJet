#!/usr/bin/env python3
"""Proton asymmetry entrypoint matching ``CollinsAsymmetryProton_StatErr.C``."""

from __future__ import annotations

import argparse

from collins_asymmetry_common import run_species


def CollinsAsymmetryProton_StatErr(iChoice: int) -> None:
    """Run the proton statistical-uncertainty workflow for the requested case."""
    run_species("Proton", iChoice)


def main() -> int:
    """Parse CLI arguments and dispatch to the proton asymmetry driver."""
    parser = argparse.ArgumentParser(description="Python translation of CollinsAsymmetryProton_StatErr.C")
    parser.add_argument("choice", type=int, help="0 for all observables, otherwise one of 1, 2, 3, 4.")
    args = parser.parse_args()
    CollinsAsymmetryProton_StatErr(args.choice)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
