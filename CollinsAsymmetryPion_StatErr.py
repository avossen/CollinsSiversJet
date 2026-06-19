#!/usr/bin/env python3
"""Pion asymmetry entrypoint matching ``CollinsAsymmetryPion_StatErr.C``."""

from __future__ import annotations

import argparse

from collins_asymmetry_common import run_species


def CollinsAsymmetryPion_StatErr(iChoice: int) -> None:
    """Run the pion statistical-uncertainty workflow for the requested case."""
    run_species("Pion", iChoice)


def main() -> int:
    """Parse CLI arguments and dispatch to the pion asymmetry driver."""
    parser = argparse.ArgumentParser(description="Python translation of CollinsAsymmetryPion_StatErr.C")
    parser.add_argument("choice", type=int, help="0 for all observables, otherwise one of 1, 2, 3, 4.")
    args = parser.parse_args()
    CollinsAsymmetryPion_StatErr(args.choice)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
