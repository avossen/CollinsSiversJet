#!/usr/bin/env python3
"""Run the Collins/Sivers skim-building stage for one or more Q² samples."""

from __future__ import annotations

import argparse
from pathlib import Path


DEFAULT_SKIM_OUTPUT_TEMPLATE = "q2_{min_q2}_skim.root"
DEFAULT_TRAINING_OUTPUT_TEMPLATE = "q2_{min_q2}_training.root"
ALL_Q2_VALUES = (1, 10, 100, 1000)


def resolve_q2_input_path(path_str: str) -> str:
    """Resolve a Q² input path to a file, wildcard, or directory value."""
    path = Path(path_str)
    if path.is_dir():
        return str(path)
    return path_str


def run_preprocess_workflow(
    q2_inputs: dict[int, str | None],
    skim_output_template: str = DEFAULT_SKIM_OUTPUT_TEMPLATE,
    training_output_template: str | None = DEFAULT_TRAINING_OUTPUT_TEMPLATE,
    max_events: int | None = None,
    download_coverage_fractions: dict[int, float] | None = None,
) -> None:
    """Build one reduced skim file for each requested Q² sample."""
    from collinsSiversJetSkim import build_skim

    if download_coverage_fractions is None:
        download_coverage_fractions = {}
    run_q2_values = [q for q in (1, 10, 100, 1000) if q2_inputs.get(q) is not None]
    if not run_q2_values:
        raise ValueError("No Q2 inputs provided; cannot run preprocessing.")

    for min_q2 in run_q2_values:
        input_path = resolve_q2_input_path(q2_inputs[min_q2])
        output_path = skim_output_template.format(min_q2=min_q2)
        training_output_path = None
        if training_output_template is not None:
            training_output_path = training_output_template.format(min_q2=min_q2)
        print(f"[1/1] Building reduced skim for Q2={min_q2}")
        print(f"      using input path: {input_path}")
        if training_output_path is not None:
            print(f"      writing training trees: {training_output_path}")
        build_skim(
            input_path,
            output_path,
            min_q2,
            training_output=training_output_path,
            max_events=max_events,
            download_coverage_fraction=download_coverage_fractions.get(min_q2, 1.0),
        )


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the skim-building workflow wrapper."""
    parser = argparse.ArgumentParser(description="Build reduced Collins/Sivers skim trees for the requested Q² samples.")
    parser.add_argument("--q2-1-input", help="Input ROOT file or directory for the Q2 = 1 run.")
    parser.add_argument("--q2-10-input", help="Input ROOT file or directory for the Q2 = 10 run.")
    parser.add_argument("--q2-100-input", help="Input ROOT file or directory for the Q2 = 100 run.")
    parser.add_argument("--q2-1000-input", help="Input ROOT file or directory for the Q2 = 1000 run.")
    parser.add_argument(
        "--only-q2",
        action="append",
        type=int,
        choices=ALL_Q2_VALUES,
        dest="only_q2_values",
        help="Run only the selected Q2 value. Repeat the option to run multiple Q2 samples.",
    )
    parser.add_argument(
        "--skim-output-template",
        default=DEFAULT_SKIM_OUTPUT_TEMPLATE,
        help="Template for per-Q2 skim outputs. Must contain {min_q2}.",
    )
    parser.add_argument(
        "--training-output-template",
        default=DEFAULT_TRAINING_OUTPUT_TEMPLATE,
        help="Template for per-Q2 training ROOT outputs. Must contain {min_q2}. Use an empty value only from Python to disable the separate file.",
    )
    parser.add_argument(
        "--noLowQ2",
        action="store_true",
        help="Skip the Q2 = 1 preprocessing stage.",
    )
    parser.add_argument(
        "--max-events",
        type=int,
        default=None,
        help="Maximum number of raw events to process per Q2 sample. Defaults to no limit.",
    )
    parser.add_argument("--q2-1-download-coverage", type=float, default=1.0, help="Dataset coverage fraction for Q2 = 1.")
    parser.add_argument("--q2-10-download-coverage", type=float, default=1.0, help="Dataset coverage fraction for Q2 = 10.")
    parser.add_argument("--q2-100-download-coverage", type=float, default=1.0, help="Dataset coverage fraction for Q2 = 100.")
    parser.add_argument("--q2-1000-download-coverage", type=float, default=1.0, help="Dataset coverage fraction for Q2 = 1000.")
    args = parser.parse_args()
    if "{min_q2}" not in args.skim_output_template:
        raise ValueError("--skim-output-template must contain '{min_q2}'")
    if args.training_output_template is not None and "{min_q2}" not in args.training_output_template:
        raise ValueError("--training-output-template must contain '{min_q2}'")
    selected_q2_values = list(ALL_Q2_VALUES)
    if args.only_q2_values:
        selected_q2_values = sorted(set(args.only_q2_values))
    if args.noLowQ2 and 1 in selected_q2_values:
        parser.error("--noLowQ2 cannot be combined with --only-q2 1")
    if args.noLowQ2:
        selected_q2_values = [q2 for q2 in selected_q2_values if q2 != 1]

    q2_input_args = {
        1: args.q2_1_input,
        10: args.q2_10_input,
        100: args.q2_100_input,
        1000: args.q2_1000_input,
    }
    for q2 in selected_q2_values:
        if not q2_input_args[q2]:
            parser.error(f"--q2-{q2}-input is required when running Q2 = {q2}")

    args.selected_q2_values = selected_q2_values
    return args


def main() -> int:
    """Entry point for the skim-building workflow wrapper."""
    args = parse_args()
    q2_inputs = {
        1: args.q2_1_input if 1 in args.selected_q2_values else None,
        10: args.q2_10_input if 10 in args.selected_q2_values else None,
        100: args.q2_100_input if 100 in args.selected_q2_values else None,
        1000: args.q2_1000_input if 1000 in args.selected_q2_values else None,
    }
    run_preprocess_workflow(
        q2_inputs=q2_inputs,
        skim_output_template=args.skim_output_template,
        training_output_template=args.training_output_template,
        max_events=args.max_events,
        download_coverage_fractions={
            1: args.q2_1_download_coverage,
            10: args.q2_10_download_coverage,
            100: args.q2_100_download_coverage,
            1000: args.q2_1000_download_coverage,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
