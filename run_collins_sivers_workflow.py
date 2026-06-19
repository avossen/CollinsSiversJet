#!/usr/bin/env python3
"""Run the skim-based CollinsSiversJetCombined workflow end-to-end."""

from __future__ import annotations

import argparse
from pathlib import Path

from luminosity_config import DEFAULT_BEAM_CONFIG, DEFAULT_PROJECTED_LUMINOSITY_FB


DEFAULT_Q2_OUTPUT_TEMPLATE = "Q2_{min_q2}.root"


def resolve_q2_input_path(path_str: str) -> str:
    """Resolve a Q2 input path to a file, wildcard, or directory value."""
    path = Path(path_str)
    if path.is_dir():
        return str(path)
    return path_str


def run_full_workflow(
    q2_inputs: dict[int, str | None],
    q2_output_template: str = DEFAULT_Q2_OUTPUT_TEMPLATE,
    combined_output: str = "CombinedCollinsSiversJetSimulation.root",
    asymmetry_dir: str = "asymmetry",
    result_dir: str = "resultPlots",
    print_plots: bool = True,
    projected_lumi_fb: float = DEFAULT_PROJECTED_LUMINOSITY_FB,
    beam_config: str = DEFAULT_BEAM_CONFIG,
    force_unity_download_coverage: bool = False,
) -> None:
    """Execute the combined Collins and Sivers workflow from reduced skim inputs."""
    from SiversJetAsymmetry_StatErr import SiversJetAsymmetry_StatErr
    from collinsSiversJetQA import run_analysis
    from collins_asymmetry_common import run_species
    from combineCollinsSiversSimulation import combine
    from makeSiversStatErrPlots import make_plot
    from makeSiversThetaDebugPlots import make_theta_debug_plot
    from makeStatErrPlots_piKP import run_all_standard_plots
    from makeResolutionPlots import make_resolution_plots

    run_q2_values = [q for q in (1, 10, 100, 1000) if q2_inputs.get(q) is not None]
    if not run_q2_values:
        raise ValueError("No Q2 inputs provided; cannot run workflow.")

    for min_q2 in run_q2_values:
        input_path = resolve_q2_input_path(q2_inputs[min_q2])
        output_path = q2_output_template.format(min_q2=min_q2)
        print(f"[1/5] Running shared Collins/Sivers QA for Q2={min_q2}")
        print(f"      using skim input: {input_path}")
        run_analysis(input_path, output_path, min_q2)

    print("[2/5] Combining Q2 outputs")
    combine(
        input_template=q2_output_template,
        output_path=combined_output,
        min_q2_values=run_q2_values,
        projected_lumi_fb=projected_lumi_fb,
        beam_config=beam_config,
        force_unity_download_coverage=force_unity_download_coverage,
    )

    print("[3/5] Running Collins asymmetry extraction for pion, kaon, and proton")
    Path(asymmetry_dir).mkdir(exist_ok=True)
    for species in ("Pion", "Kaon", "Proton"):
        run_species(species, 0, combined_input=combined_output, output_dir=asymmetry_dir)

    print("[4/5] Running Sivers asymmetry extraction")
    SiversJetAsymmetry_StatErr(0, combined_output, asymmetry_dir)

    print("[5/5] Generating Collins and Sivers plots")
    Path(result_dir).mkdir(exist_ok=True)
    run_all_standard_plots(
        print_flag=1 if print_plots else 0,
        asymmetry_dir=asymmetry_dir,
        result_dir=result_dir,
        projected_lumi_fb=projected_lumi_fb,
        beam_config=beam_config,
    )
    make_plot(
        asymmetry_dir=asymmetry_dir,
        output_dir=result_dir,
        print_plots=print_plots,
        projected_lumi_fb=projected_lumi_fb,
        beam_config=beam_config,
    )
    make_theta_debug_plot(input_root=combined_output, output_dir=result_dir, print_plot=print_plots)
    make_resolution_plots(input_root=combined_output, output_dir=result_dir, print_plots=print_plots)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the skim-based full-pipeline wrapper."""
    parser = argparse.ArgumentParser(description="Run the CollinsSiversJetCombined workflow from reduced skim trees.")
    parser.add_argument("--q2-1-input", help="Input skim ROOT file or directory for the Q2 = 1 run.")
    parser.add_argument("--q2-10-input", required=True, help="Input skim ROOT file or directory for the Q2 = 10 run.")
    parser.add_argument("--q2-100-input", required=True, help="Input skim ROOT file or directory for the Q2 = 100 run.")
    parser.add_argument("--q2-1000-input", required=True, help="Input skim ROOT file or directory for the Q2 = 1000 run.")
    parser.add_argument(
        "--q2-output-template",
        default=DEFAULT_Q2_OUTPUT_TEMPLATE,
        help="Template for per-Q2 QA outputs. Must contain {min_q2}.",
    )
    parser.add_argument(
        "--combined-output",
        default="CombinedCollinsSiversJetSimulation.root",
        help="Path for the combined ROOT output.",
    )
    parser.add_argument(
        "--asymmetry-dir",
        default="asymmetry",
        help="Directory for Collins and Sivers asymmetry ROOT outputs.",
    )
    parser.add_argument(
        "--result-dir",
        default="resultPlots",
        help="Directory for final Collins and Sivers plot outputs.",
    )
    parser.add_argument(
        "--noLowQ2",
        action="store_true",
        help="Skip the Q2 = 1 processing stage.",
    )
    parser.add_argument(
        "--no-print-plots",
        action="store_true",
        help="Run the plotting stage without writing PDFs.",
    )
    parser.add_argument(
        "--projected-lumi-fb",
        type=float,
        default=DEFAULT_PROJECTED_LUMINOSITY_FB,
        help="Projected integrated luminosity used for sample weighting and plot labels.",
    )
    parser.add_argument(
        "--beam-config",
        default=DEFAULT_BEAM_CONFIG,
        help="Beam-energy configuration used to select generated-luminosity weights and plot labels.",
    )
    parser.add_argument(
        "--force-unity-download-coverage",
        action="store_true",
        help="Ignore persisted download coverage metadata during the combine step and weight all Q2 samples as though coverage were 1.0.",
    )
    args = parser.parse_args()
    if "{min_q2}" not in args.q2_output_template:
        raise ValueError("--q2-output-template must contain '{min_q2}'")
    if not args.noLowQ2 and not args.q2_1_input:
        parser.error("--q2-1-input is required unless --noLowQ2 is set")
    return args


def main() -> int:
    """Entry point for the combined full workflow wrapper."""
    args = parse_args()
    q2_inputs = {
        1: args.q2_1_input if not args.noLowQ2 else None,
        10: args.q2_10_input,
        100: args.q2_100_input,
        1000: args.q2_1000_input,
    }
    run_full_workflow(
        q2_inputs=q2_inputs,
        q2_output_template=args.q2_output_template,
        combined_output=args.combined_output,
        asymmetry_dir=args.asymmetry_dir,
        result_dir=args.result_dir,
        print_plots=not args.no_print_plots,
        projected_lumi_fb=args.projected_lumi_fb,
        beam_config=args.beam_config,
        force_unity_download_coverage=args.force_unity_download_coverage,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
