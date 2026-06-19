#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

WORKDIR="/work/agv7/collins_sivers_jet_combined_workdir"
SBATCH_TIME="02:00:00"
SBATCH_MEM="16G"
SBATCH_CPUS="4"
TEST_MODE=0
LOCAL_ONLY=0
DRY_RUN=0
QUIET=0
NO_LOW_Q2=0
PROJECTED_LUMI_FB="10"
BEAM_CONFIG="10x130"
FORCE_UNITY_DOWNLOAD_COVERAGE=0
Q2_1_INPUT=""
Q2_10_INPUT=""
Q2_100_INPUT=""
Q2_1000_INPUT=""
TEST_FILE_LIMIT=5
SBATCH_PARTITION=""
SBATCH_ACCOUNT=""

usage() {
  cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Options:
  --workdir DIR            Directory containing the skim ROOT files and analysis outputs.
  --q2-1-input PATH        Override the skim input for the Q2=1 sample.
  --q2-10-input PATH       Override the skim input for the Q2=10 sample.
  --q2-100-input PATH      Override the skim input for the Q2=100 sample.
  --q2-1000-input PATH     Override the skim input for the Q2=1000 sample.
  --partition NAME         SLURM partition for sbatch.
  --account NAME           SLURM account for sbatch.
  --time TIME              SLURM runtime (default: ${SBATCH_TIME}).
  --mem MEM                SLURM memory (default: ${SBATCH_MEM}).
  --cpus-per-task INT      SLURM CPUs per task (default: ${SBATCH_CPUS}).
  --projected-lumi-fb VAL  Projected luminosity in fb^-1 used for weighting and plot labels.
  --beam-config NAME       Generated-luminosity table to use (default: ${BEAM_CONFIG}).
  --force-unity-download-coverage
                         Ignore persisted download coverage metadata in the combine step and weight samples as though coverage were 1.0.
  --test                   Run locally instead of submitting via sbatch.
  --test-files N           Compatibility option retained for CLI symmetry; unused once skim files exist.
  --noLowQ2                Skip the Q2 = 1 skim input.
  --local-only             Run the workflow immediately instead of submitting sbatch.
  --dry-run                Print actions without running them.
  --quiet                  Minimize logging output.
  -h, --help               Print this message.
EOF
}

log() {
  if [[ "$QUIET" -eq 0 ]]; then
    echo "$@"
  fi
}

die() {
  echo "ERROR: $*" >&2
  exit 1
}

ensure_environment() {
  if ! command -v python >/dev/null 2>&1; then
    die "python not found in PATH. Please load the EIC environment first, e.g. ./eic-shell"
  fi
}

generate_sbatch_script() {
  local q2_1_input=$1
  local q2_10_input=$2
  local q2_100_input=$3
  local q2_1000_input=$4
  local no_low_q2=$5
  local script_path="${WORKDIR}/run_collins_sivers_analysis.sbatch"

  cat > "$script_path" <<EOF
#!/usr/bin/env bash
#SBATCH --job-name=CollinsSiversAnalysis
#SBATCH --output=${WORKDIR}/slurm-analysis-%j.out
#SBATCH --time=${SBATCH_TIME}
#SBATCH --mem=${SBATCH_MEM}
#SBATCH --cpus-per-task=${SBATCH_CPUS}
EOF
  if [[ -n "$SBATCH_PARTITION" ]]; then
    printf '%s\n' "#SBATCH --partition=${SBATCH_PARTITION}" >> "$script_path"
  fi
  if [[ -n "$SBATCH_ACCOUNT" ]]; then
    printf '%s\n' "#SBATCH --account=${SBATCH_ACCOUNT}" >> "$script_path"
  fi

  local first_arg
  if [[ "$no_low_q2" -eq 1 ]]; then
    first_arg=$(printf '  --noLowQ2 \\\n')
  else
    first_arg=$(printf '  --q2-1-input "%s" \\\n' "$q2_1_input")
  fi
  local force_unity_arg=""
  if [[ "$FORCE_UNITY_DOWNLOAD_COVERAGE" -eq 1 ]]; then
    force_unity_arg=$(printf '  --force-unity-download-coverage \\\n')
  fi

  cat >> "$script_path" <<EOF

set -euo pipefail
cd "$REPO_ROOT"
python run_collins_sivers_workflow.py \
${first_arg}  --q2-10-input "$q2_10_input" \
  --q2-100-input "$q2_100_input" \
  --q2-1000-input "$q2_1000_input" \
  --projected-lumi-fb "$PROJECTED_LUMI_FB" \
  --beam-config "$BEAM_CONFIG" \
${force_unity_arg}  --q2-output-template "$WORKDIR/Q2_{min_q2}.root" \
  --combined-output "$WORKDIR/CombinedCollinsSiversJetSimulation.root" \
  --asymmetry-dir "$WORKDIR/asymmetry" \
  --result-dir "$WORKDIR/resultPlots"
EOF
  chmod +x "$script_path"
  echo "$script_path"
}

main() {
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --workdir)
        WORKDIR="$2"
        shift 2
        ;;
      --q2-1-input)
        Q2_1_INPUT="$2"
        shift 2
        ;;
      --q2-10-input)
        Q2_10_INPUT="$2"
        shift 2
        ;;
      --q2-100-input)
        Q2_100_INPUT="$2"
        shift 2
        ;;
      --q2-1000-input)
        Q2_1000_INPUT="$2"
        shift 2
        ;;
      --partition)
        SBATCH_PARTITION="$2"
        shift 2
        ;;
      --account)
        SBATCH_ACCOUNT="$2"
        shift 2
        ;;
      --time)
        SBATCH_TIME="$2"
        shift 2
        ;;
      --mem)
        SBATCH_MEM="$2"
        shift 2
        ;;
      --cpus-per-task)
        SBATCH_CPUS="$2"
        shift 2
        ;;
      --projected-lumi-fb)
        PROJECTED_LUMI_FB="$2"
        shift 2
        ;;
      --beam-config)
        BEAM_CONFIG="$2"
        shift 2
        ;;
      --force-unity-download-coverage)
        FORCE_UNITY_DOWNLOAD_COVERAGE=1
        shift
        ;;
      --test)
        TEST_MODE=1
        LOCAL_ONLY=1
        shift
        ;;
      --test-files)
        TEST_FILE_LIMIT="$2"
        shift 2
        ;;
      --noLowQ2)
        NO_LOW_Q2=1
        shift
        ;;
      --local-only)
        LOCAL_ONLY=1
        shift
        ;;
      --dry-run)
        DRY_RUN=1
        shift
        ;;
      --quiet)
        QUIET=1
        shift
        ;;
      -h|--help)
        usage
        exit 0
        ;;
      *)
        die "Unknown option: $1"
        ;;
    esac
  done

  ensure_environment
  mkdir -p "$WORKDIR"

  local q2_1_input=${Q2_1_INPUT:-$WORKDIR/q2_1_skim.root}
  local q2_10_input=${Q2_10_INPUT:-$WORKDIR/q2_10_skim.root}
  local q2_100_input=${Q2_100_INPUT:-$WORKDIR/q2_100_skim.root}
  local q2_1000_input=${Q2_1000_INPUT:-$WORKDIR/q2_1000_skim.root}

  if [[ "$TEST_MODE" -eq 1 ]]; then
    log "Test mode keeps the analysis local. The --test-files value (${TEST_FILE_LIMIT}) is ignored for skim inputs."
  fi

  log "Using workdir: $WORKDIR"
  log "Projected luminosity: ${PROJECTED_LUMI_FB} fb-1"
  log "Beam config: $BEAM_CONFIG"
  log "Force unity download coverage: $FORCE_UNITY_DOWNLOAD_COVERAGE"
  log "Q2=1 skim: $q2_1_input"
  log "Q2=10 skim: $q2_10_input"
  log "Q2=100 skim: $q2_100_input"
  log "Q2=1000 skim: $q2_1000_input"

  if [[ "$LOCAL_ONLY" -eq 1 ]]; then
    local cmd=(
      python run_collins_sivers_workflow.py
      --q2-10-input "$q2_10_input"
      --q2-100-input "$q2_100_input"
      --q2-1000-input "$q2_1000_input"
      --projected-lumi-fb "$PROJECTED_LUMI_FB"
      --beam-config "$BEAM_CONFIG"
      --q2-output-template "$WORKDIR/Q2_{min_q2}.root"
      --combined-output "$WORKDIR/CombinedCollinsSiversJetSimulation.root"
      --asymmetry-dir "$WORKDIR/asymmetry"
      --result-dir "$WORKDIR/resultPlots"
    )
    if [[ "$FORCE_UNITY_DOWNLOAD_COVERAGE" -eq 1 ]]; then
      cmd+=(--force-unity-download-coverage)
    fi
    if [[ "$NO_LOW_Q2" -eq 0 ]]; then
      cmd+=(--q2-1-input "$q2_1_input")
    else
      cmd+=(--noLowQ2)
    fi
    if [[ "$DRY_RUN" -eq 1 ]]; then
      printf 'DRY RUN:'
      printf ' %q' "${cmd[@]}"
      printf '\n'
    else
      (
        cd "$REPO_ROOT"
        "${cmd[@]}"
      )
    fi
  else
    local sbatch_script
    sbatch_script=$(generate_sbatch_script "$q2_1_input" "$q2_10_input" "$q2_100_input" "$q2_1000_input" "$NO_LOW_Q2")
    if [[ "$DRY_RUN" -eq 1 ]]; then
      log "DRY RUN: would submit sbatch $sbatch_script"
    else
      sbatch "$sbatch_script"
    fi
  fi
}

main "$@"
