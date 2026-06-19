#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

DEFAULT_Q2_1_DID='epic:/RECO/26.04.1/epic_craterlake/DIS/pythia6.428-1.0/NC/noRad/ep/10x130/q2_1to10'
DEFAULT_Q2_10_DID='epic:/RECO/26.04.1/epic_craterlake/DIS/pythia6.428-1.0/NC/noRad/ep/10x130/q2_10to100'
DEFAULT_Q2_100_DID='epic:/RECO/26.04.1/epic_craterlake/DIS/pythia6.428-1.0/NC/noRad/ep/10x130/q2_100to1000'
DEFAULT_Q2_1000_DID='epic:/RECO/26.04.1/epic_craterlake/DIS/pythia6.428-1.0/NC/noRad/ep/10x130/q2_1000to10000'

WORKDIR="/work/agv7/collins_sivers_jet_combined_workdir"
SBATCH_TIME="02:00:00"
SBATCH_MEM="16G"
SBATCH_CPUS="4"
EIC_SHELL=""
TEST_FILE_LIMIT=5
TEST_MODE=0
LOCAL_ONLY=0
DRY_RUN=0
QUIET=0
NO_LOW_Q2=0
PROJECTED_LUMI_FB="10"
BEAM_CONFIG="10x130"
FORCE_UNITY_DOWNLOAD_COVERAGE=0
ONLY_Q2_VALUES=()
Q2_1_DID=""
Q2_10_DID=""
Q2_100_DID=""
Q2_1000_DID=""
SBATCH_PARTITION=""
SBATCH_ACCOUNT=""

usage() {
  cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Options:
  --workdir DIR            Local staging directory for downloaded ROOT files and outputs.
  --q2-1-did DID           Override the DID for the Q2=1 dataset.
  --q2-10-did DID          Override the DID for the Q2=10 dataset.
  --q2-100-did DID         Override the DID for the Q2=100 dataset.
  --q2-1000-did DID        Override the DID for the Q2=1000 dataset.
  --partition NAME         SLURM partition for sbatch.
  --account NAME           SLURM account for sbatch.
  --time TIME              SLURM runtime (default: ${SBATCH_TIME}).
  --mem MEM                SLURM memory (default: ${SBATCH_MEM}).
  --cpus-per-task INT      SLURM CPUs per task (default: ${SBATCH_CPUS}).
  --eic-shell PATH         eic-shell launcher to use inside the batch job.
  --projected-lumi-fb VAL  Projected luminosity in fb^-1 used for weighting and plot labels.
  --beam-config NAME       Generated-luminosity table to use (default: ${BEAM_CONFIG}).
  --force-unity-download-coverage
                         Ignore persisted download coverage metadata in the combine step and weight samples as though coverage were 1.0.
  --test                   Download a small number of files and run locally.
  --test-files N           Number of files per Q2 range in test mode (default: ${TEST_FILE_LIMIT}).
  --noLowQ2                Skip downloading and running the Q2 = 1 sample.
  --only-q2 N              Rebuild only the selected Q2 sample in preprocess. Repeat to run multiple samples.
  --local-only             Run the full workflow immediately instead of submitting sbatch.
  --dry-run                Print actions without running them.
  --quiet                  Minimize logging output.
  -h, --help               Print this message.

Notes:
  This wrapper now orchestrates both stages:
  1. download + preprocess to reduced skim trees
  2. run the main analysis workflow on those skim trees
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

resolve_eic_shell() {
  if [[ -n "$EIC_SHELL" ]]; then
    [[ -x "$EIC_SHELL" ]] || die "Configured eic-shell is not executable: $EIC_SHELL"
    return
  fi

  local candidate
  for candidate in \
    "$(dirname "$REPO_ROOT")/eic-shell" \
    "$HOME/eic/eic-shell"
  do
    if [[ -x "$candidate" ]]; then
      EIC_SHELL="$candidate"
      return
    fi
  done

  if candidate=$(command -v eic-shell 2>/dev/null); then
    EIC_SHELL="$candidate"
    return
  fi

  die "Could not find eic-shell. Use --eic-shell PATH or install it at \$HOME/eic/eic-shell."
}

validate_only_q2_values() {
  if [[ ${#ONLY_Q2_VALUES[@]} -eq 0 ]]; then
    return
  fi

  local q2
  for q2 in "${ONLY_Q2_VALUES[@]}"; do
    case "$q2" in
      1|10|100|1000)
        ;;
      *)
        die "--only-q2 must be one of: 1, 10, 100, 1000"
        ;;
    esac
  done

  if [[ "$NO_LOW_Q2" -eq 1 ]]; then
    for q2 in "${ONLY_Q2_VALUES[@]}"; do
      if [[ "$q2" == "1" ]]; then
        die "--noLowQ2 cannot be combined with --only-q2 1"
      fi
    done
  fi
}

generate_sbatch_script() {
  local eic_shell=$1
  local script_path="${WORKDIR}/run_collins_sivers_slurm.sbatch"

  cat > "$script_path" <<EOF
#!/usr/bin/env bash
#SBATCH --job-name=CollinsSiversCombined
#SBATCH --output=${WORKDIR}/slurm-%j.out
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

  cat >> "$script_path" <<EOF

set -euo pipefail
cd "$REPO_ROOT"
EOF

  printf 'echo %q\n' "EIC shell: $eic_shell" >> "$script_path"
  printf '%q ' "$eic_shell" -- "$REPO_ROOT/run_collins_sivers_preprocess.sh" --workdir "$WORKDIR" --local-only >> "$script_path"
  if [[ "$NO_LOW_Q2" -eq 1 ]]; then
    printf '%q ' --noLowQ2 >> "$script_path"
  fi
  local q2
  for q2 in "${ONLY_Q2_VALUES[@]}"; do
    printf '%q %q ' --only-q2 "$q2" >> "$script_path"
  done
  if [[ "$TEST_MODE" -eq 1 ]]; then
    printf '%q %q ' --test-files "$TEST_FILE_LIMIT" >> "$script_path"
  fi
  if [[ -n "$Q2_1_DID" ]]; then
    printf '%q %q ' --q2-1-did "$Q2_1_DID" >> "$script_path"
  fi
  if [[ -n "$Q2_10_DID" ]]; then
    printf '%q %q ' --q2-10-did "$Q2_10_DID" >> "$script_path"
  fi
  if [[ -n "$Q2_100_DID" ]]; then
    printf '%q %q ' --q2-100-did "$Q2_100_DID" >> "$script_path"
  fi
  if [[ -n "$Q2_1000_DID" ]]; then
    printf '%q %q ' --q2-1000-did "$Q2_1000_DID" >> "$script_path"
  fi
  if [[ "$QUIET" -eq 1 ]]; then
    printf '%q ' --quiet >> "$script_path"
  fi
  printf '\n' >> "$script_path"

  printf '%q ' "$eic_shell" -- "$REPO_ROOT/run_collins_sivers_analysis.sh" --workdir "$WORKDIR" --local-only >> "$script_path"
  if [[ "$NO_LOW_Q2" -eq 1 ]]; then
    printf '%q ' --noLowQ2 >> "$script_path"
  fi
  printf '%q %q ' --projected-lumi-fb "$PROJECTED_LUMI_FB" >> "$script_path"
  printf '%q %q ' --beam-config "$BEAM_CONFIG" >> "$script_path"
  if [[ "$FORCE_UNITY_DOWNLOAD_COVERAGE" -eq 1 ]]; then
    printf '%q ' --force-unity-download-coverage >> "$script_path"
  fi
  if [[ "$TEST_MODE" -eq 1 ]]; then
    printf '%q %q ' --test-files "$TEST_FILE_LIMIT" >> "$script_path"
  fi
  if [[ "$QUIET" -eq 1 ]]; then
    printf '%q ' --quiet >> "$script_path"
  fi
  printf '\n' >> "$script_path"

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
      --q2-1-did)
        Q2_1_DID="$2"
        shift 2
        ;;
      --q2-10-did)
        Q2_10_DID="$2"
        shift 2
        ;;
      --q2-100-did)
        Q2_100_DID="$2"
        shift 2
        ;;
      --q2-1000-did)
        Q2_1000_DID="$2"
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
      --eic-shell)
        EIC_SHELL="$2"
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
      --only-q2)
        ONLY_Q2_VALUES+=("$2")
        shift 2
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

  validate_only_q2_values
  mkdir -p "$WORKDIR"

  local preprocess_cmd=(
    "$REPO_ROOT/run_collins_sivers_preprocess.sh"
    --workdir "$WORKDIR"
    --local-only
  )
  local analysis_cmd=(
    "$REPO_ROOT/run_collins_sivers_analysis.sh"
    --workdir "$WORKDIR"
    --local-only
    --projected-lumi-fb "$PROJECTED_LUMI_FB"
    --beam-config "$BEAM_CONFIG"
  )

  if [[ "$NO_LOW_Q2" -eq 1 ]]; then
    preprocess_cmd+=(--noLowQ2)
    analysis_cmd+=(--noLowQ2)
  fi
  local q2
  for q2 in "${ONLY_Q2_VALUES[@]}"; do
    preprocess_cmd+=(--only-q2 "$q2")
  done
  if [[ -n "$Q2_1_DID" ]]; then
    preprocess_cmd+=(--q2-1-did "$Q2_1_DID")
  fi
  if [[ -n "$Q2_10_DID" ]]; then
    preprocess_cmd+=(--q2-10-did "$Q2_10_DID")
  fi
  if [[ -n "$Q2_100_DID" ]]; then
    preprocess_cmd+=(--q2-100-did "$Q2_100_DID")
  fi
  if [[ -n "$Q2_1000_DID" ]]; then
    preprocess_cmd+=(--q2-1000-did "$Q2_1000_DID")
  fi
  if [[ "$TEST_MODE" -eq 1 ]]; then
    preprocess_cmd+=(--test)
    analysis_cmd+=(--test)
    preprocess_cmd+=(--test-files "$TEST_FILE_LIMIT")
    analysis_cmd+=(--test-files "$TEST_FILE_LIMIT")
  fi
  if [[ "$QUIET" -eq 1 ]]; then
    preprocess_cmd+=(--quiet)
    analysis_cmd+=(--quiet)
  fi
  if [[ "$FORCE_UNITY_DOWNLOAD_COVERAGE" -eq 1 ]]; then
    analysis_cmd+=(--force-unity-download-coverage)
  fi

  if [[ ${#ONLY_Q2_VALUES[@]} -gt 0 ]]; then
    log "Preprocess-only Q2 selection: ${ONLY_Q2_VALUES[*]}"
  fi

  if [[ "$LOCAL_ONLY" -eq 1 ]]; then
    if [[ "$DRY_RUN" -eq 1 ]]; then
      printf 'DRY RUN:'
      printf ' %q' "${preprocess_cmd[@]}"
      printf '\n'
      printf 'DRY RUN:'
      printf ' %q' "${analysis_cmd[@]}"
      printf '\n'
    else
      "${preprocess_cmd[@]}"
      "${analysis_cmd[@]}"
    fi
  else
    resolve_eic_shell
    local sbatch_script
    sbatch_script=$(generate_sbatch_script "$EIC_SHELL")
    if [[ "$DRY_RUN" -eq 1 ]]; then
      log "Using eic-shell: $EIC_SHELL"
      log "DRY RUN: would submit sbatch $sbatch_script"
    else
      log "Using eic-shell: $EIC_SHELL"
      sbatch "$sbatch_script"
    fi
  fi
}

main "$@"
