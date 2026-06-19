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
TEST_FILE_LIMIT=5
TEST_MODE=0
LOCAL_ONLY=0
DRY_RUN=0
QUIET=0
NO_LOW_Q2=0
MAX_EVENTS=""
ONLY_Q2_VALUES=()
Q2_1_DID=""
Q2_10_DID=""
Q2_100_DID=""
Q2_1000_DID=""
SBATCH_PARTITION=""
SBATCH_ACCOUNT=""
declare -A DOWNLOAD_TOTAL_COUNTS=()
declare -A DOWNLOAD_REQUESTED_COUNTS=()
declare -A DOWNLOAD_SUCCESS_COUNTS=()
declare -A DOWNLOAD_AVAILABLE_COUNTS=()
declare -A DOWNLOAD_FAILED_COUNTS=()
declare -A DOWNLOAD_COVERAGE_FRACTIONS=()

usage() {
  cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Options:
  --workdir DIR            Local staging directory for downloaded ROOT files and skim outputs.
  --q2-1-did DID           Override the DID for the Q2=1 dataset.
  --q2-10-did DID          Override the DID for the Q2=10 dataset.
  --q2-100-did DID         Override the DID for the Q2=100 dataset.
  --q2-1000-did DID        Override the DID for the Q2=1000 dataset.
  --partition NAME         SLURM partition for sbatch.
  --account NAME           SLURM account for sbatch.
  --time TIME              SLURM runtime (default: ${SBATCH_TIME}).
  --mem MEM                SLURM memory (default: ${SBATCH_MEM}).
  --cpus-per-task INT      SLURM CPUs per task (default: ${SBATCH_CPUS}).
  --test                   Download a small number of files and run locally.
  --test-files N           Number of files per Q2 range in test mode (default: ${TEST_FILE_LIMIT}).
  --noLowQ2                Skip downloading and skimming the Q2 = 1 sample.
  --only-q2 N              Run only the selected Q2 sample. Repeat to run multiple samples.
  --local-only             Run the preprocessing step immediately instead of submitting sbatch.
  --dry-run                Print actions without running them.
  --quiet                  Minimize logging output.
  -h, --help               Print this message.

Notes:
  This wrapper assumes the current shell already has the required EIC environment loaded
  and that \`rucio\`, \`xrdcp\`, and \`python\` are available on PATH.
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
  if ! command -v rucio >/dev/null 2>&1; then
    die "rucio not found in PATH. Please load the EIC environment first, e.g. ./eic-shell"
  fi
  if ! command -v xrdcp >/dev/null 2>&1; then
    die "xrdcp not found in PATH. Please load the EIC environment first, e.g. ./eic-shell"
  fi
  if ! command -v python >/dev/null 2>&1; then
    die "python not found in PATH. Please load the EIC environment first, e.g. ./eic-shell"
  fi
}

count_downloaded_files() {
  local dest=$1
  shift
  declare -A present_files=()
  local basename
  while IFS= read -r basename; do
    if [[ -n "$basename" ]]; then
      present_files["$basename"]=1
    fi
  done < <(find "$dest" -type f -printf '%f\n' 2>/dev/null)

  local downloaded_count=0
  local file_did
  for file_did in "$@"; do
    basename=${file_did##*/}
    if [[ -n "${present_files[$basename]:-}" ]]; then
      ((downloaded_count += 1))
    fi
  done

  echo "$downloaded_count"
}

resolve_root_pfn() {
  local file_did=$1
  local replica_output
  replica_output=$(rucio replica list file --protocols root --pfns --rses isopenaccess "$file_did") || return 1

  local pfn
  pfn=$(printf '%s\n' "$replica_output" | awk '{for (i = 1; i <= NF; ++i) if ($i ~ /^root:\/\//) {print $i; exit}}')
  [[ -n "$pfn" ]] || return 1

  echo "$pfn"
}

download_file_via_xrdcp() {
  local file_did=$1
  local dest=$2
  local basename=${file_did##*/}
  local target_path="${dest}/${basename}"

  if [[ -f "$target_path" ]]; then
    return 0
  fi

  local pfn
  pfn=$(resolve_root_pfn "$file_did") || return 1
  xrdcp -f "$pfn" "$target_path"
}

download_q2() {
  local q2=$1
  local did=$2
  local dest=$3
  mkdir -p "$dest"

  local raw_output
  raw_output=$(rucio list-files "$did")
  local all_files=()
  readarray -t all_files < <(
    printf '%s\n' "$raw_output" |
    awk -F'|' '/epic:/ {gsub(/^[[:space:]]+|[[:space:]]+$/, "", $2); if (length($2)) print $2}'
  )
  local files=("${all_files[@]}")
  local total_count=${#all_files[@]}
  if [[ "$TEST_MODE" -eq 1 && ${#files[@]} -gt "$TEST_FILE_LIMIT" ]]; then
    files=("${all_files[@]:0:${TEST_FILE_LIMIT}}")
  fi
  if [[ ${#files[@]} -eq 0 ]]; then
    die "No files found for DID ${did}"
  fi

  if [[ "$TEST_MODE" -eq 1 ]]; then
    log "Downloading up to ${TEST_FILE_LIMIT} files for Q2=${q2} from DID ${did} via xrdcp"
  else
    log "Downloading full dataset for Q2=${q2} from DID ${did} via xrdcp"
  fi

  local download_status=0
  local file_did
  for file_did in "${files[@]}"; do
    if ! download_file_via_xrdcp "$file_did" "$dest"; then
      download_status=1
      log "WARNING: Failed to resolve or download ${file_did} for Q2=${q2}"
    fi
  done

  local requested_count=${#files[@]}
  local successful_count
  successful_count=$(count_downloaded_files "$dest" "${files[@]}")
  local available_count
  available_count=$(count_downloaded_files "$dest" "${all_files[@]}")
  local failed_count=$((requested_count - successful_count))
  local coverage_fraction
  coverage_fraction=$(awk -v available="$available_count" -v total="$total_count" 'BEGIN {printf "%.12g", available / total}')

  DOWNLOAD_TOTAL_COUNTS["$q2"]=$total_count
  DOWNLOAD_REQUESTED_COUNTS["$q2"]=$requested_count
  DOWNLOAD_SUCCESS_COUNTS["$q2"]=$successful_count
  DOWNLOAD_AVAILABLE_COUNTS["$q2"]=$available_count
  DOWNLOAD_FAILED_COUNTS["$q2"]=$failed_count
  DOWNLOAD_COVERAGE_FRACTIONS["$q2"]=$coverage_fraction

  if [[ "$successful_count" -eq 0 ]]; then
    die "No files downloaded successfully for Q2=${q2} from DID ${did} (download exit code ${download_status})"
  fi

  if [[ "$failed_count" -gt 0 || "$download_status" -ne 0 ]]; then
    log "WARNING: Q2=${q2} download completed with failures: total=${total_count} requested=${requested_count} successful=${successful_count} available=${available_count} failed=${failed_count} coverage_fraction=${coverage_fraction} download_exit=${download_status}"
  else
    log "Q2=${q2} download summary: total=${total_count} requested=${requested_count} successful=${successful_count} available=${available_count} failed=${failed_count} coverage_fraction=${coverage_fraction}"
  fi
}

generate_sbatch_script() {
  local script_path="${WORKDIR}/run_collins_sivers_preprocess.sbatch"

  cat > "$script_path" <<EOF
#!/usr/bin/env bash
#SBATCH --job-name=CollinsSiversSkim
#SBATCH --output=${WORKDIR}/slurm-preprocess-%j.out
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

  local max_events_arg=""
  if [[ -n "$MAX_EVENTS" ]]; then
    max_events_arg=$(printf '  --max-events "%s" \\\n' "$MAX_EVENTS")
  fi
  local cmd_lines=()
  local q2
  for q2 in "${ONLY_Q2_VALUES[@]}"; do
    cmd_lines+=("  --only-q2 \"${q2}\" \\")
    cmd_lines+=("  --q2-${q2}-input \"$WORKDIR/q2_${q2}\" \\")
    cmd_lines+=("  --q2-${q2}-download-coverage \"${DOWNLOAD_COVERAGE_FRACTIONS[$q2]:-1.0}\" \\")
  done

  cat >> "$script_path" <<EOF

set -euo pipefail
cd "$REPO_ROOT"
python run_collins_sivers_preprocess.py \
$(printf '%s\n' "${cmd_lines[@]}")
${max_events_arg}  \
  --skim-output-template "$WORKDIR/q2_{min_q2}_skim.root" \
  --training-output-template "$WORKDIR/q2_{min_q2}_training.root"
EOF
  chmod +x "$script_path"
  echo "$script_path"
}

validate_only_q2_values() {
  if [[ ${#ONLY_Q2_VALUES[@]} -eq 0 ]]; then
    if [[ "$NO_LOW_Q2" -eq 1 ]]; then
      ONLY_Q2_VALUES=(10 100 1000)
    else
      ONLY_Q2_VALUES=(1 10 100 1000)
    fi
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

should_run_q2() {
  local target_q2=$1
  local q2
  for q2 in "${ONLY_Q2_VALUES[@]}"; do
    if [[ "$q2" == "$target_q2" ]]; then
      return 0
    fi
  done
  return 1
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

  ensure_environment
  validate_only_q2_values
  mkdir -p "$WORKDIR"

  local q2_1_did=${Q2_1_DID:-$DEFAULT_Q2_1_DID}
  local q2_10_did=${Q2_10_DID:-$DEFAULT_Q2_10_DID}
  local q2_100_did=${Q2_100_DID:-$DEFAULT_Q2_100_DID}
  local q2_1000_did=${Q2_1000_DID:-$DEFAULT_Q2_1000_DID}

  log "Assuming current shell environment already has rucio, xrdcp, and python configured"
  log "Using workdir: $WORKDIR"
  log "Max events per Q2 sample: ${MAX_EVENTS:-unlimited}"
  log "Q2=1 DID: $q2_1_did"
  log "Q2=10 DID: $q2_10_did"
  log "Q2=100 DID: $q2_100_did"
  log "Q2=1000 DID: $q2_1000_did"
  log "Selected Q2 samples: ${ONLY_Q2_VALUES[*]}"

  local q2_1_input="$WORKDIR/q2_1"
  local q2_10_input="$WORKDIR/q2_10"
  local q2_100_input="$WORKDIR/q2_100"
  local q2_1000_input="$WORKDIR/q2_1000"

  if should_run_q2 1; then
    if [[ "$DRY_RUN" -eq 1 ]]; then
      log "DRY RUN: would download Q2=1 data to $q2_1_input"
    else
      download_q2 1 "$q2_1_did" "$q2_1_input"
    fi
  fi
  if should_run_q2 10; then
    if [[ "$DRY_RUN" -eq 1 ]]; then
      log "DRY RUN: would download Q2=10 data to $q2_10_input"
    else
      download_q2 10 "$q2_10_did" "$q2_10_input"
    fi
  fi
  if should_run_q2 100; then
    if [[ "$DRY_RUN" -eq 1 ]]; then
      log "DRY RUN: would download Q2=100 data to $q2_100_input"
    else
      download_q2 100 "$q2_100_did" "$q2_100_input"
    fi
  fi
  if should_run_q2 1000; then
    if [[ "$DRY_RUN" -eq 1 ]]; then
      log "DRY RUN: would download Q2=1000 data to $q2_1000_input"
    else
      download_q2 1000 "$q2_1000_did" "$q2_1000_input"
    fi
  fi

  if [[ "$LOCAL_ONLY" -eq 1 ]]; then
    local cmd=(
      python run_collins_sivers_preprocess.py
      --skim-output-template "$WORKDIR/q2_{min_q2}_skim.root"
      --training-output-template "$WORKDIR/q2_{min_q2}_training.root"
    )
    if [[ -n "$MAX_EVENTS" ]]; then
      cmd+=(--max-events "$MAX_EVENTS")
    fi
    local q2
    for q2 in "${ONLY_Q2_VALUES[@]}"; do
      cmd+=(--only-q2 "$q2")
      cmd+=(--q2-"$q2"-input "$WORKDIR/q2_$q2")
      cmd+=(--q2-"$q2"-download-coverage "${DOWNLOAD_COVERAGE_FRACTIONS[$q2]:-1.0}")
    done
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
    sbatch_script=$(generate_sbatch_script)
    if [[ "$DRY_RUN" -eq 1 ]]; then
      log "DRY RUN: would submit sbatch $sbatch_script"
    else
      sbatch "$sbatch_script"
    fi
  fi
}

main "$@"
