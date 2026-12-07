#!/usr/bin/env bash
# Submit the Collins/Sivers pipeline as one preprocess job per Q2 sample,
# run one after another (each starts only after the previous one succeeds),
# followed by one analysis job that starts after the last preprocess job.
#
# Arguments are NOT passed through eic-shell on the sbatch line: eic-shell
# drops trailing options such as --only-q2. Instead, each job runs a small
# generated script (in WORKDIR) that contains the full command.
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

WORKDIR="/work/agv7/collins_sivers_jet_combined_workdir"
EIC_SHELL="${HOME}/eic/eic-shell"
PARTITION="common"
ACCOUNT="vossenlab"
PREPROCESS_TIME="2-00:00:00"
ANALYSIS_TIME="12:00:00"
MEM="16G"
CPUS="4"
PROJECTED_LUMI_FB="10"
BEAM_CONFIG="10x130"
NO_LOW_Q2=0
DRY_RUN=0
Q2_VALUES=(1 10 100 1000)

usage() {
  cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Submits one preprocess job per Q2 sample, chained one after another with
afterok dependencies, then one analysis job that depends on the last one.

Options:
  --workdir DIR           Staging/output directory (default: ${WORKDIR}).
  --preprocess-time T     Walltime per preprocess job (default: ${PREPROCESS_TIME}).
  --analysis-time T       Walltime for the analysis job (default: ${ANALYSIS_TIME}).
  --mem MEM               Memory per job (default: ${MEM}).
  --cpus-per-task N       CPUs per job (default: ${CPUS}).
  --projected-lumi-fb V   Projected luminosity in fb^-1 (default: ${PROJECTED_LUMI_FB}).
  --beam-config NAME      Generated-luminosity table (default: ${BEAM_CONFIG}).
  --noLowQ2               Skip the Q2 = 1 sample.
  --dry-run               Write the scripts and print actions, but do not submit.
  -h, --help              Show this help.
EOF
}

die() {
  echo "ERROR: $*" >&2
  exit 1
}

parse_args() {
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --workdir) WORKDIR="$2"; shift 2 ;;
      --preprocess-time) PREPROCESS_TIME="$2"; shift 2 ;;
      --analysis-time) ANALYSIS_TIME="$2"; shift 2 ;;
      --mem) MEM="$2"; shift 2 ;;
      --cpus-per-task) CPUS="$2"; shift 2 ;;
      --projected-lumi-fb) PROJECTED_LUMI_FB="$2"; shift 2 ;;
      --beam-config) BEAM_CONFIG="$2"; shift 2 ;;
      --noLowQ2) NO_LOW_Q2=1; shift ;;
      --dry-run) DRY_RUN=1; shift ;;
      -h|--help) usage; exit 0 ;;
      *) die "Unknown option: $1" ;;
    esac
  done

  if [[ "$NO_LOW_Q2" -eq 1 ]]; then
    Q2_VALUES=(10 100 1000)
  fi
}

# Writes a command script that eic-shell runs. Args: name, command line.
write_run_script() {
  local name=$1
  shift
  local path="${WORKDIR}/${name}.sh"
  {
    echo "#!/usr/bin/env bash"
    echo "set -euo pipefail"
    echo "cd \"${REPO_ROOT}\""
    printf '%s \\\n' "$@" | sed '$ s/ \\$//'
  } > "$path"
  chmod +x "$path"
  echo "$path"
}

write_sbatch() {
  # Args: job name, output name, time, run script path
  local jobname=$1
  local outname=$2
  local walltime=$3
  local run_script=$4
  local path="${WORKDIR}/${jobname}.sbatch"
  cat > "$path" <<EOF
#!/usr/bin/env bash
#SBATCH --job-name=${jobname}
#SBATCH --output=${WORKDIR}/slurm-${outname}-%j.out
#SBATCH --time=${walltime}
#SBATCH --mem=${MEM}
#SBATCH --cpus-per-task=${CPUS}
#SBATCH --partition=${PARTITION}
#SBATCH --account=${ACCOUNT}

set -euo pipefail
echo "EIC shell: ${EIC_SHELL}"
"${EIC_SHELL}" -- "${run_script}"
EOF
  chmod +x "$path"
  echo "$path"
}

main() {
  parse_args "$@"

  mkdir -p "$WORKDIR"
  [[ -x "$EIC_SHELL" ]] || die "eic-shell is not executable: $EIC_SHELL"

  local noq2_flag=""
  if [[ "$NO_LOW_Q2" -eq 1 ]]; then
    noq2_flag=" --noLowQ2"
  fi

  local prev=""
  local q2 run_script sbatch_path job_id
  for q2 in "${Q2_VALUES[@]}"; do
    run_script=$(write_run_script "preprocess_q2_${q2}_run" \
      "./run_collins_sivers_preprocess.sh --workdir ${WORKDIR} --local-only --only-q2 ${q2}")
    sbatch_path=$(write_sbatch "CSJ-pre-q2-${q2}" "preprocess-q2-${q2}" "$PREPROCESS_TIME" "$run_script")
    if [[ "$DRY_RUN" -eq 1 ]]; then
      echo "DRY RUN: would submit preprocess Q2=${q2}: ${sbatch_path} (after: ${prev:-none})"
      prev="DRY"
      continue
    fi
    if [[ -z "$prev" ]]; then
      job_id=$(sbatch --parsable "$sbatch_path")
    else
      job_id=$(sbatch --parsable --dependency=afterok:"$prev" "$sbatch_path")
    fi
    prev="$job_id"
    echo "Submitted preprocess Q2=${q2}: job ${job_id}"
  done

  local analysis_run analysis_sbatch
  analysis_run=$(write_run_script "analysis_run" \
    "./run_collins_sivers_analysis.sh --workdir ${WORKDIR} --local-only --projected-lumi-fb ${PROJECTED_LUMI_FB} --beam-config ${BEAM_CONFIG}${noq2_flag}")
  analysis_sbatch=$(write_sbatch "CSJ-analysis" "analysis" "$ANALYSIS_TIME" "$analysis_run")
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "DRY RUN: would submit analysis after last preprocess: ${analysis_sbatch}"
    return
  fi
  local analysis_id
  analysis_id=$(sbatch --parsable --dependency=afterok:"$prev" "$analysis_sbatch")
  echo "Submitted analysis: job ${analysis_id} (afterok:${prev})"
}

main "$@"
