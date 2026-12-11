#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

WORKDIR="/work/agv7/collins_sivers_jet_combined_workdir"
OUTPUT_DIR=""
PYTHON_BIN="python"
SBATCH_TIME="04:00:00"
SBATCH_MEM="32G"
SBATCH_CPUS="8"
SBATCH_PARTITION=""
SBATCH_ACCOUNT=""
RUN_NAME=""
EPOCHS="40"
BATCH_SIZE="128"
GRADIENT_ACCUMULATION_STEPS="1"
LEARNING_RATE="0.001"
WEIGHT_DECAY="0.0001"
MODEL_DIM="128"
NUM_HEADS="4"
NUM_SAB_LAYERS="2"
PDG_EMBEDDING_DIM="16"
DROPOUT="0.1"
EARLY_STOPPING_PATIENCE="8"
NUM_WORKERS="0"
SEED="1337"
DEVICE="auto"
PROJECTED_LUMI_FB="10"
BEAM_CONFIG="10x130"
MAX_JETS_PER_Q2=""
MAX_CONSTITUENTS_PER_JET=""
MAX_EVENT_HADRONS_PER_JET=""
LOCAL_ONLY=0
DRY_RUN=0
QUIET=0
ONLY_Q2_VALUES=()
TRAINING_INPUTS=()

usage() {
  cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Options:
  --workdir DIR                     Directory containing q2_*_training.root files.
  --training-input PATH             Explicit q2_*_training.root input. Repeat to override discovery.
  --only-q2 N                       Restrict training to one Q2 sample. Repeat to use multiple samples.
  --output-dir DIR                  Directory where run artifacts will be written.
  --run-name NAME                   Optional run name.
  --python PATH                     Python executable to use inside the job (default: ${PYTHON_BIN}).
  --partition NAME                  SLURM partition for sbatch.
  --account NAME                    SLURM account for sbatch.
  --time TIME                       SLURM runtime (default: ${SBATCH_TIME}).
  --mem MEM                         SLURM memory (default: ${SBATCH_MEM}).
  --cpus-per-task N                 SLURM CPUs per task (default: ${SBATCH_CPUS}).
  --epochs N                        Training epochs (default: ${EPOCHS}).
  --batch-size N                    Mini-batch size (default: ${BATCH_SIZE}).
  --gradient-accumulation-steps N   Micro-batches per optimizer step (default: ${GRADIENT_ACCUMULATION_STEPS}).
  --learning-rate VAL               Adam learning rate (default: ${LEARNING_RATE}).
  --weight-decay VAL                Adam weight decay (default: ${WEIGHT_DECAY}).
  --model-dim N                     Hidden width per branch (default: ${MODEL_DIM}).
  --num-heads N                     Attention heads per block (default: ${NUM_HEADS}).
  --num-sab-layers N                Self-attention blocks per branch (default: ${NUM_SAB_LAYERS}).
  --pdg-embedding-dim N             PDG embedding size (default: ${PDG_EMBEDDING_DIM}).
  --dropout VAL                     Dropout rate (default: ${DROPOUT}).
  --early-stopping-patience N       Validation patience (default: ${EARLY_STOPPING_PATIENCE}).
  --num-workers N                   DataLoader workers (default: ${NUM_WORKERS}).
  --seed N                          Random seed (default: ${SEED}).
  --device NAME                     Training device: auto, cpu, or cuda.
  --projected-lumi-fb VAL           Projected luminosity in fb^-1 for q2 weighting.
  --beam-config NAME                Generated-luminosity table key (default: ${BEAM_CONFIG}).
  --max-jets-per-q2 N               Optional per-file jet limit.
  --max-constituents-per-jet N      Optional cap on constituents per jet.
  --max-event-hadrons-per-jet N     Optional cap on event hadrons per jet.
  --local-only                      Run immediately instead of submitting sbatch.
  --dry-run                         Print the command or sbatch script path without running it.
  --quiet                           Minimize logging output.
  -h, --help                        Print this message.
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
}

build_local_command() {
  local cmd=(
    "$REPO_ROOT/run_parton_classifier_training.sh"
    --workdir "$WORKDIR"
    --output-dir "$OUTPUT_DIR"
    --python "$PYTHON_BIN"
    --epochs "$EPOCHS"
    --batch-size "$BATCH_SIZE"
    --gradient-accumulation-steps "$GRADIENT_ACCUMULATION_STEPS"
    --learning-rate "$LEARNING_RATE"
    --weight-decay "$WEIGHT_DECAY"
    --model-dim "$MODEL_DIM"
    --num-heads "$NUM_HEADS"
    --num-sab-layers "$NUM_SAB_LAYERS"
    --pdg-embedding-dim "$PDG_EMBEDDING_DIM"
    --dropout "$DROPOUT"
    --early-stopping-patience "$EARLY_STOPPING_PATIENCE"
    --num-workers "$NUM_WORKERS"
    --seed "$SEED"
    --device "$DEVICE"
    --projected-lumi-fb "$PROJECTED_LUMI_FB"
    --beam-config "$BEAM_CONFIG"
  )

  if [[ -n "$RUN_NAME" ]]; then
    cmd+=(--run-name "$RUN_NAME")
  fi
  if [[ -n "$MAX_JETS_PER_Q2" ]]; then
    cmd+=(--max-jets-per-q2 "$MAX_JETS_PER_Q2")
  fi
  if [[ -n "$MAX_CONSTITUENTS_PER_JET" ]]; then
    cmd+=(--max-constituents-per-jet "$MAX_CONSTITUENTS_PER_JET")
  fi
  if [[ -n "$MAX_EVENT_HADRONS_PER_JET" ]]; then
    cmd+=(--max-event-hadrons-per-jet "$MAX_EVENT_HADRONS_PER_JET")
  fi

  local q2
  for q2 in "${ONLY_Q2_VALUES[@]}"; do
    cmd+=(--only-q2 "$q2")
  done

  local input_path
  for input_path in "${TRAINING_INPUTS[@]}"; do
    cmd+=(--training-input "$input_path")
  done

  printf '%q ' "${cmd[@]}"
}

generate_sbatch_script() {
  local script_path="${OUTPUT_DIR}/run_parton_classifier.sbatch"

  mkdir -p "$OUTPUT_DIR"

  cat > "$script_path" <<EOF
#!/usr/bin/env bash
#SBATCH --job-name=PartonSetTransformer
#SBATCH --output=${OUTPUT_DIR}/slurm-%j.out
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
$(build_local_command)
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
      --training-input)
        TRAINING_INPUTS+=("$2")
        shift 2
        ;;
      --only-q2)
        ONLY_Q2_VALUES+=("$2")
        shift 2
        ;;
      --output-dir)
        OUTPUT_DIR="$2"
        shift 2
        ;;
      --run-name)
        RUN_NAME="$2"
        shift 2
        ;;
      --python)
        PYTHON_BIN="$2"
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
      --epochs)
        EPOCHS="$2"
        shift 2
        ;;
      --batch-size)
        BATCH_SIZE="$2"
        shift 2
        ;;
      --gradient-accumulation-steps)
        GRADIENT_ACCUMULATION_STEPS="$2"
        shift 2
        ;;
      --learning-rate)
        LEARNING_RATE="$2"
        shift 2
        ;;
      --weight-decay)
        WEIGHT_DECAY="$2"
        shift 2
        ;;
      --model-dim)
        MODEL_DIM="$2"
        shift 2
        ;;
      --num-heads)
        NUM_HEADS="$2"
        shift 2
        ;;
      --num-sab-layers)
        NUM_SAB_LAYERS="$2"
        shift 2
        ;;
      --pdg-embedding-dim)
        PDG_EMBEDDING_DIM="$2"
        shift 2
        ;;
      --dropout)
        DROPOUT="$2"
        shift 2
        ;;
      --early-stopping-patience)
        EARLY_STOPPING_PATIENCE="$2"
        shift 2
        ;;
      --num-workers)
        NUM_WORKERS="$2"
        shift 2
        ;;
      --seed)
        SEED="$2"
        shift 2
        ;;
      --device)
        DEVICE="$2"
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
      --max-jets-per-q2)
        MAX_JETS_PER_Q2="$2"
        shift 2
        ;;
      --max-constituents-per-jet)
        MAX_CONSTITUENTS_PER_JET="$2"
        shift 2
        ;;
      --max-event-hadrons-per-jet)
        MAX_EVENT_HADRONS_PER_JET="$2"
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
        usage
        die "unknown option: $1"
        ;;
    esac
  done

  validate_only_q2_values
  if [[ -z "$OUTPUT_DIR" ]]; then
    OUTPUT_DIR="$WORKDIR/parton_classifier_runs"
  fi

  if [[ "$LOCAL_ONLY" -eq 1 ]]; then
    if [[ "$DRY_RUN" -eq 1 ]]; then
      printf 'DRY RUN: '
      build_local_command
      printf '\n'
      exit 0
    fi
    log "Running parton-classifier training locally"
    local cmd=(
      bash "$REPO_ROOT/run_parton_classifier_training.sh"
      --workdir "$WORKDIR"
      --output-dir "$OUTPUT_DIR"
      --python "$PYTHON_BIN"
      --epochs "$EPOCHS"
      --batch-size "$BATCH_SIZE"
      --gradient-accumulation-steps "$GRADIENT_ACCUMULATION_STEPS"
      --learning-rate "$LEARNING_RATE"
      --weight-decay "$WEIGHT_DECAY"
      --model-dim "$MODEL_DIM"
      --num-heads "$NUM_HEADS"
      --num-sab-layers "$NUM_SAB_LAYERS"
      --pdg-embedding-dim "$PDG_EMBEDDING_DIM"
      --dropout "$DROPOUT"
      --early-stopping-patience "$EARLY_STOPPING_PATIENCE"
      --num-workers "$NUM_WORKERS"
      --seed "$SEED"
      --device "$DEVICE"
      --projected-lumi-fb "$PROJECTED_LUMI_FB"
      --beam-config "$BEAM_CONFIG"
    )
    if [[ -n "$RUN_NAME" ]]; then
      cmd+=(--run-name "$RUN_NAME")
    fi
    if [[ -n "$MAX_JETS_PER_Q2" ]]; then
      cmd+=(--max-jets-per-q2 "$MAX_JETS_PER_Q2")
    fi
    if [[ -n "$MAX_CONSTITUENTS_PER_JET" ]]; then
      cmd+=(--max-constituents-per-jet "$MAX_CONSTITUENTS_PER_JET")
    fi
    if [[ -n "$MAX_EVENT_HADRONS_PER_JET" ]]; then
      cmd+=(--max-event-hadrons-per-jet "$MAX_EVENT_HADRONS_PER_JET")
    fi
    local q2
    for q2 in "${ONLY_Q2_VALUES[@]}"; do
      cmd+=(--only-q2 "$q2")
    done
    local input_path
    for input_path in "${TRAINING_INPUTS[@]}"; do
      cmd+=(--training-input "$input_path")
    done
    "${cmd[@]}"
    exit 0
  fi

  local sbatch_script
  sbatch_script=$(generate_sbatch_script)
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "DRY RUN: sbatch $sbatch_script"
    exit 0
  fi
  log "Submitting ${sbatch_script}"
  sbatch "$sbatch_script"
}

main "$@"
