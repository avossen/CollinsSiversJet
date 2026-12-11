# Parton Classifier Training

This pipeline trains a three-branch set-transformer classifier to predict the
jet-initiating parton PDG code from the training ROOT files produced by the
Collins/Sivers preprocessing stage.

The implementation is in:
- `train_parton_set_transformer.py`
- `predict_parton_set_transformer.py`
- `run_parton_classifier_training.sh`
- `run_parton_classifier_slurm.sh`

Detailed architecture notes are in `SET_TRANSFORMER_ARCHITECTURE.txt`.

## Inputs

By default the trainer discovers `q2_*_training.root` files under a work
directory. Each file must contain:
- `trainingJets`
- `trainingJetConstituents`
- `trainingEventHadrons`

The three trees are joined by `(event_id, jet_id)`.

## Dependencies

The training environment needs Python packages for:
- `numpy`
- `awkward`
- `uproot`
- `torch`
- `tensorboard`

ROOT is not required by the training pipeline itself.

## Direct Python usage

Run directly from the repository root:

```bash
python train_parton_set_transformer.py \
  --workdir /work/agv7/collins_sivers_jet_combined_workdir \
  --output-dir /work/agv7/collins_sivers_jet_combined_workdir/parton_classifier_runs
```

Useful options:
- `--only-q2 100` to restrict to one or more Q2 samples
- `--max-jets-per-q2 5000` to cap the number of matched jets per training file
- `--max-constituents-per-jet 32` and `--max-event-hadrons-per-jet 128` to bound ragged inputs
- `--epochs`, `--batch-size`, `--gradient-accumulation-steps`, `--learning-rate`, `--device`

Example debug run:

```bash
python train_parton_set_transformer.py \
  --workdir /work/agv7/collins_sivers_jet_combined_workdir \
  --only-q2 10 \
  --only-q2 100 \
  --max-jets-per-q2 2000 \
  --max-constituents-per-jet 24 \
  --max-event-hadrons-per-jet 96 \
  --epochs 10 \
  --batch-size 16 \
  --gradient-accumulation-steps 4 \
  --device cpu
```

## Local wrapper

The shell wrapper forwards the common options and defaults the output directory
to `${WORKDIR}/parton_classifier_runs`.

```bash
bash run_parton_classifier_training.sh \
  --workdir /work/agv7/collins_sivers_jet_combined_workdir \
  --max-jets-per-q2 5000 \
  --epochs 25 \
  --batch-size 32 \
  --gradient-accumulation-steps 4
```

To inspect the exact command without launching training:

```bash
bash run_parton_classifier_training.sh \
  --workdir /work/agv7/collins_sivers_jet_combined_workdir \
  --only-q2 100 \
  --max-jets-per-q2 1000 \
  --dry-run
```

## SLURM wrapper

Submit a batch job:

```bash
bash run_parton_classifier_slurm.sh \
  --workdir /work/agv7/collins_sivers_jet_combined_workdir \
  --partition shared \
  --account my_account \
  --time 08:00:00 \
  --mem 64G \
  --cpus-per-task 8 \
  --epochs 40 \
  --batch-size 128
```

Run the same wrapper command locally instead of submitting:

```bash
bash run_parton_classifier_slurm.sh \
  --workdir /work/agv7/collins_sivers_jet_combined_workdir \
  --local-only \
  --max-jets-per-q2 2000
```

Preview the local or sbatch command:

```bash
bash run_parton_classifier_slurm.sh --workdir /work/agv7/collins_sivers_jet_combined_workdir --dry-run
bash run_parton_classifier_slurm.sh --workdir /work/agv7/collins_sivers_jet_combined_workdir --local-only --dry-run
```

## Outputs

Each run directory contains:
- `best_model.pt`: checkpoint with the best validation-loss model
- `preprocessing.json`: saved normalization statistics and PDG vocabularies for fresh-data inference
- `run_metadata.json`: input files, feature names, label mapping, limits, split counts, and model config
- `metrics.json`: best validation metrics and final test metrics
- `tensorboard/`: TensorBoard event files

Launch TensorBoard with:

```bash
tensorboard --logdir /work/agv7/collins_sivers_jet_combined_workdir/parton_classifier_runs
```

Logged scalars include:
- training loss
- validation loss
- learning rate
- weighted accuracy
- weighted macro F1

Use `--gradient-accumulation-steps` when the per-device batch must stay small
for memory reasons. For example, `--batch-size 16 --gradient-accumulation-steps 8`
keeps the loader batch at 16 jets while updating the optimizer every 8
micro-batches instead of every batch.

## Fresh-data inference

The training run now saves the preprocessing bundle needed to reproduce feature
normalization and PDG encoding on fresh inputs. To run inference on new
`q2_*_training.root` files:

```bash
python predict_parton_set_transformer.py \
  --checkpoint /work/agv7/collins_sivers_jet_combined_workdir/parton_classifier_runs/full_q2_10_100_1000/best_model.pt \
  --workdir /work/agv7/collins_sivers_jet_combined_workdir \
  --only-q2 10 \
  --only-q2 100 \
  --only-q2 1000 \
  --output /work/agv7/collins_sivers_jet_combined_workdir/parton_classifier_runs/full_q2_10_100_1000/predictions.csv
```

Useful options:
- `--training-input PATH` to point at explicit fresh files
- `--max-jets-per-q2`, `--max-constituents-per-jet`, `--max-event-hadrons-per-jet` for capped prediction jobs
- `--batch-size` and `--device`

The CSV output includes:
- `source_file`
- `event_id`
- `jet_id`
- `min_q2`
- `predicted_pdg`
- top-class probability
- one probability column per trained PDG class
- `truth_pdg` when that branch exists in the input file

## Notes

- Jets with `initiating_parton_pdg == 0` are dropped before training because
  they do not have a matched initiating parton label.
- The q2 sample weights match the statistical uncertainty analysis:
  `projected_lumi / (generated_lumi * download_coverage_fraction)`.
- The excluded simulation-only parton-matching variables are documented in
  `SET_TRANSFORMER_ARCHITECTURE.txt`.
