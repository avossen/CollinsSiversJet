# Changelog

## 2026-06-18

- Extended `collinsSiversJetSkim.py` to persist explicit `event_id`, `jet_id`,
  and `hadron_id` links across the skim trees, plus per-event jet/hadron
  counts, so jets and selected hadrons can be traced back to their parent
  events and jets directly from the skim output.
- Added closest-parton matching in the skim using `MCParticles` light quarks
  (`|PDG| = 1, 2, 3`) and gluons (`PDG = 21`), matched by the smallest
  jet-parton distance in `eta` and `phi` while requiring the reconstructed jet
  momentum magnitude to be at least a configurable fraction of the parton
  momentum.
- Added closest generated-charged-jet matching in the skim using
  `GeneratedChargedJets`, with configurable `|delta_eta|`, `|delta_phi|`, and
  reconstructed-to-generated energy-fraction cuts. The selected skim now saves
  the matched generated-jet kinematics and truth jet-electron azimuth needed
  for resolution studies.
- Added truth-hadron matching for the Collins analysis by following the
  reconstructed charged-particle to `MCParticles` association and saving the
  truth-level Collins angle alongside the reconstructed one for each accepted
  hadron.
- Added new skim CLI controls:
  `--parton-max-delta-eta`, `--parton-max-delta-phi`,
  `--parton-min-jet-momentum-fraction`, `--gen-jet-max-delta-eta`,
  `--gen-jet-max-delta-phi`, and `--gen-jet-min-energy-fraction`.
- Extended `collinsSiversJetQA.py` to fill jet kinematic resolution histograms
  versus the same `q2`, `x`, `qt`, and `qt/pT(e)` binning used by the Sivers
  projections, plus Collins and Sivers angle resolution histograms versus the
  same observable binning used in their asymmetry extractions.
- Extended `combineCollinsSiversSimulation.py` so the new resolution
  histograms are luminosity-weighted and merged into the combined ROOT output
  together with the existing QA payload.
- Added `makeResolutionPlots.py` and wired it into
  `run_collins_sivers_workflow.py` so the workflow now renders per-bin jet,
  Sivers-angle, and Collins-angle resolution projection grids into
  `resultPlots/`.
- Added regression coverage for the new shared helper utilities and updated the
  workflow test expectations for the added resolution-plot stage.
- Extended `collinsSiversJetSkim.py` to write three additional training trees
  alongside the analysis skim: `trainingJets`, `trainingJetConstituents`, and
  `trainingEventHadrons`.
- The new `trainingJets` tree reuses the existing closest light-parton/gluon
  match to label each selected reconstructed jet with its initiating-parton
  PDG plus the jet/parton `delta_eta`, `delta_phi`, and `delta_energy`, while
  also storing the reconstructed jet `eta`, `phi`, and energy.
- The new `trainingJetConstituents` tree stores one row per reconstructed jet
  constituent with its PDG, reconstructed energy, energy fraction relative to
  the full jet energy, and distance to the selected jet axis.
- The new `trainingEventHadrons` tree stores reconstructed charged hadrons for
  the full event relative to each selected jet, including PDG, `delta_eta`,
  `delta_phi`, `delta_r`, and an explicit flag that differentiates hadrons
  inside the selected jet from those elsewhere in the event.
- Changed the preprocessing workflow defaults so the training trees are now
  written to separate `q2_*_training.root` files, while the analysis skim trees
  remain in `q2_*_skim.root`. Direct `collinsSiversJetSkim.py` usage can still
  keep both payloads in one file unless `--training-output` is provided.

## 2026-06-15

- Added `--only-q2` subset support to `run_collins_sivers_preprocess.py`,
  `run_collins_sivers_preprocess.sh`, and `run_collins_sivers_slurm.sh`.
- This allows rerunning just one preprocess sample such as `Q2=1000` without
  rebuilding the other skim files.
- In the SLURM wrapper, the `--only-q2` selection is forwarded only to the
  preprocess stage; the downstream analysis stage still reads the full skim set
  from the workdir unless its input paths are overridden separately.

## 2026-06-11

- Changed `run_collins_sivers_preprocess.sh` to resolve ROOT PFNs with
  `rucio replica list file --protocols root --pfns --rses isopenaccess`
  and stage raw inputs with `xrdcp` instead of `rucio download`.

## 2026-06-10

- Added `--force-unity-download-coverage` to the analysis-side entrypoints:
  `combineCollinsSiversSimulation.py`, `run_collins_sivers_workflow.py`,
  `run_collins_sivers_analysis.sh`, and `run_collins_sivers_slurm.sh`.
- When this flag is enabled, the combine step ignores the persisted
  `downloadCoverageFraction` histogram for weighting and uses a coverage
  fraction of `1.0` for each Q² sample instead.
- Updated the combine-stage logging to print both the stored coverage fraction
  and the effective coverage fraction actually used for weighting.
- Added regression coverage for:
  forcing unity coverage in `combineCollinsSiversSimulation.py`,
  forwarding the flag through `run_collins_sivers_workflow.py`,
  forwarding the flag through `run_collins_sivers_analysis.sh`.
- Documented the new option in `README.md`.
- Fixed preprocess coverage accounting in `run_collins_sivers_preprocess.sh`
  so `downloadCoverageFraction` is derived from all DID files already present
  in the per-Q² workdir, not just the subset requested in the current
  invocation. This avoids underestimating coverage when rerunning in test mode
  with a reused workdir.
- Changed the preprocess default event cap from `250000` to no limit in
  `collinsSiversJetSkim.py` and `run_collins_sivers_preprocess.py`. The
  `run_collins_sivers_preprocess.sh` wrapper now only applies an event limit if
  its `MAX_EVENTS` variable is set explicitly.
- Updated the Collins and Sivers asymmetry plot renderers, plus the theta debug
  plot renderer, to save each output canvas as both `.pdf` and `.root`, so the
  rendered plots can be reopened and edited in ROOT.
- Changed the projected Collins and Sivers asymmetry plots to use a fixed
  y-axis range of `[-0.02, 0.02]`.
- Added an explicit helper and regression test to keep reconstructed
  constituent-particle momenta sourced from
  `ReconstructedChargedParticles.momentum.{x,y,z}` rather than jet momentum
  components.
