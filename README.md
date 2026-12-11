# CollinsSiversJetCombined

This folder combines the newer `CollinsInJetAnalysis` event/input flow with the jet-electron Sivers analysis from `SiversJet`.

`run_collins_sivers_preprocess.py` is the first-stage entrypoint. It reads the raw `events` trees, applies the shared event and jet selections once, and writes compact skim trees that contain only the downstream quantities the analysis still needs.

`run_collins_sivers_workflow.py` is the second-stage entrypoint. It reads those skim trees, builds one QA/yield ROOT file per Q² sample, combines the weighted samples, then launches both the Collins hadron-in-jet asymmetry extraction and the Sivers jet-electron asymmetry extraction from the same combined ROOT file. By default the combination stage scales each Q² sample to a projected integrated luminosity of `10 fb^-1`, and the same value is propagated into the result-plot labels.

If you need to ignore persisted download coverage metadata during the combine step, pass `--force-unity-download-coverage` to `run_collins_sivers_workflow.py`, `run_collins_sivers_analysis.sh`, or `run_collins_sivers_slurm.sh`. That forces each Q² sample to be weighted as though the stored coverage fraction were `1.0`.

`run_collins_sivers_preprocess.sh` downloads raw inputs and runs the first stage. `run_collins_sivers_analysis.sh` runs the second stage from the skim files. `run_collins_sivers_slurm.sh` remains as the convenience wrapper that performs both stages in sequence.

The skim builder lives in `collinsSiversJetSkim.py`, and the skim-based histogram filling step lives in `collinsSiversJetQA.py`.

The preprocessing workflow now writes the training-oriented trees to separate
`q2_*_training.root` files by default, while the main analysis skim remains in
`q2_*_skim.root`. Those training files contain `trainingJets` for selected-jet
labels and reconstructed jet kinematics, `trainingJetConstituents` for
per-constituent features inside each selected jet, and
`trainingEventHadrons` for reconstructed charged hadrons in the full event
stored relative to each selected jet with an `is_jet_constituent` flag.

There is now a separate set-transformer classifier pipeline for predicting the
initiating parton PDG from those training trees. Use
`train_parton_set_transformer.py` for training,
`predict_parton_set_transformer.py` for fresh-data inference, or the wrapper scripts
`run_parton_classifier_training.sh` and `run_parton_classifier_slurm.sh`.
Usage is documented in `README_parton_classifier.md`, and the detailed model
layout is documented in `SET_TRANSFORMER_ARCHITECTURE.txt`.
