# Validation status

This artifact was tested in a CPU environment using a tiny synthetic corpus and smoke configuration. It is not a reproduction of the manuscript's experiments.

## Executed checks

- Python module compilation.
- Five unit tests: exact 35,977 actor–critic parameters in research dimensions and gain/residual rule; channel normalization and reference-free transceiver; discounted returns and MI gradients; noiseless LDPC/QAM decoding; confidence interval handling.
- End-to-end smoke training of Meta-RL, RL-NoMeta, Reptile-RL, DeepSC-style, Transfer-SemCom and neural JSCC, plus digital evaluation.
- All seven listed ablation/sensitivity modes trained and evaluated in the smoke configuration.
- SNR, OOD and CSI smoke evaluation; feedback adaptation for policy and transfer methods; CPU benchmark; CSV and plot generation.

Smoke results are intentionally excluded from this distribution. The `smoke` configuration is clearly labeled and uses token overlap instead of SBERT. Research configurations require the actual Sentence-BERT encoder.

## Not validated

Full Europarl training, real SBERT encoder loading/inference, GPU performance, full eight-seed metrics, original manuscript plot reproduction, and every unspecified implementation choice against original code/logs have not been established. The exact Table V total model size/FLOPs/latencies are not guaranteed by this reconstruction. A direct full-dimension instantiation counted 11,313,904 transceiver parameters and 35,977 actor–critic parameters (11,349,881 combined; separate MI estimator and SBERT excluded), not the manuscript’s 12.86 M total. This is an explicit known difference that must be reconciled against the original implementation before claiming exact reproduction.

## Before using this as a manuscript reproduction package

- [ ] Compare model architecture, tokenizer, data hashes and split counts with original experiment artifacts.
- [ ] Confirm all reconstruction defaults listed in `implementation_notes.md`, especially weight sharing, MI regularization/batch handling, feedback size, pilot features and LDPC construction.
- [ ] Pin exact dependency versions, SBERT model revision, GPU/driver/CUDA environment, seed list and deterministic settings.
- [ ] Run the complete experiment suite and retain all raw logs, trained checkpoints, per-seed outputs and configuration manifests.
- [ ] Compare Figures 2–6 and Tables III–V with the original simulation records; report and explain discrepancies rather than replacing results with paper values.
- [ ] Verify all seed/condition coverage, calculate intervals across independent runs, and report outage rates for the digital comparator.
- [ ] Check fairness of feedback budgets, code rate signaling, and baseline capacity; state timing scope and profiler limitations.
- [ ] Obtain all coauthor/institutional approvals, confirm dataset redistribution terms, and select a license before public release.
