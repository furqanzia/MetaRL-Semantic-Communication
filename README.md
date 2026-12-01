# Meta-Reinforcement Learning-Based Adapter-Gain
Control for Adaptive Semantic Communication over
Fading Channels

Implementation accompanying the paper "Meta-Reinforcement Learning for Adaptive Semantic Communication over Fading Channels." This repository provides the proposed architecture, meta-RL training algorithms, channel models, comparison baselines, and performance evaluation scripts

## What is implemented

- Transformer text transceiver, four independently scaled residual adapters, complex baseband symbols and power normalization (Eq. 3–6).
- AWGN, temporally correlated Rayleigh/Rician, unseen Nakagami-m, pilot observations, and synthetic imperfect-CSI perturbations (Eq. 21–23).
- Eight-dimensional pre-action state; tanh-squashed Gaussian actor with four gains; critic; 35,977 actor–critic parameters in the research configuration.
- DV mutual-information estimator, BLEU-1, and fixed 384-dimensional Sentence-BERT semantic similarity.
- Warm start, Algorithm 1 MI initialization, Algorithm 2 joint pretraining, Algorithm 3 first-order support/query meta-learning, and Algorithm 4 feedback-assisted adaptation; reference-free inference.
- Six baselines: RL-NoMeta, Reptile-RL, DeepSC-style, Transfer-SemCom, neural JSCC (LSTM), and bandwidth-constrained Huffman–LDPC/16-QAM.
- No-meta, no-adapter, no-MI reward, no-similarity reward, BLEU-only, and inner-step sensitivity ablations.
- ID and SNR-shift tests, channel OOD tests, online adaptation, imperfect CSI, convergence, parameter counts, partial profiler FLOP estimates, measured timing, and confidence intervals.
- Scripts that produce Figures 2–6 and CSV equivalents of Tables III–V .

## 1. Install

Python 3.10–3.12 is recommended. The CPU smoke test was also executed with Python 3.13 and PyTorch 2.10. For real training use a CUDA-enabled PyTorch installation appropriate to your GPU and driver; see https://pytorch.org/get-started/locally/.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The semantic extra uses `sentence-transformers` and downloads `sentence-transformers/all-MiniLM-L6-v2` on first use. Internet access or a pre-cached model is required for research runs. To run only offline CPU tests, install `pip install -e '.[dev]'` instead.

## 2. Test the installation first (CPU)

```bash
python -m pytest -q
python scripts/smoke.py runs/smoke
```

The smoke script makes a tiny, artificial test corpus, trains all six neural methods, evaluates all seven methods, exercises optional online updates, measures timing and creates plots. It uses token overlap instead of SBERT and small networks; its outputs are explicitly marked **SMOKE TEST — NOT PAPER RESULTS**. It must never be used as experimental evidence for the manuscript.

## 3. Prepare Europarl

Obtain an English Europarl sentence corpus from the official project: https://www.statmt.org/europarl/ . For example, extract the English side of a v7 parallel corpus. The exact corpus edition/language pair and file used in the original experiments were not supplied; use your actual input file for any reproduction attempt. Store one English sentence per line, UTF-8, at `data/raw/europarl.en`.

```bash
python -m semcom prepare --config configs/paper.yaml \
  --input data/raw/europarl.en --output data/processed --seed 42
```

The script deduplicates normalized text, splits 80/10/10 before BPE fitting, fits the 30k BPE vocabulary **on training text only**, filters to 4–30 BPE pieces (excluding BOS/EOS), and saves arrays, tokenizer and a manifest of corpus hashes and counts. Final ratios can differ slightly after filtering; original splitting conventions should be checked. The corpus, model files and results are excluded from Git by default.

## 4. Train Meta-RL

```bash
python -m semcom train --config configs/paper.yaml \
  --data data/processed --method meta-rl --seed 42 --device cuda \
  --out runs/paper/meta-rl/42
```

Produces `warm.pt`, `joint.pt`, `model.pt`, `run.json`, and `convergence.csv`. The research configuration uses 30,000 warm-start updates, 20,000 joint updates and 800 meta-iterations. At default 5 tasks, 3 support updates, 4 support trajectories/update, 4 query trajectories/task and horizon 10, phase 3 uses 640,000 sentence-level interactions (excluding pretraining). Validation evaluation is separately tracked and not counted as policy training interaction.

For phase-by-phase execution, use `--phase warm`, then `--phase joint --initial path/to/warm.pt`, then `--phase meta --initial path/to/joint.pt`. Intermediate checkpoints are phase snapshots, not exact optimizer/RNG-resume checkpoints. Use a fresh output directory for a new run; never mix incompatible configurations. Only load trusted checkpoints.

### Matched baselines

Start both policy baselines from the **same joint checkpoint** as Meta-RL:

```bash
python -m semcom train --config configs/paper.yaml --data data/processed \
  --method rl-nometa --seed 42 --phase meta \
  --initial runs/paper/meta-rl/42/joint.pt --out runs/paper/rl-nometa/42
python -m semcom train --config configs/paper.yaml --data data/processed \
  --method reptile-rl --seed 42 --phase meta \
  --initial runs/paper/meta-rl/42/joint.pt --out runs/paper/reptile-rl/42
```

For `deepsc`, `transfer-semcom` and `neural-jscc`, use the same train command with `--method` changed and omit `--initial`/`--phase`. `huffman-ldpc` builds the codebook and LDPC family from training data/config at evaluation time and does not require a checkpoint.

## 5. Evaluate held-out data

```bash
python -m semcom evaluate --config configs/paper.yaml --data data/processed \
  --method meta-rl --seed 42 --checkpoint runs/paper/meta-rl/42/model.pt \
  --out runs/paper/meta-rl/42 --regimes snr ood csi adapt --save-predictions
```

Default evaluation is stochastic policy inference as in Eq. (2); it can be changed explicitly in a separate configuration. Offline scoring is outside the reference-free inference computation. `--save-predictions` writes per-sentence JSONL (includes corpus text; check redistribution rights before publishing). CSV files store actual per-task metrics, task seeds, feedback budgets, outage and decoder-failure rates. For comparable methods, evaluation uses the same task, channel and query sentence draws. Feedback and query samples are disjoint within each task.

For digital evaluation omit `--checkpoint`. To benchmark a neural method, replace `evaluate` with `benchmark`, supply the checkpoint, and omit `--regimes` and `--save-predictions`. Timing uses the actual hardware, synchronized device calls, and separately records update-only versus full adaptation latency. FLOP counts are supported-operator profiler estimates, not exact architecture-wide counts.

## 6. Run the full experiment suite

```bash
python scripts/run_paper.py --data data/processed --out runs/paper \
  --config configs/paper.yaml --device cuda --ablations --benchmark
```

Defaults to the eight seeds in the research configuration. For a preliminary run, use `--seeds 42 --methods meta-rl rl-nometa reptile-rl`. Use `--skip-training` only when completed checkpoints from the matching config and dataset already exist. The complete experiment suite is computationally intensive; run on suitable research hardware. The script will not fabricate missing results.

Aggregate or replot existing runs:

```bash
python -m semcom report --runs runs/paper --out runs/paper/report
```

Reports include Fig. 2 BLEU-4, Fig. 3 semantic similarity, Fig. 4 adaptation, Fig. 5 CSI robustness, Fig. 6 early/full convergence, Table III generalization, Table IV ablations and Table V per-seed complexity. Means are computed within each independent seed before calculating Student-t 95% confidence intervals across seeds. A single-seed run has no estimated confidence interval. Missing seed coverage is reported, not imputed. 

## Repository Structure

The repository is organized into modular components for system modeling, training, evaluation, and experimental analysis.

```
configs/
  paper.yaml              Full-scale research configuration
  smoke.yaml              Lightweight functional verification

semcom/
  data.py                 Europarl preprocessing and BPE tokenization
  channels.py             Fading channels, pilots, and imperfect CSI
  models.py               Semantic transceivers and residual adapters
  policy.py               Actor–critic, FOMAML, and Reptile algorithms
  metrics.py              MINE, BLEU, and Sentence-BERT metrics
  rollout.py              Trajectory generation and reward computation
  training.py             Training algorithms and baseline methods
  digital.py              Huffman coding, LDPC, and 16-QAM
  evaluation.py           Performance evaluation and online adaptation
  report.py               Results aggregation and visualization
  cli.py                  Command-line interface

scripts/
  run_paper.py            Multi-seed experimental execution
  smoke.py                End-to-end functional verification
  smoke.sh                Automated verification script

tests/
  test_core.py            Core component unit tests

docs/
  Implementation_Details.md System architecture and implementation details
  validation.md           Validation and experimental reproducibility

.github/
  workflows/tests.yml     Automated continuous integration tests
```

## Citation and License

If you use this code in your research, please cite the accompanying manuscript:

**Title:** Meta-Reinforcement Learning for Adaptive Semantic Communication over Fading Channels

**Authors:** Muhammad Furqan Zia, Messaoud Ahmed Ouameur, Miloud Bagaa, Sinem Coleri, Adlen Ksentini, and Daniel Massicotte.

The final bibliographic citation and DOI will be provided upon publication.

This reference implementation is released under the MIT License. See the LICENSE file for details. Third-party datasets and pretrained models remain subject to their respective licenses and usage terms.
