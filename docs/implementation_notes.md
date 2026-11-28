# Implementation notes and correspondence with the manuscript

## Provenance and scope

This is a fresh implementation using the final supplied manuscript (revision 6) and configurable choices for details the final PDF does not specify. It is not a recovered copy of the author's original code. No original checkpoints, logs, plotting arrays, hardware records or dataset files were supplied to establish exact reproduction. Paper-size runs and exact reported numerical values have not been independently validated by this package. The YAML values below must be checked against the real experiment records before claiming exact reproducibility.

## Paper-defined configuration

| Paper component | Code |
|---|---|
| Eq. (1)–(6), four gains and residual rule | `models.py`, `rollout.py` |
| Eq. (8), eight-dimensional pre-action state | `models.observable_state`, `policy.StateScaler` |
| Bounded Gaussian gains | `policy.ActorCritic` (exact tanh Jacobian) |
| Eq. (9)–(11), DV MI and composite reward | `metrics.py`, `rollout.assign_reward` |
| Algorithm 1 | `training.init_mine` |
| Algorithm 2 | `training.joint_pretrain` |
| Eq. (15)–(17), Algorithm 3 | `policy.py`, `training.meta_train` |
| Eq. (18)–(19), Algorithm 4 | `evaluation.online_step`, `run_evaluation` |
| Eq. (20)–(23) | `models.encode_channel`, `channels.py` |
| Sections V-A/B, Table II | `configs/paper.yaml`, `data.py`, `training.py`, `evaluation.py` |
| Fig. 2–6 / Tables III–V | `report.py` |

Research config retains the 30k BPE vocabulary, 4–30 token length, three Transformer layers at each end (d_model=128, 8 heads, FFN=512, embedding=256), 16 data symbols plus 2 pilots, adapter bottleneck 32, four gain bounds ±0.5, two 128-unit actor/critic layers, two 256-unit MINE layers, discount .99, horizon 10, reward (.4,.3,.3), SNR and fading parameter ranges, training iteration counts, nominal 640k meta-interaction budget, eight seeds and 95% confidence intervals. Eq. (3) is implemented as residual **addition in all four modules**; the multiplication node in the supplied Fig. 1 is not followed. The decoder adapter is applied to continuous decoder features before output projection and token generation.

## Additional choices not fixed by the final manuscript

| Component | Explicit implementation choice / verification needed |
|---|---|
| Data edition / splits | User supplies English Europarl file; deduplicate text, split before BPE length filter, train-only SentencePiece BPE, seed 42. Record exact input hashes/counts; verify against original preprocessing. |
| Tokenization / decoding | BOS/EOS/PAD IDs 1/2/0, UNK 3; max 30 lexical BPE pieces plus BOS/EOS, greedy autoregressive decoding and EOS forced at cap; evaluate whitespace-tokenized decoded strings. |
| Semantic prior K | Shared BPE vocabulary/tokenizer and learned model context, not an external knowledge graph. |
| Transceiver architecture | Shared token embedding tied to output projection; 256→128 input projection, 128→256 output projection, learned positions, dropout 0.1, encoder padded features zeroed. Channel MLP maps flattened 32×128 memory through 256 units to 32 real coordinates and vice versa. No source-length metadata passed to receiver. These unspecified choices affect model size. |
| Adapters | ReLU bottleneck with biases; channel encoder adapter operates on real/imaginary vector before power normalization; receiver memory is a fixed-length latent sequence. |
| State normalization | Estimate dB SNR as 10 log10(|hhat|²/noise variance); variance known to simulator. Feature energy is mean squared activation; moments include valid BOS/EOS positions, exclude padding. Fit scaler on 4096 training samples after warm-start, then freeze. |
| Channel traces | Unit average fading power; independent episodes; Rician LOS phase sampled once per episode; correlated diffuse component. Nakagami samples iid within episode because OOD temporal dynamics were not specified. Complex noise variance from task-average SNR. |
| Pilot observations | Two unit-energy pilots; residual is mean squared deviation from the pilot sample mean. Synthetic CSI error is independently generated, not the LS pilot estimate. Both methods get the same synthetic error model; CSI availability and gain sync assumed ideal. |
| Warm-start | CE only, batch 128, independent AWGN draws; adapters frozen. |
| MI | 5000 initialization steps, λ=.01, minibatch 128; use mean-pooled Tx features (unadapted encoder output over valid positions) and Rx memory mean; empirical DV with random permutation and logsumexp; running observed min/max during joint pretraining then freeze. Exact original MI inputs/normalization range must be checked. |
| Joint rollout | 13 complete trajectories of 10 decisions (130); choose 128 paired features for MINE/CE-MI loss; compute shared rollout MI reward on all 130. This reconciles the 128 MI batch with horizon 10 but is an implementation choice. |
| Policy optimizer | Explicit SGD-style gradient updates as equations, with global norm clipping 1 separately for actor/critic; AdamW for transceiver and Adam for MINE. AdamW weight decay .01. Original policy optimizer and activation choices should be checked. |
| Meta tasks | Sample fading family uniformly; task SNR, ρ, K and CSI error variance uniformly over stated ranges. Fresh trajectories and unique within-task support/query sentence IDs. Independent validation seed to avoid influencing training RNG. |
| RL-NoMeta | Four pooled rounds at default inner=3, one pooled update across tasks per round; same total training interactions but not necessarily same number of optimization operations. |
| Reptile-RL | Three support updates and fresh query trajectories collected/scored for accounting; query is not used for gradients. Outer interpolation uses stated outer learning rates. Check original query usage. |
| Feedback adaptation | Four 10-step trajectories = 40 complete transitions/update; 40/120/200 feedback sentences for 1/3/5 updates. Reset from trained checkpoint per task. TD targets use zero terminal bootstrap. Query data are disjoint from feedback samples. |
| Evaluation size | Four tasks/condition, 128 query sentences/task, synthetic nominal CSI variance 0. These are reconstruction defaults, not documented counts in final PDF. OOD and adaptation zero-shot share identical task/query draws. |
| SBERT | all-MiniLM-L6-v2 (384 dimensions); cosine on normalized embeddings. Pin actual model revision and dependencies for archival reproducibility. |
| Metrics / statistics | NLTK sentence BLEU smoothing method 1; independent seeds 42–49; task means within each seed and Student-t 95% CI across seeds. |
| Fixed DeepSC-style | Transformer with adapters disabled; pooled fading supervised CE plus DV-MI, 50k steps. Not the original DeepSC code. |
| Transfer-SemCom | AWGN 30k warm-start + 20k fading CE fine-tune, no adapters; online supervised AdamW on same feedback samples, full transceiver updated. |
| Neural JSCC | Two-layer bidirectional LSTM encoder and two-layer autoregressive LSTM decoder, hidden 128, shared embedding, same channel MLP. Inspired by Farsad et al.; not exact original model. Actual parameter count measured, not assumed equal to paper. |
| Huffman–LDPC | Training-token Huffman code (EOS terminates; no PAD/BOS; pseudocount 1). 64 coded bits at 16-QAM. Shortened sparse systematic accumulator mother code with prefix parity checks, effective rates 1/4, 1/2, 3/4 (16/32/48 information bits). Select lowest feasible rate; ideal rate indication, excluded from nominal budget and disclosed here. Known deterministic XOR scrambling gives unit ensemble QAM power; 20 sum-product BP iterations; CRC not implemented. Empty or failed codeword/outage gets zero for both metrics; record outage and decoding failures separately. This is a specified reconstruction, not recovered LDPC parity matrices. |
| Ablations | No-MI removes reward MI, not CE regularizer; No-Sim removes semantic reward; remaining weights renormalized proportionally. No-Adapter removes residual modules at training and inference. No-Meta uses pooled algorithm. Inner-1/5 hold outer iterations fixed, so interaction budgets change and must be disclosed. |
| Complexity | Report actual model, policy, MINE counts separately, not the Table V target values. SBERT is a separate reward/scoring model. PyTorch profiler FLOPs cover only supported ops and may undercount attention. Timing: batch 1, 100 warmups, 1000 runs, synchronized; full online adaptation includes reconstruction/reward/gradient, update-only excludes reconstruction/reward for policy methods. Feedback transmission is not included. Report hardware/versions/precision. |

The choices above include settings proposed in the preceding manuscript-editing conversation but omitted from the submitted PDF. They remain configurable and must be cross-checked against the original experiments. The actor and critic counts are directly testable; the complete transceiver count is architecture-dependent and should not be forced to match Table V. All numeric evaluation results are produced by executing the code, not by inserting values from the paper.

## Baseline references

The baseline code is a comparable implementation, not an exact reproduction of the cited authors' repositories.

- H. Xie et al., “Deep Learning Enabled Semantic Communication Systems,” IEEE TSP, 2021 (DeepSC and transfer-learning motivation).
- A. Nichol et al., “On First-Order Meta-Learning Algorithms,” 2018, arXiv:1803.02999 (Reptile).
- C. Finn et al., “Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks,” ICML 2017 (first-order approximation).
- N. Farsad et al., “Deep Learning for Joint Source-Channel Coding of Text,” ICASSP 2018 (neural JSCC motivation).
- C. Liang et al., “Knowledge Graph Fusion Based Semantic Communication Framework,” IEEE TMC, 2025 (conventional Huffman–LDPC benchmark motivation).
- D. A. Huffman, “A Method for the Construction of Minimum-Redundancy Codes,” 1952; R. G. Gallager, “Low-Density Parity-Check Codes,” 1962 (coding foundations).
- M. I. Belghazi et al., “Mutual Information Neural Estimation,” ICML 2018; K. Papineni et al., “BLEU,” ACL 2002; N. Reimers and I. Gurevych, “Sentence-BERT,” EMNLP 2019; P. Koehn, “Europarl,” MT Summit 2005.
