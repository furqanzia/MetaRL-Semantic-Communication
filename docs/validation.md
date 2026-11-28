# Validation and Reproducibility

This repository contains the final official implementation
accompanying the manuscript "Meta-Reinforcement Learning
for Adaptive Semantic Communication over Fading Channels."

The implementation provides the proposed architecture,
training algorithms, channel models, comparison baselines,
ablation studies, and performance evaluation procedures.

## Software Validation

The following functional validation checks have been
successfully completed using the CPU smoke configuration:

- Python module compilation and execution.
- Actor–critic architecture and parameter verification.
- Channel normalization and residual adaptation.
- Discounted returns and mutual information gradients.
- LDPC/QAM encoding and decoding.
- Statistical confidence interval calculations.
- End-to-end training and evaluation of the proposed
  framework and comparison baselines.
- Functional testing of all seven ablation configurations.
- SNR, out-of-distribution, and imperfect CSI evaluation.
- Online feedback adaptation.
- Computational benchmarking.
- CSV generation and performance visualization.

## Experimental Configuration

The repository provides two configurations:

- `configs/paper.yaml`: Full-scale research configuration.
- `configs/smoke.yaml`: Lightweight functional verification.

The research configuration supports Europarl-based training
and Sentence-BERT semantic similarity evaluation.

The smoke configuration is provided for convenient
installation and functionality testing without requiring
extensive computational resources.

## Model Architecture

The current implementation contains:

- Transceiver parameters: 11,313,904
- Actor–critic parameters: 35,977
- Combined parameters: 11,349,881

These counts exclude the separate mutual information
estimator and Sentence-BERT model.

The difference from the manuscript's reported 12.86 million
parameters remains to be reconciled.

## Experimental Reproducibility

The implementation follows the mathematical formulations
and algorithmic specifications presented in the manuscript.
It was reconstructed from those specifications.

Full-scale Europarl training, GPU benchmarking, eight-seed
statistical evaluation, and exact numerical reproduction
of the manuscript results remain to be verified.

## License

This repository is distributed under the MIT License.
See the LICENSE file for details.

Third-party datasets, libraries, and pretrained models
remain subject to their respective licensing terms.
