# Beyond Concatenation: Cross-Modal Attention with Gated Fusion and Transformer Encoders for Urdu Multimodal Hate Speech Detection

Code for the MMHS11K experiments by Saqib Hussain Bangash, Tila Muhammad, Muhammad Haris Imran, Javaria Fatima, and Muhammad Atif Saeed.

The study compares concatenation with cross-modal attention and gated fusion, replaces the original encoders with XLM-RoBERTa and a Vision Transformer, and evaluates early, intermediate, and late fusion under the same data split.

## Main results

| Setting | Accuracy |
|---|---:|
| Baseline paper, Urdu | 81.5% |
| Early fusion, three seeds | 87.73% +/- 0.44 |
| Intermediate fusion, three seeds | 81.86% +/- 3.84 |
| Late fusion, Urdu, three seeds | 87.95% +/- 0.13 |
| Late fusion, English, three seeds | 87.30% +/- 0.39 |

## Scripts

The `scripts` folder contains the experiment code in run order:

1. Frozen original encoders
2. End-to-end original encoders
3. End-to-end multi-seed runs
4. Transformer early fusion
5. Transformer intermediate fusion
6. Late fusion on Urdu
7. Late fusion on English
8. Urdu late-fusion multi-seed runs
9. Early-fusion multi-seed runs
10. Intermediate-fusion multi-seed runs
11. English late-fusion multi-seed runs

The scripts were run as GPU notebooks and download the public MMHS11K dataset from Figshare (DOI: 10.6084/m9.figshare.27310764.v3). The dataset is not redistributed in this repository.

Every run uses 7,920 training examples, 880 stratified validation examples with split seed 42, and the official 2,200-example test set.

## Requirements

Python with PyTorch, torchvision, transformers, scikit-learn, pandas, NumPy, Pillow, and tqdm. A CUDA GPU is recommended.
