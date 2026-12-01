# Assignment 3: Multi-Kernel 1D CNN for AG News

## Problem and objectives

This assignment classifies news headlines and article snippets into **World, Sports, Business,** and **Sci/Tech**. It compares a mean-pooled embedding classifier with parallel 1D convolution branches, then measures whether character-level spelling noise during training improves predictions on misspelled text.

The goals are to implement the models directly in PyTorch, use a leak-free and reproducible official AG News split, report clean and noisy test metrics, and interpret the extension through a controlled ablation.

## Dataset and preprocessing

`datasets.load_dataset("ag_news")` downloads the official 120,000 article training split and 7,600 article test split. The training split is stratified into 90% train and 10% validation with seed 42. Only the training subset builds the vocabulary; validation and test articles cannot add vocabulary entries. The four integer labels map to World, Sports, Business, and Sci/Tech. The project reports class counts and plots the training class distribution and article word-count distribution.

Text is lowercased and whitespace-normalized, then tokenized into word-like tokens and punctuation. A vocabulary reserves index 0 for padding and index 1 for unknown words. Articles are truncated or padded to 64 tokens by default. All experiments share this vocabulary and encoding. No pretrained embeddings are used.

## Models

### Mean-pooled embedding baseline

Each token ID maps to a learned vector $e_i \in \mathbb{R}^{d}$. With mask $m_i=1$ for real tokens and 0 for padding, the sentence vector is

$$h = \frac{\sum_i m_i e_i}{\max(1,\sum_i m_i)}.$$

The masked mean is passed through dropout, a ReLU hidden layer, dropout, and a four-class linear layer. Padding therefore contributes nothing to the average.

### Multi-kernel CNN

The embedding sequence is transposed to channels-first format. Three parallel 1D convolutions use widths 3, 4, and 5. For a convolution filter $W$ and local window $x_{t:t+k-1}$, each feature is $c_t=\mathrm{ReLU}(W*x_{t:t+k-1}+b)$. Global max pooling selects the strongest activation for each filter; pooled branch vectors are concatenated and passed through dropout and a four-class output layer. Kernel widths 3, 4, and 5 respond to local patterns spanning roughly three-, four-, and five-token phrases, respectively. This lets the model combine phrase patterns at several scales.

### Student-designed extension: spelling-error robustness

Experiment C uses the same CNN capacity as B and adds reproducible character-level noise to a configurable fraction of its training examples. Deletion, insertion, substitution, and adjacent transposition are selected randomly, with a per-word probability and a cap on the share of words changed. Very short tokens are left alone, punctuation is preserved, and labels remain attached to their original article. The generated examples are re-created deterministically from the seed and epoch. Validation stays clean. Evaluation uses the same clean test examples for all models plus one shared, fixed noisy copy of each test article.

This is a synthetic robustness test: it represents a restrained subset of typing errors, not every real spelling or keyboard error distribution.

## Training setup

Default settings: seed 42, embedding dimension 128, 128 filters per CNN kernel, kernel widths 3/4/5, dropout 0.3, batch size 128, AdamW at 0.001, up to 10 epochs, early-stopping patience 3, and maximum length 64. Cross-entropy is optimized. The best validation-loss checkpoint is saved for each model. A ReduceLROnPlateau scheduler reduces the learning rate when validation loss stalls. CUDA is selected automatically when available; CPU is supported.

## Experimental methodology and ablation

| Experiment | Architecture | Spelling-noise training |
|---|---|---|
| A | Mean-pooled embedding | No |
| B | Multi-kernel CNN | No |
| C | Same multi-kernel CNN | Yes, mixed with clean articles |

Every model is trained independently on the same train/validation split. The clean and noisy test conditions use identical underlying articles and labels. Accuracy, macro precision, macro recall, macro F1, class-wise precision/recall/F1, and confusion matrices are computed from model predictions. Robustness gap is `clean test accuracy − noisy test accuracy`; a smaller gap indicates less degradation under this synthetic perturbation. The ablation compares B and C to isolate the augmentation policy, while A and B compare pooling with convolution.

## Actual results

The table below is populated by the end-to-end run. A fresh checkout shows no invented or placeholder metrics.

<!-- RESULTS:START -->

| Experiment | Clean accuracy | Noisy accuracy | Macro precision (clean) | Macro recall (clean) | Macro F1 (clean) | Trainable parameters | Training seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mean-Pooled Baseline | 0.9197 | 0.9162 | 0.9198 | 0.9197 | 0.9197 | 5,605,380 | 105.8 |
| Multi-Kernel CNN | 0.9193 | 0.9180 | 0.9193 | 0.9193 | 0.9193 | 5,786,884 | 489.5 |
| Extended CNN (noise augmentation) | 0.9217 | 0.9207 | 0.9217 | 0.9217 | 0.9217 | 5,786,884 | 556.1 |

These values are generated from actual saved-checkpoint predictions by `main.py`. Robustness gap is clean accuracy minus noisy accuracy. See `outputs/metrics.json` for full per-class reports and the confusion matrices.

<!-- RESULTS:END -->

Interpret results from the generated `outputs/metrics.txt` and `outputs/metrics.json`. One random seed and one synthetic noise recipe are a useful lab demonstration, not evidence of broad statistical significance.

## Visualizations and artifacts

The run creates 300-DPI plots for dataset class distribution, token length distribution, train/validation accuracy and loss, one clean confusion matrix per experiment, clean-test metric comparison, clean-vs-noisy accuracy, and robustness gap. Detailed class reports and matrices are saved to JSON/text. Best checkpoints are stored as `models/model_1.pt` through `models/model_3.pt`; dataset caches live in this assignment directory.

## Folder structure

```text
Assignment3_MultiKernel_CNN/
├── README.md, requirements.txt, config.py, main.py
├── src/                 # data, preprocessing, models, augmentation, train/evaluate/plots
├── models/               # best validation checkpoints
├── outputs/              # final metrics, history and figures
├── models_smoke/         # isolated one-epoch smoke checkpoints
└── outputs_smoke/        # isolated smoke artifacts
```

## Installation and execution

Use Python 3.10+ in a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py --help
python main.py
```

Useful options are `--epochs 10`, `--batch-size 128`, `--max-length 64`, `--noise-probability 0.12`, and `--noise-fraction 0.5`. `python main.py --evaluate-only` loads the three final checkpoints without retraining and regenerates evaluation outputs. `python main.py --smoke-test` runs a one-epoch, reduced-data pipeline in `models_smoke/` and `outputs_smoke/` without overwriting final experiment artifacts. The official AG News download requires internet on first run; a clear error is raised if it cannot be loaded. No alternative dataset is silently substituted.

## Limitations and observations

The CNN max-pooling implementation masks sequence positions after the actual article length. Convolution windows near boundaries can include padded embeddings, as in ordinary padded text CNNs; padding embeddings are fixed at zero. The noise generator applies a simple uniform character operation and does not model context-sensitive spelling or word-level substitutions. Results may vary with hyperparameters and hardware, and CPU training can take considerably longer than a GPU run.
