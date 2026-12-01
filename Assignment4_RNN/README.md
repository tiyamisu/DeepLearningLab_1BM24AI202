# NumPy RNN with Backpropagation Through Time for Spoken Digit Recognition

## Assignment and problem statement

This Deep Learning Lab project implements a vanilla recurrent neural network (RNN) and backpropagation through time (BPTT) directly in NumPy. It verifies the analytical gradients with finite differences, trains on the prepared Free Spoken Digit Dataset MFCC sequences, evaluates the selected model on the official test split, and visualizes hidden-state evolution.

The goal is to classify a spoken digit from an ordered series of acoustic feature frames. Unlike a fixed-size image, an utterance is naturally a sequence, and its duration varies. The RNN therefore reads each frame in order and carries a hidden representation from one time step to the next.

## Objectives

- Implement recurrent forward propagation and stable softmax cross-entropy using NumPy.
- Derive and implement gradients for all five parameter groups with manual BPTT.
- Verify masked, variable-length BPTT with numerical finite differences.
- Train with mini-batch NumPy Adam, gradient clipping, validation, early stopping, and a safe NumPy checkpoint.
- Report real test-set classification metrics and visualize both predictions and hidden states.

## RNN architecture and equations

For a batch-first input (x_tin\mathbb{R}^{B\times D}), the Elman RNN updates its hidden state as

\[
h_t = \tanh(x_t W_{xh} + h_{t-1} W_{hh} + b_h), \qquad h_0=0.
\]

The final valid hidden state represents each utterance. The classifier produces logits and probabilities:

\[
z = h_L W_{hy}+b_y, \qquad p_k=\frac{\exp(z_k)}{\sum_j\exp(z_j)}.
\]

Here (L) is the true sequence length for that sample. The implementation subtracts the maximum logit before exponentiation and uses the log-sum-exp identity for cross-entropy, avoiding overflow and unstable logarithms. For a batch of (B) labeled sequences, the loss is

\[
\mathcal{L}=\frac{1}{B}\sum_{i=1}^{B}\left[\log\sum_k\exp(z_{ik})-z_{i,y_i}\right].
\]

The trainable parameter count for input width (D), hidden width (H), and (C) classes is (DH+H^2+H+HC+C). With this project’s (D=13,H=64,C=10), the model has **5,642 parameters**.

## Forward propagation, variable lengths, and padding

The saved MFCC sequences are already standardized using statistics fitted on training frames. The RNN loader does not normalize them again. For efficient batches, sequences are right-padded with zero and accompanied by lengths and a Boolean valid-frame mask.

At a valid step, the network applies the tanh recurrence. At a padded step, the hidden state is carried forward unchanged. The classifier gathers (h_{L_i}) for each sample rather than selecting the final position of the padded batch. Thus padding cannot modify the sequence representation. During BPTT the mask also prevents padded inputs from contributing to any weight or bias gradient; the identity carry through padding routes gradients to the correct last real step.

## Backpropagation Through Time

BPTT is necessary because the same recurrent matrix (W_{hh}) is reused at every time step. The final loss depends on earlier inputs through a chain of hidden states, so each shared parameter’s gradient must include its contribution at every valid step.

For the softmax-cross-entropy output,

\[
\Delta z = \frac{P-Y}{B},\quad
\nabla W_{hy}=h_L^T\Delta z,\quad
\nabla b_y=\sum_i\Delta z_i,\quad
\Delta h_L=\Delta z W_{hy}^T.
\]

Moving backward through time, the hidden pre-activation derivative is

\[
\Delta a_t=\Delta h_t\odot(1-h_t^2),
\]

and each time step contributes

\[
\nabla W_{xh} \mathrel{+}=x_t^T\Delta a_t,\quad
\nabla W_{hh} \mathrel{+}=h_{t-1}^T\Delta a_t,\quad
\nabla b_h \mathrel{+}=\sum_i\Delta a_{t,i},\quad
\Delta h_{t-1}=\Delta a_tW_{hh}^T.
\]

The code injects the classifier gradient at each sample’s own final valid frame and accumulates these terms over valid times. Batch averaging is applied consistently through \((P-Y)/B\). Before each update, the global L2 norm across all gradient arrays is clipped to 5.0 when it exceeds the threshold.

Adam keeps separate first and second moments for each parameter array. At update (t), it computes (m_t=\beta_1m_{t-1}+(1-\beta_1)g_t), (v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2), corrects initialization bias with (\hat m_t=m_t/(1-\beta_1^t)) and (\hat v_t=v_t/(1-\beta_2^t)), then updates (\theta\leftarrow\theta-\eta\hat m_t/(\sqrt{\hat v_t}+\epsilon)). This run uses (\beta_1=0.9), (\beta_2=0.999), and (\epsilon=10^{-8}).

## Numerical gradient verification

`gradient_check.py` tests every scalar in `W_xh`, `W_hh`, `b_h`, `W_hy`, and `b_y` on a small float64 model. A three-sequence batch has lengths `[4, 2, 3]`; padded input frames are deliberately nonzero, ensuring masking is actually tested. For each parameter value \(\theta\), the numerical derivative is

\[
\frac{\mathcal{L}(\theta+\epsilon)-\mathcal{L}(\theta-\epsilon)}{2\epsilon},\qquad \epsilon=10^{-5}.
\]

The standalone run compares it with manual BPTT and records element counts, maximum and mean absolute and relative errors, and pass/fail for each group in `outputs/gradient_check_results.txt`.

## Dataset and MFCC features

The prepared dataset is the Free Spoken Digit Dataset (FSDD), with digit labels 0–9. Each recording is represented as a variable-length sequence of 13 MFCC coefficients per frame. MFCCs summarize the short-time spectral envelope on a perceptual Mel scale. The existing extraction uses 40 Mel bands, a 25 ms Hann window, 10 ms hop, and a 256-point FFT at 8 kHz. Dataset inspection, splitting, normalization, and MFCC methodology are documented in [DATASET_README.md](DATASET_README.md) and `data/preprocessing_report.txt`.

The verified splits contain 2,160 training, 540 validation, and 300 official test examples. Official FSDD test indices 0–4 remain held out. The 80/20 train-validation split was made only from official training indices 5–49. The model-selection loop reads training and validation data only. The official test NPZ is opened only after training and best-checkpoint selection finish.

Each split archive loads safely with `allow_pickle=False` and contains `X`, `y`, `lengths`, and `mask`. Shapes are:

| Split | X shape | Samples per digit |
|---|---:|---:|
| Train | `(2160, 229, 13)` | 216 |
| Validation | `(540, 220, 13)` | 54 |
| Test | `(300, 115, 13)` | 30 |

## Training, validation, checkpointing

The default experiment uses a 64-unit tanh RNN, 32 sequences per mini-batch, Adam learning rate 0.001, at most 50 epochs, patience 7, global gradient clipping at 5.0, and seed 42. Only training sample order is shuffled. Validation loss is measured after each epoch; early stopping monitors validation cross-entropy, and the checkpoint is selected by the lowest validation loss. The complete epoch history and actual elapsed time are saved. Parameters are stored as named numeric arrays in `models/best_rnn.npz`; architecture and run settings are also saved as JSON metadata, without pickle. A reload check compares validation probabilities exactly.

## Evaluation and visual interpretation

The selected checkpoint is evaluated on the official test split. The report includes accuracy, macro precision/recall/F1, per-digit precision/recall/F1/support, loss, parameter count, best validation result, and training duration. Undefined per-class metrics use zero-division behavior 0. The confusion matrix rows are true digits and columns are predictions.

Hidden-state heatmaps show how each of the 64 units changes over valid frames. Activation curves track selected units, and the norm plot shows the overall hidden-state magnitude. A paired visualization contrasts two correctly classified test utterances from different digits; its companion MFCC heatmap shows the acoustic sequence presented to the RNN. Padded frames are never plotted as recurrent activity.

### Actual experiment results

The model trained for 49 of the 50 maximum epochs and stopped after seven epochs without a new best validation loss. The best-loss checkpoint is from epoch 42 (validation loss 0.4906, validation accuracy 0.8741). Peak validation accuracy across the run was 0.8944 at epoch 43. Training took 27.35 seconds on this CPU environment.

On the official 300-sequence test split, the selected checkpoint reached **85.33% accuracy**, **0.8608 macro precision**, **0.8533 macro recall**, **0.8525 macro F1**, and **0.5681 cross-entropy loss**. Per-digit recall ranged from 0.7000 for digit 8 to 0.9667 for digit 1. The confusion matrix shows 21/30 digit-8 examples correct (four were predicted as 6); digits 1 and 4 had 29/30 and 28/30 correct respectively. Full measured values are in `outputs/metrics.txt`, `outputs/classification_report.txt`, and `outputs/confusion_matrix.csv`.

The hidden-state heatmaps show time-varying activity across valid MFCC frames. In the paired plot, two correctly recognized digits form different activation patterns as their acoustic sequences unfold; the L2 norm also changes over time rather than staying fixed. This illustrates the RNN’s recurrent summary of the frame history. See the high-resolution plots in `outputs/`.

## Project structure

```text
Assignment4_RNN/
├── README.md
├── DATASET_README.md
├── config.py
├── main.py
├── gradient_check.py
├── prepare_dataset.py                # Existing preprocessing pipeline; not run by training
├── src/
│   ├── rnn.py                         # NumPy forward and manual BPTT
│   ├── loss.py                        # Stable softmax and cross-entropy
│   ├── optimizer.py                   # NumPy Adam
│   ├── bptt.py                        # Global gradient clipping
│   ├── data.py                        # Safe MFCC split loader and batching
│   ├── train.py                       # Training loop and early stopping
│   ├── evaluate.py                    # Metrics and reports
│   └── visualization.py               # Training, test, MFCC, and hidden-state figures
├── data/processed/                    # Existing verified MFCCs and manifest
├── models/                            # Best NumPy checkpoint and config
├── outputs/                           # Reports and generated plots
└── tests/                             # Model, BPTT, optimizer, data, and training checks
```

## Installation and execution

From the Assignment 4 folder in PowerShell:

```powershell
python -m pip install -r requirements.txt
python gradient_check.py
python main.py
```

Useful options:

```powershell
python main.py --help
python main.py --epochs 50 --hidden-size 64 --batch-size 32 --learning-rate 0.001 --seed 42
python main.py --smoke-test
python main.py --evaluate-only
python -m pytest tests -v
```

The smoke test uses only synthetic inputs and writes no model or result files. Evaluation-only mode loads the saved checkpoint and does not retrain. Tests are also standard-library `unittest` cases and can run with `python -m unittest discover -s tests -v` when pytest is unavailable.

## Limitations

This is a small speaker-dependent spoken-digit dataset, so test results should not be interpreted as broad speech-recognition performance. A single final hidden state compresses the whole utterance into one vector; longer or more varied speech may benefit from richer recurrent architectures, but this assignment intentionally demonstrates the vanilla RNN and its BPTT directly.
