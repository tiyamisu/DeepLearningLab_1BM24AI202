# Deep Learning Laboratory

**Repository:** `DeepLearningLab_1BM24AI202` &nbsp;|&nbsp; **Student:** Tiyasha Sarkar &nbsp;|&nbsp; **USN:** 1BM24AI202 &nbsp;|&nbsp; **GitHub:** [`tiyamisu`](https://github.com/tiyamisu)

This repository contains the continuous evaluation assignments for the **Deep Learning Laboratory** course. Each assignment is organized as a self-contained, reproducible module with its own source code, configuration, saved checkpoints, evaluation artifacts, dependencies, and documentation.

---

## Repository Structure

```text
DeepLearningLab_1BM24AI202/
│
├── Assignment1_CNN/               # NumPy conv/pooling & basic PyTorch CNN (CIFAR-10)
├── Assignment2_Residual_CNNs/     # Plain vs. Residual CNNs, MobileNetV3 & Grad-CAM (CIFAR-10)
├── Assignment3_MultiKernel_CNN/   # Multi-kernel 1D CNN & spelling-noise robustness (AG News)
├── Assignment4_RNN/               # Pure-NumPy Elman RNN & manual BPTT (FSDD MFCCs)
├── .gitignore
└── README.md
```

---

## Assignments Overview

| # | Assignment | Domain / Dataset | Core Techniques | Key Measured Results | Links |
|---:|---|---|---|---|---|
| 1 | **Convolution, Max-Pooling & Basic CNN** | Vision / CIFAR-10 | NumPy 2D Conv & MaxPool, Hugging Face Hub, 2-layer PyTorch CNN | **63.45%** best val acc, **62.00%** test acc | [Folder](Assignment1_CNN/) · [README](Assignment1_CNN/README.md) |
| 2 | **Residual CNNs, Transfer Learning & Grad-CAM** | Vision / CIFAR-10 | Residual blocks, Augmentation + BN, MobileNetV3-Small, Grad-CAM | **66.55%** Residual CNN, **88.40%** fine-tuned MobileNetV3 | [Folder](Assignment2_Residual_CNNs/) · [README](Assignment2_Residual_CNNs/README.md) |
| 3 | **Multi-Kernel 1D CNN** | NLP / AG News | Masked mean-pooling vs. parallel 1D CNN (3/4/5), spelling-noise augmentation | **92.17%** clean / **92.07%** noisy test acc (Extended CNN) | [Folder](Assignment3_MultiKernel_CNN/) · [README](Assignment3_MultiKernel_CNN/README.md) |
| 4 | **NumPy RNN with BPTT** | Audio / FSDD (MFCC) | Pure-NumPy Elman RNN, manual masked BPTT, finite-diff grad check, Adam | **85.33%** test acc, **0.8525** macro F1 | [Folder](Assignment4_RNN/) · [README](Assignment4_RNN/README.md) |

---

## Detailed Summaries

### 1. [Assignment 1: Convolution, Max-Pooling and a Basic CNN on CIFAR-10](Assignment1_CNN/README.md)
* **Objective:** Implement core CNN operations from scratch, explore dataset/model cards on the Hugging Face Hub, and build an end-to-end PyTorch image classifier.
* **Key Concepts:**
  * Hugging Face Hub exploration (`uoft-cs/cifar10`) and leak-free train / validation / test splitting (10,000 / 2,000 / 2,000).
  * Pure-NumPy 2D convolution (`convolution2d`) and 2D max-pooling (`max_pooling2d`) verified against hand calculations and `torch.nn.functional.conv2d`.
  * Spatial dimension analysis across kernel sizes, strides, and zero-padding.
  * PyTorch 2-layer CNN (545,098 trainable parameters) trained with Adam and Dropout (`0.3`).
* **Results:** Best validation accuracy **63.45%** (Epoch 14); test accuracy **62.00%** (Macro F1 **0.6217**).
* **Location:** [`Assignment1_CNN/`](Assignment1_CNN/) · [Full Report](Assignment1_CNN/README.md)

---

### 2. [Assignment 2: Residual CNNs, Augmentation + Batch Normalisation, Transfer Learning & Grad-CAM](Assignment2_Residual_CNNs/README.md)
* **Objective:** Compare plain and residual CNNs under controlled settings, evaluate transfer learning strategies, and interpret predictions visually.
* **Key Concepts:**
  * Controlled comparison between a 13-convolution `PlainCNN` and `ResidualCNN` ($y = \mathcal{F}(x) + x$ with identity and projection shortcuts).
  * Training-only data augmentation (random crop, horizontal flip, mild color jitter) and Batch Normalization.
  * Transfer learning with `MobileNetV3-Small` (`IMAGENET1K_V1`): frozen feature extraction vs. partial fine-tuning.
  * Interpretability via intermediate feature maps and **Grad-CAM** overlays.
* **Results (Test Accuracy):** Plain CNN **63.90%**, Residual CNN **66.55%**, Frozen MobileNetV3-Small **85.45%**, Partially Fine-Tuned MobileNetV3-Small **88.40%**.
* **Location:** [`Assignment2_Residual_CNNs/`](Assignment2_Residual_CNNs/) · [Full Report](Assignment2_Residual_CNNs/README.md)

---

### 3. [Assignment 3: Multi-Kernel 1D CNN for AG News](Assignment3_MultiKernel_CNN/README.md)
* **Objective:** Classify news articles into World, Sports, Business, and Sci/Tech, and evaluate robustness to character-level spelling noise.
* **Key Concepts:**
  * Leak-free stratified 90/10 split of the official AG News training set (120,000 train, 7,600 test) with training-only vocabulary construction.
  * Masked mean-pooled embedding baseline vs. multi-kernel 1D CNN (parallel kernel widths 3, 4, and 5 with global max pooling).
  * Controlled ablation on synthetic character-level noise augmentation (deletion, insertion, substitution, transposition).
* **Results (Clean / Noisy Test Accuracy):**
  * Mean-Pooled Baseline: **91.97%** / **91.62%** (5,605,380 parameters)
  * Multi-Kernel CNN: **91.93%** / **91.80%** (5,786,884 parameters)
  * Extended CNN (noise augmentation): **92.17%** / **92.07%** (5,786,884 parameters)
* **Location:** [`Assignment3_MultiKernel_CNN/`](Assignment3_MultiKernel_CNN/) · [Full Report](Assignment3_MultiKernel_CNN/README.md)

---

### 4. [Assignment 4: NumPy RNN with Backpropagation Through Time for Spoken Digit Recognition](Assignment4_RNN/README.md)
* **Objective:** Implement an Elman RNN and manual BPTT from scratch in NumPy to classify variable-length spoken-digit MFCC sequences.
* **Key Concepts:**
  * Pure-NumPy tanh recurrence ($D=13, H=64, C=10$; 5,642 parameters) and numerically stable log-sum-exp softmax cross-entropy.
  * Masked variable-length sequence handling and manual BPTT verified via finite-difference numerical gradient checking.
  * Mini-batch NumPy Adam optimizer with global L2 gradient clipping (`5.0`) and early stopping on validation loss.
  * Acoustic MFCC and hidden-state evolution visualizations across valid frames.
* **Results:** Best validation loss **0.4906** at Epoch 42 (peak validation accuracy **89.44%** at Epoch 43); official test accuracy **85.33%** (Macro F1 **0.8525**, Cross-Entropy Loss **0.5681**).
* **Location:** [`Assignment4_RNN/`](Assignment4_RNN/) · [Full Report](Assignment4_RNN/README.md)

---

## Getting Started

Each assignment has its own `requirements.txt` and entry point. Navigate into any assignment folder to install dependencies and run:

```bash
# Assignment 1
cd Assignment1_CNN && pip install -r requirements.txt && python cnn_part1.py

# Assignment 2
cd Assignment2_Residual_CNNs && pip install -r requirements.txt && python main.py

# Assignment 3
cd Assignment3_MultiKernel_CNN && pip install -r requirements.txt && python main.py

# Assignment 4
cd Assignment4_RNN && pip install -r requirements.txt && python main.py
```
