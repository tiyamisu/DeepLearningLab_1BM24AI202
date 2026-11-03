# Assignment 1 - Convolution, Max-Pooling and a Basic CNN on CIFAR-10

**Course:** Deep Learning Lab (Continuous Evaluation - Part 1) &nbsp;|&nbsp; **USN:** 1BM24AI202 &nbsp;|&nbsp; **GitHub:** `tiyamisu` &nbsp;|&nbsp; **Repository:** `DeepLearningLab_1BM24AI202`

---

## 1. Objective

The objective of this assignment is to understand the core mathematical operations behind Convolutional Neural Networks (CNNs) by implementing them from scratch, exploring pretrained models and datasets on the Hugging Face Hub, and designing, training, and evaluating a complete CNN pipeline in PyTorch:

- **Hugging Face Hub Exploration:** Query live dataset and model cards to study metadata, intended use, architecture descriptions, and limitations.
- **Scratch NumPy Implementations:** Implement 2D convolution and 2D max-pooling from first principles without deep-learning frameworks, verifying outputs against hand calculations and unit tests.
- **Dimensional Analysis:** Analyze the mathematical relationship governing feature map dimensions under varying kernel sizes, strides, and padding.
- **Data Pipeline & Preprocessing:** Load CIFAR-10, construct disjoint, leak-free training, validation, and test splits, and transform RGB images into normalized tensors.
- **CNN Architecture & Training:** Build a modular PyTorch CNN, train it on 10,000 CIFAR-10 images with Adam optimization and dropout regularization, and checkpoint the best validation model.
- **Rigorous Evaluation:** Quantify model performance using test loss, overall test accuracy, class-level precision, recall, and F1-scores, a 10x10 confusion matrix, and visual inspection of test predictions.

---

## 2. Dataset and Data Split

### CIFAR-10 Dataset
The **CIFAR-10** dataset consists of 60,000 32x32 color (RGB) images across 10 mutually exclusive classes:
`airplane`, `automobile`, `bird`, `cat`, `deer`, `dog`, `frog`, `horse`, `ship`, `truck`.

The dataset is loaded directly from the Hugging Face Hub (`uoft-cs/cifar10`, with fallback to `cifar10`).

### Train / Validation / Test Distribution
To reflect realistic compute budgets while maintaining statistically rigorous evaluation, a total subset of **14,000 images** is utilized:

| Subset | Size | Source | Purpose |
|---|---:|---|---|
| **Training** | 10,000 images | Random slice of official CIFAR-10 train set (Seed: 42) | Model weight optimization |
| **Validation** | 2,000 images | Disjoint random slice of official CIFAR-10 train set | Hyperparameter monitoring & checkpoint selection |
| **Testing** | 2,000 images | Random slice of official CIFAR-10 test set | Final unbiased model performance evaluation |
| **Total** | **14,000 images** | | |

> **Data Leakage Prevention:** Per-channel mean and standard deviation for normalization are calculated strictly from the **10,000 training images** only. Train and validation index partitions are verified to be strictly disjoint.

---

## 3. Scratch Convolution and Max-Pooling (NumPy)

### 2D Convolution (`convolution2d`)
Implemented in pure NumPy following the standard deep learning cross-correlation convention:
$$\text{Output}[i, j] = \sum_{m} \sum_{n} \text{Input}_{\text{padded}}[i \cdot S + m, \; j \cdot S + n] \times \text{Kernel}[m, n]$$
- Supports arbitrary kernel sizes, arbitrary strides ($S$), and zero-padding ($P$).
- Verified against hand calculation on a $5 \times 5$ matrix with a $3 \times 3$ vertical Sobel filter, matching expected values exactly:
  $$\begin{bmatrix} -6 & 12 & 16 \\ -5 & 7 & 12 \\ -6 & -1 & 3 \end{bmatrix}$$
- Numerically asserted against `torch.nn.functional.conv2d` for consistency.

### 2D Max-Pooling (`max_pooling2d`)
- Slides a window of shape $(\text{pool\_size} \times \text{pool\_size})$ over the input matrix and computes the maximum element in each window.
- Verified on a $4 \times 4$ test matrix with $2 \times 2$ pooling (stride 2) producing $\begin{bmatrix} 6 & 5 \\ 8 & 9 \end{bmatrix}$ and $3 \times 3$ pooling (stride 1) producing $\begin{bmatrix} 7 & 6 \\ 8 & 9 \end{bmatrix}$.

### Feature Map Dimensionality Formula
For an input dimension $W_{\text{in}}$, kernel size $K$, padding $P$, and stride $S$:
$$W_{\text{out}} = \left\lfloor \frac{W_{\text{in}} + 2P - K}{S} \right\rfloor + 1$$

#### Output Spatial Dimension Grid (for 32x32 input):
| Kernel Size | Stride | Padding = 0 | Padding = 1 | Padding = 2 |
|:---:|:---:|:---:|:---:|:---:|
| **3 x 3** | 1 | 30 x 30 | 32 x 32 ("same") | 34 x 34 |
| **3 x 3** | 2 | 15 x 15 | 16 x 16 | 17 x 17 |
| **5 x 5** | 1 | 28 x 28 | 30 x 30 | 32 x 32 |
| **5 x 5** | 2 | 14 x 14 | 15 x 15 | 16 x 16 |

- **Kernel Size:** Larger kernels increase the receptive field but reduce output spatial dimensions when unpadded.
- **Stride:** Downsamples feature maps by taking steps of size $S$, scaling output resolution inversely by approximately $S$.
- **Padding:** Preserves border information and controls spatial dimensional shrinkage.

---

## 4. CNN Architecture

The model is built in PyTorch using sequential convolutional and linear layers:

```text
Input: [Batch, 3, 32, 32]
│
├── Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1)
├── ReLU()
├── MaxPool2d(kernel_size=2, stride=2)   ──> Output: [Batch, 32, 16, 16]
│
├── Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
├── ReLU()
├── MaxPool2d(kernel_size=2, stride=2)   ──> Output: [Batch, 64, 8, 8]
│
├── Flatten()                            ──> Output: [Batch, 4096]
├── Linear(in_features=4096, out_features=128)
├── ReLU()
├── Dropout(p=0.3)
└── Linear(in_features=128, out_features=10)   ──> Output: [Batch, 10]
```

### Parameter Count Breakdown:
- **Conv Layer 1:** $(3 \times 3 \times 3 + 1) \times 32 = 896$ parameters
- **Conv Layer 2:** $(32 \times 3 \times 3 + 1) \times 64 = 18,496$ parameters
- **Linear Layer 1:** $(4096 + 1) \times 128 = 524,416$ parameters
- **Linear Layer 2:** $(128 + 1) \times 10 = 1,290$ parameters
- **Total Trainable Parameters:** **545,098**

---

## 5. Training Configuration

- **Loss Function:** `nn.CrossEntropyLoss()`
- **Optimizer:** `torch.optim.Adam` (Learning Rate: `1e-3`)
- **Batch Size:** 64
- **Epochs:** 20
- **Random Seed:** 42 (ensures deterministic splits and initialization)
- **Model Checkpointing:** The model checkpoint is saved whenever validation accuracy achieves a new maximum. Weights from the best validation epoch are reloaded for final test set evaluation.
- **Checkpoint Location:** `models/cifar10_cnn.pth`

---

## 6. Experimental Results

The experiment ran across 20 full epochs. The model selected for test evaluation was checkpointed at **Epoch 14**, where validation accuracy reached its peak.

### Summary Metrics
| Metric | Value |
|---|---|
| **Best Validation Epoch** | **Epoch 14** |
| **Best Validation Accuracy** | **63.45%** |
| **Validation Loss at Best Epoch** | 1.3465 |
| **Final Test Loss** | 1.3423 |
| **Final Test Accuracy** | **62.00%** |
| **Macro Average F1-Score** | 0.6217 |
| **Weighted Average F1-Score** | 0.6203 |

### Per-Class Test Performance
*Evaluated on the 2,000-image test set (from `outputs/metrics.txt`):*

| Class | Precision | Recall | F1-Score | Support |
|---|:---:|:---:|:---:|:---:|
| **Airplane** | 0.6364 | 0.6584 | 0.6472 | 202 |
| **Automobile** | 0.7784 | 0.7059 | 0.7404 | 204 |
| **Bird** | 0.3702 | 0.5272 | 0.4350 | 184 |
| **Cat** | 0.5029 | 0.3707 | 0.4268 | 232 |
| **Deer** | 0.5647 | 0.5189 | 0.5408 | 185 |
| **Dog** | 0.5797 | 0.5530 | 0.5660 | 217 |
| **Frog** | 0.6933 | 0.7879 | 0.7376 | 198 |
| **Horse** | 0.6304 | 0.6667 | 0.6480 | 174 |
| **Ship** | 0.7701 | 0.6907 | 0.7283 | 194 |
| **Truck** | 0.7418 | 0.7524 | 0.7470 | 210 |
| **Overall Accuracy** | | | **0.6200** | 2000 |
| **Macro Avg** | 0.6268 | 0.6232 | 0.6217 | 2000 |
| **Weighted Avg** | 0.6273 | 0.6200 | 0.6203 | 2000 |

### Key Observations
1. **Vehicles vs Animals:** Vehicles (`automobile`: 74.0% F1, `truck`: 74.7% F1, `ship`: 72.8% F1) achieve substantially higher classification accuracy due to distinct geometric contours and consistent structural features.
2. **Animal Confusions:** `cat` (42.7% F1) and `bird` (43.5% F1) exhibit higher confusion rates, primarily with visually similar classes such as `dog` and `deer`.
3. **Generalization Gap:** Training loss decreases monotonically down to ~0.177, while validation loss plateaus around epoch 6-8 and gently rises after epoch 14, highlighting the expected capacity boundary of a small 2-conv layer CNN on 10,000 samples and validating the necessity of dropout and best-validation checkpointing.

---

## 7. Visualizations and Artifacts

All figures and logs are preserved in `outputs/` and `models/`:

| File Path | Description |
|---|---|
| `outputs/sample_images.png` | CIFAR-10 sample image per class with class labels |
| `outputs/convolution_result.png` | NumPy scratch convolution result comparing raw input, edge kernel, and feature maps |
| `outputs/max_pooling_result.png` | NumPy max-pooling visualization demonstrating window reduction from 4x4 to 2x2 |
| `outputs/kernel_stride_padding.png` | Receptive field and spatial output size grids under various (K, S, P) configurations |
| `outputs/training_validation_loss.png` | Training loss vs. Validation loss curve across 20 epochs |
| `outputs/training_validation_accuracy.png` | Training accuracy vs. Validation accuracy curve across 20 epochs |
| `outputs/confusion_matrix.png` | 10x10 normalized confusion matrix for test set predictions |
| `outputs/sample_predictions.png` | 15 test sample predictions displaying true vs. predicted classes and correctness flags |
| `outputs/metrics.txt` | Complete classification report with precision, recall, F1, and support per class |
| `outputs/training_history.json` | Recorded history per epoch of train/val loss and train/val accuracy |
| `outputs/hub_exploration.txt` | Live model card and dataset card excerpts fetched from Hugging Face Hub |
| `models/cifar10_cnn.pth` | Saved PyTorch model checkpoint from the best validation epoch (Epoch 14) |

---

## 8. Installation and Execution

### Prerequisites
Python 3.10+ with `pip`.

### Setup
```bash
# Navigate to the Assignment 1 folder
cd Assignment1_CNN

# Install exact dependencies
pip install -r requirements.txt
```

### Running the Script
```bash
# 1. Full assignment run (10,000 train / 2,000 val / 2,000 test, 20 epochs)
python cnn_part1.py

# 2. Fast smoke test (verifies full pipeline with miniature subsets in seconds)
python cnn_part1.py --smoke-test

# 3. NumPy-only mode (executes sections 2-4 without PyTorch or network access)
python cnn_part1.py --numpy-only

# 4. Custom training hyperparameters
python cnn_part1.py --epochs 10 --batch-size 128 --lr 0.0005

# 5. Interactive visualization mode (displays plot windows in addition to saving)
python cnn_part1.py --show
```

---

## 9. Folder Structure

```text
Assignment1_CNN/
│
├── README.md                          # Comprehensive Assignment 1 documentation
├── requirements.txt                   # Assignment 1 dependencies
├── cnn_part1.py                       # Self-contained implementation script
│
├── models/
│   ├── .gitkeep
│   └── cifar10_cnn.pth                # Best checkpoint (Val Acc: 63.45%)
│
└── outputs/
    ├── confusion_matrix.png
    ├── convolution_result.png
    ├── hub_exploration.txt
    ├── kernel_stride_padding.png
    ├── max_pooling_result.png
    ├── metrics.txt
    ├── sample_images.png
    ├── sample_predictions.png
    ├── training_history.json
    ├── training_validation_accuracy.png
    └── training_validation_loss.png
```

