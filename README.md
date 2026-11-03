# Deep Learning Laboratory

**Repository:** `DeepLearningLab_1BM24AI202` &nbsp;|&nbsp; **Student:** Tiyasha Sarkar &nbsp;|&nbsp; **USN:** 1BM24AI202 &nbsp;|&nbsp; **GitHub:** [`tiyamisu`](https://github.com/tiyamisu)

This repository hosts practical assignments and implementations for the **Deep Learning Laboratory** course. Each assignment is structured as an independent, fully reproducible module with its own source code, dedicated models, generated evaluation artifacts, dependencies, and documentation.

---

## Repository Overview

```text
DeepLearningLab_1BM24AI202/
│
├── Assignment1_CNN/
│   ├── README.md                      # Detailed assignment report and results
│   ├── requirements.txt               # Dependencies for Assignment 1
│   ├── cnn_part1.py                   # Complete implementation script
│   ├── models/
│   │   └── cifar10_cnn.pth            # Best validation checkpoint (Val Acc: 63.45%)
│   └── outputs/                       # Visualizations, confusion matrix, metrics, history
│
├── Assignment2_Residual_CNNs/
│   ├── README.md                      # Comprehensive documentation and comparison tables
│   ├── requirements.txt               # Dependencies for Assignment 2
│   ├── main.py                        # Central pipeline driver
│   ├── config.py                      # Hyperparameter and run configuration
│   ├── src/                           # Modular implementations (Residual block, Grad-CAM, etc.)
│   ├── models/                        # Checkpoints (Plain, Residual, MobileNetV3)
│   └── outputs/                       # Comparative curves, Grad-CAM overlays, metrics
│
├── .gitignore                         # Repository-level ignore rules
└── README.md                          # Repository overview and navigation
```

---

## Laboratory Assignments

### [Assignment 1: Convolution, Max-Pooling and a Basic CNN on CIFAR-10](Assignment1_CNN/README.md)
* **Focus:** First-principles implementation of fundamental CNN operations, Hugging Face Hub dataset exploration, and custom PyTorch CNN training.
* **Core Topics:**
  - Exploring model and dataset cards on Hugging Face Hub (`uoft-cs/cifar10`).
  - Scratch 2D convolution and 2D max-pooling in pure NumPy with unit test assertions.
  - Spatial dimension arithmetic across various kernel sizes, strides, and zero-padding configurations.
  - Leak-free train / validation / test splits (10,000 / 2,000 / 2,000) on CIFAR-10.
  - PyTorch 2-layer ConvNet with dropout regularization and best-validation model checkpointing.
* **Key Measured Results:**
  - **Best Validation Accuracy:** **63.45%** (Epoch 14)
  - **Test Accuracy:** **62.00%**
  - **Artifacts:** Confusion matrix, training/validation loss & accuracy curves, dimension grids, 15 sample predictions.
* **Folder:** [`Assignment1_CNN/`](Assignment1_CNN/)

---

### [Assignment 2: Residual CNNs, Data Augmentation, Transfer Learning & Grad-CAM](Assignment2_Residual_CNNs/README.md)
* **Focus:** Advanced architectural patterns, training stability, transfer learning strategies, and interpretability.
* **Core Topics:**
  - Implementation of modular `ResidualBlock` with identity and projection shortcuts ($y = \mathcal{F}(x) + x$).
  - Controlled architectural comparison between a 13-convolution `PlainCNN` and `ResidualCNN`.
  - Data augmentation (random cropping, horizontal flips, mild color jitter) and Batch Normalization.
  - Transfer learning with pretrained `MobileNetV3-Small`: comparing **frozen feature extraction** against **partial fine-tuning**.
  - Visual interpretability using intermediate feature maps and **Grad-CAM** gradient-weighted class activation mapping.
* **Folder:** [`Assignment2_Residual_CNNs/`](Assignment2_Residual_CNNs/)

---

## Getting Started

Each assignment is self-contained. Navigate to the respective assignment directory to install its dependencies and execute its scripts:

### For Assignment 1:
```bash
cd Assignment1_CNN
pip install -r requirements.txt
python cnn_part1.py
```

### For Assignment 2:
```bash
cd Assignment2_Residual_CNNs
pip install -r requirements.txt
python main.py
```
