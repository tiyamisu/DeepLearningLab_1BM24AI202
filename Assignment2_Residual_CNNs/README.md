# Assignment 2 - Residual CNNs, Augmentation + Batch Normalisation, Transfer Learning, Grad-CAM

**Course:** Deep Learning Lab (continuous evaluation) &nbsp;|&nbsp; **USN:** 1BM24AI202 &nbsp;|&nbsp; **GitHub:** `tiyamisu`

> **Status of the results.** All numbers in this project are produced by running `python main.py`.
> Nothing is typed in by hand. The section *"Actual experimental results"* below is **overwritten automatically**
> by `main.py` with the measured table when a full run finishes. If it still says "not generated yet",
> the full run has not been executed in this copy of the repository.

## 1. Objective
Implement residual connections and compare plain vs residual CNNs; apply data augmentation and batch
normalisation; compare **frozen feature extraction** with **partial fine-tuning** of a pretrained
MobileNetV3-Small on a CIFAR-10 subset; visualise **feature maps** and **Grad-CAM** explanations.

## 2. Learning outcomes
1. Build a reusable residual block (identity and projection shortcuts) and explain `y = F(x) + x`.
2. Use data augmentation and batch normalisation and explain how they improve generalisation and stability.
3. Compare a plain CNN and a residual CNN fairly (same split, same settings) using measured metrics.
4. Use a pretrained lightweight CNN: replace the classifier, freeze/unfreeze layers, compare two strategies.
5. Interpret models with intermediate feature maps and Grad-CAM.

## 3. Technologies
Python 3.10+, PyTorch, torchvision (CIFAR-10 dataset + MobileNetV3-Small weights API), NumPy, Matplotlib,
Pillow, scikit-learn (metrics only).

## 4. Folder structure
```
Assignment2_Residual_CNNs/
+-- README.md  requirements.txt  main.py  config.py  .gitignore
+-- src/
|   +-- dataset.py        CIFAR-10 loading, seeded non-overlapping splits, Dataset/DataLoader
|   +-- transforms.py     train (augmented) and eval (deterministic) transforms, 224px ImageNet pipeline
|   +-- plain_cnn.py      PlainBlock + PlainCNN (no skips)
|   +-- residual_cnn.py   ResidualBlock (identity / projection shortcut) + ResidualCNN
|   +-- pretrained_cnn.py MobileNetV3-Small loading, head replacement, freezing, verification helpers
|   +-- train.py          seeding, device, training loop, best-validation checkpointing
|   +-- evaluate.py       test metrics, confusion matrix, metrics.txt / model_summary.txt / README table
|   +-- visualization.py  curves, comparisons, confusion matrices, augmentation grid, feature maps
|   +-- gradcam.py        Grad-CAM with forward/backward hooks + overlay figure
+-- models/    plain_cnn.pth  residual_cnn.pth  frozen_mobilenet.pth  finetuned_mobilenet.pth
+-- outputs/   figures, metrics.txt, training_history.json, model_summary.txt
```

## 5. Dataset (Module 1)
CIFAR-10 (60,000 32x32 RGB images, 10 classes) loaded with `torchvision.datasets.CIFAR10`; it is cached in
`~/.cache/dl_lab_cifar10` (outside the repository; override with the `CIFAR10_DATA_DIR` environment variable).

| Subset | Default size (`config.py`) | Source |
|---|---:|---|
| Training | 10,000 | seeded slice of the official train split |
| Validation | 2,000 | disjoint seeded slice of the official train split |
| Test | 2,000 | seeded sample of the official test split |
| Transfer-learning train / val | 3,000 / 1,000 | first N images of the training / validation subsets |

The transfer experiments use smaller training/validation sets because 224x224 inputs are much slower on a CPU;
they are evaluated on the **same 2,000-image test subset** as the CNNs. All sizes are configurable
(`config.py` or `--n-train`, `--n-val`, `--n-test`, `--transfer-train`, `--transfer-val`). `main.py` prints the actual
sizes and per-class distributions, asserts the exact sizes and the absence of train/val index overlap, and also
checks for identical-pixel images across subsets. Seed = 42. Normalisation statistics come from the training subset only.

**Training / validation / test.** Training data updates the weights. Validation data is never used for updates; it
monitors generalisation and selects the best epoch. Test data is used once per model at the end and never for tuning.

## 6. Data augmentation and batch normalisation (Module 2)
*Augmentation* (training only): random crop with 4-pixel padding, random horizontal flip, mild colour jitter (+-10 %).
Validation/test use only `ToTensor + Normalize` (deterministic; `main.py` asserts that two calls give identical tensors).
`outputs/augmentation_examples.png` shows originals next to augmented versions. Augmentation creates new plausible
variants every epoch, so the network cannot memorise exact pixels and learns features that tolerate shifts, mirroring and
lighting changes, which reduces over-fitting.

*Batch normalisation:* per channel, `x_hat = (x - mu_batch) / sqrt(var_batch + eps)`, `y = gamma * x_hat + beta` (gamma, beta
learned; running statistics used at evaluation time). It keeps activations in a stable range, permits larger learning rates,
reduces sensitivity to initialisation, speeds up convergence and has a mild regularising effect. Every convolution in the
plain and residual CNNs is followed by BN.

## 7. Architectures (Modules 3-4)
Both CNNs are the **same network except for the skip connections**: stem conv(3->16)+BN+ReLU, three stages with widths
16/32/64 and 2 blocks each (stride-2 at the start of stages 2 and 3: 32x32 -> 16x16 -> 8x8), global average pooling,
FC(128)+ReLU+Dropout(0.3)+FC(10). That is 13 3x3 convolutions in each network.
* `PlainBlock`: conv-BN-ReLU-conv-BN-ReLU.
* `ResidualBlock`: `y = ReLU(BN(conv(ReLU(BN(conv(x))))) + shortcut(x))`; **identity** shortcut when shapes match, **projection**
  shortcut (1x1 conv with the same stride + BN) when channels or resolution change. The block raises an error if `F(x)` and the
  shortcut shapes differ, and `main.py` prints the shapes of every block and checks that an identity block with `F(x) = 0`
  returns `ReLU(x)`.

Training settings are identical for both: AdamW (lr 1e-3, weight decay 5e-4), cosine learning-rate schedule, batch 64, 12 epochs,
same seed and split. The checkpoint with the best **validation** accuracy is kept.

## 8. Residual connections explained
A plain block must learn the full mapping `H(x)`. A residual block learns the **residual** `F(x) = H(x) - x` and outputs
`y = F(x) + x`. 
* *Information flow:* if extra depth is not useful, `F(x)` can shrink towards 0 and the block passes `x` through unchanged, so
  identity is easy to represent and deeper nets should not be worse than shallower ones.
* *Gradient flow:* `dy/dx = dF/dx + 1`. The constant `1` gives the gradient a direct path to earlier layers through every block, so
  it cannot vanish entirely even when `dF/dx` is small, which makes deep networks easier to train.
* *Dimensions:* `F(x)` and `x` must have the same shape to be added, hence the projection shortcut when the shape changes.

Whether this helps for this small 13-layer network is decided by the measured results (a network this shallow may show little difference).

## 9. Transfer learning with MobileNetV3-Small (Module 6)
Weights: `torchvision.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1` (official weights API). The last layer `classifier[3]`
(1024 -> 1000) is replaced by a new `Linear(1024, 10)`. Images are resized 32 -> 224 and normalised with the ImageNet mean/std;
the **same pipeline** is used in both experiments (only a random horizontal flip is applied to training images).
If the weights cannot be downloaded, the script reports the failure, marks those experiments "not run", and **never** falls back
to a randomly initialised model.

| | Experiment A - frozen | Experiment B - partial fine-tuning |
|---|---|---|
| Trainable | only the new `classifier[3]` | new `classifier[3]` + last 3 entries of `model.features` (`config.unfreeze_last_n`) |
| Learning rates | head 1e-3 | head 1e-3, unfrozen backbone blocks 1e-4 (10x smaller) |
| Frozen parts | everything else, kept in `eval()` so BatchNorm statistics are not changed | everything before the unfrozen blocks, also in `eval()` |

`main.py` verifies the trainable layers (asserted set of trainable units, printed per-layer table), and after training checks
that **every frozen tensor, including BatchNorm buffers, is bit-identical to its pre-training snapshot** while trainable tensors changed.
Parameter counts, training time, curves, test accuracy, precision, recall and F1 are all measured. No claim about which strategy is better
is made unless the measured gap exceeds roughly two standard errors (the code enforces this wording in `metrics.txt`).

## 10. Feature maps and Grad-CAM (Modules 7-8)
*Feature maps* (`feature_maps.png`): a correctly classified test image is passed through the trained Residual CNN; forward hooks capture the
output of the stem and three residual blocks; the first 8 channels of each layer are shown. Early layers (high resolution) respond to
simple patterns such as edges, colour blobs and textures; deeper layers (lower resolution, more channels) respond to larger, more abstract
shapes useful for the class decision.

*Grad-CAM* (`gradcam_explanations.png`): a forward hook stores the activations `A` of the last convolutional stage and a backward hook stores
the gradients of the predicted-class score; channel weights `alpha_k` = global average of the gradients; `cam = ReLU(sum_k alpha_k A^k)`, normalised
to [0,1], resized to the input resolution and overlaid on the image. The figure shows the original image with its actual class, then, for the Residual
CNN and the fine-tuned MobileNetV3, the heatmap, the overlay and the predicted class (correct or incorrect). It uses 3 correctly and 3 incorrectly
classified test images (chosen by the Residual CNN, seeded). Grad-CAM shows which regions raised the predicted class score, which helps to check whether
a model looks at the object or at background cues, particularly for wrong predictions. It is an explanation aid, not proof of causality.

## 11. Installation
```bash
python -m pip install -r requirements.txt
```
(CPU-only PyTorch is fine. If installing torch is slow, see https://pytorch.org/get-started/locally/ for the CPU wheel command.)

## 12. How to run (from inside this folder, Windows / VS Code terminal)
```bash
cd Assignment2_Residual_CNNs
python main.py --smoke-test      # tiny end-to-end check (writes to outputs_smoke/ and models_smoke/); needs internet once
python main.py                   # full run (defaults in config.py)
python main.py --epochs 8 --n-train 5000 --transfer-epochs 3     # faster run if CPU time is limited
python main.py --skip-transfer   # only the plain and residual CNNs
```
The first run downloads CIFAR-10 (about 170 MB) and the MobileNetV3-Small weights (about 10 MB) into cache folders outside the repository.
Output folders are created automatically. Runtime on a CPU depends on your machine; reduce `--epochs` / `--n-train` if needed.

## 13. Actual experimental results
<!-- RESULTS_START -->
Measured by `main.py` (CNN subsets train/val/test = 10000/2000/2000; transfer subsets = 3000/1000/2000):

| Experiment | Trainable params | Train time (s) | Best epoch | Best val acc | Clean train acc | Test acc | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Plain CNN | 181,466 | 317.0 | 12 | 0.6370 | 0.6673 | 0.6390 | 0.6326 | 0.6415 | 0.6308 |
| Residual CNN | 184,218 | 330.5 | 12 | 0.6710 | 0.7136 | 0.6655 | 0.6599 | 0.6687 | 0.6604 |
| MobileNetV3-Small frozen feature extraction | 10,250 | 99.2 | 5 | 0.8380 | 0.9217 | 0.8545 | 0.8562 | 0.8576 | 0.8554 |
| MobileNetV3-Small partial fine-tuning | 654,890 | 139.6 | 5 | 0.8820 | 0.9943 | 0.8840 | 0.8855 | 0.8854 | 0.8851 |

**Observations (computed from these numbers):**

- Plain CNN test accuracy 63.90% vs Residual CNN 66.55% (difference -2.65 points; approx. 2 standard errors = 3.01 points on 2000 test images). The gap is within sampling noise, so this run does NOT show that either is better.
- Trainable parameters: 181,466 vs 184,218; training time 317.0s vs 330.5s.
- Generalisation gap (clean train acc - test acc): Plain CNN +2.83 pts, Residual CNN +4.81 pts.
- MobileNetV3-Small frozen feature extraction test accuracy 85.45% vs MobileNetV3-Small partial fine-tuning 88.40% (difference -2.95 points; approx. 2 standard errors = 2.13 points on 2000 test images). MobileNetV3-Small partial fine-tuning is higher by more than sampling noise in this single run.
- Trainable parameters: 10,250 vs 654,890; training time 99.2s vs 139.6s.
- Generalisation gap (clean train acc - test acc): MobileNetV3-Small frozen feature extraction +6.72 pts, MobileNetV3-Small partial fine-tuning +11.03 pts.
- All results come from ONE run with ONE random seed; repeat with other seeds (--seed) before drawing firm conclusions.
<!-- RESULTS_END -->

## 14. Output files
| File | Content |
|---|---|
| `outputs/sample_images.png` | one training image per class |
| `outputs/augmentation_examples.png` | originals vs random augmentations |
| `outputs/plain_cnn_training.png`, `residual_cnn_training.png` | loss and accuracy curves per model |
| `outputs/model_comparison.png` | side-by-side loss/accuracy curves + metric bar chart (plain vs residual) |
| `outputs/confusion_matrix_plain.png`, `confusion_matrix_residual.png` | 10x10 test confusion matrices |
| `outputs/pretrained_comparison.png` | frozen vs partial fine-tuning: curves, metrics, parameters, time |
| `outputs/feature_maps.png` | feature maps of the Residual CNN |
| `outputs/gradcam_explanations.png` | Grad-CAM for the Residual CNN and fine-tuned MobileNetV3 |
| `outputs/metrics.txt` | all measured results, classification reports, computed observations |
| `outputs/training_history.json` | epoch-wise train/validation loss and accuracy for every experiment |
| `outputs/model_summary.txt` | architectures, parameter counts, trainable-layer tables, explanations |
| `models/*.pth` | best-validation checkpoints (state dict, class names, normalisation, best epoch) |

"Training accuracy" is reported two ways: the last-epoch running accuracy (augmented images, dropout on) and a **clean** accuracy
(no augmentation, dropout off) used for the generalisation gap `clean train acc - test acc`.

## 15. Conclusion
This assignment connects the theory of skip connections, batch normalisation and augmentation to measured experiments on identical data splits,
compares training a small CNN from scratch with reusing ImageNet features (frozen vs partially fine-tuned), and uses feature maps and Grad-CAM to
look inside the models. Draw conclusions only from the measured table above: single-seed differences smaller than about two standard errors on a
2,000-image test set are not evidence that one model is better.
