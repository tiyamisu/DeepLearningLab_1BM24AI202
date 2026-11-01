# Deep Learning Lab - Convolution, Max-Pooling and a Basic CNN on CIFAR-10

**Repository:** `DeepLearningLab_1BM24AI202` &nbsp;|&nbsp; **Author:** GitHub `tiyamisu` &nbsp;|&nbsp; **USN:** 1BM24AI202

> Everything is in one script, `cnn_part1.py`. All accuracy numbers and curves are produced by actually
> running it; this README intentionally contains **no pre-filled results**. After you run the script,
> open `outputs/metrics.txt` for the real numbers.

---

## 1. Project overview
This lab introduces the Hugging Face Hub (datasets, models and model cards), implements 2D convolution and
max-pooling **from scratch in NumPy**, studies how kernel size, stride and padding change feature-map size,
and finally trains a small CNN in PyTorch on a **14,000-image subset of CIFAR-10**.

## 2. Objectives
- Locate public datasets/models on the Hugging Face Hub and read their documentation.
- Implement and verify convolution and max-pooling without deep-learning libraries.
- Predict output dimensions with the standard formula and explain the role of kernel size, stride and padding.
- Convert RGB images to tensors and separate training / validation / test data.
- Train and evaluate a CNN; interpret learning curves, confusion matrix and example predictions.

## 3. Learning outcomes and where they are covered
| # | Outcome | Where in the project |
|---|---|---|
| 1 | Locate dataset + model repo, interpret documentation | Section 1 of the script (`explore_hub`) -> prints live dataset card / model card excerpts, saved in `outputs/hub_exploration.txt` |
| 2 | Single-channel convolution and max-pooling verified on a small matrix | Sections 2 and 3 (`convolution2d`, `max_pooling2d`) with hard-coded hand-computed expected results and `assert`s |
| 3 | Predict output dimensions; explain kernel/stride/padding | Section 4 (12-setting table, checked against the real NumPy output shape), `outputs/kernel_stride_padding.png` |
| 4 | RGB -> tensor; train / validation / test | Section 5: PIL -> NumPy `(H,W,C)` -> tensor `(C,H,W)` -> normalised; 10,000 / 2,000 / 2,000 split |
| 5 | Train, evaluate, interpret | Section 7: loss/accuracy curves, 10x10 confusion matrix, 15 example predictions, classification report |

## 4. Technologies
Python 3.10+, NumPy, Matplotlib, PyTorch, Hugging Face `datasets`, `huggingface_hub`, Pillow, scikit-learn.
(No TensorFlow / Keras.)

## 5. Hugging Face Hub (introduction)
The Hub hosts Git repositories of **models**, **datasets** and **Spaces**. Each repository's `README.md` is its
documentation: a *model card* (intended use, training data, limitations, metrics) or a *dataset card*
(structure, splits, licence), preceded by YAML metadata. Public repositories need **no token**.
`datasets.load_dataset(...)` downloads and caches data; `huggingface_hub.HfApi`, `ModelCard` and `DatasetCard`
search and read metadata. The script queries the Hub **live** and prints the dataset card and the model card of a
public CIFAR-10 image-classification model (architecture, intended use, limitations *as written in that card*;
if a card lacks a section the script says so). The Hub model is used only for documentation reading; the lab CNN
is trained from scratch.

## 6. Dataset
CIFAR-10: 60,000 colour images, 32x32 pixels, RGB, 10 classes (official split: 50,000 train / 10,000 test).
The script loads it from the Hub (expected repository id `uoft-cs/cifar10`, with the legacy alias `cifar10` as
fallback; the script detects the image/label columns and class names from the dataset's own features instead of
assuming them).

**Classes (label index -> name):** 0 airplane, 1 automobile, 2 bird, 3 cat, 4 deer, 5 dog, 6 frog, 7 horse, 8 ship, 9 truck.

## 7. Subset distribution (exact, as required)
| Subset | Images | Source |
|---|---:|---|
| Training | 10,000 | random slice of the official *train* split |
| Validation | 2,000 | a *disjoint* slice of the official *train* split |
| Testing | 2,000 | random sample of the official *test* split |
| **Total** | **14,000** | |

Seed 42 (`--seed`) makes the split reproducible. Train/validation indices come from one permutation (so they cannot
overlap); the test images come from the official test split. The script asserts the sizes and checks index and
pixel-content overlap. Channel mean/std for normalisation are computed from the **training subset only**.

## 8. NumPy convolution
`convolution2d(input_matrix, kernel, stride=1, padding=0)` zero-pads the input, slides the kernel, multiplies
element-wise and sums. It uses the CNN convention (cross-correlation: kernel not flipped, same as `nn.Conv2d`).
Verified on a 5x5 input with a 3x3 vertical-edge kernel; result
`[[-6, 12, 16], [-5, 7, 12], [-6, -1, 3]]` was computed by hand and with an independent pure-Python loop and is
asserted in the script (also padding=1 -> 5x5, stride=2 -> 2x2, identity kernel). If PyTorch is installed it is
additionally compared with `F.conv2d` *as a check only*.

## 9. NumPy max-pooling
`max_pooling2d(input_matrix, pool_size=2, stride=None)` (stride defaults to the pool size) takes the maximum in each
window. Verified on a 4x4 matrix: 2x2/stride 2 -> `[[6,5],[8,9]]`; 3x3/stride 1 -> `[[7,6],[8,9]]`.
Pooling reduces size and computation, adds small translation invariance, keeps the strongest activations and has no
learnable parameters.

## 10. Kernel size, stride and padding
`Output size = floor((Input + 2 x Padding - Kernel) / Stride) + 1`

Input 32x32 (computed by the script and checked against real `convolution2d` output):

| Kernel | Stride | Pad 0 | Pad 1 | Pad 2 |
|---|---|---|---|---|
| 3x3 | 1 | 30 | 32 | 34 |
| 3x3 | 2 | 15 | 16 | 17 |
| 5x5 | 1 | 28 | 30 | 32 |
| 5x5 | 2 | 14 | 15 | 16 |

- **Kernel size:** larger kernel -> larger receptive field, more weights, smaller output (loses k-1 pixels at stride 1, pad 0).
- **Stride:** larger stride -> window skips positions -> output roughly divided by the stride.
- **Padding:** adds zeros around the border -> larger output; "same" size at stride 1 needs p = (k-1)/2; it preserves border information.

## 11. CNN architecture
`Conv(3->32, 3x3, pad 1) -> ReLU -> MaxPool(2) -> Conv(32->64, 3x3, pad 1) -> ReLU -> MaxPool(2) -> Flatten (4096)
-> Linear(4096->128) -> ReLU -> Dropout(0.3) -> Linear(128->10)`.
Shapes: `[B,3,32,32] -> [B,32,16,16] -> [B,64,8,8] -> [B,4096] -> [B,128] -> [B,10]`.
By arithmetic this has 545,098 trainable parameters; the script prints the actual count.
Dropout(0.3) is the one small addition to the suggested architecture, to limit over-fitting on 10k images.

## 12. Training methodology
CrossEntropyLoss, Adam (lr 1e-3), batch size 64, 20 epochs (all configurable with `--batch-size`, `--epochs`, `--lr`).
Per epoch the script records training/validation loss and accuracy (training accuracy is measured while training,
with dropout active). The weights from the epoch with the **best validation accuracy** are kept and saved to
`models/cifar10_cnn.pth`. GPU is used automatically when available, otherwise CPU. Seeds are fixed for reproducibility
(GPU runs may still differ slightly between hardware).

## 13. Evaluation methodology
The test subset is used **once**, after training, with the best-validation weights: test loss, test accuracy,
per-class precision/recall/F1 (`classification_report`), macro and weighted averages, a 10x10 confusion matrix
(rows = actual, columns = predicted, class-name labels), and 15 example predictions marked correct/incorrect. The script
also prints a plain-language reading of the learning curves computed from the recorded values.

## 14. Installation (local, Windows)
```bash
python -m pip install numpy matplotlib torch datasets huggingface_hub pillow scikit-learn
```
or `python -m pip install -r requirements.txt`.

## 15. Running locally
```bash
python cnn_part1.py                  # full assignment run (10,000 / 2,000 / 2,000, 20 epochs)
python cnn_part1.py --smoke-test     # quick pipeline check (tiny subsets, 2 epochs, writes to *_smoke folders)
python cnn_part1.py --numpy-only     # sections 2-4 only (no PyTorch / internet needed)
python cnn_part1.py --epochs 10 --batch-size 128
python cnn_part1.py --show           # also open plot windows
```
The first run downloads CIFAR-10 (public, no token) into the Hugging Face cache.

## 16. Running in Google Colab
1. **Runtime -> Change runtime type -> T4 GPU -> Save.**
2. Install (PyTorch and NumPy are already present - do not reinstall them):
   ```python
   %pip install -q datasets huggingface_hub pillow scikit-learn
   ```
3. Get the script into Colab: either `from google.colab import files; files.upload()` and choose `cnn_part1.py`,
   or `!git clone https://github.com/tiyamisu/DeepLearningLab_1BM24AI202.git` then `%cd DeepLearningLab_1BM24AI202`.
4. Run: `%run cnn_part1.py --show` (inline plots) or `!python cnn_part1.py`.
5. Download results:
   ```python
   !zip -r results.zip outputs models
   from google.colab import files; files.download("results.zip")
   ```

## 17. Outputs
| File | Content |
|---|---|
| `outputs/sample_images.png` | one CIFAR-10 image per class |
| `outputs/convolution_result.png` | input, kernel, feature maps (also with padding / stride) |
| `outputs/max_pooling_result.png` | 4x4 input and 2x2 pooled map with windows highlighted |
| `outputs/kernel_stride_padding.png` | output-size grids for 3x3 and 5x5 kernels |
| `outputs/training_validation_loss.png` | loss curves |
| `outputs/training_validation_accuracy.png` | accuracy curves |
| `outputs/confusion_matrix.png` | 10x10 test confusion matrix |
| `outputs/sample_predictions.png` | 15 test images, actual vs predicted |
| `outputs/metrics.txt`, `training_history.json`, `hub_exploration.txt` | numeric results and fetched Hub documentation |
| `models/cifar10_cnn.pth` | trained weights (+ class names, normalisation stats) |

## 18. Project structure
```
DeepLearningLab_1BM24AI202/
+-- cnn_part1.py
+-- README.md
+-- requirements.txt
+-- .gitignore
+-- outputs/          (figures + metrics)
+-- models/           (cifar10_cnn.pth)
```

## 19. Conclusion
The lab connects the mathematics of convolution and pooling (implemented and verified by hand in NumPy) to the layers of
a working PyTorch CNN, and shows a full, leak-free train / validation / test workflow on a documented public dataset.
Report your own run's results from `outputs/metrics.txt`; compare training and validation curves to discuss
over-fitting, and use the confusion matrix to discuss which classes (typically visually similar animals) are confused.
