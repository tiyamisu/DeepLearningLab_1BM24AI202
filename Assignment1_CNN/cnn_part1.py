#!/usr/bin/env python3
"""
Deep Learning Lab - Continuous Evaluation (Part 1)
Convolution, Max-Pooling and a Basic CNN on CIFAR-10

Sections
    1. Hugging Face Hub, dataset loading and model cards
    2. 2D convolution from scratch (NumPy)
    3. 2D max-pooling from scratch (NumPy)
    4. Kernel size / stride / padding analysis
    5. CIFAR-10 subsets (10,000 train / 2,000 val / 2,000 test) and tensors
    6. Basic CNN in PyTorch
    7. Training, learning curves, confusion matrix, predictions, metrics

Usage
    python cnn_part1.py                 # full experiment
    python cnn_part1.py --numpy-only    # only sections 2-4 (no torch / no internet needed)
    python cnn_part1.py --smoke-test    # tiny, fast pipeline check (writes to *_smoke folders)
    python cnn_part1.py --epochs 10 --batch-size 128
    python cnn_part1.py --show          # also open plot windows (default: save only)
"""

import argparse
import copy
import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path

# Make printing safe on Windows consoles with legacy code pages.
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

INSTALL_CMD = ("python -m pip install numpy matplotlib torch datasets "
               "huggingface_hub pillow scikit-learn")

try:
    import numpy as np
    import matplotlib
    if "--show" not in sys.argv:          # headless-safe: save figures without opening windows
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
except ImportError as exc:
    sys.exit(f"Missing dependency '{exc.name}'. Install everything with:\n  {INSTALL_CMD}")

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
    TORCH_OK = True
except ImportError:
    TORCH_OK = False
    Dataset = object          # placeholders so the file still imports without torch
    nn = None

# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------
CIFAR10_CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
                   "dog", "frog", "horse", "ship", "truck"]
N_TRAIN, N_VAL, N_TEST = 10_000, 2_000, 2_000          # required by the assignment
HF_DATASET_CANDIDATES = ["uoft-cs/cifar10", "cifar10"]  # current id first, legacy alias second
SHOW = "--show" in sys.argv

try:
    BASE_DIR = Path(__file__).resolve().parent
except NameError:                                        # e.g. executed via exec() in a notebook
    BASE_DIR = Path.cwd()


# --------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------
def banner(title):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def finish_figure(fig, path):
    """Save a figure, optionally show it, then free memory."""
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  [saved] {path}")
    if SHOW:
        plt.show()
    plt.close(fig)


def plot_matrix(ax, mat, title):
    """Draw a small matrix as a heat-map with the numeric value written in every cell."""
    mat = np.asarray(mat)
    ax.imshow(mat, cmap="Blues")
    span = (mat.max() - mat.min()) or 1.0
    for (i, j), v in np.ndenumerate(mat):
        shade = (v - mat.min()) / span
        ax.text(j, i, f"{v:g}", ha="center", va="center", fontsize=11,
                fontweight="bold", color="white" if shade > 0.55 else "black")
    ax.set_title(title, fontsize=10)
    ax.set_xticks(range(mat.shape[1]))
    ax.set_yticks(range(mat.shape[0]))


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    if TORCH_OK:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def parse_args():
    p = argparse.ArgumentParser(description="Deep Learning Lab - CNN on CIFAR-10")
    p.add_argument("--epochs", type=int, default=20, help="training epochs (default 20)")
    p.add_argument("--batch-size", type=int, default=64, help="batch size (default 64)")
    p.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate (default 1e-3)")
    p.add_argument("--seed", type=int, default=42, help="random seed (default 42)")
    p.add_argument("--numpy-only", action="store_true", help="run sections 2-4 only")
    p.add_argument("--skip-hub", action="store_true", help="skip Hub exploration (section 1A)")
    p.add_argument("--smoke-test", action="store_true",
                   help="tiny subsets + 2 epochs to check the pipeline; NOT the assignment run")
    p.add_argument("--show", action="store_true", help="open plot windows as well as saving")
    return p.parse_args()


# ======================================================================================
# MODULE 1 - Hugging Face Hub, dataset loading and model cards
# ======================================================================================
HUB_INTRO = """
What is the Hugging Face Hub?
  A public platform (huggingface.co) that hosts versioned Git repositories of
  MODELS, DATASETS and demo Spaces. Every repository has a README that acts as
  its documentation: a "model card" for models and a "dataset card" for datasets,
  with YAML metadata (license, tags, task, datasets used, metrics) followed by
  free text (description, intended use, limitations, training details).
  - `datasets` library : load_dataset("<owner>/<name>") downloads + caches a dataset.
  - `huggingface_hub`  : HfApi / ModelCard / DatasetCard to search and read metadata.
  No account or token is needed for public repositories.
"""


def extract_section(markdown_text, keywords, max_chars=700):
    """Return the body of the first markdown heading whose title contains any keyword."""
    lines = markdown_text.splitlines()
    start, level = None, None
    for idx, line in enumerate(lines):
        m = re.match(r"^(#{1,6})\s+(.*)", line)
        if m and any(k in m.group(2).lower() for k in keywords):
            start, level = idx + 1, len(m.group(1))
            break
    if start is None:
        return None
    body = []
    for line in lines[start:]:
        m = re.match(r"^(#{1,6})\s+", line)
        if m and len(m.group(1)) <= level:
            break
        body.append(line)
    text = "\n".join(body).strip()
    if not text:
        return None
    return text[:max_chars] + (" ..." if len(text) > max_chars else "")


def explore_hub(log_path):
    """
    1A. Locate CIFAR-10 and a public image-classification model on the Hub and print
    what their ACTUAL documentation says. Everything printed here is fetched live;
    nothing is hard-coded. Returns the verified dataset repo id (or None if offline).
    """
    log = []

    def say(text=""):
        print(text)
        log.append(text)

    say(HUB_INTRO.strip("\n"))
    try:
        from huggingface_hub import HfApi, DatasetCard, ModelCard
    except ImportError:
        say("  huggingface_hub is not installed -> skipping live Hub exploration.")
        return None

    api = HfApi()
    verified_id = None

    # ---- dataset repository -------------------------------------------------------
    say("\n--- Dataset repository ---")
    for repo_id in HF_DATASET_CANDIDATES:
        try:
            info = api.dataset_info(repo_id)
            verified_id = info.id
            say(f"  Repository id : {info.id}")
            say(f"  Downloads (30d): {getattr(info, 'downloads', 'n/a')}   Likes: {getattr(info, 'likes', 'n/a')}")
            say(f"  Tags          : {', '.join(list(info.tags or [])[:12])}")
            try:
                card = DatasetCard.load(info.id)
                meta = card.data.to_dict() if card.data is not None else {}
                for key in ("pretty_name", "license", "task_categories", "size_categories", "language"):
                    if key in meta:
                        say(f"  card.{key:<16}: {meta[key]}")
                say("  Dataset card text (first 600 chars):")
                say("    " + card.text.strip()[:600].replace("\n", "\n    "))
            except Exception as exc:
                say(f"  (could not read dataset card: {type(exc).__name__}: {exc})")
            break
        except Exception as exc:
            say(f"  Could not fetch '{repo_id}': {type(exc).__name__}")
    if verified_id is None:
        say("  Dataset repository could not be reached (offline?).")

    # ---- model repository ---------------------------------------------------------
    say("\n--- Public image-classification model repository (CIFAR-10) ---")
    candidates, seen = [], set()
    for query in ("cifar10 cnn", "cifar10 resnet", "cifar10"):
        try:
            for m in api.list_models(search=query, filter="image-classification",
                                     sort="downloads", limit=10):
                mid = getattr(m, "id", None) or getattr(m, "modelId", None)
                if mid and mid not in seen:
                    seen.add(mid)
                    candidates.append(mid)
        except Exception as exc:
            say(f"  Model search '{query}' failed: {type(exc).__name__}")
    if not candidates:
        say("  No model repositories found (offline?).")
    else:
        cnn_hints = ("cnn", "resnet", "convnext", "mobilenet", "efficientnet",
                     "vgg", "densenet", "regnet")
        ordered = ([c for c in candidates if any(h in c.lower() for h in cnn_hints)] +
                   [c for c in candidates if not any(h in c.lower() for h in cnn_hints)])
        say(f"  Search results (top): {', '.join(candidates[:5])}")
        for model_id in ordered[:5]:
            try:
                card = ModelCard.load(model_id)
                minfo = api.model_info(model_id)
            except Exception as exc:
                say(f"  Could not read card for {model_id}: {type(exc).__name__}")
                continue
            is_cnn = any(h in model_id.lower() for h in cnn_hints)
            say(f"\n  Selected model : {model_id}")
            if not is_cnn:
                say("  NOTE: the id does not obviously name a CNN family; check the architecture below.")
            say(f"  pipeline_tag   : {getattr(minfo, 'pipeline_tag', 'n/a')}")
            say(f"  library        : {getattr(minfo, 'library_name', 'n/a')}")
            meta = card.data.to_dict() if card.data is not None else {}
            say(f"  license        : {meta.get('license', 'not stated')}")
            say(f"  datasets       : {meta.get('datasets', 'not stated')}")
            say(f"  metrics        : {meta.get('metrics', 'not stated')}")
            cfg = getattr(minfo, "config", None) or {}
            say(f"  architectures  : {cfg.get('architectures', 'not in config')}  model_type: {cfg.get('model_type', 'n/a')}")
            text = card.text or ""
            sections = [
                ("Architecture / model description", ("architecture", "model description", "model details")),
                ("Intended use", ("intended use", "intended uses", "uses")),
                ("Limitations / bias / risks", ("limitation", "bias", "risk")),
                ("Training details", ("training",)),
            ]
            for label, kws in sections:
                body = extract_section(text, kws)
                say(f"\n  [{label}]")
                say("    " + (body.replace("\n", "\n    ") if body else
                              "(this model card has no section with that heading)"))
            say("\n  Note: this Hub model is only for reading documentation. The CNN trained in this"
                "\n  lab is built and trained from scratch in section 6/7.")
            break

    try:
        log_path.write_text("\n".join(log), encoding="utf-8")
        print(f"  [saved] {log_path}")
    except OSError:
        pass
    return verified_id


def load_cifar10_from_hub(preferred_id=None):
    """1B. Load CIFAR-10 with Hugging Face Datasets and discover its feature names."""
    try:
        from datasets import load_dataset, Image as HFImage, ClassLabel
    except ImportError:
        raise RuntimeError("The 'datasets' package is missing. Install with:\n  " + INSTALL_CMD)

    ids = ([preferred_id] if preferred_id else []) + [i for i in HF_DATASET_CANDIDATES if i != preferred_id]
    last_err, train, test, used_id = None, None, None, None
    for repo_id in ids:
        try:
            train = load_dataset(repo_id, split="train")
            test = load_dataset(repo_id, split="test")
            used_id = repo_id
            break
        except Exception as exc:
            last_err = exc
    if train is None:
        raise RuntimeError(f"Could not load CIFAR-10 from the Hugging Face Hub ({last_err}).\n"
                           "Check your internet connection (public data, no token needed).")

    img_col = next(n for n, f in train.features.items() if isinstance(f, HFImage))
    lbl_col = next(n for n, f in train.features.items() if isinstance(f, ClassLabel))
    class_names = list(train.features[lbl_col].names)
    if len(class_names) != 10:
        raise RuntimeError(f"Expected 10 classes, found {len(class_names)}")
    if class_names != CIFAR10_CLASSES:
        print(f"  WARNING: label names differ from the expected list: {class_names}")
    return {"train": train, "test": test, "img_col": img_col, "lbl_col": lbl_col,
            "class_names": class_names, "repo_id": used_id}


def show_dataset_info(raw, out_dir):
    train, test = raw["train"], raw["test"]
    first = train[0][raw["img_col"]]
    print(f"  Repository       : {raw['repo_id']}")
    print(f"  Features         : {train.features}")
    print(f"  Official splits  : train={len(train)} images, test={len(test)} images")
    print(f"  Image (PIL)      : size={first.size} (W x H), mode={first.mode}")
    print(f"  Number of classes: {len(raw['class_names'])}")
    print(f"  Label names      : {dict(enumerate(raw['class_names']))}")

    labels = np.array(train[raw["lbl_col"]])
    fig, axes = plt.subplots(2, 5, figsize=(11, 5))
    for cls, ax in enumerate(axes.ravel()):
        idx = int(np.where(labels == cls)[0][0])
        ax.imshow(train[idx][raw["img_col"]].convert("RGB"))
        ax.set_title(f"{cls}: {raw['class_names'][cls]}", fontsize=10)
        ax.axis("off")
    fig.suptitle("CIFAR-10 sample RGB images (one per class, 32x32 pixels)")
    finish_figure(fig, out_dir / "sample_images.png")


# ======================================================================================
# MODULE 2 - 2D convolution from scratch
# ======================================================================================
def conv_output_size(input_size, kernel_size, stride=1, padding=0):
    """Output size = floor((Input + 2*Padding - Kernel) / Stride) + 1"""
    return (input_size + 2 * padding - kernel_size) // stride + 1


def convolution2d(input_matrix, kernel, stride=1, padding=0):
    """
    Single-channel 2D convolution (CNN convention = cross-correlation: the kernel is
    NOT flipped, exactly like nn.Conv2d). Zero padding is added on all four sides.
    """
    x = np.asarray(input_matrix, dtype=float)
    k = np.asarray(kernel, dtype=float)
    if x.ndim != 2 or k.ndim != 2:
        raise ValueError("input_matrix and kernel must both be 2D arrays")
    if not (isinstance(stride, int) and stride >= 1):
        raise ValueError("stride must be an integer >= 1")
    if not (isinstance(padding, int) and padding >= 0):
        raise ValueError("padding must be an integer >= 0")

    if padding > 0:
        x = np.pad(x, ((padding, padding), (padding, padding)), mode="constant", constant_values=0)
    kh, kw = k.shape
    h, w = x.shape                                    # padded size = n + 2p
    if kh > h or kw > w:
        raise ValueError("kernel is larger than the (padded) input")

    out_h = (h - kh) // stride + 1
    out_w = (w - kw) // stride + 1
    out = np.zeros((out_h, out_w))
    for i in range(out_h):
        for j in range(out_w):
            r, c = i * stride, j * stride             # top-left corner of the current window
            out[i, j] = np.sum(x[r:r + kh, c:c + kw] * k)   # element-wise multiply, then sum
    return out


EXAMPLE_INPUT = np.array([[1, 2, 3, 0, 1],
                          [4, 5, 6, 1, 0],
                          [7, 8, 9, 2, 1],
                          [1, 0, 2, 3, 4],
                          [0, 1, 3, 5, 6]])
EXAMPLE_KERNEL = np.array([[1, 0, -1],
                           [1, 0, -1],
                           [1, 0, -1]])             # vertical-edge detector
# Worked out by hand (and with an independent pure-Python loop):
EXAMPLE_EXPECTED = np.array([[-6, 12, 16],
                             [-5, 7, 12],
                             [-6, -1, 3]])


def module2_convolution(out_dir):
    banner("MODULE 2: 2D CONVOLUTION USING NUMPY")
    x, k = EXAMPLE_INPUT, EXAMPLE_KERNEL
    result = convolution2d(x, k, stride=1, padding=0)
    print("Input (5x5):\n", x)
    print("Kernel (3x3, vertical-edge detector):\n", k)
    print("Feature map (stride=1, padding=0), shape", result.shape, ":\n", result.astype(int))

    window = x[0:3, 0:3]
    terms = " + ".join(f"({a})({b})" for a, b in zip(window.ravel(), k.ravel()))
    print("\nManual check of the top-left output cell:")
    print("  window =", window.tolist())
    print(f"  {terms} = {int(np.sum(window * k))}")

    # ---- verification ----
    assert np.array_equal(result, EXAMPLE_EXPECTED), "convolution result differs from hand-computed values"
    assert result[0, 0] == -6
    padded = convolution2d(x, k, stride=1, padding=1)
    assert padded.shape == (5, 5) and padded[0, 0] == -7          # -7 worked out by hand
    assert np.array_equal(padded[1:4, 1:4], EXAMPLE_EXPECTED)      # interior unchanged by padding
    strided = convolution2d(x, k, stride=2, padding=0)
    assert np.array_equal(strided, np.array([[-6, 16], [-6, 3]]))  # every 2nd window
    identity = np.zeros((3, 3)); identity[1, 1] = 1
    assert np.array_equal(convolution2d(x, identity, 1, 1), x)     # identity kernel + 'same' padding
    print("\n  [PASS] matches the hand-computed 3x3 result, padding=1 -> 5x5, stride=2 -> 2x2, identity kernel")

    if TORCH_OK:                                                   # optional independent cross-check
        import torch.nn.functional as F
        rng = np.random.default_rng(0)
        for (s, p, ks) in [(1, 0, 3), (2, 1, 3), (1, 2, 5), (2, 2, 5)]:
            a, b = rng.normal(size=(9, 9)), rng.normal(size=(ks, ks))
            ref = F.conv2d(torch.tensor(a)[None, None], torch.tensor(b)[None, None],
                           stride=s, padding=p)[0, 0].numpy()
            assert np.allclose(convolution2d(a, b, s, p), ref)
        print("  [PASS] agrees with torch.nn.functional.conv2d (used ONLY as a check) on 4 random cases")

    print("""
How the kernel extracts features:
  The 3x3 kernel slides over the image. At every position the 9 pixels under it are
  multiplied element-wise by the kernel weights and summed into ONE output number.
  This kernel computes (left column - right column), so it responds strongly where
  brightness changes horizontally = a vertical edge. Flat regions give ~0. A CNN
  LEARNS such kernel weights from data instead of using hand-made ones.""")

    fig, axes = plt.subplots(2, 3, figsize=(12, 7.5))
    plot_matrix(axes[0, 0], x, "Input 5x5")
    plot_matrix(axes[0, 1], k, "Kernel 3x3 (vertical edge)")
    plot_matrix(axes[0, 2], result, "Output, stride=1, padding=0 -> 3x3")
    plot_matrix(axes[1, 0], padded, "stride=1, padding=1 -> 5x5")
    plot_matrix(axes[1, 1], strided, "stride=2, padding=0 -> 2x2")
    axes[1, 2].axis("off")
    axes[1, 2].text(0, 0.5,
                    "Top-left cell, worked by hand:\n"
                    "window = [[1 2 3],[4 5 6],[7 8 9]]\n"
                    "each row: first - third column\n"
                    "(1-3) + (4-6) + (7-9) = -6",
                    fontsize=10, va="center", family="monospace")
    fig.suptitle("NumPy convolution: input, kernel and feature maps")
    finish_figure(fig, out_dir / "convolution_result.png")


# ======================================================================================
# MODULE 3 - 2D max-pooling from scratch
# ======================================================================================
def max_pooling2d(input_matrix, pool_size=2, stride=None):
    """Max-pooling over a square window. stride defaults to pool_size (non-overlapping)."""
    x = np.asarray(input_matrix, dtype=float)
    if stride is None:
        stride = pool_size
    if x.ndim != 2:
        raise ValueError("input_matrix must be a 2D array")
    if not (isinstance(pool_size, int) and pool_size >= 1 and isinstance(stride, int) and stride >= 1):
        raise ValueError("pool_size and stride must be integers >= 1")
    h, w = x.shape
    if pool_size > h or pool_size > w:
        raise ValueError("pool_size is larger than the input")

    out_h = (h - pool_size) // stride + 1
    out_w = (w - pool_size) // stride + 1
    out = np.zeros((out_h, out_w))
    for i in range(out_h):
        for j in range(out_w):
            r, c = i * stride, j * stride
            out[i, j] = np.max(x[r:r + pool_size, c:c + pool_size])
    return out


POOL_INPUT = np.array([[1, 3, 2, 1],
                       [4, 6, 5, 2],
                       [7, 2, 1, 0],
                       [3, 8, 4, 9]])


def module3_pooling(out_dir):
    banner("MODULE 3: 2D MAX-POOLING USING NUMPY")
    x = POOL_INPUT
    pooled = max_pooling2d(x, pool_size=2, stride=2)
    print("Input feature map (4x4):\n", x)
    print("Max-pooled (pool=2, stride=2) shape", pooled.shape, ":\n", pooled.astype(int))
    print("Manual check: max{1,3,4,6}=6  max{2,1,5,2}=5  max{7,2,3,8}=8  max{1,0,4,9}=9")

    assert np.array_equal(pooled, np.array([[6, 5], [8, 9]]))
    overlap = max_pooling2d(x, pool_size=3, stride=1)                  # worked out by hand: 7,6 / 8,9
    assert np.array_equal(overlap, np.array([[7, 6], [8, 9]]))
    odd = max_pooling2d(np.arange(25).reshape(5, 5), 2, 2)             # floor: last row/col dropped
    assert odd.shape == (2, 2) and np.array_equal(odd, np.array([[6, 8], [16, 18]]))
    print("  [PASS] 2x2/stride 2 -> [[6,5],[8,9]]; 3x3/stride 1 -> [[7,6],[8,9]]; 5x5 -> 2x2 (floor)")

    if TORCH_OK:
        import torch.nn.functional as F
        rng = np.random.default_rng(1)
        for (ps, s) in [(2, 2), (3, 1), (2, 1), (3, 2)]:
            a = rng.normal(size=(8, 8))
            ref = F.max_pool2d(torch.tensor(a)[None, None], kernel_size=ps, stride=s)[0, 0].numpy()
            assert np.allclose(max_pooling2d(a, ps, s), ref)
        print("  [PASS] agrees with torch max_pool2d (used ONLY as a check) on 4 random cases")

    print("""
Why pooling is used in CNNs:
  1. Down-sampling: halves height and width (2x2/stride 2) -> 4x fewer values, so
     less memory/computation and fewer parameters in later layers.
  2. Small translation invariance: the max stays the same if a strong feature moves
     by one pixel inside the window.
  3. Keeps the strongest response (most prominent feature) and discards weak ones.
  4. Larger effective receptive field for deeper layers. Pooling has NO learnable weights.""")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
    plot_matrix(axes[0], x, "Input feature map 4x4 (coloured boxes = 2x2 windows)")
    plot_matrix(axes[1], pooled, "Max-pooled output 2x2 (pool=2, stride=2)")
    colors = ["tab:red", "tab:green", "tab:orange", "tab:purple"]
    for n, (r, c) in enumerate([(0, 0), (0, 2), (2, 0), (2, 2)]):
        axes[0].add_patch(Rectangle((c - 0.5, r - 0.5), 2, 2, fill=False, lw=3, edgecolor=colors[n]))
        axes[1].add_patch(Rectangle((c // 2 - 0.5, r // 2 - 0.5), 1, 1, fill=False, lw=3, edgecolor=colors[n]))
    fig.suptitle("NumPy max-pooling")
    finish_figure(fig, out_dir / "max_pooling_result.png")


# ======================================================================================
# MODULE 4 - kernel size / stride / padding analysis
# ======================================================================================
def module4_parameters(out_dir, input_size=32):
    banner("MODULE 4: KERNEL SIZE, STRIDE AND PADDING ANALYSIS")
    print("Formula:  Output size = floor((Input size + 2 x Padding - Kernel size) / Stride) + 1")
    print(f"Input size = {input_size} x {input_size} (a CIFAR-10 image side)\n")

    kernels, strides, paddings = (3, 5), (1, 2), (0, 1, 2)
    table = {}
    print(f"{'kernel':>7}{'stride':>8}{'padding':>9}   {'formula':<30}{'output':>9}   {'NumPy conv shape':>17}")
    rng = np.random.default_rng(0)
    dummy = rng.normal(size=(input_size, input_size))
    for k in kernels:
        for s in strides:
            for p in paddings:
                n = conv_output_size(input_size, k, s, p)
                actual = convolution2d(dummy, np.ones((k, k)), stride=s, padding=p).shape
                assert actual == (n, n), f"formula {n} != actual {actual}"
                table[(k, s, p)] = n
                formula = f"floor(({input_size}+{2 * p}-{k})/{s})+1"
                print(f"{k:>5}x{k:<1}{s:>8}{p:>9}   {formula:<30}{f'{n}x{n}':>9}   {str(actual):>17}")
    print("\n  [PASS] formula equals the real output shape of convolution2d for all 12 settings")

    print("""
Effects (viva summary):
  KERNEL SIZE  - a bigger kernel looks at a bigger neighbourhood (larger receptive field)
                 but shrinks the map more: with stride 1, padding 0 the loss is (k-1)
                 pixels: 3x3 -> 32 becomes 30, 5x5 -> 32 becomes 28. It also has more
                 weights (25 vs 9 per channel).
  STRIDE       - the step of the window. Stride 2 skips every other position, so the
                 output is about HALF the size (k=3,p=0: 30 -> 15). It down-samples
                 like pooling but can skip details.
  PADDING      - zeros added around the border. Each side adds to the numerator, so
                 padding grows the output. 'Same' size at stride 1 needs p=(k-1)/2:
                 p=1 for 3x3 (32 -> 32) and p=2 for 5x5 (32 -> 32). Without padding,
                 border pixels are used by few windows and the map shrinks every layer;
                 padding preserves border information and spatial size.""")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, k in zip(axes, kernels):
        grid = np.array([[table[(k, s, p)] for p in paddings] for s in strides])
        ax.imshow(grid, cmap="Blues")
        for (i, j), v in np.ndenumerate(grid):
            ax.text(j, i, f"{v}x{v}", ha="center", va="center", fontsize=13, fontweight="bold",
                    color="white" if v > grid.mean() else "black")
        ax.set_xticks(range(len(paddings)))
        ax.set_xticklabels([f"padding={p}" for p in paddings])
        ax.set_yticks(range(len(strides)))
        ax.set_yticklabels([f"stride={s}" for s in strides])
        ax.set_title(f"Kernel {k}x{k}: output size for {input_size}x{input_size} input")
    fig.suptitle("Effect of kernel size, stride and padding on feature-map size")
    finish_figure(fig, out_dir / "kernel_stride_padding.png")


# ======================================================================================
# MODULE 5 - CIFAR-10 subsets and tensors
# ======================================================================================
def make_split_indices(n_train_pool, n_test_pool, n_train, n_val, n_test, seed):
    """
    Reproducible, non-overlapping subsets.
      train + val : disjoint slices of ONE shuffled permutation of the official TRAIN split
      test        : random sample of the official TEST split (a different pool, so it can
                    never overlap with train/val)
    """
    if n_train + n_val > n_train_pool or n_test > n_test_pool:
        raise ValueError("requested subset sizes exceed the available images")
    perm = np.random.default_rng(seed).permutation(n_train_pool)
    train_idx = perm[:n_train]
    val_idx = perm[n_train:n_train + n_val]
    test_idx = np.random.default_rng(seed + 1).permutation(n_test_pool)[:n_test]
    return train_idx, val_idx, test_idx


def hf_subset_to_numpy(hf_split, indices, img_col, lbl_col):
    """HF rows -> uint8 array [N, 32, 32, 3] (RGB, channels-last) and int64 labels [N]."""
    sub = hf_split.select([int(i) for i in indices])
    images = np.stack([np.asarray(img.convert("RGB"), dtype=np.uint8) for img in sub[img_col]])
    labels = np.asarray(sub[lbl_col], dtype=np.int64)
    return images, labels


def build_splits(raw, n_train, n_val, n_test, seed):
    tr_i, va_i, te_i = make_split_indices(len(raw["train"]), len(raw["test"]), n_train, n_val, n_test, seed)
    # --- index-level overlap checks ---
    assert len(tr_i) == n_train and len(va_i) == n_val and len(te_i) == n_test
    assert len(set(tr_i) & set(va_i)) == 0, "train/val index overlap"
    ic, lc = raw["img_col"], raw["lbl_col"]
    xtr, ytr = hf_subset_to_numpy(raw["train"], tr_i, ic, lc)
    xva, yva = hf_subset_to_numpy(raw["train"], va_i, ic, lc)
    xte, yte = hf_subset_to_numpy(raw["test"], te_i, ic, lc)
    # --- content-level overlap check (identical pixel data across subsets) ---
    h = lambda a: {hashlib.md5(img.tobytes()).hexdigest() for img in a}
    htr, hva, hte = h(xtr), h(xva), h(xte)
    dup = len(htr & hva) + len(htr & hte) + len(hva & hte)
    print(f"  Index overlap train/val = 0; test comes from the official test split (different pool).")
    print(f"  Identical-pixel images shared across subsets: {dup} (CIFAR-10 can contain rare exact duplicates)")
    return {"train": (xtr, ytr), "val": (xva, yva), "test": (xte, yte)}


class CIFAR10Subset(Dataset):
    """PyTorch Dataset over pre-normalised tensors [N,3,32,32] and labels [N]."""

    def __init__(self, images, labels):
        self.images, self.labels = images, labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.images[idx], self.labels[idx]


def to_tensor(images_uint8, mean, std):
    """uint8 [N,H,W,3] -> float32 [N,3,H,W], scaled to [0,1], then (x-mean)/std per channel."""
    t = torch.from_numpy(images_uint8).permute(0, 3, 1, 2).float() / 255.0
    return (t - mean.view(1, 3, 1, 1)) / std.view(1, 3, 1, 1)


EXPLAIN_SPLITS = """
Training / validation / test sets:
  TRAINING   - the only data used to update weights (gradient descent).
  VALIDATION - unseen during weight updates; used each epoch to monitor generalisation,
               spot over-fitting and choose the best epoch/hyper-parameters.
  TEST       - touched ONCE at the very end for an unbiased estimate of real performance.
               Using it for tuning would leak information and inflate the result."""


def module5_data(raw, args, n_train, n_val, n_test):
    banner("MODULE 5: CIFAR-10 SUBSETS, RGB -> TENSORS, DATALOADERS")
    splits = build_splits(raw, n_train, n_val, n_test, args.seed)
    (xtr, ytr), (xva, yva), (xte, yte) = splits["train"], splits["val"], splits["test"]
    assert (len(ytr), len(yva), len(yte)) == (n_train, n_val, n_test)

    print(f"\n  {'Subset':<12}{'Images':>8}   array shape")
    for name, (x, y) in splits.items():
        print(f"  {name:<12}{len(y):>8}   {x.shape} uint8 (N,H,W,C)")
    print(f"  {'Total':<12}{n_train + n_val + n_test:>8}")
    for name, (x, y) in splits.items():
        print(f"  class counts [{name}]: {np.bincount(y, minlength=10).tolist()}")

    # per-channel statistics from the TRAINING subset only (no leakage from val/test)
    train_f = torch.from_numpy(xtr).permute(0, 3, 1, 2).float() / 255.0
    mean, std = train_f.mean(dim=(0, 2, 3)), train_f.std(dim=(0, 2, 3))
    del train_f
    print(f"\n  Training-set channel mean (R,G,B): {[round(v, 4) for v in mean.tolist()]}")
    print(f"  Training-set channel std  (R,G,B): {[round(v, 4) for v in std.tolist()]}")

    # step-by-step RGB image -> tensor demonstration
    from PIL import Image
    pil = Image.fromarray(xtr[0])
    arr = np.asarray(pil).copy()
    t01 = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0
    tn = (t01 - mean.view(3, 1, 1)) / std.view(3, 1, 1)
    print("\n  RGB image -> tensor (first training image):")
    print(f"    PIL image    : size={pil.size}, mode={pil.mode}")
    print(f"    NumPy array  : shape={arr.shape} (H,W,C), dtype={arr.dtype}, range=[{arr.min()},{arr.max()}]")
    print(f"    Tensor [0,1] : shape={tuple(t01.shape)} (C,H,W), range=[{t01.min():.3f},{t01.max():.3f}]")
    print(f"    Normalised   : shape={tuple(tn.shape)}, mean~{tn.mean():.3f}")
    assert tuple(t01.shape) == (3, 32, 32)

    ds = {k: CIFAR10Subset(to_tensor(x, mean, std), torch.from_numpy(y)) for k, (x, y) in splits.items()}
    gen = torch.Generator().manual_seed(args.seed)
    pin = torch.cuda.is_available()
    loaders = {
        "train": DataLoader(ds["train"], batch_size=args.batch_size, shuffle=True, generator=gen,
                            num_workers=0, pin_memory=pin),
        "val": DataLoader(ds["val"], batch_size=256, shuffle=False, num_workers=0, pin_memory=pin),
        "test": DataLoader(ds["test"], batch_size=256, shuffle=False, num_workers=0, pin_memory=pin),
    }
    xb, yb = next(iter(loaders["train"]))
    print(f"\n  One training batch: images {tuple(xb.shape)} = [Batch, Channels, Height, Width], "
          f"labels {tuple(yb.shape)}")
    assert xb.shape[1:] == (3, 32, 32) and xb.dtype == torch.float32
    print(EXPLAIN_SPLITS)
    return {"loaders": loaders, "test_images_uint8": xte, "mean": mean.tolist(), "std": std.tolist()}


# ======================================================================================
# MODULE 6 - basic CNN
# ======================================================================================
_ModuleBase = nn.Module if TORCH_OK else object


class BasicCNN(_ModuleBase):
    """Conv-ReLU-Pool x2 -> Flatten -> FC-ReLU-Dropout -> FC(10)."""

    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),    # 3x32x32  -> 32x32x32
            nn.ReLU(),
            nn.MaxPool2d(2),                               #          -> 32x16x16
            nn.Conv2d(32, 64, kernel_size=3, padding=1),   #          -> 64x16x16
            nn.ReLU(),
            nn.MaxPool2d(2),                               #          -> 64x8x8
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),                                  #          -> 4096
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(),
            nn.Dropout(0.3),                               # light regularisation (10k images only)
            nn.Linear(128, num_classes),                   # raw logits for the 10 classes
        )

    def forward(self, x):
        return self.classifier(self.features(x))


LAYER_PURPOSE = """
Purpose of each layer:
  Conv2d(3,32,3x3,pad=1)  learns 32 local filters (edges, colours) from the RGB input; pad=1 keeps 32x32
  ReLU                    non-linearity max(0,x); lets the network model more than linear functions
  MaxPool2d(2)            halves height/width (32->16), keeps strongest responses, adds small shift invariance
  Conv2d(32,64,3x3,pad=1) combines first-layer features into more complex patterns (textures, parts)
  ReLU, MaxPool2d(2)      same roles again (16->8)
  Flatten                 turns the 64x8x8 feature volume into a 4096-element vector
  Linear(4096,128)+ReLU   fully connected layer that combines all spatial features
  Dropout(0.3)            randomly zeroes 30% of units while training to reduce over-fitting
  Linear(128,10)          one score (logit) per class; CrossEntropyLoss applies softmax internally"""


def trace_shapes(model, device):
    x = torch.zeros(1, 3, 32, 32, device=device)
    model.eval()
    print(f"  {'input':<14}{tuple(x.shape)}")
    with torch.no_grad():
        for layer in list(model.features) + list(model.classifier):
            x = layer(x)
            print(f"  {type(layer).__name__:<14}{tuple(x.shape)}")


def module6_model(device):
    banner("MODULE 6: BASIC CNN (PyTorch)")
    model = BasicCNN(num_classes=10).to(device)
    print(model)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n  Trainable parameters: {n_params:,}")
    print("\n  Shape after each layer (batch of 1):")
    trace_shapes(model, device)
    with torch.no_grad():
        model.eval()
        out = model(torch.zeros(4, 3, 32, 32, device=device))
    assert tuple(out.shape) == (4, 10), f"unexpected output shape {tuple(out.shape)}"
    print(f"\n  [PASS] input [4,3,32,32] -> output {tuple(out.shape)} (10 class scores per image)")
    print(LAYER_PURPOSE)
    print("\n  Loss: CrossEntropyLoss (multi-class classification).  Optimizer: Adam.")
    return model


# ======================================================================================
# MODULE 7 - training and evaluation
# ======================================================================================
def run_epoch(model, loader, criterion, device, optimizer=None):
    """One pass over a loader. Trains if an optimizer is given, otherwise evaluates."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * x.size(0)
            correct += (logits.argmax(dim=1) == y).sum().item()
            count += x.size(0)
    return total_loss / count, correct / count


def train_model(model, loaders, device, epochs, lr):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc, best_state, best_epoch = -1.0, None, 0
    print(f"\n  Training for {epochs} epochs on {device} (lr={lr}) ...")
    print(f"  {'Epoch':>5} | {'train loss':>10} {'train acc':>9} | {'val loss':>8} {'val acc':>8} | {'time':>6}")
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, loaders["train"], criterion, device, optimizer)
        va_loss, va_acc = run_epoch(model, loaders["val"], criterion, device)
        for key, val in zip(history, (tr_loss, va_loss, tr_acc, va_acc)):
            history[key].append(val)
        if va_acc > best_val_acc:                               # checkpoint selection uses VALIDATION only
            best_val_acc, best_epoch = va_acc, epoch
            best_state = copy.deepcopy(model.state_dict())
        print(f"  {epoch:>5} | {tr_loss:>10.4f} {tr_acc:>9.4f} | {va_loss:>8.4f} {va_acc:>8.4f} | "
              f"{time.time() - t0:>5.1f}s" + ("  *best" if epoch == best_epoch else ""))
    model.load_state_dict(best_state)
    print(f"\n  Best validation accuracy {best_val_acc:.4f} at epoch {best_epoch}; "
          "those weights are used for the final test evaluation.")
    return history, best_epoch, criterion


def plot_curves(history, out_dir):
    epochs = range(1, len(history["train_loss"]) + 1)
    for key_pair, ylabel, title, fname in [
        (("train_loss", "val_loss"), "Loss", "Training and validation loss", "training_validation_loss.png"),
        (("train_acc", "val_acc"), "Accuracy", "Training and validation accuracy", "training_validation_accuracy.png"),
    ]:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.plot(epochs, history[key_pair[0]], "o-", label="Training")
        ax.plot(epochs, history[key_pair[1]], "s-", label="Validation")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend()
        finish_figure(fig, out_dir / fname)


def interpret_curves(history, best_epoch):
    """Plain-language reading of the curves, computed from the real recorded values."""
    tl, vl = history["train_loss"], history["val_loss"]
    ta, va = history["train_acc"], history["val_acc"]
    n = len(tl)
    print("\n  Learning-curve interpretation (computed from this run):")
    print(f"   - Training loss went {tl[0]:.3f} -> {tl[-1]:.3f}; validation loss {vl[0]:.3f} -> {vl[-1]:.3f}.")
    print(f"   - Lowest validation loss {min(vl):.3f} at epoch {vl.index(min(vl)) + 1}; "
          f"best validation accuracy {max(va):.3f} at epoch {best_epoch}.")
    gap = ta[-1] - va[-1]
    print(f"   - Final train/validation accuracy gap: {gap:+.3f}.")
    if n >= 3 and vl[-1] > min(vl) + 0.02 and tl[-1] < tl[vl.index(min(vl))]:
        print("   - Validation loss rises while training loss keeps falling -> OVER-FITTING after "
              f"epoch {vl.index(min(vl)) + 1} (model starts memorising the training images).")
    elif gap > 0.10:
        print("   - Large gap between training and validation accuracy suggests some over-fitting.")
    else:
        print("   - Training and validation curves stay close -> no strong over-fitting in this run "
              "(the model may even be under-fitting; more epochs or capacity could help).")


def predict_all(model, loader, criterion, device):
    model.eval()
    preds, labels, total_loss, count = [], [], 0.0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            total_loss += criterion(logits, y).item() * x.size(0)
            count += x.size(0)
            preds.append(logits.argmax(1).cpu())
            labels.append(y.cpu())
    return torch.cat(preds).numpy(), torch.cat(labels).numpy(), total_loss / count


def plot_confusion(cm, class_names, out_dir):
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True (actual) class")
    ax.set_title("Confusion matrix - test subset")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center", fontsize=9,
                color="white" if v > cm.max() / 2 else "black")
    finish_figure(fig, out_dir / "confusion_matrix.png")


def plot_predictions(test_images, y_true, y_pred, class_names, seed, out_dir, n_show=15):
    idx = np.random.default_rng(seed).choice(len(y_true), size=n_show, replace=False)
    fig, axes = plt.subplots(3, 5, figsize=(13, 8.5))
    print(f"\n  Example predictions ({n_show} random test images):")
    for ax, i in zip(axes.ravel(), idx):
        ok = y_true[i] == y_pred[i]
        ax.imshow(test_images[i])
        ax.set_title(f"Actual: {class_names[y_true[i]]}\nPred: {class_names[y_pred[i]]}\n"
                     f"{'CORRECT' if ok else 'INCORRECT'}",
                     fontsize=9, color="green" if ok else "red")
        ax.axis("off")
        print(f"   test #{i:<5} actual={class_names[y_true[i]]:<11} predicted={class_names[y_pred[i]]:<11} "
              f"{'correct' if ok else 'INCORRECT'}")
    fig.suptitle("Example predictions on the test subset")
    finish_figure(fig, out_dir / "sample_predictions.png")


def module7_train_eval(model, data, device, args, out_dir, model_dir, class_names, n_sizes):
    from sklearn.metrics import (classification_report, confusion_matrix,
                                 precision_recall_fscore_support)
    banner("MODULE 7: TRAINING AND EVALUATION")
    history, best_epoch, criterion = train_model(model, data["loaders"], device, args.epochs, args.lr)
    plot_curves(history, out_dir)
    interpret_curves(history, best_epoch)

    # ---- save weights ----
    ckpt = model_dir / "cifar10_cnn.pth"
    torch.save({"model_state_dict": model.state_dict(), "class_names": class_names,
                "mean": data["mean"], "std": data["std"], "best_epoch": best_epoch,
                "epochs": args.epochs, "batch_size": args.batch_size, "seed": args.seed}, ckpt)
    reloaded = BasicCNN().to(device)
    reloaded.load_state_dict(torch.load(ckpt, map_location=device)["model_state_dict"])
    p1, _, _ = predict_all(model, data["loaders"]["val"], criterion, device)
    p2, _, _ = predict_all(reloaded, data["loaders"]["val"], criterion, device)
    assert np.array_equal(p1, p2), "reloaded checkpoint gives different predictions"
    print(f"\n  [saved] {ckpt}  (reload check: identical predictions)")

    # ---- final test evaluation (first and only use of the test subset) ----
    y_pred, y_true, test_loss = predict_all(model, data["loaders"]["test"], criterion, device)
    test_acc = float((y_pred == y_true).mean())
    print("\n" + "-" * 80)
    print("FINAL TEST EVALUATION (test subset used once, with the best-validation weights)")
    print("-" * 80)
    print(f"  Test images   : {len(y_true)}")
    print(f"  Test loss     : {test_loss:.4f}")
    print(f"  Test accuracy : {test_acc:.4f} ({test_acc * 100:.2f}%)")
    report = classification_report(y_true, y_pred, labels=list(range(10)),
                                   target_names=class_names, digits=4, zero_division=0)
    print("\n  Classification report (precision / recall / F1 per class):\n")
    print(report)
    summary = {}
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=list(range(10)),
                                                     average=avg, zero_division=0)
        summary[avg] = (p, r, f)
        print(f"  {avg:>8} avg  precision={p:.4f}  recall={r:.4f}  F1={f:.4f}")

    cm = confusion_matrix(y_true, y_pred, labels=list(range(10)))   # rows=actual, cols=predicted
    assert cm.shape == (10, 10) and cm.sum() == len(y_true)
    plot_confusion(cm, class_names, out_dir)
    per_class = cm.diagonal() / cm.sum(axis=1).clip(min=1)
    best_c, worst_c = int(per_class.argmax()), int(per_class.argmin())
    print(f"\n  Easiest class : {class_names[best_c]} (recall {per_class[best_c]:.3f})")
    print(f"  Hardest class : {class_names[worst_c]} (recall {per_class[worst_c]:.3f})")
    off = cm.copy()
    np.fill_diagonal(off, 0)
    i, j = np.unravel_index(off.argmax(), off.shape)
    print(f"  Most frequent confusion: actual '{class_names[i]}' predicted as '{class_names[j]}' ({off[i, j]} times)")

    plot_predictions(data["test_images_uint8"], y_true, y_pred, class_names, args.seed, out_dir)

    with open(out_dir / "metrics.txt", "w", encoding="utf-8") as fh:
        fh.write(f"Subset sizes (train/val/test): {n_sizes}\nEpochs: {args.epochs}  Batch size: {args.batch_size}  "
                 f"LR: {args.lr}  Seed: {args.seed}\nBest epoch (validation accuracy): {best_epoch}\n"
                 f"Test loss: {test_loss:.4f}\nTest accuracy: {test_acc:.4f}\n\n{report}\n")
        for avg, (p, r, f) in summary.items():
            fh.write(f"{avg} avg precision={p:.4f} recall={r:.4f} f1={f:.4f}\n")
    with open(out_dir / "training_history.json", "w", encoding="utf-8") as fh:
        json.dump(history, fh, indent=2)
    print(f"  [saved] {out_dir / 'metrics.txt'} and training_history.json")


# ======================================================================================
# MAIN
# ======================================================================================
def main():
    args = parse_args()
    n_train, n_val, n_test = N_TRAIN, N_VAL, N_TEST
    out_dir, model_dir = BASE_DIR / "outputs", BASE_DIR / "models"
    if args.smoke_test:
        n_train, n_val, n_test, args.epochs = 640, 128, 128, 2
        out_dir, model_dir = BASE_DIR / "outputs_smoke", BASE_DIR / "models_smoke"
        print("*** SMOKE TEST: reduced subset sizes and epochs. NOT the assignment configuration. ***")
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    if not args.numpy_only and not TORCH_OK:
        sys.exit("PyTorch is not installed. Install everything with:\n  " + INSTALL_CMD +
                 "\n(or run with --numpy-only for sections 2-4)")
    set_seed(args.seed)

    verified_id, raw, load_error = None, None, None
    if not args.numpy_only:
        banner("MODULE 1: HUGGING FACE HUB, DATASET LOADING AND MODEL CARDS")
        print("1A. Hub exploration")
        if not args.skip_hub:
            try:
                verified_id = explore_hub(out_dir / "hub_exploration.txt")
            except Exception as exc:                       # exploration must never block the lab
                print(f"  Hub exploration failed ({type(exc).__name__}: {exc}); continuing.")
        else:
            print("  (skipped by --skip-hub)")
        print("\n1B. Loading CIFAR-10 with Hugging Face Datasets (first run downloads and caches it)")
        try:
            raw = load_cifar10_from_hub(verified_id)
            show_dataset_info(raw, out_dir)
        except Exception as exc:
            load_error = exc
            print(f"  Dataset loading failed: {exc}\n  Sections 2-4 will still run.")

    module2_convolution(out_dir)
    module3_pooling(out_dir)
    module4_parameters(out_dir)

    if args.numpy_only:
        print("\n--numpy-only: sections 2-4 finished. Run without the flag for the full experiment.")
        return
    if raw is None:
        sys.exit(f"\nCannot continue to the CNN sections: {load_error}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    data = module5_data(raw, args, n_train, n_val, n_test)
    model = module6_model(device)
    module7_train_eval(model, data, device, args, out_dir, model_dir, raw["class_names"],
                       (n_train, n_val, n_test))
    banner("DONE - outputs in " + str(out_dir) + ", weights in " + str(model_dir))


if __name__ == "__main__":
    main()
