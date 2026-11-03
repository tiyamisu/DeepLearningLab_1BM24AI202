"""CIFAR-10 loading, reproducible train/val/test subsets and PyTorch Dataset / DataLoader helpers."""
import hashlib

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset


def load_cifar10_raw(data_dir):
    """Download (first run only) and load CIFAR-10 with torchvision. Returns uint8 NHWC arrays."""
    try:
        from torchvision.datasets import CIFAR10
    except ImportError as exc:
        raise RuntimeError("torchvision is required: python -m pip install torchvision") from exc
    data_dir.mkdir(parents=True, exist_ok=True)
    try:
        train = CIFAR10(root=str(data_dir), train=True, download=True)
        test = CIFAR10(root=str(data_dir), train=False, download=True)
    except Exception as exc:
        raise RuntimeError(f"Could not download/load CIFAR-10 into '{data_dir}'. "
                           f"Check your internet connection. Original error: {exc}") from exc
    return {"x_train": train.data, "y_train": np.asarray(train.targets, dtype=np.int64),
            "x_test": test.data, "y_test": np.asarray(test.targets, dtype=np.int64),
            "classes": list(train.classes)}


def make_splits(raw, cfg):
    """
    Reproducible, non-overlapping subsets.
      train + val : two disjoint slices of ONE seeded permutation of the official train split
      test        : seeded sample of the official test split (a different pool -> no overlap)
    Returns (splits dict of (images uint8 [N,32,32,3], labels int64 [N]), #identical-pixel images shared).
    """
    n_pool, n_test_pool = len(raw["x_train"]), len(raw["x_test"])
    if cfg.n_train + cfg.n_val > n_pool or cfg.n_test > n_test_pool:
        raise ValueError("Requested subset sizes exceed the available CIFAR-10 images "
                         f"(train pool {n_pool}, test pool {n_test_pool}).")
    perm = np.random.default_rng(cfg.seed).permutation(n_pool)
    tr_idx = perm[:cfg.n_train]
    va_idx = perm[cfg.n_train:cfg.n_train + cfg.n_val]
    te_idx = np.random.default_rng(cfg.seed + 1).permutation(n_test_pool)[:cfg.n_test]
    assert len(set(tr_idx.tolist()) & set(va_idx.tolist())) == 0, "train/val index overlap"
    splits = {"train": (raw["x_train"][tr_idx], raw["y_train"][tr_idx]),
              "val": (raw["x_train"][va_idx], raw["y_train"][va_idx]),
              "test": (raw["x_test"][te_idx], raw["y_test"][te_idx])}
    assert (len(splits["train"][1]), len(splits["val"][1]), len(splits["test"][1])) == \
           (cfg.n_train, cfg.n_val, cfg.n_test)
    # content-level check: identical pixel data appearing in two different subsets
    hashes = {k: {hashlib.md5(img.tobytes()).hexdigest() for img in v[0]} for k, v in splits.items()}
    shared = (len(hashes["train"] & hashes["val"]) + len(hashes["train"] & hashes["test"]) +
              len(hashes["val"] & hashes["test"]))
    return splits, shared


def print_split_info(splits, class_names, shared):
    print(f"  {'Subset':<12}{'Images':>8}   array shape / dtype")
    for name, (x, y) in splits.items():
        print(f"  {name:<12}{len(y):>8}   {x.shape} {x.dtype}")
    print(f"  {'Total':<12}{sum(len(v[1]) for v in splits.values()):>8}")
    print("\n  Class distribution (images per class):")
    print(f"  {'class':<12}" + "".join(f"{k:>8}" for k in splits))
    for c, cname in enumerate(class_names):
        print(f"  {cname:<12}" + "".join(f"{int((v[1] == c).sum()):>8}" for v in splits.values()))
    print(f"\n  Index overlap train/val = 0 (asserted); test comes from the official test split.")
    print(f"  Identical-pixel images shared between subsets: {shared} "
          "(CIFAR-10 contains a few exact duplicates)")


def compute_mean_std(images_uint8):
    """Per-channel mean/std of the TRAINING subset only (no leakage from val/test)."""
    mean = [float((images_uint8[..., c] / 255.0).mean()) for c in range(3)]
    std = [float((images_uint8[..., c] / 255.0).std()) for c in range(3)]
    return mean, std


def make_transfer_subsets(splits, cfg):
    """Smaller subsets for the (slower, 224x224) transfer-learning experiments.
    Prefixes of the existing splits -> still disjoint; the test subset is shared with the CNNs."""
    sub = {"train": (splits["train"][0][:cfg.transfer_train], splits["train"][1][:cfg.transfer_train]),
           "val": (splits["val"][0][:cfg.transfer_val], splits["val"][1][:cfg.transfer_val]),
           "test": splits["test"]}
    return sub


class CIFARSubset(Dataset):
    """Wraps uint8 images [N,32,32,3] + labels; applies a torchvision transform to each PIL image."""

    def __init__(self, images, labels, transform):
        self.images, self.labels, self.transform = images, labels, transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img = Image.fromarray(self.images[idx])            # uint8 HWC -> PIL RGB
        return self.transform(img), int(self.labels[idx])


def make_loaders(splits, train_tf, eval_tf, batch_size, num_workers, seed, eval_batch_size=None):
    """
    train       : augmented, shuffled (seeded generator)
    val / test  : deterministic transform, no shuffle
    train_eval  : the TRAINING images with the deterministic transform (clean train accuracy)
    """
    eval_bs = eval_batch_size or batch_size * 2
    pin = torch.cuda.is_available()
    (xtr, ytr), (xva, yva), (xte, yte) = splits["train"], splits["val"], splits["test"]
    gen = torch.Generator().manual_seed(seed)

    def loader(x, y, tf, shuffle, bs):
        return DataLoader(CIFARSubset(x, y, tf), batch_size=bs, shuffle=shuffle,
                          generator=gen if shuffle else None,
                          num_workers=num_workers, pin_memory=pin)

    return {"train": loader(xtr, ytr, train_tf, True, batch_size),
            "val": loader(xva, yva, eval_tf, False, eval_bs),
            "test": loader(xte, yte, eval_tf, False, eval_bs),
            "train_eval": loader(xtr, ytr, eval_tf, False, eval_bs)}
