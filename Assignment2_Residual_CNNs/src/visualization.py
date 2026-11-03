"""All figures except Grad-CAM (see gradcam.py). Figures are saved to files (headless-safe)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from src.transforms import denormalize


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [saved] {path}")


def plot_sample_images(images, labels, class_names, path):
    """One representative image per class (from the training subset)."""
    fig, axes = plt.subplots(2, 5, figsize=(11, 5))
    for c, ax in enumerate(axes.ravel()):
        idx = int(np.where(labels == c)[0][0])
        ax.imshow(images[idx])
        ax.set_title(f"{c}: {class_names[c]}", fontsize=10)
        ax.axis("off")
    fig.suptitle("CIFAR-10 training subset - one sample per class (32x32 RGB)")
    _save(fig, path)


def plot_augmentation_examples(images, labels, class_names, train_tf, mean, std, path,
                               n_images=5, n_aug=5):
    """Original image followed by several random augmentations of it."""
    fig, axes = plt.subplots(n_images, n_aug + 1, figsize=(2.0 * (n_aug + 1), 2.1 * n_images))
    for r in range(n_images):
        pil = Image.fromarray(images[r])
        axes[r, 0].imshow(pil)
        axes[r, 0].set_title(f"original\n({class_names[labels[r]]})", fontsize=8)
        for c in range(1, n_aug + 1):
            axes[r, c].imshow(denormalize(train_tf(pil), mean, std))
            axes[r, c].set_title("augmented", fontsize=8)
        for ax in axes[r]:
            ax.axis("off")
    fig.suptitle("Training augmentation: random crop (padding), horizontal flip, mild colour jitter")
    _save(fig, path)


def plot_training_curves(history, title, path):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, (a, b), ylabel in zip(axes, (("train_loss", "val_loss"), ("train_acc", "val_acc")),
                                  ("Loss", "Accuracy")):
        ax.plot(epochs, history[a], "o-", label="Training")
        ax.plot(epochs, history[b], "s-", label="Validation")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.legend()
    axes[0].set_title("Loss")
    axes[1].set_title("Accuracy (training = augmented, dropout on)")
    fig.suptitle(title)
    _save(fig, path)


def plot_confusion_matrix(cm, class_names, title, path):
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046)
    ticks = range(len(class_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True (actual) class")
    ax.set_title(title)
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center", fontsize=8,
                color="white" if v > cm.max() / 2 else "black")
    _save(fig, path)


def _bar_metrics(ax, results, names, title):
    keys = [("accuracy", "Test acc"), ("precision_macro", "Precision"),
            ("recall_macro", "Recall"), ("f1_macro", "F1")]
    width = 0.8 / len(names)
    x = np.arange(len(keys))
    for i, n in enumerate(names):
        vals = [results[n]["test"][k] for k, _ in keys]
        bars = ax.bar(x + i * width, vals, width, label=n)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x + width * (len(names) - 1) / 2)
    ax.set_xticklabels([lbl for _, lbl in keys])
    ax.set_ylim(0, 1.1)
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)


def plot_model_comparison(results, path):
    """Side-by-side loss curves, accuracy curves and a metric bar chart: plain vs residual."""
    pn, rn = "Plain CNN", "Residual CNN"
    fig = plt.figure(figsize=(16, 8))
    gs = fig.add_gridspec(2, 3)
    curve_axes = {0: [], 1: []}                      # row -> axes (to share y-ranges; excludes the bar chart)
    for col, name in enumerate((pn, rn)):
        h = results[name]["history"]
        ep = range(1, len(h["train_loss"]) + 1)
        for row, (a, b, lbl) in enumerate((("train_loss", "val_loss", "Loss"), ("train_acc", "val_acc", "Accuracy"))):
            ax = fig.add_subplot(gs[row, col])
            curve_axes[row].append(ax)
            ax.plot(ep, h[a], "o-", label="Training")
            ax.plot(ep, h[b], "s-", label="Validation")
            ax.set_title(f"{name} - {lbl}")
            ax.set_xlabel("Epoch")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
    # same y-range for a fair visual comparison
    for row in range(2):
        axs = curve_axes[row]
        lo = min(a.get_ylim()[0] for a in axs)
        hi = max(a.get_ylim()[1] for a in axs)
        for a in axs:
            a.set_ylim(lo, hi)
    _bar_metrics(fig.add_subplot(gs[:, 2]), results, [pn, rn], "Test metrics (macro averages)")
    fig.suptitle("Plain CNN vs Residual CNN (identical split and training settings)")
    _save(fig, path)


def plot_pretrained_comparison(results, path):
    fa, fb = "MobileNetV3-Small frozen feature extraction", "MobileNetV3-Small partial fine-tuning"
    short = {fa: "Frozen", fb: "Partial fine-tune"}
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for name in (fa, fb):
        h = results[name]["history"]
        ep = range(1, len(h["train_loss"]) + 1)
        axes[0, 0].plot(ep, h["train_loss"], "o--", label=f"{short[name]} train")
        axes[0, 0].plot(ep, h["val_loss"], "s-", label=f"{short[name]} val")
        axes[0, 1].plot(ep, h["train_acc"], "o--", label=f"{short[name]} train")
        axes[0, 1].plot(ep, h["val_acc"], "s-", label=f"{short[name]} val")
    for ax, t in ((axes[0, 0], "Loss"), (axes[0, 1], "Accuracy")):
        ax.set_title(t)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    _bar_metrics(axes[1, 0], results, [fa, fb], "Test metrics (macro averages)")
    axes[1, 0].legend([short[fa], short[fb]], fontsize=8)
    names = [short[fa], short[fb]]
    params = [results[fa]["params_trainable"], results[fb]["params_trainable"]]
    bars = axes[1, 1].bar(names, params, color=["tab:blue", "tab:orange"])
    axes[1, 1].set_yscale("log")
    axes[1, 1].set_title("Trainable parameters (log scale) and training time")
    for b, n, p in zip(bars, (fa, fb), params):
        axes[1, 1].text(b.get_x() + b.get_width() / 2, p * 1.1,
                        f"{p:,} params\n{results[n]['train_time_s']:.0f} s", ha="center", fontsize=9)
    axes[1, 1].set_ylim(top=max(params) * 6)
    fig.suptitle("MobileNetV3-Small: frozen feature extraction vs partial fine-tuning")
    _save(fig, path)


def extract_feature_maps(model, layers, x):
    """Forward hooks capture the output of each (name, module) pair for one input batch."""
    store, handles = {}, []
    for name, module in layers:
        handles.append(module.register_forward_hook(
            lambda m, i, o, name=name: store.__setitem__(name, o.detach().cpu())))
    model.eval()
    try:
        with torch.no_grad():
            logits = model(x)
    finally:
        for h in handles:
            h.remove()
    return store, logits


def plot_feature_maps(model, layers, x, original_image, true_name, class_names, path, n_channels=8):
    """Grid: one row per layer, first column = input image, then the first `n_channels` channels."""
    store, logits = extract_feature_maps(model, layers, x)
    pred = int(logits.argmax(1).item())
    fig, axes = plt.subplots(len(layers), n_channels + 1, figsize=(1.7 * (n_channels + 1), 1.9 * len(layers)))
    for r, (name, _) in enumerate(layers):
        fmap = store[name][0]                                  # [C,H,W]
        axes[r, 0].imshow(original_image)
        axes[r, 0].set_ylabel(f"{name}\n{tuple(fmap.shape)}", fontsize=7, rotation=0, ha="right", va="center")
        for c in range(n_channels):
            ax = axes[r, c + 1]
            ax.imshow(fmap[c].numpy(), cmap="viridis")
            if r == 0:
                ax.set_title(f"ch {c}", fontsize=8)
        for ax in axes[r]:
            ax.set_xticks([])
            ax.set_yticks([])
    axes[0, 0].set_title(f"input\n(actual: {true_name})", fontsize=8)
    fig.suptitle(f"Feature maps (Residual CNN) - predicted: {class_names[pred]}; "
                 f"rows = layers (shape C,H,W), columns = channels", fontsize=10)
    _save(fig, path)
    return {k: tuple(v[0].shape) for k, v in store.items()}
