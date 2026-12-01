"""Publication-ready assignment plots, saved at 300 DPI."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from .dataset import LABELS

sns.set_theme(style="whitegrid", context="notebook")


def dataset_plots(labels, texts, output):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5)); sns.countplot(x=[LABELS[i] for i in labels], order=LABELS, ax=ax, color="#4472C4")
    ax.set(title="AG News training split class distribution", xlabel="Category", ylabel="Articles"); fig.tight_layout(); fig.savefig(output / "dataset_distribution.png", dpi=300); plt.close(fig)
    lengths = [len(t.split()) for t in texts]
    fig, ax = plt.subplots(figsize=(8, 5)); sns.histplot(lengths, bins=50, ax=ax, color="#70AD47")
    ax.set(title="Training article word-count distribution", xlabel="Words per article", ylabel="Articles"); fig.tight_layout(); fig.savefig(output / "sequence_length_distribution.png", dpi=300); plt.close(fig)


def training_curves(histories, output):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name, hist in histories.items():
        epochs = [x["epoch"] for x in hist]
        axes[0].plot(epochs, [x["train_accuracy"] for x in hist], label=f"{name} train")
        axes[0].plot(epochs, [x["validation_accuracy"] for x in hist], linestyle="--", label=f"{name} validation")
        axes[1].plot(epochs, [x["train_loss"] for x in hist], label=f"{name} train")
        axes[1].plot(epochs, [x["validation_loss"] for x in hist], linestyle="--", label=f"{name} validation")
    axes[0].set(title="Accuracy by epoch", xlabel="Epoch", ylabel="Accuracy")
    axes[1].set(title="Loss by epoch", xlabel="Epoch", ylabel="Cross-entropy loss")
    for ax in axes: ax.legend(fontsize=8); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(Path(output) / "training_curves.png", dpi=300); plt.close(fig)


def evaluation_plots(results, durations, output):
    output = Path(output); names = list(results)
    for name, res in results.items():
        fig, ax = plt.subplots(figsize=(6, 5)); sns.heatmap(np.asarray(res["clean"]["confusion_matrix"]), annot=True, fmt="d", cmap="Blues", xticklabels=LABELS, yticklabels=LABELS, ax=ax)
        ax.set(title=f"{name}: clean test confusion matrix", xlabel="Predicted label", ylabel="True label"); fig.tight_layout()
        slug = name.lower().replace(" ", "_").replace("-", "")
        canonical = {"meanpooled_baseline": "baseline", "multikernel_cnn": "multikernel",
                     "extended_cnn_(noise_augmentation)": "extended"}.get(slug, slug)
        fig.savefig(output / f"confusion_matrix_{canonical}.png", dpi=300); plt.close(fig)
    metrics = ["accuracy", "macro_precision", "macro_recall", "macro_f1"]
    fig, ax = plt.subplots(figsize=(10, 6)); x = np.arange(len(names)); width = .19
    for j, metric in enumerate(metrics): ax.bar(x + (j-1.5)*width, [results[n]["clean"][metric] for n in names], width, label=metric.replace("_", " ").title())
    ax.set(xticks=x, xticklabels=names, ylim=(0, 1), ylabel="Score", title="Clean test model comparison"); ax.legend(); fig.tight_layout(); fig.savefig(output / "model_comparison.png", dpi=300); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 5)); width=.36
    ax.bar(x-width/2, [results[n]["clean"]["accuracy"] for n in names], width, label="Clean test")
    ax.bar(x+width/2, [results[n]["noisy"]["accuracy"] for n in names], width, label="Noisy test")
    ax.set(xticks=x, xticklabels=names, ylim=(0,1), ylabel="Accuracy", title="Clean vs noisy test accuracy"); ax.legend(); fig.tight_layout(); fig.savefig(output / "clean_vs_noisy_accuracy.png", dpi=300); plt.close(fig)
    gaps = [results[n]["clean"]["accuracy"] - results[n]["noisy"]["accuracy"] for n in names]
    fig, ax = plt.subplots(figsize=(8, 5)); ax.bar(names, gaps, color="#ED7D31"); ax.axhline(0, color="black", linewidth=.8)
    ax.set(ylabel="Clean accuracy − noisy accuracy", title="Robustness gap (lower is better)"); fig.tight_layout(); fig.savefig(output / "robustness_comparison.png", dpi=300); plt.close(fig)
