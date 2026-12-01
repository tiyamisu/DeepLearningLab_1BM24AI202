"""Publication-ready training, classification, and hidden-state plots."""
from pathlib import Path
import numpy as np


def _setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.0)
    return plt, sns


def create_visualizations(output_dir, model, test_data, result, metrics, history=None):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    plt, sns = _setup()
    if history:
        epochs = np.arange(1, len(history["train_loss"]) + 1)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
        axes[0].plot(epochs, history["train_loss"], label="Training", linewidth=2)
        axes[0].plot(epochs, history["validation_loss"], label="Validation", linewidth=2)
        axes[0].set(title="Cross-Entropy Loss", xlabel="Epoch", ylabel="Loss"); axes[0].legend()
        axes[1].plot(epochs, history["train_accuracy"], label="Training", linewidth=2)
        axes[1].plot(epochs, history["validation_accuracy"], label="Validation", linewidth=2)
        axes[1].set(title="Classification Accuracy", xlabel="Epoch", ylabel="Accuracy", ylim=(0, 1)); axes[1].legend()
        fig.suptitle("NumPy RNN Training History"); fig.tight_layout(); fig.savefig(out/"training_curves.png", dpi=300); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(metrics["confusion_matrix"], annot=True, fmt="d", cmap="Blues", cbar=True,
                xticklabels=range(10), yticklabels=range(10), ax=ax)
    ax.set(title="Official FSDD Test Confusion Matrix", xlabel="Predicted digit", ylabel="True digit")
    fig.tight_layout(); fig.savefig(out/"confusion_matrix.png", dpi=300); plt.close(fig)

    digits = np.arange(10); width = 0.25
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(digits-width, metrics["precision"], width, label="Precision")
    ax.bar(digits, metrics["recall"], width, label="Recall")
    ax.bar(digits+width, metrics["f1"], width, label="F1-score")
    ax.set(title="Per-Digit Test Metrics", xlabel="Digit", ylabel="Score", xticks=digits, ylim=(0, 1.05)); ax.legend()
    fig.tight_layout(); fig.savefig(out/"per_class_metrics.png", dpi=300); plt.close(fig)

    correct = np.flatnonzero(result["labels"] == result["predictions"])
    chosen = []
    for idx in correct:
        digit = int(result["labels"][idx])
        if all(int(result["labels"][old]) != digit for old in chosen):
            chosen.append(int(idx))
        if len(chosen) == 2:
            break
    if len(chosen) < 2:
        raise RuntimeError("Need correctly classified test examples from two different digits for the hidden-state comparison")
    traces = []
    for idx in chosen:
        length = int(test_data.lengths[idx])
        x = test_data.X[idx:idx+1, :length]
        _, _, states, _ = model.forward(x, np.array([length]), return_states=True)
        traces.append((idx, length, states[0, 1:length+1].copy()))

    first_idx, first_len, first = traces[0]
    fig, ax = plt.subplots(figsize=(11, 6))
    sns.heatmap(first.T, cmap="vlag", center=0, ax=ax, cbar_kws={"label": "Hidden activation"})
    ax.set(title=f"Hidden-State Evolution: Test Digit {int(test_data.y[first_idx])}", xlabel="Valid timestep", ylabel="Hidden neuron")
    fig.tight_layout(); fig.savefig(out/"hidden_state_heatmap.png", dpi=300); plt.close(fig)

    selected_neurons = np.unique(np.linspace(0, model.hidden_size-1, min(6, model.hidden_size), dtype=int))
    fig, ax = plt.subplots(figsize=(10, 5))
    for neuron in selected_neurons:
        ax.plot(np.arange(1, first_len+1), first[:, neuron], label=f"h[{neuron}]")
    ax.set(title="Selected Hidden-Neuron Activations", xlabel="Valid timestep", ylabel="tanh activation"); ax.legend(ncol=3)
    fig.tight_layout(); fig.savefig(out/"hidden_state_activations.png", dpi=300); plt.close(fig)

    norm = np.linalg.norm(first, axis=1)
    fig, ax = plt.subplots(figsize=(9, 4.5)); ax.plot(np.arange(1, first_len+1), norm, color="#6a51a3", linewidth=2)
    ax.set(title="Hidden-State L2 Norm Over Time", xlabel="Valid timestep", ylabel=r"$||h_t||_2")
    fig.tight_layout(); fig.savefig(out/"hidden_state_norm.png", dpi=300); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, (idx, length, states) in zip(axes, traces):
        sns.heatmap(states.T, cmap="vlag", center=0, ax=ax, cbar=ax is axes[1],
                    cbar_kws={"label": "Hidden activation"} if ax is axes[1] else None)
        ax.set(title=f"True digit {int(test_data.y[idx])} (correct prediction)", xlabel="Valid timestep", ylabel="Hidden neuron")
    fig.suptitle("Hidden-State Evolution for Two Spoken Digits"); fig.tight_layout(); fig.savefig(out/"hidden_state_comparison.png", dpi=300); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    sns.heatmap(test_data.X[first_idx, :first_len].T, cmap="mako", ax=ax,
                cbar_kws={"label": "Normalized MFCC"})
    ax.set(title=f"Normalized MFCC Sequence: Test Digit {int(test_data.y[first_idx])}", xlabel="Valid timestep", ylabel="MFCC coefficient")
    fig.tight_layout(); fig.savefig(out/"mfcc_test_sequence.png", dpi=300); plt.close(fig)
