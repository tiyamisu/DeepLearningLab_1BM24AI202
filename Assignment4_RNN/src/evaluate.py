"""Held-out evaluation and actual classification metrics."""
import csv
import numpy as np
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from .data import iter_batches
from .loss import cross_entropy_from_logits


def evaluate_split(model, split, batch_size=64):
    indices = np.arange(len(split))
    logits_all, probability_all = [], []
    loss_sum = 0.0
    for X, y, lengths, mask in iter_batches(split, indices, batch_size):
        logits, probs, _ = model.forward(X, lengths, mask)
        loss_sum += cross_entropy_from_logits(logits, y) * len(y)
        logits_all.append(logits)
        probability_all.append(probs)
    logits = np.concatenate(logits_all)
    probabilities = np.concatenate(probability_all)
    predictions = probabilities.argmax(axis=1)
    return {"loss": loss_sum / len(split), "accuracy": float(accuracy_score(split.y, predictions)),
            "labels": split.y.copy(), "predictions": predictions, "probabilities": probabilities,
            "logits": logits}


def classification_metrics(labels, predictions):
    digits = np.arange(10)
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predictions, labels=digits, zero_division=0)
    return {"accuracy": float(accuracy_score(labels, predictions)),
            "macro_precision": float(precision.mean()), "macro_recall": float(recall.mean()),
            "macro_f1": float(f1.mean()), "precision": precision, "recall": recall,
            "f1": f1, "support": support,
            "confusion_matrix": confusion_matrix(labels, predictions, labels=digits)}


def save_evaluation(output_dir, result, model, history=None, dataset_counts=None):
    from pathlib import Path
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    metrics = classification_metrics(result["labels"], result["predictions"])
    report = classification_report(result["labels"], result["predictions"], labels=np.arange(10),
                                   target_names=[str(i) for i in range(10)], zero_division=0,
                                   digits=4)
    (out / "classification_report.txt").write_text(report + "\nZero-division behavior: undefined precision/recall/F1 is reported as 0.\n", encoding="utf-8")
    with (out / "confusion_matrix.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["true_digit\\predicted"] + list(range(10)))
        for digit, row in enumerate(metrics["confusion_matrix"]):
            writer.writerow([digit] + row.tolist())
    checkpoint_info = getattr(model, "checkpoint_metadata", {})
    best_epoch = history.get("best_epoch", checkpoint_info.get("best_epoch", "unknown")) if history else checkpoint_info.get("best_epoch", "unknown")
    best_val_acc = history.get("best_validation_accuracy") if history else checkpoint_info.get("best_validation_accuracy")
    if history is None:
        best_val_acc = checkpoint_info.get("best_validation_accuracy")
    duration = history.get("training_seconds") if history else checkpoint_info.get("training_seconds")
    counts = dataset_counts or {}
    lines = ["SPOKEN DIGIT RNN TEST METRICS", f"Training samples: {counts.get('train', 'not loaded in evaluation-only mode')}",
             f"Validation samples: {counts.get('validation', 'not loaded in evaluation-only mode')}",
             f"Test samples: {len(result['labels'])}",
             f"Trainable parameters: {model.parameter_count}", f"Best checkpoint epoch: {best_epoch}",
             f"Best validation accuracy: {best_val_acc}", f"Training duration (seconds): {duration}",
             f"Test loss: {result['loss']:.6f}", f"Test accuracy: {metrics['accuracy']:.6f}",
             f"Macro precision: {metrics['macro_precision']:.6f}", f"Macro recall: {metrics['macro_recall']:.6f}",
             f"Macro F1: {metrics['macro_f1']:.6f}", "Per-digit metrics (digit, precision, recall, F1, support):"]
    if history and "peak_validation_accuracy" in history:
        lines.insert(7, f"Peak validation accuracy across epochs: {history['peak_validation_accuracy']:.6f} (epoch {history['peak_validation_accuracy_epoch']})")
    lines += [f"{digit}: {metrics['precision'][digit]:.6f}, {metrics['recall'][digit]:.6f}, {metrics['f1'][digit]:.6f}, {metrics['support'][digit]}" for digit in range(10)]
    (out / "metrics.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return metrics
