"""Prediction, classification metrics and confusion-matrix data."""
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix
from .dataset import NewsDataset, LABELS


def evaluate(model, dataset, device, batch_size=256):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    model.eval(); true, pred = [], []
    with torch.no_grad():
        for tokens, labels in loader:
            logits = model(tokens.to(device))
            true.extend(labels.tolist()); pred.extend(logits.argmax(1).cpu().tolist())
    precision, recall, f1, _ = precision_recall_fscore_support(true, pred, average="macro", zero_division=0)
    return {"accuracy": accuracy_score(true, pred), "macro_precision": precision, "macro_recall": recall,
            "macro_f1": f1, "report": classification_report(true, pred, target_names=LABELS, zero_division=0),
            "confusion_matrix": confusion_matrix(true, pred).tolist(), "y_true": true, "y_pred": pred}


def make_dataset(texts, labels, vocab, max_length):
    return NewsDataset(texts, labels, vocab, max_length)
