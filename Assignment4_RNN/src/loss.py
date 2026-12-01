"""Numerically stable softmax and categorical cross-entropy helpers."""
import numpy as np


def softmax(logits):
    """Row-wise softmax, stabilized by subtracting each row maximum."""
    z = np.asarray(logits)
    shifted = z - np.max(z, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / exps.sum(axis=1, keepdims=True)


def cross_entropy_from_logits(logits, labels):
    """Mean categorical cross-entropy computed with the log-sum-exp identity."""
    z = np.asarray(logits)
    y = np.asarray(labels, dtype=np.int64)
    if z.ndim != 2 or y.shape != (z.shape[0],):
        raise ValueError("logits must be (batch, classes) and labels (batch,)")
    if np.any(y < 0) or np.any(y >= z.shape[1]):
        raise ValueError("labels fall outside the output class range")
    maxima = np.max(z, axis=1)
    log_normalizer = maxima + np.log(np.exp(z - maxima[:, None]).sum(axis=1))
    return float(np.mean(log_normalizer - z[np.arange(len(y)), y]))
