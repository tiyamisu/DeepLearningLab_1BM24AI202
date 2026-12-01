"""Training-only normalization and dataset validation helpers."""
import numpy as np


def fit_normalization(sequences, epsilon=1e-8):
    frames = np.concatenate(sequences, axis=0).astype(np.float64)
    mean = frames.mean(axis=0)
    std = frames.std(axis=0)
    safe_std = np.where(std < epsilon, 1.0, std)
    return mean.astype(np.float32), safe_std.astype(np.float32), (std < epsilon)


def normalize_sequences(sequences, mean, std):
    result = [((np.asarray(s, dtype=np.float32) - mean) / std).astype(np.float32) for s in sequences]
    if any(not np.isfinite(s).all() for s in result):
        raise ValueError("normalization produced non-finite MFCC values")
    return result
