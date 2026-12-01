"""Small BPTT-related utilities shared by training and unit tests."""
import numpy as np


def clip_gradients(gradients, max_norm):
    """Apply global L2-norm clipping and return clipped gradients and old norm."""
    if max_norm <= 0:
        raise ValueError("max_norm must be positive")
    norm = float(np.sqrt(sum(float(np.sum(g.astype(np.float64) ** 2)) for g in gradients.values())))
    scale = min(1.0, max_norm / (norm + 1e-12))
    return {name: grad * scale for name, grad in gradients.items()}, norm
