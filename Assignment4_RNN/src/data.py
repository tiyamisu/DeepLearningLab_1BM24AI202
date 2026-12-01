"""Validated loading of the prepared, already-normalized MFCC splits."""
from pathlib import Path
import numpy as np


class SequenceSplit:
    def __init__(self, X, y, lengths, mask, name="split"):
        self.X, self.y = X, y
        self.lengths, self.mask = lengths, mask
        self.name = name
        self.validate()

    def validate(self):
        n, steps, features = self.X.shape
        if self.X.dtype != np.float32 or features != 13:
            raise ValueError(f"{self.name}: expected float32 MFCC array with 13 features")
        if self.y.shape != (n,) or self.lengths.shape != (n,) or self.mask.shape != (n, steps):
            raise ValueError(f"{self.name}: inconsistent X/y/lengths/mask dimensions")
        if not np.isfinite(self.X).all() or np.any((self.y < 0) | (self.y > 9)):
            raise ValueError(f"{self.name}: invalid MFCC values or digit labels")
        if np.any(self.lengths < 1) or np.any(self.lengths > steps):
            raise ValueError(f"{self.name}: sequence lengths out of bounds")
        expected = np.arange(steps)[None, :] < self.lengths[:, None]
        if not np.array_equal(self.mask, expected):
            raise ValueError(f"{self.name}: mask does not match valid sequence lengths")
        for i, length in enumerate(self.lengths):
            if np.any(self.X[i, length:] != 0):
                raise ValueError(f"{self.name}: padded normalized values must be zero")

    def __len__(self):
        return self.y.size


def load_split(path, name=None):
    path = Path(path)
    with np.load(path, allow_pickle=False) as archive:
        required = {"X", "y", "lengths", "mask"}
        if set(archive.files) != required:
            raise ValueError(f"{path} must contain exactly {sorted(required)}")
        values = [archive[key].copy() for key in ("X", "y", "lengths", "mask")]
    return SequenceSplit(*values, name=name or path.stem)


def iter_batches(split, indices, batch_size):
    """Yield index batches trimmed to their longest true sequence length."""
    for start in range(0, len(indices), batch_size):
        idx = np.asarray(indices[start:start + batch_size], dtype=np.int64)
        lengths = split.lengths[idx]
        width = int(lengths.max())
        yield split.X[idx, :width], split.y[idx], lengths, split.mask[idx, :width]
