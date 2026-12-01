"""Vanilla Elman RNN with explicit NumPy forward propagation and manual BPTT."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from .loss import softmax, cross_entropy_from_logits


class VanillaRNN:
    """Final-valid-hidden-state sequence classifier.

    Inputs have shape (batch, time, input_size); states have shape
    (batch, time + 1, hidden_size), where state[:, 0] is the zero initial state.
    The mask must describe a valid prefix for each sequence, so padded frames
    neither change hidden state nor contribute BPTT parameter gradients.
    """
    PARAMETER_NAMES = ("W_xh", "W_hh", "b_h", "W_hy", "b_y")

    def __init__(self, input_size, hidden_size, output_size, seed=42, dtype=np.float32):
        if min(input_size, hidden_size, output_size) <= 0:
            raise ValueError("all model dimensions must be positive")
        self.input_size, self.hidden_size, self.output_size = int(input_size), int(hidden_size), int(output_size)
        self.dtype = np.dtype(dtype)
        rng = np.random.default_rng(seed)
        self.W_xh = (rng.standard_normal((self.input_size, self.hidden_size)) * np.sqrt(1.0 / self.input_size)).astype(self.dtype)
        self.W_hh = (rng.standard_normal((self.hidden_size, self.hidden_size)) * np.sqrt(1.0 / self.hidden_size)).astype(self.dtype)
        self.b_h = np.zeros(self.hidden_size, dtype=self.dtype)
        self.W_hy = (rng.standard_normal((self.hidden_size, self.output_size)) * np.sqrt(1.0 / self.hidden_size)).astype(self.dtype)
        self.b_y = np.zeros(self.output_size, dtype=self.dtype)

    @property
    def parameters(self):
        return {name: getattr(self, name) for name in self.PARAMETER_NAMES}

    @property
    def parameter_count(self):
        return int(sum(p.size for p in self.parameters.values()))

    def _validate_inputs(self, X, lengths=None, mask=None):
        x = np.asarray(X, dtype=self.dtype)
        if x.ndim != 3 or x.shape[2] != self.input_size or x.shape[1] == 0:
            raise ValueError(f"X must have shape (batch, time, {self.input_size}) with time > 0")
        if not np.isfinite(x).all():
            raise ValueError("X contains NaN or infinity")
        batch, steps = x.shape[:2]
        if lengths is None:
            if mask is None:
                lens = np.full(batch, steps, dtype=np.int64)
            else:
                m = np.asarray(mask, dtype=bool)
                if m.shape != (batch, steps):
                    raise ValueError("mask shape must be (batch, time)")
                lens = m.sum(axis=1).astype(np.int64)
        else:
            lens = np.asarray(lengths, dtype=np.int64)
            if lens.shape != (batch,):
                raise ValueError("lengths shape must be (batch,)")
        if np.any(lens < 1) or np.any(lens > steps):
            raise ValueError("each sequence length must be between 1 and padded time")
        expected = np.arange(steps)[None, :] < lens[:, None]
        if mask is not None and not np.array_equal(np.asarray(mask, dtype=bool), expected):
            raise ValueError("mask must be a valid-prefix mask consistent with lengths")
        return x, lens, expected

    def forward(self, X, lengths=None, mask=None, return_states=False):
        x, lens, valid = self._validate_inputs(X, lengths, mask)
        batch, steps = x.shape[:2]
        states = np.zeros((batch, steps + 1, self.hidden_size), dtype=self.dtype)
        for t in range(steps):
            # h_t = tanh(x_t W_xh + h_(t-1) W_hh + b_h).
            proposed = np.tanh(x[:, t] @ self.W_xh + states[:, t] @ self.W_hh + self.b_h)
            # At padding, carry h_(t-1) unchanged; padding cannot alter the representation.
            states[:, t + 1] = np.where(valid[:, t, None], proposed, states[:, t])
        final_hidden = states[np.arange(batch), lens]
        logits = final_hidden @ self.W_hy + self.b_y
        probabilities = softmax(logits)
        cache = {"inputs": x, "lengths": lens, "mask": valid, "states": states,
                 "final_hidden": final_hidden, "logits": logits, "probabilities": probabilities}
        if return_states:
            return logits, probabilities, states, cache
        return logits, probabilities, cache

    def predict_proba(self, X, lengths=None, mask=None):
        return self.forward(X, lengths, mask)[1]

    def predict(self, X, lengths=None, mask=None):
        return np.argmax(self.predict_proba(X, lengths, mask), axis=1)

    def loss(self, X, labels, lengths=None, mask=None):
        logits, _, _ = self.forward(X, lengths, mask)
        return cross_entropy_from_logits(logits, labels)

    def backward(self, cache, labels):
        """Calculate exact analytical gradients with reverse-time BPTT."""
        y = np.asarray(labels, dtype=np.int64)
        probs = cache["probabilities"]
        batch, classes = probs.shape
        if y.shape != (batch,) or np.any(y < 0) or np.any(y >= classes):
            raise ValueError("labels must contain one valid class per batch item")
        # Softmax + cross-entropy derivative, averaged consistently over batch.
        d_logits = probs.copy()
        d_logits[np.arange(batch), y] -= 1.0
        d_logits /= batch
        grads = {name: np.zeros_like(param) for name, param in self.parameters.items()}
        grads["W_hy"] = cache["final_hidden"].T @ d_logits
        grads["b_y"] = d_logits.sum(axis=0)
        dh_future = np.zeros((batch, self.hidden_size), dtype=self.dtype)
        output_to_hidden = d_logits @ self.W_hy.T
        states, inputs, valid, lengths = cache["states"], cache["inputs"], cache["mask"], cache["lengths"]
        for t in range(inputs.shape[1] - 1, -1, -1):
            # Inject classifier gradient at each sample's own final valid timestep.
            dh = dh_future + (lengths == t + 1)[:, None] * output_to_hidden
            active = valid[:, t, None]
            h_t = states[:, t + 1]
            # tanh derivative; masked rows have no parameter contribution.
            da = dh * (1.0 - h_t * h_t) * active
            grads["W_xh"] += inputs[:, t].T @ da
            grads["W_hh"] += states[:, t].T @ da
            grads["b_h"] += da.sum(axis=0)
            through_recurrence = da @ self.W_hh.T
            # Inactive padded transitions are identity carries, not tanh steps.
            dh_future = np.where(active, through_recurrence, dh)
        return grads

    def loss_and_backward(self, X, labels, lengths=None, mask=None):
        logits, _, cache = self.forward(X, lengths, mask)
        return cross_entropy_from_logits(logits, labels), self.backward(cache, labels)

    def save(self, path, metadata=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        info = {"input_size": self.input_size, "hidden_size": self.hidden_size,
                "output_size": self.output_size, "dtype": self.dtype.name,
                "class_mapping": {str(i): i for i in range(self.output_size)}}
        if metadata:
            info.update(metadata)
        arrays = {name: value for name, value in self.parameters.items()}
        arrays["metadata_json"] = np.asarray(json.dumps(info))
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as saved:
            info = json.loads(str(saved["metadata_json"].item()))
            model = cls(info["input_size"], info["hidden_size"], info["output_size"],
                        dtype=np.dtype(info.get("dtype", "float32")))
            for name in cls.PARAMETER_NAMES:
                value = saved[name]
                if value.shape != getattr(model, name).shape:
                    raise ValueError(f"checkpoint parameter {name} has an incompatible shape")
                getattr(model, name)[:] = value
        model.checkpoint_metadata = info
        return model
