"""Finite-difference verification of all five manual NumPy RNN gradient groups."""
from pathlib import Path
import numpy as np
from config import OUTPUTS_DIR
from src.rnn import VanillaRNN


def run_gradient_check(epsilon=1e-5, tolerance=1e-5, write_report=True):
    rng = np.random.default_rng(2026)
    batch, steps, input_size, hidden, classes = 3, 4, 2, 3, 3
    lengths = np.array([4, 2, 3], dtype=np.int64)
    mask = np.arange(steps)[None, :] < lengths[:, None]
    X = rng.normal(0.0, 0.3, (batch, steps, input_size)).astype(np.float64)
    # Large padded values ensure masking, rather than accidental zero inputs, is tested.
    X[~mask] = rng.normal(25.0, 2.0, X[~mask].shape)
    labels = np.array([0, 2, 1], dtype=np.int64)
    model = VanillaRNN(input_size, hidden, classes, seed=19, dtype=np.float64)
    loss, analytical = model.loss_and_backward(X, labels, lengths, mask)
    results = []
    all_pass = True
    for group in model.PARAMETER_NAMES:
        parameter = getattr(model, group)
        numeric = np.empty_like(parameter)
        for index in np.ndindex(parameter.shape):
            original = parameter[index]
            parameter[index] = original + epsilon
            loss_plus = model.loss(X, labels, lengths, mask)
            parameter[index] = original - epsilon
            loss_minus = model.loss(X, labels, lengths, mask)
            parameter[index] = original
            numeric[index] = (loss_plus - loss_minus) / (2.0 * epsilon)
        absolute = np.abs(analytical[group] - numeric)
        relative = absolute / np.maximum(1e-8, np.abs(analytical[group]) + np.abs(numeric))
        # Mixed criterion is robust for gradients near zero while retaining a strict 1e-5 bound.
        passed = bool(np.all(absolute <= tolerance * np.maximum(1.0, np.abs(analytical[group]) + np.abs(numeric))))
        all_pass &= passed
        results.append({"group": group, "elements": int(parameter.size),
                        "max_absolute_error": float(absolute.max()),
                        "mean_absolute_error": float(absolute.mean()),
                        "max_relative_error": float(relative.max()),
                        "mean_relative_error": float(relative.mean()), "pass": passed})
    lines = ["NUMPY RNN BPTT GRADIENT CHECK", f"Seed: 2026 | epsilon: {epsilon:g} | tolerance: {tolerance:g}",
             "Synthetic variable-length batch: X=(3, 4, 2), hidden=3, classes=3, lengths=[4, 2, 3].",
             "Padded input values were deliberately nonzero; the valid-prefix mask must exclude them.",
             f"Mean loss: {loss:.12g}", "", "Group | elements | max abs error | mean abs error | max rel error | mean rel error | status"]
    for r in results:
        lines.append(f"{r['group']} | {r['elements']} | {r['max_absolute_error']:.3e} | {r['mean_absolute_error']:.3e} | {r['max_relative_error']:.3e} | {r['mean_relative_error']:.3e} | {'PASS' if r['pass'] else 'FAIL'}")
    lines += ["", f"OVERALL: {'PASS' if all_pass else 'FAIL'}"]
    report = "\n".join(lines) + "\n"
    print(report, end="")
    if write_report:
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        (OUTPUTS_DIR / "gradient_check_results.txt").write_text(report, encoding="utf-8")
    return all_pass, results


if __name__ == "__main__":
    raise SystemExit(0 if run_gradient_check() else 1)
