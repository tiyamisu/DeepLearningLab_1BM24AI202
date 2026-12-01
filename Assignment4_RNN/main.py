"""Train and evaluate a manual NumPy RNN on the prepared FSDD MFCC splits."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

from config import (ROOT, PROCESSED_DIR, OUTPUTS_DIR, INPUT_SIZE, HIDDEN_SIZE,
                    OUTPUT_SIZE, LEARNING_RATE, BATCH_SIZE, EPOCHS, PATIENCE,
                    GRADIENT_CLIP_NORM, SEED)
from gradient_check import run_gradient_check
from src.data import load_split
from src.evaluate import evaluate_split, save_evaluation
from src.optimizer import Adam
from src.rnn import VanillaRNN
from src.train import train_model, save_history
from src.visualization import create_visualizations

MODEL_DIR = ROOT / "models"
CHECKPOINT = MODEL_DIR / "best_rnn.npz"


def smoke_test(seed=SEED):
    """Small synthetic forward/backward/update check that writes no artifacts."""
    rng = np.random.default_rng(seed)
    lengths = np.array([6, 4, 5, 3], dtype=np.int64)
    mask = np.arange(6)[None, :] < lengths[:, None]
    X = rng.normal(size=(4, 6, INPUT_SIZE)).astype(np.float32)
    X[~mask] = 0.0
    y = np.array([0, 1, 2, 3], dtype=np.int64)
    model = VanillaRNN(INPUT_SIZE, 8, OUTPUT_SIZE, seed=seed)
    loss, grads = model.loss_and_backward(X, y, lengths, mask)
    if not np.isfinite(loss) or any(not np.isfinite(g).all() for g in grads.values()):
        raise RuntimeError("smoke test produced non-finite loss or gradients")
    optimizer = Adam(1e-3)
    optimizer.step(model.parameters, grads)
    probabilities = model.predict_proba(X, lengths, mask)
    print(f"Smoke test PASS | loss={loss:.5f} | predictions shape={model.predict(X, lengths, mask).shape} | parameter count={model.parameter_count}")
    return probabilities


def load_training_metadata():
    with (PROCESSED_DIR / "dataset_metadata.json").open(encoding="utf-8") as f:
        metadata = json.load(f)
    with np.load(PROCESSED_DIR / "normalization_stats.npz", allow_pickle=False) as stats:
        mean, std = stats["mean"].copy(), stats["std"].copy()
    if mean.shape != (INPUT_SIZE,) or std.shape != (INPUT_SIZE,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError("saved normalization statistics are invalid")
    # The arrays in each split are already normalized. Stats are retained only in
    # checkpoint metadata for reproducible inference; do not apply them again.
    return metadata, mean, std


def run(args):
    if args.smoke_test:
        smoke_test(args.seed)
        return 0

    if args.evaluate_only:
        if not CHECKPOINT.exists():
            raise FileNotFoundError(f"No trained checkpoint found at {CHECKPOINT}")
        model = VanillaRNN.load(CHECKPOINT)
        dataset_meta, _, _ = load_training_metadata()
        test_data = load_split(PROCESSED_DIR / "test.npz", "test")
        # Official test arrays are first read here, after model selection is complete.
        result = evaluate_split(model, test_data)
        history_path = OUTPUTS_DIR / "training_history.json"
        history = json.loads(history_path.read_text(encoding="utf-8"))["history"] if history_path.exists() else None
        metrics = save_evaluation(OUTPUTS_DIR, result, model, history=history,
                                  dataset_counts=dataset_meta["split_sizes"])
        create_visualizations(OUTPUTS_DIR, model, test_data, result, metrics, history)
        print(f"Loaded checkpoint and evaluated official test split once: accuracy={metrics['accuracy']:.4f}, macro-F1={metrics['macro_f1']:.4f}")
        return 0

    # Load only train/validation until model selection and best checkpoint are final.
    train_data = load_split(PROCESSED_DIR / "train.npz", "train")
    validation_data = load_split(PROCESSED_DIR / "validation.npz", "validation")
    dataset_meta, normalization_mean, normalization_std = load_training_metadata()
    if train_data.X.shape[2] != validation_data.X.shape[2]:
        raise ValueError("training and validation feature dimensions differ")
    if not run_gradient_check(write_report=True)[0]:
        raise RuntimeError("Gradient check failed; training is stopped")

    np.random.seed(args.seed)
    model = VanillaRNN(train_data.X.shape[2], args.hidden_size, OUTPUT_SIZE, seed=args.seed, dtype=np.float32)
    config = {"input_size": model.input_size, "hidden_size": model.hidden_size,
              "output_size": model.output_size, "activation": "tanh",
              "optimizer": "NumPy Adam", "learning_rate": args.learning_rate,
              "batch_size": args.batch_size, "max_epochs": args.epochs,
              "patience": args.patience, "gradient_clip_norm": GRADIENT_CLIP_NORM,
              "seed": args.seed, "loss": "mean softmax cross-entropy",
              "normalization": "provided training-derived stats; input arrays are already normalized"}
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    history = train_model(model, train_data, validation_data, epochs=args.epochs,
                          batch_size=args.batch_size, learning_rate=args.learning_rate,
                          patience=args.patience, seed=args.seed,
                          clip_norm=GRADIENT_CLIP_NORM, checkpoint_path=CHECKPOINT,
                          checkpoint_metadata={"training_config": config,
                              "normalization_mean": normalization_mean.tolist(),
                              "normalization_std": normalization_std.tolist(),
                              "dataset": "FSDD", "feature_dimension": model.input_size})
    save_history(OUTPUTS_DIR / "training_history.json", history, config)
    model_config = {**config, "parameter_count": model.parameter_count,
                    "class_mapping": {str(i): i for i in range(OUTPUT_SIZE)},
                    "best_epoch": history["best_epoch"],
                    "best_validation_accuracy": history["best_validation_accuracy"],
                    "best_validation_loss": history["best_validation_loss"]}
    (MODEL_DIR / "model_config.json").write_text(json.dumps(model_config, indent=2), encoding="utf-8")

    best_model = VanillaRNN.load(CHECKPOINT)
    # Reload consistency is checked only on validation data, before test access.
    probe = np.arange(min(8, len(validation_data)))
    width = int(validation_data.lengths[probe].max())
    before = best_model.predict_proba(validation_data.X[probe, :width],
                                      validation_data.lengths[probe], validation_data.mask[probe, :width])
    after_reload = VanillaRNN.load(CHECKPOINT).predict_proba(
        validation_data.X[probe, :width], validation_data.lengths[probe], validation_data.mask[probe, :width])
    if not np.array_equal(before, after_reload):
        raise RuntimeError("checkpoint reload changed validation predictions")
    print("Checkpoint reload consistency: PASS (identical validation probabilities)")

    # Test data is opened once, after training, early stopping, and checkpoint selection.
    test_data = load_split(PROCESSED_DIR / "test.npz", "test")
    result = evaluate_split(best_model, test_data)
    counts = {"train": len(train_data), "validation": len(validation_data), "test": len(test_data)}
    metrics = save_evaluation(OUTPUTS_DIR, result, best_model, history, counts)
    create_visualizations(OUTPUTS_DIR, best_model, test_data, result, metrics, history)
    print(f"Final test accuracy={metrics['accuracy']:.4f}; macro-F1={metrics['macro_f1']:.4f}; "
          f"best validation accuracy={history['best_validation_accuracy']:.4f}; "
          f"training time={history['training_seconds']:.1f}s")
    print(f"Checkpoint: {CHECKPOINT}")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--hidden-size", type=int, default=HIDDEN_SIZE)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument("--smoke-test", action="store_true", help="Run synthetic forward/backward/update without writing artifacts")
    parser.add_argument("--evaluate-only", action="store_true", help="Load best checkpoint and evaluate official test split without training")
    args = parser.parse_args()
    if args.epochs < 1 or args.hidden_size < 1 or args.batch_size < 1 or args.learning_rate <= 0 or args.patience < 1:
        parser.error("epochs, hidden-size, batch-size, learning-rate, and patience must be positive")
    try:
        return run(args)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
