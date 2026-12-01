"""Mini-batch training and validation for the NumPy vanilla RNN."""
import json
import time
import numpy as np
from .bptt import clip_gradients
from .data import iter_batches
from .optimizer import Adam


def train_model(model, train_data, validation_data, *, epochs, batch_size,
                learning_rate, patience, seed, clip_norm, checkpoint_path,
                checkpoint_metadata):
    rng = np.random.default_rng(seed)
    optimizer = Adam(learning_rate=learning_rate)
    history = {"train_loss": [], "train_accuracy": [], "validation_loss": [],
               "validation_accuracy": [], "epoch_seconds": []}
    best_loss, best_accuracy, best_epoch = float("inf"), 0.0, 0
    stale_epochs = 0
    start_all = time.perf_counter()
    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        permutation = rng.permutation(len(train_data))
        loss_sum, correct, seen = 0.0, 0, 0
        for X, y, lengths, mask in iter_batches(train_data, permutation, batch_size):
            logits, probabilities, cache = model.forward(X, lengths, mask)
            # Record the objective/accuracy before this mini-batch update.
            from .loss import cross_entropy_from_logits
            loss_sum += cross_entropy_from_logits(logits, y) * len(y)
            correct += int(np.sum(np.argmax(probabilities, axis=1) == y))
            seen += len(y)
            gradients = model.backward(cache, y)
            clipped, _ = clip_gradients(gradients, clip_norm)
            optimizer.step(model.parameters, clipped)

        from .evaluate import evaluate_split
        validation = evaluate_split(model, validation_data, batch_size)
        elapsed = time.perf_counter() - epoch_start
        history["train_loss"].append(loss_sum / seen)
        history["train_accuracy"].append(correct / seen)
        history["validation_loss"].append(validation["loss"])
        history["validation_accuracy"].append(validation["accuracy"])
        history["epoch_seconds"].append(elapsed)
        print(f"Epoch {epoch:02d}/{epochs} | train loss {loss_sum/seen:.4f} acc {correct/seen:.4f} | "
              f"val loss {validation['loss']:.4f} acc {validation['accuracy']:.4f} | "
              f"lr {learning_rate:.5g} | {elapsed:.1f}s", flush=True)

        # Keep the checkpoint with the lowest validation cross-entropy.
        if validation["loss"] < best_loss - 1e-8:
            best_loss = validation["loss"]
            best_accuracy = validation["accuracy"]
            best_epoch = epoch
            stale_epochs = 0
            model.save(checkpoint_path, metadata={**checkpoint_metadata,
                       "best_epoch": best_epoch, "best_validation_loss": best_loss,
                       "best_validation_accuracy": best_accuracy,
                       "optimizer": "NumPy Adam", "learning_rate": learning_rate,
                       "batch_size": batch_size, "seed": seed})
        else:
            stale_epochs += 1
        if stale_epochs >= patience:
            print(f"Early stopping after {epoch} epochs (no validation-loss improvement for {patience} epochs).", flush=True)
            break
    duration = time.perf_counter() - start_all
    history["best_epoch"] = best_epoch
    history["best_validation_loss"] = best_loss
    history["best_validation_accuracy"] = best_accuracy
    history["peak_validation_accuracy"] = float(max(history["validation_accuracy"]))
    history["peak_validation_accuracy_epoch"] = int(np.argmax(history["validation_accuracy"]) + 1)
    history["training_seconds"] = duration
    # Preserve the best-epoch weights while attaching complete run timing metadata.
    best_model = type(model).load(checkpoint_path)
    best_model.save(checkpoint_path, metadata={**best_model.checkpoint_metadata,
                     "training_seconds": duration, "epochs_completed": len(history["train_loss"])})
    return history


def save_history(path, history, config):
    from pathlib import Path
    Path(path).write_text(json.dumps({"configuration": config, "history": history}, indent=2), encoding="utf-8")
