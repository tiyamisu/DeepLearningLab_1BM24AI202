"""Seeding, device selection, the training loop and the generic train-and-evaluate routine."""
import copy
import random
import time

import numpy as np
import torch
import torch.nn as nn

from src.evaluate import evaluate_model


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def count_parameters(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def run_epoch(model, loader, criterion, device, optimizer=None, set_train_mode=None):
    """One pass over `loader`. Trains when an optimizer is given, otherwise evaluates (no gradients)."""
    training = optimizer is not None
    if training:
        model.train() if set_train_mode is None else set_train_mode(model)
    else:
        model.eval()
    total_loss, correct, count = 0.0, 0, 0
    with torch.enable_grad() if training else torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * x.size(0)
            correct += (logits.argmax(dim=1) == y).sum().item()
            count += x.size(0)
    return total_loss / count, correct / count


def fit(model, loaders, device, epochs, optimizer, scheduler=None, set_train_mode=None):
    """Train for `epochs`; keep the weights of the epoch with the best VALIDATION accuracy."""
    criterion = nn.CrossEntropyLoss()
    history = {k: [] for k in ("train_loss", "train_acc", "val_loss", "val_acc", "epoch_time")}
    best_acc, best_loss, best_epoch, best_state = -1.0, float("inf"), 0, None
    print(f"  {'Epoch':>5} | {'train loss':>10} {'train acc':>9} | {'val loss':>8} {'val acc':>8} | {'time':>6}")
    start = time.time()
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, loaders["train"], criterion, device, optimizer, set_train_mode)
        va_loss, va_acc = run_epoch(model, loaders["val"], criterion, device)
        if scheduler is not None:
            scheduler.step()
        dt = time.time() - t0
        for key, val in zip(history, (tr_loss, tr_acc, va_loss, va_acc, dt)):
            history[key].append(val)
        improved = va_acc > best_acc or (va_acc == best_acc and va_loss < best_loss)
        if improved:
            best_acc, best_loss, best_epoch = va_acc, va_loss, epoch
            best_state = copy.deepcopy(model.state_dict())      # selection uses VALIDATION only
        print(f"  {epoch:>5} | {tr_loss:>10.4f} {tr_acc:>9.4f} | {va_loss:>8.4f} {va_acc:>8.4f} | "
              f"{dt:>5.1f}s" + ("  *best" if improved else ""))
    train_time = time.time() - start
    model.load_state_dict(best_state)
    return history, best_epoch, best_acc, train_time


def train_and_evaluate(name, description, model, optimizer, scheduler, loaders, epochs, device,
                       class_names, set_train_mode=None):
    """Train, restore best-validation weights, then evaluate ONCE on the test subset."""
    trainable, total = count_parameters(model)
    print(f"\n--- {name} ---")
    print(f"  {description}")
    print(f"  Parameters: trainable {trainable:,} / total {total:,}   device: {device}   epochs: {epochs}")
    history, best_epoch, best_acc, train_time = fit(model, loaders, device, epochs, optimizer,
                                                    scheduler, set_train_mode)
    print(f"  Best validation accuracy {best_acc:.4f} at epoch {best_epoch}; "
          f"training time {train_time:.1f}s")
    # clean (augmentation-free, dropout-off) accuracy on the training images: fair train-vs-test gap
    _, clean_train_acc = run_epoch(model, loaders["train_eval"], nn.CrossEntropyLoss(), device)
    test = evaluate_model(model, loaders["test"], device, class_names)
    print(f"  Clean train acc {clean_train_acc:.4f} | TEST loss {test['loss']:.4f}  acc {test['accuracy']:.4f}  "
          f"macro P/R/F1 {test['precision_macro']:.4f}/{test['recall_macro']:.4f}/{test['f1_macro']:.4f}")
    return {"name": name, "description": description, "status": "ok",
            "params_trainable": trainable, "params_total": total, "epochs": epochs,
            "train_time_s": train_time, "best_epoch": best_epoch, "best_val_acc": best_acc,
            "final_train_acc": history["train_acc"][-1], "clean_train_acc": clean_train_acc,
            "history": history, "test": test, "notes": [], "summary": str(model)}


def save_checkpoint(path, model, class_names, extra=None):
    torch.save({"model_state_dict": model.state_dict(), "class_names": list(class_names),
                **(extra or {})}, path)


def verify_checkpoint(path, build_fn, model, sample_batch, device):
    """Reload the saved file into a fresh model and check it reproduces the trained model's output."""
    ckpt = torch.load(path, map_location="cpu")
    fresh = build_fn()
    fresh.load_state_dict(ckpt["model_state_dict"])
    fresh.to(device).eval()
    model.eval()
    with torch.no_grad():
        x = sample_batch.to(device)
        return bool(torch.allclose(model(x), fresh(x), atol=1e-5))
