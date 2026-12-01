"""Reusable deterministic training loop with early stopping and checkpoints."""
import random
import time
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from .augmentation import corrupt_text


class MixedNoiseDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_length, noise_fraction, noise_probability, seed):
        self.texts, self.labels, self.vocab, self.max_length = texts, labels, vocab, max_length
        self.noise_fraction, self.noise_probability, self.seed = noise_fraction, noise_probability, seed
        self.epoch = 0

    def __len__(self): return len(self.labels)

    def __getitem__(self, index):
        text = self.texts[index]
        if self.noise_fraction > 0 and (index + self.epoch * len(self.labels)) % max(1, round(1 / self.noise_fraction)) == 0:
            text = corrupt_text(text, random.Random(self.seed + self.epoch * len(self.labels) + index), self.noise_probability)
        return torch.tensor(self.vocab.encode(text, self.max_length)), torch.tensor(self.labels[index], dtype=torch.long)


def seed_everything(seed):
    random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(False)


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, count = 0.0, 0, 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for tokens, labels in loader:
            tokens, labels = tokens.to(device), labels.to(device)
            if training: optimizer.zero_grad(set_to_none=True)
            logits = model(tokens); loss = loss_fn(logits, labels)
            if training: loss.backward(); optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item(); count += labels.size(0)
    return total_loss / max(count, 1), correct / max(count, 1)


def train_model(model, train_dataset, val_dataset, config, device, checkpoint, noisy_dataset=None):
    seed_everything(config.seed)
    generator = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True, generator=generator,
                              num_workers=config.num_workers, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False, num_workers=config.num_workers)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=1, factor=0.5)
    model.to(device)
    best_loss, stale, history = float("inf"), 0, []
    started = time.perf_counter()
    for epoch in range(config.epochs):
        if noisy_dataset is not None: noisy_dataset.epoch = epoch
        train_loss, train_acc = run_epoch(model, train_loader, loss_fn, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, loss_fn, device)
        scheduler.step(val_loss)
        record = {"epoch": epoch + 1, "train_loss": train_loss, "train_accuracy": train_acc,
                  "validation_loss": val_loss, "validation_accuracy": val_acc}
        history.append(record)
        print(f"Epoch {epoch + 1:02d}/{config.epochs} | train loss {train_loss:.4f} acc {train_acc:.4f} | val loss {val_loss:.4f} acc {val_acc:.4f}", flush=True)
        if val_loss < best_loss:
            best_loss, stale = val_loss, 0
            torch.save({"model_state": model.state_dict(), "epoch": epoch + 1, "validation_loss": val_loss}, checkpoint)
        else:
            stale += 1
            if stale >= config.patience: print("Early stopping.", flush=True); break
    duration = time.perf_counter() - started
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state["model_state"])
    return history, duration
