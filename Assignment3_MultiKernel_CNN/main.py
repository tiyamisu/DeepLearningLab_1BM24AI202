"""End-to-end AG News mean-pooling and multi-kernel CNN experiments."""
import argparse
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))

import numpy as np
import torch
from config import Config
from src.dataset import load_ag_news, LABELS
from src.baseline import MeanPooledBaseline
from src.multikernel_cnn import MultiKernelCNN
from src.extended_cnn import ExtendedCNN
from src.train import MixedNoiseDataset, train_model, seed_everything
from src.evaluate import evaluate, make_dataset
from src.augmentation import corrupt_text
from src.visualization import dataset_plots, training_curves, evaluation_plots


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--noise-probability", type=float, default=0.12)
    parser.add_argument("--noise-fraction", type=float, default=0.5)
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--smoke-test", action="store_true", help="Run a small one-epoch pipeline in isolated smoke folders")
    return parser.parse_args()


def update_readme(results):
    readme = ROOT / "README.md"
    content = readme.read_text(encoding="utf-8")
    rows = []
    for name, result in results.items():
        clean, noisy = result["clean"], result["noisy"]
        seconds = result.get("duration_seconds")
        duration = f"{seconds:.1f}" if seconds is not None else "not recorded"
        rows.append(f"| {name} | {clean['accuracy']:.4f} | {noisy['accuracy']:.4f} | {clean['macro_precision']:.4f} | {clean['macro_recall']:.4f} | {clean['macro_f1']:.4f} | {result['parameters']:,} | {duration} |")
    table = "\n".join(rows)
    start, end = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
    section = f"{start}\n\n| Experiment | Clean accuracy | Noisy accuracy | Macro precision (clean) | Macro recall (clean) | Macro F1 (clean) | Trainable parameters | Training seconds |\n|---|---:|---:|---:|---:|---:|---:|---:|\n{table}\n\nThese values are generated from actual saved-checkpoint predictions by `main.py`. Robustness gap is clean accuracy minus noisy accuracy. See `outputs/metrics.json` for full per-class reports and the confusion matrices.\n\n{end}"
    if start in content and end in content:
        left = content.index(start); right = content.index(end) + len(end)
        content = content[:left] + section + content[right:]
        readme.write_text(content, encoding="utf-8")


def main():
    args = arguments()
    if args.epochs < 1 or args.batch_size < 1 or args.max_length < 1:
        raise SystemExit("epochs, batch size and maximum length must be positive integers")
    if not 0 <= args.noise_probability <= 1 or not 0 <= args.noise_fraction <= 1:
        raise SystemExit("noise probability and noise fraction must be between 0 and 1")
    config = Config(epochs=1 if args.smoke_test else args.epochs,
                    batch_size=min(args.batch_size, 32) if args.smoke_test else args.batch_size,
                    max_length=min(args.max_length, 48) if args.smoke_test else args.max_length,
                    noise_probability=args.noise_probability, noise_fraction=args.noise_fraction)
    seed_everything(config.seed)
    device = torch.device("cuda" if config.device == "auto" and torch.cuda.is_available() else "cpu" if config.device == "auto" else config.device)
    print(f"Device: {device}; seed={config.seed}", flush=True)
    splits, vocab, raw = load_ag_news(config.seed, config.validation_fraction, config.max_vocab, config.min_frequency, config.max_length)
    data_key = "smoke" if args.smoke_test else ""
    if args.smoke_test:
        # Fixed, label-stratified-size excerpts keep the smoke path quick while using only official data.
        def limit(texts, labels, limit):
            per_class = max(1, limit // len(LABELS))
            chosen = []
            for class_id in range(len(LABELS)):
                chosen.extend(i for i, label in enumerate(labels) if label == class_id and
                              sum(labels[j] == class_id for j in chosen) < per_class)
            return [texts[i] for i in chosen], [labels[i] for i in chosen]
        tr_text, tr_label = limit(raw["train_texts"], raw["train_labels"], 1200)
        va_text, va_label = limit(raw["validation_texts"], raw["validation_labels"], 400)
        te_text, te_label = limit(raw["test_texts"], raw["test_labels"], 400)
        raw.update(train_texts=tr_text, train_labels=tr_label, validation_texts=va_text, validation_labels=va_label, test_texts=te_text, test_labels=te_label)
        from src.dataset import NewsDataset
        splits = {"train": NewsDataset(tr_text, tr_label, vocab, config.max_length),
                  "validation": NewsDataset(va_text, va_label, vocab, config.max_length),
                  "test": NewsDataset(te_text, te_label, vocab, config.max_length)}
    out = ROOT / ("outputs_smoke" if data_key else "outputs")
    models_dir = ROOT / ("models_smoke" if data_key else "models")
    out.mkdir(parents=True, exist_ok=True); models_dir.mkdir(parents=True, exist_ok=True)
    dataset_plots(raw["train_labels"], raw["train_texts"], out)
    from collections import Counter
    summary = [f"Official AG News: train={len(raw['train_texts'])}, validation={len(raw['validation_texts'])}, test={len(raw['test_texts'])}",
               f"Vocabulary size (training text only): {len(vocab)}", "Train class distribution:"]
    summary.extend(f"  {LABELS[i]}: {Counter(raw['train_labels'])[i]}" for i in range(4))
    summary += ["", "Example training articles:"]
    summary.extend(f"  [{LABELS[label]}] {text[:300]}" for text, label in list(zip(raw["train_texts"], raw["train_labels"]))[:5])
    (out / "dataset_summary.txt").write_text("\n".join(summary), encoding="utf-8")
    definitions = {
        "Mean-Pooled Baseline": lambda: MeanPooledBaseline(len(vocab), config.embedding_dim, config.dropout),
        "Multi-Kernel CNN": lambda: MultiKernelCNN(len(vocab), config.embedding_dim, config.filters, config.kernels, config.dropout),
        "Extended CNN (noise augmentation)": lambda: ExtendedCNN(len(vocab), config.embedding_dim, config.filters, config.kernels, config.dropout),
    }
    histories, results = {}, {}
    previous_metrics_path = out / "metrics.json"
    previous_metrics = json.loads(previous_metrics_path.read_text(encoding="utf-8")) if args.evaluate_only and previous_metrics_path.exists() else {}
    previous_history_path = out / "training_history.json"
    if args.evaluate_only and previous_history_path.exists():
        histories = json.loads(previous_history_path.read_text(encoding="utf-8"))
    clean_test = make_dataset(raw["test_texts"], raw["test_labels"], vocab, config.max_length)
    rng = random.Random(config.seed + 500)
    noisy_texts = [corrupt_text(text, rng, config.noise_probability) for text in raw["test_texts"]]
    noisy_test = make_dataset(noisy_texts, raw["test_labels"], vocab, config.max_length)
    for index, (name, factory) in enumerate(definitions.items()):
        model = factory()
        checkpoint = models_dir / f"model_{index + 1}.pt"
        duration = 0.0
        if not args.evaluate_only:
            if index == 2:
                train_data = MixedNoiseDataset(raw["train_texts"], raw["train_labels"], vocab, config.max_length,
                                               config.noise_fraction, config.noise_probability, config.seed)
            else:
                train_data = splits["train"]
            histories[name], duration = train_model(model, train_data, splits["validation"], config, device, checkpoint,
                                                    train_data if index == 2 else None)
        else:
            if not checkpoint.exists(): raise FileNotFoundError(f"Missing checkpoint {checkpoint}; run python main.py first.")
            model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)["model_state"])
            duration = previous_metrics.get(name, {}).get("duration_seconds") or None
        model.to(device)
        # Reloaded best checkpoint predictions are evaluated on matched examples.
        clean_metrics = evaluate(model, clean_test, device)
        noisy_metrics = evaluate(model, noisy_test, device)
        params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        results[name] = {"clean": clean_metrics, "noisy": noisy_metrics,
                         "robustness_gap": clean_metrics["accuracy"] - noisy_metrics["accuracy"],
                         "parameters": params, "duration_seconds": duration}
        print(f"{name}: clean={clean_metrics['accuracy']:.4f}, noisy={noisy_metrics['accuracy']:.4f}, gap={results[name]['robustness_gap']:.4f}", flush=True)
    if not args.evaluate_only: training_curves(histories, out)
    evaluation_plots(results, {k: v["duration_seconds"] for k, v in results.items()}, out)
    serializable = {name: {**{k: v for k, v in item.items() if k not in ("clean", "noisy")},
                           "clean": {k: v for k, v in item["clean"].items() if k not in ("y_true", "y_pred")},
                           "noisy": {k: v for k, v in item["noisy"].items() if k not in ("y_true", "y_pred")}}
                    for name, item in results.items()}
    (out / "metrics.json").write_text(json.dumps(serializable, indent=2), encoding="utf-8")
    if not args.evaluate_only:
        (out / "training_history.json").write_text(json.dumps(histories, indent=2), encoding="utf-8")
    with (out / "metrics.txt").open("w", encoding="utf-8") as handle:
        for name, item in results.items():
            duration = f"{item['duration_seconds']:.1f}s" if item["duration_seconds"] is not None else "not recorded"
            handle.write(f"{name}\nTrainable parameters: {item['parameters']} | duration: {duration} | robustness gap: {item['robustness_gap']:.4f}\n")
            handle.write(f"Clean accuracy {item['clean']['accuracy']:.4f}; noisy accuracy {item['noisy']['accuracy']:.4f}\nMacro precision/recall/F1: {item['clean']['macro_precision']:.4f}/{item['clean']['macro_recall']:.4f}/{item['clean']['macro_f1']:.4f}\nPer-class clean report:\n{item['clean']['report']}\nNoisy report:\n{item['noisy']['report']}\n\n")
    summaries = []
    for name, item in results.items():
        summaries.append(f"{name}: {item['parameters']:,} trainable parameters; best checkpoint: {models_dir / f'model_{list(definitions).index(name) + 1}.pt'}; training duration seconds: {item['duration_seconds'] if item['duration_seconds'] is not None else 'not recorded'}")
    (out / "model_summary.txt").write_text("\n".join(summaries) + "\n", encoding="utf-8")
    if not args.smoke_test: update_readme(results)
    print(f"Artifacts written under {out}", flush=True)


if __name__ == "__main__": main()
