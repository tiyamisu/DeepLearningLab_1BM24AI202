#!/usr/bin/env python3
"""
Deep Learning Lab - Assignment 2
Residual connections, plain vs residual CNNs, augmentation + batch normalisation,
MobileNetV3-Small transfer learning (frozen vs partial fine-tuning), feature maps and Grad-CAM.

Run from inside this folder:
    python main.py                  # full experiment (sizes/epochs come from config.py)
    python main.py --smoke-test     # tiny end-to-end check (writes to outputs_smoke/ + models_smoke/)
    python main.py --epochs 8 --n-train 5000 --transfer-epochs 3     # smaller / faster run
    python main.py --skip-transfer  # only the plain / residual CNNs
"""
import argparse
import importlib
import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):                 # safe printing on Windows consoles
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def _check_dependencies():
    needed = [("numpy", "numpy"), ("matplotlib", "matplotlib"), ("torch", "torch"),
              ("torchvision", "torchvision"), ("PIL", "pillow"), ("sklearn", "scikit-learn")]
    missing = []
    for module, pip_name in needed:
        try:
            importlib.import_module(module)
        except ImportError:
            missing.append(pip_name)
    if missing:
        sys.exit("Missing dependencies: " + ", ".join(missing) +
                 "\nInstall them with:\n  python -m pip install -r requirements.txt")


_check_dependencies()

import numpy as np                                                   # noqa: E402
import torch                                                         # noqa: E402
from PIL import Image                                                # noqa: E402

from config import Config                                            # noqa: E402
from src import dataset as D                                         # noqa: E402
from src import evaluate as E                                        # noqa: E402
from src import gradcam as G                                         # noqa: E402
from src import pretrained_cnn as P                                  # noqa: E402
from src import train as TR                                          # noqa: E402
from src import transforms as TFM                                    # noqa: E402
from src import visualization as V                                   # noqa: E402
from src.plain_cnn import PlainCNN                                   # noqa: E402
from src.residual_cnn import ResidualBlock, ResidualCNN              # noqa: E402

N_PLAIN = "Plain CNN"
N_RES = "Residual CNN"
N_FROZEN = "MobileNetV3-Small frozen feature extraction"
N_FT = "MobileNetV3-Small partial fine-tuning"

# --------------------------------------------------------------------------------------
# Explanations (printed during the run, also in README.md / model_summary.txt)
# --------------------------------------------------------------------------------------
EXPLAIN_SPLITS = """
Training / validation / test data:
  TRAINING   - used to update the weights.
  VALIDATION - never used for weight updates; monitors generalisation each epoch, selects the best
               epoch (checkpoint) and any settings. It is the only data used for model selection.
  TEST       - used ONCE per model at the end for an unbiased estimate; never used for tuning."""

EXPLAIN_AUG_BN = """
Data augmentation:
  Random crops (after padding), horizontal flips and mild colour jitter create new plausible
  versions of every training image each epoch. The network cannot memorise exact pixels, so it
  learns features that survive small shifts/mirroring/lighting changes -> better generalisation
  and less over-fitting. Validation/test images are NEVER augmented (deterministic evaluation).

Batch normalisation (BN):
  For each channel, BN normalises activations over the mini-batch:
      x_hat = (x - mean_batch) / sqrt(var_batch + eps),     y = gamma * x_hat + beta
  (gamma, beta are learned; running averages of mean/var are used in eval mode.)
  It keeps layer inputs in a stable range, which allows larger learning rates, makes training
  less sensitive to initialisation, speeds up convergence and adds a slight regularising noise
  (batch statistics differ from batch to batch)."""

EXPLAIN_RESIDUAL = """
Residual connections:
  A normal block learns H(x) directly. A residual block learns the RESIDUAL F(x) and outputs
      y = F(x) + x          (here followed by ReLU)
  Information: if a block has nothing useful to add, F(x) can go to 0 and the block simply passes x on,
  so adding depth cannot easily make the signal worse (identity is easy to represent).
  Gradients: since dy/dx = dF/dx + 1, the '+1' gives the gradient a direct path back to earlier layers
  through every block; it cannot vanish completely even if dF/dx is small. This makes deeper networks
  easier to optimise.
  Shapes: F(x) and x must have the same shape to be added. When channels or resolution change
  (stride 2) a projection shortcut (1x1 conv + BN) maps x to the new shape; otherwise the identity is used."""

EXPLAIN_TRANSFER = """
Transfer learning with MobileNetV3-Small (ImageNet weights):
  A network pretrained on ImageNet already knows generic visual features (edges, textures, parts).
  Images are resized 32 -> 224 and normalised with ImageNet statistics, as the weights expect.
  Experiment A (frozen): all pretrained layers frozen (kept in eval mode, BN statistics unchanged);
      only the NEW final classification layer (classifier[3], 1024 -> 10) is trained.
  Experiment B (partial fine-tuning): same start, but the last blocks of the backbone are also unfrozen
      and trained with a 10x smaller learning rate (so pretrained features change only gently).
  Which is better is decided ONLY by the measured results below, not assumed."""

EXPLAIN_FEATURES = """
Feature maps: each channel of a convolutional layer's output is a 'feature map' showing where in the image
  that learned filter responds. Early layers (high resolution) respond to simple patterns such as edges,
  colours and textures; deeper layers (lower resolution, more channels) respond to larger, more abstract
  parts and shapes that are useful for the class decision."""

EXPLAIN_GRADCAM = """
Grad-CAM: for the predicted class score y_c, the gradients dy_c/dA of the last conv feature maps A are
  averaged per channel (importance weights alpha_k); the ReLU of the weighted sum of the maps shows the
  image regions that INCREASE that class score. Overlaying it on the image shows what the CNN looked at,
  helping to spot whether it relies on the object or on background cues, especially for wrong predictions."""


# --------------------------------------------------------------------------------------
def banner(title):
    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)


def parse_args():
    p = argparse.ArgumentParser(description="Deep Learning Lab - Assignment 2")
    p.add_argument("--smoke-test", action="store_true", help="tiny end-to-end check (separate output folders)")
    p.add_argument("--skip-transfer", action="store_true", help="skip the MobileNetV3 experiments")
    p.add_argument("--seed", type=int)
    p.add_argument("--epochs", type=int, help="epochs for the plain / residual CNNs")
    p.add_argument("--batch-size", type=int)
    p.add_argument("--n-train", type=int)
    p.add_argument("--n-val", type=int)
    p.add_argument("--n-test", type=int)
    p.add_argument("--transfer-epochs", type=int)
    p.add_argument("--transfer-train", type=int)
    p.add_argument("--transfer-val", type=int)
    return p.parse_args()


def build_config(args):
    cfg = Config.smoke() if args.smoke_test else Config()
    for arg_name, cfg_name in [("seed", "seed"), ("epochs", "epochs"), ("batch_size", "batch_size"),
                               ("n_train", "n_train"), ("n_val", "n_val"), ("n_test", "n_test"),
                               ("transfer_epochs", "transfer_epochs"), ("transfer_train", "transfer_train"),
                               ("transfer_val", "transfer_val")]:
        value = getattr(args, arg_name)
        if value is not None:
            setattr(cfg, cfg_name, value)
    return cfg


# --------------------------------------------------------------------------------------
# architecture / dimension checks (always run; cheap)
# --------------------------------------------------------------------------------------
def run_architecture_checks(cfg):
    banner("ARCHITECTURE CHECKS (forward passes and residual dimension matching)")
    x = torch.randn(4, 3, 32, 32)
    for name, cls in ((N_PLAIN, PlainCNN), (N_RES, ResidualCNN)):
        m = cls(10, cfg.widths, cfg.blocks_per_stage, cfg.dropout).eval()
        with torch.no_grad():
            out = m(x)
        assert tuple(out.shape) == (4, 10), f"{name}: unexpected output {tuple(out.shape)}"
        print(f"  [PASS] {name}: input {tuple(x.shape)} -> output {tuple(out.shape)} (10 CIFAR-10 classes)")

    res = ResidualCNN(10, cfg.widths, cfg.blocks_per_stage, cfg.dropout).eval()
    print("\n  Residual blocks - shapes before the addition F(x) + shortcut(x):")
    with torch.no_grad():
        h = res.stem(x)
        for i, blk in enumerate(res.stages):
            before = tuple(h.shape)
            h = blk(h)                       # raises if F(x) and shortcut shapes differ
            kind = "projection (1x1 conv+BN)" if blk.uses_projection else "identity"
            print(f"    block {i + 1}: {before} -> {tuple(h.shape)}   shortcut = {kind}")
    print("  [PASS] all residual additions have matching dimensions")

    blk = ResidualBlock(16, 16, 1).eval()    # identity maths: F(x)=0  =>  y = ReLU(x)
    with torch.no_grad():
        blk.bn2.weight.zero_()
        blk.bn2.bias.zero_()
        t = torch.randn(2, 16, 8, 8)
        assert torch.allclose(blk(t), torch.relu(t), atol=1e-6)
    print("  [PASS] with F(x)=0 an identity block returns ReLU(x), i.e. y = ReLU(F(x) + x) works as defined")
    proj = ResidualBlock(16, 32, 2).eval()
    with torch.no_grad():
        assert tuple(proj(torch.randn(2, 16, 8, 8)).shape) == (2, 32, 4, 4)
    print("  [PASS] projection block 16->32 channels, stride 2: [2,16,8,8] -> [2,32,4,4]")


# --------------------------------------------------------------------------------------
# experiments
# --------------------------------------------------------------------------------------
def run_cnn_experiment(name, cls, ckpt_name, cfg, splits, mean, std, class_names, device):
    TR.set_seed(cfg.seed)                                    # same seed for both CNNs
    train_tf, eval_tf = TFM.build_cnn_transforms(mean, std, cfg)
    loaders = D.make_loaders(splits, train_tf, eval_tf, cfg.batch_size, cfg.num_workers, cfg.seed)

    def build():
        return cls(10, cfg.widths, cfg.blocks_per_stage, cfg.dropout)

    model = build().to(device)
    n_conv = 1 + 2 * len(cfg.widths) * cfg.blocks_per_stage
    desc = (f"{n_conv} conv layers (3x3) with BatchNorm+ReLU, widths {cfg.widths}, stride-2 down-sampling, "
            f"global average pooling, FC(128)+Dropout({cfg.dropout})+FC(10); "
            + ("NO skip connections" if cls is PlainCNN else "identity/projection skip connections"))
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    res = TR.train_and_evaluate(name, desc, model, optimizer, scheduler, loaders, cfg.epochs, device, class_names)

    path = cfg.model_dir / ckpt_name
    TR.save_checkpoint(path, model, class_names, {"mean": mean, "std": std, "best_epoch": res["best_epoch"],
                                                  "seed": cfg.seed})
    xb, _ = next(iter(loaders["val"]))
    ok = TR.verify_checkpoint(path, build, model, xb[:8], device)
    res["notes"].append(f"Checkpoint {ckpt_name} saved; reload reproduces outputs: {ok}")
    print(f"  [saved] {path} (reload check: {ok})")
    return res, model


def run_transfer_experiment(mode, name, ckpt_name, cfg, data_t, tfs, class_names, device):
    TR.set_seed(cfg.seed)                                    # identical head initialisation for A and B
    train_tf, eval_tf = tfs
    loaders = D.make_loaders(data_t, train_tf, eval_tf, cfg.transfer_batch_size, cfg.num_workers, cfg.seed,
                             eval_batch_size=cfg.transfer_batch_size * 2)
    model = P.build_transfer_model(mode, cfg.unfreeze_last_n, 10).to(device)

    # ---- verify which layers are trainable ----
    n_feat = len(model.features)
    expected = {"classifier.3"}
    if mode == "finetune":
        expected |= {f"features.{i}" for i in range(n_feat - cfg.unfreeze_last_n, n_feat)}
    got = P.trainable_prefixes(model)
    assert got == expected, f"unexpected trainable units: {sorted(got)} (expected {sorted(expected)})"
    layout = P.describe_trainable(model)
    print(f"\n  Trainable layout ({mode}):\n{layout}")
    assert model.classifier[3].out_features == 10

    head = list(model.classifier[3].parameters())
    head_ids = {id(p) for p in head}
    backbone = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
    groups = [{"params": head, "lr": cfg.head_lr}]
    if backbone:
        groups.append({"params": backbone, "lr": cfg.backbone_lr})
    optimizer = torch.optim.AdamW(groups, weight_decay=cfg.transfer_weight_decay)

    before = P.snapshot_state(model)
    desc = ("Pretrained ImageNet MobileNetV3-Small; frozen backbone, only the new final layer "
            "(1024->10) is trained" if mode == "frozen" else
            f"Pretrained ImageNet MobileNetV3-Small; last {cfg.unfreeze_last_n} feature blocks + new final "
            f"layer trained (backbone lr {cfg.backbone_lr}, head lr {cfg.head_lr})")
    res = TR.train_and_evaluate(name, desc, model, optimizer, None, loaders, cfg.transfer_epochs, device,
                                class_names, set_train_mode=P.make_train_mode_fn(model))

    frozen_ok, n_frozen, changed = P.check_frozen_unchanged(before, model)
    assert frozen_ok, "a frozen tensor changed during training!"
    assert changed, "no trainable tensor changed - training did nothing?"
    res["notes"].append(f"Frozen-parameter check: {n_frozen} frozen tensors (weights + BN buffers) are "
                        f"bit-identical after training: {frozen_ok}; trainable tensors changed: {changed}")
    res["notes"].append("Trainable layout:\n" + layout)
    print(f"  [PASS] {n_frozen} frozen tensors unchanged after training; trainable tensors did change")

    path = cfg.model_dir / ckpt_name
    TR.save_checkpoint(path, model, class_names, {"best_epoch": res["best_epoch"], "seed": cfg.seed,
                                                  "mode": mode})
    xb, _ = next(iter(loaders["val"]))
    ok = TR.verify_checkpoint(path, lambda: P.build_mobilenet_architecture(10), model, xb[:4], device)
    res["notes"].append(f"Checkpoint {ckpt_name} saved; reload reproduces outputs: {ok}")
    print(f"  [saved] {path} (reload check: {ok})")
    return res, model


def feature_map_layers(model):
    """Layers shown in feature_maps.png: stem, first / middle / last residual block."""
    n = len(model.stages)
    picks = sorted({0, n // 2, n - 1})
    layers = [("stem conv+BN+ReLU", model.stem)]
    layers += [(f"residual block {i + 1}", model.stages[i]) for i in picks]
    return layers


# --------------------------------------------------------------------------------------
def main():
    args = parse_args()
    cfg = build_config(args)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    cfg.model_dir.mkdir(parents=True, exist_ok=True)
    out = cfg.output_dir
    checks = []                                              # smoke-test checklist (appended on success)

    if cfg.smoke_test:
        print("*** SMOKE TEST: tiny subsets and 1 epoch. Results are NOT the assignment results. ***")
    TR.set_seed(cfg.seed)
    device = TR.get_device()
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else " (CPU)"))
    print(f"PyTorch {torch.__version__}; seed {cfg.seed}; outputs -> {out}")

    # ============================== MODULE 1: dataset ==============================
    banner("MODULE 1: DATASET PREPARATION (CIFAR-10, reproducible non-overlapping subsets)")
    raw = D.load_cifar10_raw(cfg.data_dir)
    class_names = raw["classes"]
    print(f"  CIFAR-10 loaded from {cfg.data_dir} (outside the Git repository); classes: {class_names}")
    splits, shared = D.make_splits(raw, cfg)
    D.print_split_info(splits, class_names, shared)
    sizes = {"cnn": f"{cfg.n_train}/{cfg.n_val}/{cfg.n_test}",
             "transfer": f"{cfg.transfer_train}/{cfg.transfer_val}/{cfg.n_test}"}
    mean, std = D.compute_mean_std(splits["train"][0])
    print(f"\n  Normalisation (training-subset statistics) mean={[round(v, 4) for v in mean]} "
          f"std={[round(v, 4) for v in std]}")
    V.plot_sample_images(splits["train"][0], splits["train"][1], class_names, out / "sample_images.png")
    print(EXPLAIN_SPLITS)
    checks.append("dataset loading and exact subset sizes")

    # ============================== MODULE 2: augmentation + BN ==============================
    banner("MODULE 2: DATA AUGMENTATION AND BATCH NORMALISATION")
    train_tf, eval_tf = TFM.build_cnn_transforms(mean, std, cfg)
    print("  Train transform:", [type(t).__name__ for t in train_tf.transforms])
    print("  Eval/test transform (deterministic):", [type(t).__name__ for t in eval_tf.transforms])
    a = train_tf(Image.fromarray(splits["train"][0][0]))
    b = eval_tf(Image.fromarray(splits["train"][0][0]))
    c = eval_tf(Image.fromarray(splits["train"][0][0]))
    assert tuple(a.shape) == (3, 32, 32) and torch.equal(b, c), "eval transform must be deterministic"
    print(f"  [PASS] augmented tensor shape {tuple(a.shape)}; eval transform gives identical output twice")
    V.plot_augmentation_examples(splits["train"][0], splits["train"][1], class_names, train_tf, mean, std,
                                 out / "augmentation_examples.png")
    print(EXPLAIN_AUG_BN)
    checks.append("augmentation (train random, eval deterministic) + figure")

    run_architecture_checks(cfg)
    print(EXPLAIN_RESIDUAL)
    checks.append("plain & residual forward pass, residual dimension matching")

    results, models = {}, {}

    # ============================== MODULES 3-5: plain vs residual ==============================
    banner("MODULE 3: PLAIN CNN")
    results[N_PLAIN], models[N_PLAIN] = run_cnn_experiment(N_PLAIN, PlainCNN, "plain_cnn.pth", cfg, splits,
                                                           mean, std, class_names, device)
    V.plot_training_curves(results[N_PLAIN]["history"], f"{N_PLAIN} - training and validation", out / "plain_cnn_training.png")
    V.plot_confusion_matrix(results[N_PLAIN]["test"]["confusion_matrix"], class_names,
                            "Plain CNN - confusion matrix (test subset)", out / "confusion_matrix_plain.png")
    print("\n  Classification report (test subset):\n" + results[N_PLAIN]["test"]["report"])

    banner("MODULE 4: RESIDUAL CNN (same split, same training settings)")
    results[N_RES], models[N_RES] = run_cnn_experiment(N_RES, ResidualCNN, "residual_cnn.pth", cfg, splits,
                                                       mean, std, class_names, device)
    V.plot_training_curves(results[N_RES]["history"], f"{N_RES} - training and validation", out / "residual_cnn_training.png")
    V.plot_confusion_matrix(results[N_RES]["test"]["confusion_matrix"], class_names,
                            "Residual CNN - confusion matrix (test subset)", out / "confusion_matrix_residual.png")
    print("\n  Classification report (test subset):\n" + results[N_RES]["test"]["report"])
    checks.append("plain and residual CNN training, evaluation, checkpoints")

    banner("MODULE 5: PLAIN CNN vs RESIDUAL CNN")
    V.plot_model_comparison(results, out / "model_comparison.png")
    for line in E.build_observations(results, pairs=[(N_PLAIN, N_RES)]):
        print("  " + line)

    # ============================== MODULE 6: transfer learning ==============================
    transfer_models = {}
    if not args.skip_transfer:
        banner("MODULE 6: PRETRAINED MobileNetV3-Small - FROZEN vs PARTIAL FINE-TUNING")
        print(EXPLAIN_TRANSFER)
        data_t = D.make_transfer_subsets(splits, cfg)
        print(f"\n  Transfer subsets (train/val/test): {sizes['transfer']} images, input {cfg.image_size}x{cfg.image_size}, "
              "ImageNet normalisation (identical for A and B)")
        tfs = TFM.build_transfer_transforms(cfg)
        for mode, name, ckpt in (("frozen", N_FROZEN, "frozen_mobilenet.pth"),
                                 ("finetune", N_FT, "finetuned_mobilenet.pth")):
            banner(f"EXPERIMENT {'A' if mode == 'frozen' else 'B'}: {name}")
            try:
                results[name], transfer_models[mode] = run_transfer_experiment(
                    mode, name, ckpt, cfg, data_t, tfs, class_names, device)
            except P.PretrainedWeightsError as exc:
                print(f"\n  PRETRAINED WEIGHTS UNAVAILABLE: {exc}")
                results[name] = {"name": name, "status": "failed", "error": str(exc), "notes": []}
        if all(results.get(n, {}).get("status") == "ok" for n in (N_FROZEN, N_FT)):
            V.plot_pretrained_comparison(results, out / "pretrained_comparison.png")
            for line in E.build_observations(results, pairs=[(N_FROZEN, N_FT)]):
                print("  " + line)
            checks.append("MobileNet classifier replacement, frozen vs partially unfrozen parameters, "
                          "both experiments trained and evaluated")
        else:
            print("  pretrained_comparison.png NOT generated because at least one transfer experiment did not run.")
    else:
        for n in (N_FROZEN, N_FT):
            results[n] = {"name": n, "status": "failed", "error": "skipped with --skip-transfer", "notes": []}

    # ============================== MODULE 7: feature maps ==============================
    banner("MODULE 7: FEATURE MAP VISUALISATION (Residual CNN)")
    res_model = models[N_RES].eval()
    test_x, test_y = splits["test"]
    t = results[N_RES]["test"]
    ok_idx = np.where(t["y_true"] == t["y_pred"])[0]
    idx = int(ok_idx[0]) if len(ok_idx) else 0                # first correctly classified test image
    x = eval_tf(Image.fromarray(test_x[idx])).unsqueeze(0).to(device)
    shapes = V.plot_feature_maps(res_model, feature_map_layers(res_model), x, test_x[idx],
                                 class_names[int(test_y[idx])], class_names, out / "feature_maps.png")
    for k, v in shapes.items():
        print(f"  {k:<22} activation shape (C,H,W) = {v}")
    print(EXPLAIN_FEATURES)
    checks.append("feature map extraction")

    # ============================== MODULE 8: Grad-CAM ==============================
    banner("MODULE 8: GRAD-CAM")
    examples = G.select_examples(t["y_true"], t["y_pred"], cfg.seed)
    cams = [(N_RES, res_model, G.GradCAM(res_model, res_model.stages[-1]), eval_tf)]
    if "finetune" in transfer_models:
        mob = transfer_models["finetune"]
        cams.append(("MobileNetV3 fine-tuned", mob, G.GradCAM(mob, mob.features[-1]), tfs[1]))
    rows = []
    try:
        for i in examples:
            row = {"image": test_x[i], "true": int(test_y[i]), "models": []}
            for title, model, cam_obj, tf in cams:
                xi = tf(Image.fromarray(test_x[i])).unsqueeze(0).to(device)
                cam, pred, prob = cam_obj(xi)
                assert cam.min() >= 0 and cam.max() <= 1.0 + 1e-6
                row["models"].append({"title": title, "cam": cam, "pred": pred, "prob": prob})
            rows.append(row)
    finally:
        for _, _, cam_obj, _ in cams:
            cam_obj.remove()
    G.make_gradcam_figure(rows, class_names, out / "gradcam_explanations.png")
    print(f"  Grad-CAM generated for {len(rows)} test images ({len(cams)} model(s)); "
          f"correct/incorrect examples chosen by the Residual CNN's predictions.")
    print(EXPLAIN_GRADCAM)
    checks.append("Grad-CAM generation")

    # ============================== MODULE 9: reports ==============================
    banner("MODULE 9: FINAL REPORTS")
    E.write_metrics_txt(out / "metrics.txt", cfg, sizes, results, [])
    theory = "\n".join([EXPLAIN_RESIDUAL, EXPLAIN_AUG_BN, EXPLAIN_TRANSFER])
    E.write_model_summary(out / "model_summary.txt", results, theory)
    payload = {"meta": {"seed": cfg.seed, "cnn_subsets_train_val_test": sizes["cnn"],
                        "transfer_subsets_train_val_test": sizes["transfer"], "device": str(device),
                        "smoke_test": cfg.smoke_test},
               "experiments": {n: ({"history": r["history"], "best_epoch": r["best_epoch"],
                                    "best_val_acc": r["best_val_acc"], "train_time_s": r["train_time_s"]}
                                   if r["status"] == "ok" else {"status": r["status"], "error": r["error"]})
                               for n, r in results.items()}}
    (out / "training_history.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"  [saved] {out / 'metrics.txt'}, model_summary.txt, training_history.json")
    if not cfg.smoke_test:
        updated = E.update_readme_results(ROOT / "README.md", E.results_markdown(results, sizes))
        print(f"  README results table {'updated' if updated else 'NOT updated (markers not found)'}")

    # ---- final verification of generated files ----
    expected = ["sample_images.png", "augmentation_examples.png", "plain_cnn_training.png",
                "residual_cnn_training.png", "model_comparison.png", "confusion_matrix_plain.png",
                "confusion_matrix_residual.png", "feature_maps.png", "gradcam_explanations.png",
                "metrics.txt", "training_history.json", "model_summary.txt"]
    expected_models = ["plain_cnn.pth", "residual_cnn.pth"]
    if all(results[n]["status"] == "ok" for n in (N_FROZEN, N_FT)):
        expected.append("pretrained_comparison.png")
        expected_models += ["frozen_mobilenet.pth", "finetuned_mobilenet.pth"]
    problems = [str(out / f) for f in expected if not (out / f).exists() or (out / f).stat().st_size == 0]
    problems += [str(cfg.model_dir / f) for f in expected_models
                 if not (cfg.model_dir / f).exists() or (cfg.model_dir / f).stat().st_size == 0]
    print("\n  Output verification:", "all expected files exist and are non-empty" if not problems
          else "MISSING/EMPTY -> " + ", ".join(problems))
    failed = [n for n, r in results.items() if r["status"] != "ok"]
    if failed:
        print("  Experiments NOT run:", failed)
    if cfg.smoke_test:
        banner("SMOKE TEST CHECKLIST (each line was exercised in this run)")
        for item in checks:
            print("  [OK]", item)
    banner("DONE")


if __name__ == "__main__":
    main()
