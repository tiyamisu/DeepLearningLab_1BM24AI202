"""
Pretrained MobileNetV3-Small (torchvision, ImageNet weights) for CIFAR-10 transfer learning.

  mode "frozen"   : everything frozen except the NEW final classification layer (classifier[3])
  mode "finetune" : same, plus the last N entries of model.features are unfrozen
Frozen parts are kept in eval() mode during training so their BatchNorm running statistics
are not changed either (otherwise "frozen" layers would still be modified).
"""
import torch.nn as nn


class PretrainedWeightsError(RuntimeError):
    """Raised when the pretrained ImageNet weights cannot be obtained."""


def load_pretrained_mobilenet():
    try:
        from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
    except ImportError as exc:
        raise PretrainedWeightsError("torchvision >= 0.13 is required "
                                     "(python -m pip install -U torchvision).") from exc
    try:
        return mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    except Exception as exc:       # typically: no internet / blocked download
        raise PretrainedWeightsError(
            "Could not obtain the pretrained MobileNetV3-Small ImageNet weights "
            f"({type(exc).__name__}: {exc}). Check your internet connection and retry. "
            "No randomly initialised model is substituted.") from exc


def build_mobilenet_architecture(num_classes=10):
    """Same architecture with a 10-class head but NO pretrained weights (for checkpoint reloading)."""
    from torchvision.models import mobilenet_v3_small
    model = mobilenet_v3_small(weights=None)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    return model


def build_transfer_model(mode, unfreeze_last_n, num_classes=10):
    if mode not in ("frozen", "finetune"):
        raise ValueError("mode must be 'frozen' or 'finetune'")
    model = load_pretrained_mobilenet()
    n_blocks = len(model.features)
    if not (1 <= unfreeze_last_n < n_blocks):
        raise ValueError(f"unfreeze_last_n must be in [1, {n_blocks - 1}]")
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)   # new head
    for p in model.parameters():                       # 1) freeze everything
        p.requires_grad = False
    for p in model.classifier[3].parameters():         # 2) the new head is always trainable
        p.requires_grad = True
    if mode == "finetune":                             # 3) unfreeze the last backbone block(s)
        for idx in range(n_blocks - unfreeze_last_n, n_blocks):
            for p in model.features[idx].parameters():
                p.requires_grad = True
    return model


def trainable_prefixes(model):
    """Top-level units that contain trainable parameters, e.g. {'features.12', 'classifier.3'}."""
    return {".".join(name.split(".")[:2]) for name, p in model.named_parameters() if p.requires_grad}


def describe_trainable(model):
    """Text table: for every top-level unit, TRAINABLE/FROZEN and its parameter count."""
    units = {}
    for name, p in model.named_parameters():
        key = ".".join(name.split(".")[:2])
        n, trainable = units.get(key, (0, p.requires_grad))
        units[key] = (n + p.numel(), trainable and p.requires_grad)
    lines = [f"    {k:<14}{'TRAINABLE' if t else 'frozen':<11}{n:>10,} params" for k, (n, t) in units.items()]
    return "\n".join(lines)


def make_train_mode_fn(model):
    """Returns f(model) that puts ONLY the trainable units (+ the head's Dropout) in train() mode."""
    modules = dict(model.named_modules())
    active = [modules[p] for p in sorted(trainable_prefixes(model))] + [model.classifier[2]]

    def set_mode(m):
        m.eval()
        for mod in active:
            mod.train()
    return set_mode


def snapshot_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def check_frozen_unchanged(before, model):
    """After training: every tensor (weights AND BN buffers) outside the trainable units must be
    bit-identical to the snapshot, and at least one trainable tensor must have changed."""
    import torch
    prefixes = tuple(p + "." for p in trainable_prefixes(model))
    after = model.state_dict()
    frozen_ok, n_frozen, trainable_changed = True, 0, False
    for key, old in before.items():
        new = after[key].detach().cpu()
        if key.startswith(prefixes):
            if not torch.equal(old, new):
                trainable_changed = True
        else:
            n_frozen += 1
            frozen_ok = frozen_ok and torch.equal(old, new)
    return frozen_ok, n_frozen, trainable_changed
