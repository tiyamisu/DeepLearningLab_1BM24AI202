"""
Central configuration for Assignment 2.

Every size / epoch / batch-size / learning-rate used by main.py lives here, so the
experiment can be made smaller or larger WITHOUT touching any other file.
You can also override the most common values from the command line, e.g.
    python main.py --epochs 8 --n-train 5000
"""
import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent

CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]      # official CIFAR-10 order

# ImageNet statistics required by torchvision's pretrained MobileNetV3-Small weights
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _default_data_dir():
    """Dataset cache lives OUTSIDE the Git repository (override with CIFAR10_DATA_DIR)."""
    return Path(os.environ.get("CIFAR10_DATA_DIR", Path.home() / ".cache" / "dl_lab_cifar10"))


@dataclass
class Config:
    # ---- reproducibility -------------------------------------------------------------
    seed: int = 42

    # ---- dataset subset sizes (Modules 1-5) ------------------------------------------
    n_train: int = 10_000          # taken from the official CIFAR-10 train split
    n_val: int = 2_000             # disjoint slice of the official train split
    n_test: int = 2_000            # sampled from the official test split

    # ---- plain / residual CNN training (Modules 3-5) ---------------------------------
    batch_size: int = 64
    epochs: int = 12
    lr: float = 1e-3
    weight_decay: float = 5e-4
    widths: tuple = (16, 32, 64)   # channels of the three stages (small -> CPU friendly)
    blocks_per_stage: int = 2      # 2 blocks x 2 convs x 3 stages (+ stem) = 13 conv layers
    dropout: float = 0.3

    # ---- augmentation (Module 2) -----------------------------------------------------
    crop_padding: int = 4
    use_color_jitter: bool = True
    color_jitter: float = 0.1      # mild: brightness / contrast / saturation +-10 %
    num_workers: int = 0           # 0 is the safest choice on Windows

    # ---- transfer learning with MobileNetV3-Small (Module 6) -------------------------
    transfer_train: int = 3_000    # first N images of the training subset
    transfer_val: int = 1_000      # first N images of the validation subset
    # (the transfer experiments are evaluated on the SAME test subset as the CNNs)
    transfer_epochs: int = 5
    transfer_batch_size: int = 32
    head_lr: float = 1e-3          # new classification layer
    backbone_lr: float = 1e-4      # unfrozen backbone blocks (10x smaller)
    transfer_weight_decay: float = 1e-4
    unfreeze_last_n: int = 3       # partial fine-tuning: last N entries of model.features
    image_size: int = 224          # input resolution expected by the pretrained model

    # ---- paths -----------------------------------------------------------------------
    data_dir: Path = field(default_factory=_default_data_dir)
    output_dir: Path = ROOT / "outputs"
    model_dir: Path = ROOT / "models"
    smoke_test: bool = False

    @classmethod
    def smoke(cls):
        """Tiny configuration that exercises the whole pipeline in a few minutes."""
        return cls(n_train=200, n_val=100, n_test=100, batch_size=32, epochs=1,
                   transfer_train=64, transfer_val=32, transfer_epochs=1, transfer_batch_size=16,
                   output_dir=ROOT / "outputs_smoke", model_dir=ROOT / "models_smoke",
                   smoke_test=True)
