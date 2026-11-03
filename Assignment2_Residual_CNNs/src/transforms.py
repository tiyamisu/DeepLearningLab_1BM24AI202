"""Image transforms. Training = random augmentation; validation/test = deterministic only."""
import numpy as np
from torchvision import transforms as T

from config import IMAGENET_MEAN, IMAGENET_STD


def build_cnn_transforms(mean, std, cfg):
    """32x32 transforms for the plain / residual CNNs."""
    train_steps = [T.RandomCrop(32, padding=cfg.crop_padding),    # shift: random 32x32 crop of the padded image
                   T.RandomHorizontalFlip(p=0.5)]                 # mirror image
    if cfg.use_color_jitter:                                      # optional, mild
        j = cfg.color_jitter
        train_steps.append(T.ColorJitter(brightness=j, contrast=j, saturation=j))
    train_steps += [T.ToTensor(), T.Normalize(mean, std)]
    train_tf = T.Compose(train_steps)
    eval_tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])   # NO randomness
    return train_tf, eval_tf


def build_transfer_transforms(cfg):
    """
    224x224 + ImageNet normalisation for MobileNetV3-Small. The SAME pipeline is used for
    frozen feature extraction and partial fine-tuning (only a horizontal flip is random).
    """
    size = (cfg.image_size, cfg.image_size)
    train_tf = T.Compose([T.Resize(size), T.RandomHorizontalFlip(p=0.5),
                          T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    eval_tf = T.Compose([T.Resize(size), T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    return train_tf, eval_tf


def denormalize(tensor, mean, std):
    """Normalised CHW tensor -> HWC float image in [0,1] for plotting."""
    img = tensor.detach().cpu().numpy().transpose(1, 2, 0)
    return np.clip(img * np.asarray(std) + np.asarray(mean), 0.0, 1.0)
