"""
Grad-CAM (Selvaraju et al.) implemented with a forward hook and a backward hook.

  1. forward hook  -> activations A^k of the target conv layer
  2. backward hook -> gradients dy_c / dA^k of the class score y_c
  3. alpha_k = global-average-pool of the gradients over (H, W)
  4. cam     = ReLU( sum_k alpha_k * A^k )
  5. normalise to [0,1] and resize to the input resolution, then overlay on the image
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self.gradients = None
        self._handles = [target_layer.register_forward_hook(self._forward_hook),
                         target_layer.register_full_backward_hook(self._backward_hook)]

    def _forward_hook(self, module, inputs, output):
        self.activations = output.detach()

    def _backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def remove(self):
        for h in self._handles:
            h.remove()

    def __call__(self, x, class_idx=None):
        """x: [1,3,H,W]. Returns (cam [H,W] in [0,1], class used, softmax prob of that class)."""
        self.model.eval()
        self.model.zero_grad()
        # The input must require grad so a graph exists even when the backbone is frozen.
        x = x.clone().requires_grad_(True)
        with torch.enable_grad():
            logits = self.model(x)
            if class_idx is None:
                class_idx = int(logits.argmax(dim=1).item())      # explain the PREDICTED class
            prob = float(torch.softmax(logits.detach(), dim=1)[0, class_idx])
            logits[0, class_idx].backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)            # alpha_k  [1,K,1,1]
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))  # [1,1,h,w]
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        self.model.zero_grad()
        return cam.cpu().numpy(), class_idx, prob


def overlay_heatmap(image_uint8, cam, alpha=0.45):
    """Returns (image resized to the CAM size, jet-coloured overlay) as float arrays in [0,1]."""
    h, w = cam.shape
    base = np.asarray(Image.fromarray(image_uint8).resize((w, h), Image.Resampling.BICUBIC),
                      dtype=np.float32) / 255.0
    heat = matplotlib.colormaps["jet"](cam)[..., :3]
    return base, np.clip((1 - alpha) * base + alpha * heat, 0.0, 1.0)


def select_examples(y_true, y_pred, seed, n_correct=3, n_wrong=3):
    """Seeded choice of correctly and incorrectly classified test images."""
    rng = np.random.default_rng(seed)
    correct = rng.permutation(np.where(y_true == y_pred)[0])[:n_correct]
    wrong = rng.permutation(np.where(y_true != y_pred)[0])[:n_wrong]
    return [int(i) for i in correct] + [int(i) for i in wrong]


def make_gradcam_figure(rows, class_names, path):
    """
    rows: list of dicts {"image": uint8 HWC, "true": int,
                         "models": [{"title": str, "cam": ndarray, "pred": int, "prob": float}, ...]}
    Columns: original image | (heatmap, overlay) for every model.
    """
    n_models = len(rows[0]["models"])
    ncols = 1 + 2 * n_models
    fig, axes = plt.subplots(len(rows), ncols, figsize=(2.4 * ncols, 2.6 * len(rows)), squeeze=False)
    for r, row in enumerate(rows):
        axes[r, 0].imshow(row["image"])
        axes[r, 0].set_title(f"Actual: {class_names[row['true']]}", fontsize=8)
        for m, info in enumerate(row["models"]):
            base, over = overlay_heatmap(row["image"], info["cam"])
            ok = info["pred"] == row["true"]
            axes[r, 1 + 2 * m].imshow(info["cam"], cmap="jet", vmin=0, vmax=1)
            axes[r, 1 + 2 * m].set_title(f"{info['title']}\nGrad-CAM heatmap", fontsize=7)
            axes[r, 2 + 2 * m].imshow(over)
            axes[r, 2 + 2 * m].set_title(f"Pred: {class_names[info['pred']]} ({info['prob']:.2f})\n"
                                         f"{'CORRECT' if ok else 'INCORRECT'}",
                                         fontsize=7, color="green" if ok else "red")
        for ax in axes[r]:
            ax.axis("off")
    fig.suptitle("Grad-CAM: regions that most increase the score of the predicted class", fontsize=11, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [saved] {path}")
