"""Model loading, preprocessing, and hooks that expose attention and its gradients."""

from dataclasses import dataclass
from pathlib import Path

import timm
import torch
from PIL import Image, ImageOps
from timm.data import ImageNetInfo, create_transform, resolve_model_data_config
from torchvision.transforms import Compose

# The tag is pinned because timm may change which weights the bare name points to.
MODEL_NAME = "vit_base_patch16_224.augreg2_in21k_ft_in1k"


def select_device(name: str = "auto") -> torch.device:
    """Pick cuda > mps > cpu, or fail early if an explicit choice is unavailable."""
    available = {
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
        "cpu": True,
    }
    if name == "auto":
        name = next(device for device, ok in available.items() if ok)
    elif not available[name]:
        raise SystemExit(f"Device '{name}' is not available on this machine.")
    return torch.device(name)


@dataclass
class ViT:
    """A classifier with the preprocessing and geometry needed to explain it."""

    model: torch.nn.Module
    transform: object
    device: torch.device
    crop_pct: float
    input_size: int
    labels: ImageNetInfo

    def preprocess(self, image: Image.Image) -> torch.Tensor:
        return self.transform(image).unsqueeze(0).to(self.device)

    def normalize(self, image: Image.Image) -> torch.Tensor:
        """Apply only the last two transform steps (to tensor, mean/std), without resizing."""
        return Compose(self.transform.transforms[-2:])(image)

    def label(self, class_idx: int) -> str:
        return self.labels.index_to_description(class_idx).split(",")[0]


def load_vit(device: torch.device) -> ViT:
    """Load the pretrained ViT, frozen and in eval mode."""
    model = timm.create_model(MODEL_NAME, pretrained=True).eval().to(device)
    # Both methods read the CLS row, which only explains the output if the head uses CLS.
    if model.global_pool != "token":
        raise ValueError("This implementation needs a ViT that classifies from the CLS token.")
    # Only attention gradients are needed; freezing skips computing 86M parameter gradients.
    model.requires_grad_(False)
    # Use the checkpoint's own config: it expects mean/std 0.5, not the usual ImageNet values.
    config = resolve_model_data_config(model)
    return ViT(
        model=model,
        transform=create_transform(**config, is_training=False),
        device=device,
        crop_pct=config["crop_pct"],
        input_size=config["input_size"][-1],
        labels=ImageNetInfo(),
    )


def load_image(path: str | Path) -> Image.Image:
    """Open as upright RGB: phone photos store rotation in EXIF, PNGs may have alpha."""
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


class AttentionRecorder:
    """Record every block's attention matrix and, after backward(), its gradient.

    timm normally calls scaled_dot_product_attention, which never returns the attention
    weights. Setting `fused_attn = False` selects timm's equivalent manual path, where the
    softmax output goes through `attn_drop` (a no-op in eval mode) just before multiplying
    the values. Hooking that module gives the exact tensor the model uses.
    """

    def __init__(self, model: torch.nn.Module):
        self.layers = [block.attn for block in model.blocks]
        self.attentions: list[torch.Tensor] = []
        self.gradients: list[torch.Tensor] = []

    def __enter__(self) -> "AttentionRecorder":
        self._fused = [layer.fused_attn for layer in self.layers]
        self._handles = []
        for layer in self.layers:
            layer.fused_attn = False
            self._handles.append(layer.attn_drop.register_forward_hook(self._save_attention))
        return self

    def __exit__(self, *exc) -> None:
        for handle in self._handles:
            handle.remove()
        for layer, fused in zip(self.layers, self._fused):
            layer.fused_attn = fused

    def _save_attention(self, _module, _inputs, attention: torch.Tensor) -> None:
        self.attentions.append(attention.detach())
        # backward() visits blocks last to first, so insert at the front to match attentions.
        attention.register_hook(lambda grad: self.gradients.insert(0, grad))


def record_attention(vit: ViT, x: torch.Tensor, class_idx: int | None = None):
    """Run one image and return (logits, attentions, gradients, class_idx).

    Gradients are those of the raw logit for `class_idx` (default: the top prediction). The
    logit is used because softmax would mix in gradients from every competing class.
    """
    # Parameters are frozen, so the input must require grad for a graph to be built.
    x = x.detach().requires_grad_()
    with AttentionRecorder(vit.model) as recorder:
        logits = vit.model(x)
        if class_idx is None:
            class_idx = logits.argmax(dim=-1).item()
        logits[0, class_idx].backward()
    if not len(recorder.attentions) == len(recorder.gradients) == len(recorder.layers):
        raise RuntimeError("Attention was not captured in every block; check the timm version.")
    return logits.detach(), recorder.attentions, recorder.gradients, class_idx
