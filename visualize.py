"""Place patch heatmaps on the original image and save side-by-side figures."""

import math
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from matplotlib.patches import Rectangle
from PIL import Image

plt.switch_backend("Agg")  # Render to files only, so this also works on machines with no display.
COLORMAP = "inferno"


def crop_box(image_size: tuple[int, int], input_size: int, crop_pct: float) -> tuple[float, ...]:
    """Return (left, top, right, bottom) of the model's view, in original-image pixels.

    Repeats the arithmetic of the resize + centre-crop transform. validation.py checks it by
    cutting this box out of the original and comparing it with the real model input.
    """
    width, height = image_size
    short_side = math.floor(input_size / crop_pct)
    if width <= height:
        resized_w, resized_h = short_side, int(short_side * height / width)
    else:
        resized_w, resized_h = int(short_side * width / height), short_side
    left = round((resized_w - input_size) / 2)
    top = round((resized_h - input_size) / 2)
    scale_x, scale_y = width / resized_w, height / resized_h
    return (left * scale_x, top * scale_y, (left + input_size) * scale_x, (top + input_size) * scale_y)


def normalize(patch_map: torch.Tensor) -> torch.Tensor:
    """Scale one map to [0, 1], saturating the top 2% (4 of 196 patches).

    ViTs give a few background patches very large attention (see the README). Without the cap,
    those outliers take up the whole colour range and hide the rest of the map. Colours show
    where relevance is, and cannot be compared between maps.
    """
    low, high = patch_map.min(), patch_map.quantile(0.98)
    return ((patch_map - low) / (high - low)).clamp(0, 1)


def draw_overlay(ax, image: Image.Image, patch_map: torch.Tensor, box: tuple[float, ...]) -> None:
    """Draw the heatmap over the region the model saw, and outline that region."""
    left, top, right, bottom = box
    heat = normalize(patch_map)[None, None]
    heat = F.interpolate(heat, size=(224, 224), mode="bilinear", align_corners=False)[0, 0].numpy()
    ax.imshow(image)
    # Opacity follows relevance, so unimportant areas still show the photo.
    ax.imshow(heat, cmap=COLORMAP, vmin=0, vmax=1, alpha=0.15 + 0.6 * heat,
              extent=(left, right, bottom, top))
    ax.add_patch(Rectangle((left, top), right - left, bottom - top, fill=False, ec="white", lw=1, ls="--"))
    # Drawing the heatmap narrows the axes to the crop, so restore the full image.
    ax.set_xlim(0, image.width)
    ax.set_ylim(image.height, 0)


def save_overlays(image: Image.Image, box: tuple[float, ...], maps: dict[str, torch.Tensor],
                  path: str | Path, original_title: str = "Original") -> None:
    """Save the original followed by one overlay per entry in `maps` (title -> patch map)."""
    columns = len(maps) + 1
    panel_width = 4.0
    panel_height = panel_width * image.height / image.width
    fig, axes = plt.subplots(1, columns, figsize=(panel_width * columns + 0.8, panel_height + 0.9),
                             layout="constrained")
    axes[0].imshow(image)
    axes[0].set_title(original_title, fontsize=10)
    for ax, (title, patch_map) in zip(axes[1:], maps.items()):
        draw_overlay(ax, image, patch_map, box)
        ax.set_title(title, fontsize=10)
    for ax in axes:
        ax.axis("off")
    colors = plt.cm.ScalarMappable(cmap=COLORMAP)
    fig.colorbar(colors, ax=axes, shrink=0.7, label="Relevance (scaled per map)")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
