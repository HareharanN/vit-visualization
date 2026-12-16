"""Check that the explanations are correct: python validation.py [--image cat_and_dog.jpg ...]

1. Invariants: facts that must hold if attention, gradients and geometry are captured correctly.
2. Deletion curve: hiding the most relevant patches should hurt the prediction the fastest.
3. Class discrimination: cat and dog maps of one image should point at different animals.
4. Randomized weights: the map must change when the model's weights are destroyed.
"""

import argparse
import copy
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from PIL import Image

from methods import attention_rollout, cls_to_patch_map, gradient_relevance
from visualize import crop_box, save_overlays
from vit_model import ViT, load_image, load_vit, record_attention, select_device

SAMPLES = Path(__file__).parent / "samples"
CAT_DOG_IMAGES = [SAMPLES / f"{name}.jpg" for name in ("cat_dog", "cat_dog_2", "cat_dog_3")]
DELETION_IMAGES = ["balloon", "car", "cat_dog", "elephant", "golden", "lighthouse", "macaw", "zebra"]
CAT_CLASSES = range(281, 286)  # ImageNet's domestic cats
DOG_CLASSES = range(151, 269)  # ImageNet's dog breeds
FRACTIONS = torch.linspace(0, 1, 21)  # 0%, 5%, ..., 100% of patches hidden
RANDOM_SEEDS = 10
COLORS = {"relevance": "#257de0", "rollout": "#f47230", "random": "#7a7a7a"}


def explain(vit: ViT, x: torch.Tensor, class_idx: int | None = None):
    """Return ({method: patch map}, class_idx) for one preprocessed image."""
    _, attentions, gradients, class_idx = record_attention(vit, x, class_idx)
    prefix = vit.model.num_prefix_tokens
    maps = {
        "relevance": cls_to_patch_map(gradient_relevance(attentions, gradients), prefix),
        "rollout": cls_to_patch_map(attention_rollout(attentions), prefix),
    }
    return maps, class_idx


def rank_correlation(a: torch.Tensor, b: torch.Tensor) -> float:
    """Spearman correlation: compares the order of patches, so map scale does not matter."""
    ranks = torch.stack([m.flatten().argsort().argsort().float() for m in (a, b)])
    return torch.corrcoef(ranks)[0, 1].item()


def most_relevant_first(patch_map: torch.Tensor) -> torch.Tensor:
    return patch_map.flatten().argsort(descending=True)


@torch.no_grad()
def logits_when_hidden(vit: ViT, x: torch.Tensor, order: torch.Tensor, fractions: torch.Tensor) -> torch.Tensor:
    """Classify copies of x with a growing share of patches hidden, following `order`.

    Hidden pixels become 0 in normalized space, which is mid-grey for this model.
    """
    grid = int(len(order) ** 0.5)
    patch = x.shape[-1] // grid
    rank = order.argsort()  # rank[p] is the position of patch p in the deletion order
    counts = (fractions * len(order)).round()
    hidden = (rank[None] < counts[:, None]).float().reshape(-1, 1, grid, grid)
    hidden = hidden.repeat_interleave(patch, dim=2).repeat_interleave(patch, dim=3)
    return vit.model(x * (1 - hidden.to(x.device))).cpu()


def check_invariants(vit: ViT, image: Image.Image) -> bool:
    print("\n1. Invariants")
    x = vit.preprocess(image)
    with torch.no_grad():
        expected = vit.model(x)  # timm's default path, with no hooks
    logits, attentions, gradients, _ = record_attention(vit, x)

    def row_sum_error(matrix: torch.Tensor) -> float:
        return (matrix.sum(dim=-1) - 1).abs().max().item()

    # Only CLS reaches the head, so in the last block no other row can affect the logit.
    last_rows = gradients[-1][0].abs().amax(dim=(0, 2))
    # Cutting our box straight out of the original must give the pixels the model received.
    box = crop_box(image.size, vit.input_size, vit.crop_pct)
    size = (vit.input_size, vit.input_size)
    ours = vit.normalize(image.resize(size, Image.Resampling.BICUBIC, box=box))
    crop_error = (ours - x[0].cpu()).abs().mean().item()

    checks = [
        ("recording leaves the logits unchanged", (logits - expected).abs().max().item(), 1e-3),
        ("attention rows sum to 1", max(map(row_sum_error, attentions)), 1e-4),
        ("rollout rows sum to 1", row_sum_error(attention_rollout(attentions)), 1e-4),
        ("last-block gradient is zero outside the CLS row", last_rows[1:].max().item(), 0.0),
        ("crop box reproduces the model input", crop_error, 1e-3),
    ]
    for name, error, limit in checks:
        print(f"  [{'PASS' if error <= limit else 'FAIL'}] {name} (error {error:.1e}, limit {limit:.0e})")
    return all(error <= limit for _, error, limit in checks) and last_rows[0].item() > 0


def deletion_test(vit: ViT, output_dir: Path) -> None:
    print(f"\n2. Deletion curve: mean over {len(DELETION_IMAGES)} images (AUC: lower = better)")
    print(f"  {'image':<12}{'class':<24}{'relevance':>10}{'rollout':>10}{'random':>10}")
    curves = {name: [] for name in COLORS}  # each entry: (seeds, fractions); one "seed" if not random
    for name in DELETION_IMAGES:
        x = vit.preprocess(load_image(SAMPLES / f"{name}.jpg"))
        maps, class_idx = explain(vit, x)
        orders = {method: [most_relevant_first(m)] for method, m in maps.items()}
        patches = maps["rollout"].numel()
        orders["random"] = [torch.randperm(patches, generator=torch.Generator().manual_seed(seed))
                            for seed in range(RANDOM_SEEDS)]
        row = f"  {name:<12}{vit.label(class_idx):<24}"
        for method, method_orders in orders.items():
            logit = torch.stack([logits_when_hidden(vit, x, order, FRACTIONS)[:, class_idx]
                                 for order in method_orders])
            # 1 = untouched image, 0 = fully hidden, so every image counts equally in the mean.
            logit = (logit - logit[:, -1:]) / (logit[:, :1] - logit[:, -1:])
            curves[method].append(logit)
            row += f"{torch.trapezoid(logit, FRACTIONS).mean().item():>10.3f}"
        print(row)

    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    summary = f"  {'MEAN':<36}"
    for method, color in COLORS.items():
        per_seed = torch.stack(curves[method]).mean(dim=0)  # average images, keep seeds apart
        mean = per_seed.mean(dim=0)
        auc = torch.trapezoid(mean, FRACTIONS).item()
        summary += f"{auc:>10.3f}"
        ax.plot(FRACTIONS * 100, mean, color=color, lw=2, label=f"{method} (AUC {auc:.3f})")
        if method == "random":
            std = per_seed.std(dim=0)
            ax.fill_between(FRACTIONS * 100, mean - std, mean + std, color=color, alpha=0.2, lw=0,
                            label=f"random, ±1 std over {RANDOM_SEEDS} orders")
    print(summary)
    ax.set(xlabel="Patches hidden (%)", ylabel="Target logit (1 = original, 0 = all hidden)", xlim=(0, 100),
           title=f"Deletion curve, mean of {len(DELETION_IMAGES)} images (lower = better)")
    ax.grid(color="#e5e5e5", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(output_dir / "deletion_curve.png", dpi=130)
    plt.close(fig)


def discrimination_test(vit: ViT, image: Image.Image, class_idxs: list[int] | None, path: Path) -> torch.Tensor:
    """Return drops[i, j]: the fall in logit j after hiding the top 20% of patches from map i."""
    x = vit.preprocess(image)
    with torch.no_grad():
        logits = vit.model(x).cpu()[0]
    if class_idxs is None:
        class_idxs = [max(group, key=lambda c: logits[c].item()) for group in (CAT_CLASSES, DOG_CLASSES)]
    names = [vit.label(c) for c in class_idxs]
    probs = logits.softmax(dim=0)
    results = [explain(vit, x, c)[0] for c in class_idxs]

    hidden = [logits_when_hidden(vit, x, most_relevant_first(maps["relevance"]), torch.tensor([0.2]))[0]
              for maps in results]
    drops = torch.stack([(logits - h)[class_idxs] for h in hidden])
    print(f"\n  {'top 20% hidden, map for':<28}" + "".join(f"{'drop in ' + name:>28}" for name in names))
    for name, row in zip(names, drops):
        print(f"  {name:<28}" + "".join(f"{drop.item():>28.2f}" for drop in row))
    correlations = [f"{method} {rank_correlation(results[0][method], results[1][method]):.2f}"
                    for method in ("relevance", "rollout")]
    print(f"  rank correlation between the two classes' maps: {', '.join(correlations)}")

    titles = [f"Relevance for: {name}\n(p = {probs[c].item():.1%})" for name, c in zip(names, class_idxs)]
    save_overlays(image, crop_box(image.size, vit.input_size, vit.crop_pct),
                  {title: maps["relevance"] for title, maps in zip(titles, results)}, path)
    return drops


def randomization_test(vit: ViT, images: list[Image.Image]) -> None:
    """Adebayo et al. (2018): an explanation that ignores the weights does not explain the model."""
    print(f"\n4. Randomized weights: rank correlation with the original map, mean of {len(images)} image(s)")
    inputs = [vit.preprocess(image) for image in images]
    originals = [explain(vit, x) for x in inputs]
    generator = torch.Generator().manual_seed(0)
    for blocks in (1, 3, 6):
        model = copy.deepcopy(vit.model)
        for p in model.blocks[-blocks:].parameters():
            # Shuffling keeps each tensor's value distribution and destroys only what was learned.
            p.copy_(p.flatten()[torch.randperm(p.numel(), generator=generator).to(p.device)].view_as(p))
        shuffled = [explain(replace(vit, model=model), x, class_idx)[0]
                    for x, (_, class_idx) in zip(inputs, originals)]
        scores = {method: sum(rank_correlation(maps[method], new[method])
                              for (maps, _), new in zip(originals, shuffled)) / len(images)
                  for method in ("relevance", "rollout")}
        print(f"  last {blocks} block(s) shuffled: relevance {scores['relevance']:.2f}, rollout {scores['rollout']:.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", type=Path, nargs="+", default=CAT_DOG_IMAGES,
                        help="image(s) containing a cat and a dog")
    parser.add_argument("--class-idx", type=int, nargs=2, metavar=("A", "B"),
                        help="two classes to compare (default: best-scoring cat and dog)")
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--output-dir", type=Path, default=Path("output"))
    args = parser.parse_args()

    device = select_device(args.device)
    print(f"Device: {device}")
    vit = load_vit(device)
    images = [load_image(path) for path in args.image]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    passed = check_invariants(vit, images[0])
    deletion_test(vit, args.output_dir)
    print("\n3. Class discrimination (logit drop: higher = the hidden patches mattered more)")
    drops = torch.stack([discrimination_test(vit, image, args.class_idx, args.output_dir / f"classes_{path.stem}.png")
                         for path, image in zip(args.image, images)])
    own, total = drops.diagonal(dim1=1, dim2=2), 2 * len(images)
    print(f"\n  A class's own map lowers its logit more than the other class's map does: "
          f"{(own > drops.flip(1).diagonal(dim1=1, dim2=2)).sum()}/{total}")
    print(f"  A map lowers its own class's logit more than the other class's logit: "
          f"{(own > drops.flip(2).diagonal(dim1=1, dim2=2)).sum()}/{total}")
    randomization_test(vit, images)
    print(f"\nFigures saved in: {args.output_dir}")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
