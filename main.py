"""Explain a ViT prediction: python main.py --image path [--class-idx N] [--method both]"""

import argparse
from pathlib import Path

from methods import attention_rollout, cls_to_patch_map, gradient_relevance
from visualize import crop_box, save_overlays
from vit_model import load_image, load_vit, record_attention, select_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, help="path to the input image")
    parser.add_argument("--class-idx", type=int, help="ImageNet class 0-999 (default: top prediction)")
    parser.add_argument("--method", choices=["rollout", "relevance", "both"], default="both")
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--output", help="output path (default: output/<image>_<class>_<method>.png)")
    args = parser.parse_args()
    if not Path(args.image).is_file():
        parser.error(f"image not found: {args.image}")
    if args.class_idx is not None and not 0 <= args.class_idx < 1000:
        parser.error("--class-idx must be between 0 and 999")
    return args


def main() -> None:
    args = parse_args()
    device = select_device(args.device)
    print(f"Device: {device}")
    vit = load_vit(device)
    image = load_image(args.image)

    logits, attentions, gradients, class_idx = record_attention(vit, vit.preprocess(image), args.class_idx)
    probs = logits.softmax(dim=-1)[0]
    print("Top predictions:")
    for prob, idx in zip(*probs.topk(5)):
        print(f"  {idx.item():4d}  {vit.label(idx.item()):<30} {prob.item():6.1%}")
    print(f"Explaining: {class_idx} ({vit.label(class_idx)})")

    prefix = vit.model.num_prefix_tokens
    maps = {}
    if args.method in ("rollout", "both"):
        maps["Attention rollout\n(same for every class)"] = cls_to_patch_map(attention_rollout(attentions), prefix)
    if args.method in ("relevance", "both"):
        title = f"Gradient-weighted relevance\nfor: {vit.label(class_idx)}"
        maps[title] = cls_to_patch_map(gradient_relevance(attentions, gradients), prefix)

    output = args.output or f"output/{Path(args.image).stem}_{class_idx}_{args.method}.png"
    top = probs.argmax().item()
    save_overlays(image, crop_box(image.size, vit.input_size, vit.crop_pct), maps, output,
                  original_title=f"Original\nprediction: {vit.label(top)} ({probs[top].item():.0%})")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
