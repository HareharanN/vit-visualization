"""Attention rollout and gradient-weighted relevance, written from the papers' equations.

Each attention tensor has shape (1, heads, tokens, tokens). Entry [i, j] is how much output
token i reads from input token j. Token 0 is CLS, followed by the patches in row-major order.
"""

import torch


def attention_rollout(attentions: list[torch.Tensor]) -> torch.Tensor:
    """Abnar & Zuidema (2020): follow attention from the output back to the input.

    Uses attention only, so the result is the same whichever class is being explained.
    """
    identity = torch.eye(attentions[0].shape[-1], device=attentions[0].device)
    rollout = identity
    for attention in attentions:
        # The identity stands for the residual connection, which carries each token forward.
        layer = attention[0].mean(dim=0) + identity
        layer = layer / layer.sum(dim=-1, keepdim=True)
        rollout = layer @ rollout
    return rollout


def gradient_relevance(attentions: list[torch.Tensor], gradients: list[torch.Tensor]) -> torch.Tensor:
    """Chefer et al. (ICCV 2021), self-attention rule: R <- R + mean_heads((grad * A)+) @ R.

    The gradient of the class logit weights each attention entry by its effect on that class,
    which makes the result class-specific.
    """
    relevance = torch.eye(attentions[0].shape[-1], device=attentions[0].device)
    for attention, gradient in zip(attentions, gradients):
        # Clamp before averaging, so a head that opposes the class cannot cancel one that helps.
        layer = (gradient * attention)[0].clamp(min=0).mean(dim=0)
        relevance = relevance + layer @ relevance
    return relevance


def cls_to_patch_map(token_map: torch.Tensor, num_prefix_tokens: int) -> torch.Tensor:
    """Turn a token-to-token matrix into a patch grid, on the CPU.

    The head reads only the final CLS token, so row 0 is the explanation. CLS's own column is
    dropped because it has no location in the image.
    """
    patches = token_map[0, num_prefix_tokens:]
    side = int(len(patches) ** 0.5)
    return patches.reshape(side, side).cpu()
