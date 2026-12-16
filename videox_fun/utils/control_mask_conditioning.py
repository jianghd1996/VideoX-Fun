"""Condition layout for the direct-control / GT-endpoint experiment."""

import torch
import random
from contextlib import contextmanager
import numpy as np


@contextmanager
def control_mask_seed(seed):
    """Seed CPU mask sampling for validation without changing training RNG."""
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            random.seed(seed)
            np.random.seed(seed % (2 ** 32))
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def apply_control_random_mask(control, coverage, mask_sampler, probability=0.5,
                              normalized_rgb=False):
    """Remove the same RGB/coverage regions before VAE encoding.

    Inputs are [B,3,F,H,W] RGB and [B,1,F,H,W] coverage in [0,1].
    mask_sampler is the existing get_random_mask([F,3,H,W]); 1 removes control.
    Black render holes are 0 in RGB [0,1], or -1 in normalized RGB [-1,1].
    This helper never receives or modifies GT/endpoints.
    """
    if not 0 <= probability <= 1:
        raise ValueError("Control random-mask probability must be in [0,1]")
    if (control.ndim != 5 or control.shape[1] != 3
            or coverage.shape != (control.shape[0], 1, *control.shape[2:])):
        raise ValueError("Control RGB/coverage must share B,F,H,W")
    if probability == 0:
        return control, coverage, 0.0
    selected = torch.rand(control.shape[0]) < probability
    if not selected.any():
        return control, coverage, 0.0
    control, coverage = control.clone(), coverage.clone()
    removed_pixels = 0
    for index in range(control.shape[0]):
        if not selected[index]:
            continue
        removal = mask_sampler((control.shape[2], 3, *control.shape[-2:]))
        if removal.shape != (control.shape[2], 1, *control.shape[-2:]):
            raise ValueError("Random mask sampler returned a misaligned mask")
        removed_pixels += int(removal.sum().item())
        removal = removal.permute(1, 0, 2, 3).to(device=control.device, dtype=torch.bool)
        control[index].masked_fill_(removal, -1.0 if normalized_rgb else 0.0)
        coverage[index].masked_fill_(removal.to(coverage.device), 0.0)
    return control, coverage, removed_pixels / coverage.numel()


def make_endpoint_condition(video):
    """Mask normalized [B, 3, F, H, W] video; only GT endpoints remain known.

    Mask values follow the inference API: 0 is known, 1 is generated.
    Multiplication happens after RGB normalization, so hidden pixels are zero
    in [-1, 1] space, exactly as in prepare_mask_latents's input path.
    Encode the complete resulting video with the VAE, never isolated endpoints.
    """
    if video.ndim != 5 or video.shape[1] != 3 or video.shape[2] < 1:
        raise ValueError("Expected normalized video [B, 3, F, H, W], F >= 1")
    mask = torch.ones_like(video[:, :1])
    mask[:, :, :1] = 0
    mask[:, :, -1:] = 0
    return video * (1 - mask), mask


def merge_direct_control_condition(control_with_coverage, endpoint_latents):
    """Return y=[control48, coverage4, VAE(masked GT endpoints)48].

    The GT availability mask is used to prepare the VAE input only. It is not
    concatenated here. y has 100 channels; noisy latents add the other 48.
    """
    if control_with_coverage.ndim != 5 or endpoint_latents.ndim != 5:
        raise ValueError("Expected 5-D control and GT condition tensors")
    if control_with_coverage.shape[1] != 52 or endpoint_latents.shape[1] != 48:
        raise ValueError("Direct-control experiment requires control48 + coverage4 + GT48")
    if (control_with_coverage.shape[0] != endpoint_latents.shape[0]
            or control_with_coverage.shape[2:] != endpoint_latents.shape[2:]):
        raise ValueError("Control, coverage mask and GT condition must share B, T, H, W")
    return torch.cat([control_with_coverage, endpoint_latents], dim=1)

