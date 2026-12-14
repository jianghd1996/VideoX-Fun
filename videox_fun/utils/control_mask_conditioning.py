"""Condition layout for the direct-control / GT-endpoint experiment."""

import torch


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
