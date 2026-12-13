"""Supervise grayscale flatness and native-resolution thin detail from clean labels."""

import torch
import torch.nn.functional as F

from contrast_fusion.layer_losses import GRAY_TOLERANCE


FLAT_STRENGTH = 0.004
LINE_STRENGTH = 0.007
FLAT_WINDOWS = ((1, 1), (5, 2), (11, 4))


def _image_mean(values, mask):
    return (values * mask).sum((-2, -1), keepdim=True) / mask.sum((-2, -1), keepdim=True).clamp_min(1)


def _active_mean(values, active):
    return (values * active).sum() / active.sum().clamp_min(1)


def flat_detail_penalty(prediction, target, labels, *, flat_strength=FLAT_STRENGTH, line_strength=LINE_STRENGTH):
    """Score tone, spatial excursions and signed line contrast in labeled regions.

    Synthetic faint scenes mark lines with IDs 1 and 3 and ovals with ID 2.
    Label 0 is clean background. Label -1 excludes an unannotated pixel.
    """
    error = (prediction - target) / GRAY_TOLERANCE
    foreground = (labels > 0).to(error.dtype)
    background = (labels == 0).to(error.dtype)
    flat = background * (1 - F.max_pool2d(foreground, 7, stride=1, padding=3))
    has_flat = flat.sum((-2, -1), keepdim=True) > 0
    bias = _image_mean(error, flat)
    spatial = (error - bias) * flat
    flat_loss = 0.25 * _active_mean(bias.square(), has_flat)
    for size, stride in FLAT_WINDOWS:
        window = F.avg_pool2d(spatial, size, stride)
        valid = F.avg_pool2d(flat, size, stride) == 1
        active = valid.any(dim=(-2, -1), keepdim=True)
        # The hinge increases the cost of excursions above four gray levels.
        excursion = (window.abs() - 0.5).clamp_min(0)
        local = _image_mean(window.square() + 2 * excursion.square(), valid)
        flat_loss = flat_loss + _active_mean(local, active) / len(FLAT_WINDOWS)

    # Compare each line pixel to nearby clean background, avoiding its blurred fringe.
    neighbors = background * (1 - F.max_pool2d(foreground, 3, stride=1, padding=1))
    support = F.avg_pool2d(neighbors, 9, stride=1, padding=4)
    nearby = F.avg_pool2d(torch.cat((target, prediction), dim=1) * neighbors, 9, stride=1, padding=4)
    target_bg, output_bg = (nearby / support.clamp_min(1 / 81)).chunk(2, dim=1)
    target_contrast = target - target_bg
    line_error = ((prediction - output_bg) - target_contrast) / GRAY_TOLERANCE
    line_pixel = F.smooth_l1_loss(line_error, torch.zeros_like(line_error), beta=0.5, reduction='none')
    lines = torch.cat((labels == 1, labels == 3), dim=1)
    lines = lines & (support >= 8 / 81) & (target_contrast.abs() >= 2 / 255)
    line_loss = _active_mean(_image_mean(line_pixel, lines), lines.any(dim=(-2, -1), keepdim=True))
    return flat_strength * flat_loss + line_strength * line_loss
