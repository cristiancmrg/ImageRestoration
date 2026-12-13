"""Differentiable, reference-based losses on a restoration output pyramid."""

import torch
import torch.nn.functional as F


SCALES = (1, 2, 4)
SCALE_WEIGHTS = (0.55, 0.30, 0.15)
GRAY_TOLERANCE = 8 / 255
COMPONENT_WEIGHTS = {'shape': 0.5, 'contrast': 0.5, 'gray': 0.35, 'repeat': 0.15, 'background': 0.25}
STRENGTH = 0.012


def _pool(image, scale):
    return image if scale == 1 else F.avg_pool2d(image, scale)


def _mean(image, weight):
    return (image * weight).sum(dim=(-2, -1), keepdim=True) / weight.sum(dim=(-2, -1), keepdim=True).clamp_min(1)


def _average(value, active):
    return (value * active).sum() / active.sum().clamp_min(1)


def _bands(labels, dtype):
    objects = (labels == torch.arange(1, 4, device=labels.device)[None, :, None, None]).to(dtype)
    background = (labels == 0).to(dtype)
    expand = F.max_pool2d(objects, 3, stride=1, padding=1)
    inner = 1 - F.max_pool2d(1 - objects, 3, stride=1, padding=1)
    has_core = inner.sum(dim=(-2, -1), keepdim=True) > 0
    core = torch.where(has_core, inner, objects)
    perimeter = (expand - inner) * torch.maximum(objects, background)
    region = F.max_pool2d(objects, 9, stride=1, padding=4) * torch.maximum(objects, background)
    annulus = (F.max_pool2d(objects, 17, stride=1, padding=8) - expand) * background
    flat = background * (1 - F.max_pool2d(objects.amax(dim=1, keepdim=True), 7, stride=1, padding=3))
    return objects, core, perimeter, region, annulus, flat


def make_layer_weights(labels, dtype):
    """Precompute aligned object and background weights for repeated evaluations."""
    bands = _bands(labels, dtype)
    return tuple(tuple(_pool(mask, scale) for mask in bands) for scale in SCALES)


def layer_losses(prediction, target, weights, repeat_prediction=None):
    """Return layer-weighted silhouette, contrast, gray-level, repeat and blank losses.

    Images are normalized NCHW grayscale. Labels 1–3 are distinct objects,
    0 is reference background and -1 excludes an unannotated sample.
    A repeat prediction uses the same scene and structured noise as prediction.
    """
    total = {name: prediction.new_zeros(()) for name in COMPONENT_WEIGHTS}
    tolerance = GRAY_TOLERANCE
    for scale, scale_weight, (objects, core, band, region, annulus, flat) in zip(SCALES, SCALE_WEIGHTS, weights):
        p, t = _pool(prediction, scale), _pool(target, scale)
        target_delta = _mean(t, core) - _mean(t, annulus)
        pred_bg = _mean(p, annulus)
        pred_delta = _mean(p, core) - pred_bg
        support = ((objects >= 0.5).sum(dim=(-2, -1), keepdim=True) >= 2)
        active = support & (annulus.sum(dim=(-2, -1), keepdim=True) >= 2) & (target_delta.abs() >= 2 / 255)

        signed_pixel = target_delta.sign() * (p - pred_bg)
        soft = torch.sigmoid((signed_pixel - 0.5 * target_delta.abs()) / (2 / 255))
        overlap = (region * soft * objects).sum(dim=(-2, -1), keepdim=True)
        size = (region * (soft + objects)).sum(dim=(-2, -1), keepdim=True)
        shape = _average(1 - (2 * overlap + 1e-6) / (size + 1e-6), active)
        normalized_delta_error = (pred_delta - target_delta) / target_delta.abs().clamp_min(tolerance)
        contrast = _average(F.smooth_l1_loss(normalized_delta_error, torch.zeros_like(normalized_delta_error),
                                             beta=0.5, reduction='none'), active)

        error = ((p - t).abs() / tolerance - 1).clamp_min(0)
        gray = _average(0.6 * _mean(error, band) + 0.4 * _mean(error, core), active)
        background = (error.square() * flat).sum() / flat.sum().clamp_min(1)
        repeat = prediction.new_zeros(())
        if repeat_prediction is not None:
            delta = (p - _pool(repeat_prediction, scale)) / tolerance
            repeat = 0.5 * (delta.square() * flat).sum() / flat.sum().clamp_min(1)
        for key, value in zip(total, (shape, contrast, gray, repeat, background)):
            total[key] = total[key] + scale_weight * value
    return total


def weighted_penalty(losses):
    return sum(COMPONENT_WEIGHTS[name] * value for name, value in losses.items())
