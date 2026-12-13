"""Reference image losses for the grayscale restoration benchmark."""

from math import ceil

import torch
import torch.nn.functional as F


_SIGMAS = (0.5, 1.0, 2.0, 4.0, 8.0)
_MIX_WEIGHT = 0.84
_LUMINANCE_CONSTANT = 0.01**2
_CONTRAST_CONSTANT = 0.03**2


def _replicated_gaussian_weights(length, offsets, kernel):
    centers = torch.arange(length, device=kernel.device)[:, None]
    source_pixels = (centers + offsets).clamp(0, length - 1)
    weights = kernel.new_zeros((length, length))
    return weights.scatter_add_(1, source_pixels, kernel.expand(length, -1))


def _gaussian_mean(fields, sigma):
    radius = ceil(3 * sigma)
    offsets = torch.arange(-radius, radius + 1, device=fields.device)
    kernel = torch.exp(-0.5 * (offsets.to(fields.dtype) / sigma).square())
    kernel = kernel / kernel.sum()
    # For these small tiles, matrix multiplication is faster on CPU than padded convolutions.
    horizontal = _replicated_gaussian_weights(fields.shape[-1], offsets, kernel)
    vertical = _replicated_gaussian_weights(fields.shape[-2], offsets, kernel)
    filtered_rows = F.linear(fields, horizontal)
    return F.linear(filtered_rows.transpose(-2, -1), vertical).transpose(-2, -1)


def mix_loss(prediction, target):
    """Return Zhao et al.'s Mix loss adapted to [0, 1] grayscale NCHW tensors.

    Compute the five full-resolution contrast terms and coarsest luminance
    term with unit exponents, as in the authors' training approximation.
    Average the pixel-centered losses over the batch and image dimensions.
    Use unit-sum Gaussian filters truncated at three standard deviations
    with replicated border pixels, so constant targets stay constant at edges.

    Source: Zhao et al. (2017), DOI 10.1109/TCI.2016.2644865, Sections III-C/D.
    """
    difference = prediction - target
    centered_prediction = prediction - 0.5
    centered_target = target - 0.5
    moments = torch.cat((centered_prediction, centered_target, centered_prediction.square(),
                         centered_target.square(), difference.square()), dim=0)

    contrast_product = torch.ones_like(prediction)
    for sigma in _SIGMAS:
        coarsest = sigma == _SIGMAS[-1]
        fields = torch.cat((moments, difference.abs()), dim=0) if coarsest else moments
        means = _gaussian_mean(fields, sigma).split(prediction.shape[0], dim=0)
        mean_prediction, mean_target, second_prediction, second_target, second_difference = means[:5]
        mean_difference_sq = (mean_prediction - mean_target).square()
        variance_prediction = (second_prediction - mean_prediction.square()).clamp_min(0)
        variance_target = (second_target - mean_target.square()).clamp_min(0)
        variance_difference = (second_difference - mean_difference_sq).clamp_min(0)
        # Variance of the difference equals the sum of variances minus twice the covariance.
        contrast = 1 - variance_difference / (variance_prediction + variance_target + _CONTRAST_CONSTANT)
        contrast_product = contrast_product * contrast

    luminance = 1 - mean_difference_sq / ((mean_prediction + 0.5).square()
                                        + (mean_target + 0.5).square() + _LUMINANCE_CONSTANT)
    structural_loss = (1 - luminance * contrast_product).mean()
    weighted_absolute_error = means[-1].mean()
    return _MIX_WEIGHT * structural_loss + (1 - _MIX_WEIGHT) * weighted_absolute_error
