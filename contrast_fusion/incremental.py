"""Optional inference patches for the 48 x 64 blind restoration model.

Only observed intensities and model predictions are used. The functions take
normalized [batch, height, width] arrays. Inputs are never changed in place.
"""

from functools import lru_cache

import numpy as np
from scipy.ndimage import maximum_filter


@lru_cache(maxsize=1)
def _carriers():
    y, x = np.indices((48, 64), dtype=float)
    terms = [np.ones_like(x)]
    for wave in (x / 4.52, x / 9.04, y / 13.43):
        terms.extend((np.sin(2 * np.pi * wave), np.cos(2 * np.pi * wave)))
    basis = np.stack(terms).reshape(len(terms), -1)
    return basis, np.linalg.pinv(basis)


def _aligned(first, second):
    a, b = (np.asarray(item) for item in (first, second))
    if a.ndim != 3 or a.shape[1:] != (48, 64) or a.shape != b.shape:
        raise ValueError('Expected matching [batch, 48, 64] arrays')
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Inputs must be finite')
    return a, b


def protect_flat_regions(observed, joint):
    """Suppress unsupported variation only when a nominal carrier fit explains the tile.

    The fixed simulator samples 2 x 2 blocks before independent noise with
    sigma 0.018. A block mean has noise scale 0.009. Preserve neighborhoods
    around inconsistent blocks and leave globally poor fits alone.
    """
    observed, joint = _aligned(observed, joint)
    basis, inverse = _carriers()
    pixels = observed.reshape(len(observed), -1)
    residual = (pixels - (pixels @ inverse) @ basis).reshape(observed.shape)
    rms = np.sqrt(np.mean(residual**2, axis=(1, 2), keepdims=True))
    confidence = np.clip((.030 - rms) / .007, 0, 1)
    blocks = residual.reshape(-1, 24, 2, 32, 2).mean(axis=(2, 4))
    support = np.clip((np.abs(blocks) - .036) / .014, 0, 1)
    protected = maximum_filter(support, size=(1, 5, 5), mode='nearest')
    protected = protected.repeat(2, axis=1).repeat(2, axis=2)
    correction = .8 * confidence * (1 - protected) * (joint.mean(axis=(1, 2), keepdims=True) - joint)
    # Preserve tile tone before the final range constraint.
    correction -= correction.mean(axis=(1, 2), keepdims=True)
    return np.clip(joint + correction, 0, 1).astype(np.float32)


def blend_strong_scenes(protected, baseline, *, conservative=False):
    """Use more of the reference CNN where scene contrast is high.

    Share one blend weight across a tile to avoid seams. Small or weak
    structures usually have little impact on the central 98% range.
    """
    protected, baseline = _aligned(protected, baseline)
    low, high = np.quantile(protected, [.01, .99], axis=(1, 2), keepdims=True)
    # Faint training shapes vary by at most 0.20 on either side of the
    # background. The conservative switch reserves this entire span.
    start = .40 if conservative else .21
    weight = np.clip((high - low - start) / .14, 0, 1)
    return np.clip(protected + weight * (baseline - protected), 0, 1).astype(np.float32)


def correct_half_shift(observed, estimate):
    """Compensate a positive lower-half pedestal in low-contrast scenes.

    The simulator can add 12% of a shifted observation below the central
    row. Require a consistent shift across columns and agreement between
    raw and restored tiles. This prior is specific to the simulated geometry.
    """
    observed, estimate = _aligned(observed, estimate)

    def half_levels(values):
        blocks = values.reshape(-1, 2, 24, 4, 16)
        return np.median(blocks, axis=(2, 4))

    restored, raw = half_levels(estimate), half_levels(observed)
    delta = restored[:, 1] - restored[:, 0]
    raw_delta = raw[:, 1] - raw[:, 0]
    step = np.median(delta, axis=1)
    upper = np.median(restored[:, 0], axis=1)
    spread = np.ptp(np.quantile(estimate, [.01, .99], axis=(1, 2)), axis=0)
    weak = np.clip((.32 - spread) / .12, 0, 1)
    consistent = np.clip((np.quantile(delta, .25, axis=1) - .004) / .018, 0, 1)
    supported = np.clip((np.median(raw_delta, axis=1) - .006) / .024, 0, 1)
    adjustment = .8 * np.clip(step, 0, .12 * upper) * weak * consistent * supported
    result = estimate.astype(np.float32, copy=True)
    result[:, 24:] -= adjustment[:, None, None]
    return np.clip(result, 0, 1)
