"""Paired tile bootstrap for the archived Run 011 benchmark metrics."""

import numpy as np
from scipy.ndimage import label

from contrast_fusion.geometry_metrics import describe_object


BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 1741
_MODE_COUNT = 3
_LINE_IDS = (1, 3)


def _aligned(values):
    arrays = tuple(np.asarray(value) for value in values)
    first = arrays[0]
    if first.ndim != 3 or not first.size or len(first) % _MODE_COUNT:
        raise ValueError('Expected nonempty (tile, height, width) arrays in three equal-sized mode blocks')
    if any(array.shape != first.shape or not np.isfinite(array).all() for array in arrays):
        raise ValueError('Expected aligned tile arrays with finite values')
    return arrays


def _draw_tiles(rng, tile_count):
    per_mode = tile_count // _MODE_COUNT
    indices = rng.integers(per_mode, size=(BOOTSTRAP_DRAWS, _MODE_COUNT, per_mode), dtype=np.int32)
    indices += np.arange(_MODE_COUNT, dtype=np.int32)[:, None] * per_mode
    return indices.reshape(BOOTSTRAP_DRAWS, tile_count)


def _spatial_variance(tiles):
    residual = tiles - tiles.mean(axis=(1, 2), keepdims=True)
    return np.mean(residual**2, axis=(1, 2), dtype=np.float64)


def _has_structure(deviations, threshold):
    detections = []
    for tile in deviations:
        components, _ = label(tile >= threshold)
        detections.append(np.any(np.bincount(components.ravel())[1:] >= 4))
    return np.asarray(detections, dtype=np.int8)


def _dark_line_counts(control, joint, targets, labels):
    eligible = np.zeros(len(targets), dtype=np.int8)
    recovered_control = np.zeros_like(eligible)
    recovered_joint = np.zeros_like(eligible)
    for tile, (before, after, target, mask) in enumerate(zip(control, joint, targets, labels)):
        for object_id in _LINE_IDS:
            if not np.any(mask == object_id):
                continue
            before_score, _ = describe_object(target, before, mask, object_id)
            retention = before_score['signed_contrast_retention']
            if retention is None or before_score['target_contrast_gray'] >= 0:
                continue
            after_score, _ = describe_object(target, after, mask, object_id)
            eligible[tile] += 1
            recovered_control[tile] += retention >= 0.5
            recovered_joint[tile] += after_score['signed_contrast_retention'] >= 0.5
    return eligible, recovered_control, recovered_joint


def _effect(control, joint, sampled_differences):
    return {
        'control': float(control),
        'joint': float(joint),
        'difference': float(joint - control),
        'difference_ci95': np.quantile(sampled_differences, (0.025, 0.975)).tolist(),
    }


def compare_archived(control_blank, joint_blank, control_faint, joint_faint, target, labels):
    """Estimate joint-minus-control effects on aligned [0, 1] grayscale tiles.

    Blank and faint tiles use independent bootstrap draws stratified by the
    fixed, mixed, and novel mode blocks. Draws are shared between methods.
    Both diagonal slots follow the same tile, and dark-line recall sums line
    counts across modes before dividing. A draw with no eligible dark lines
    has undefined recall and is omitted from its percentile interval only.
    Rates are fractions and blank spatial RMS is in 8-bit gray levels.
    """
    blanks = _aligned((control_blank, joint_blank))
    faint = _aligned((control_faint, joint_faint, target, labels))
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    blank_draws = _draw_tiles(rng, len(blanks[0]))
    before_var, after_var = (_spatial_variance(tiles) for tiles in blanks)
    sampled_rms = 255 * (np.sqrt(after_var[blank_draws].mean(axis=1))
                         - np.sqrt(before_var[blank_draws].mean(axis=1)))
    results = {
        'blank_spatial_rms_gray': _effect(255 * np.sqrt(before_var.mean()), 255 * np.sqrt(after_var.mean()),
                                          sampled_rms),
    }

    deviations = tuple(np.abs(tiles - np.median(tiles, axis=(1, 2), keepdims=True)) for tiles in blanks)
    thresholds = {'blank_false_structure_8gray_rate': 8 / 255, 'blank_false_structure_rate': 0.075}
    for metric, threshold in thresholds.items():
        before, after = (_has_structure(tiles, threshold) for tiles in deviations)
        sampled_effect = (after - before)[blank_draws].mean(axis=1)
        results[metric] = _effect(before.mean(), after.mean(), sampled_effect)

    eligible, recovered_control, recovered_joint = _dark_line_counts(*faint)
    total = eligible.sum()
    if total:
        faint_draws = _draw_tiles(rng, len(eligible))
        sampled_counts = eligible[faint_draws].sum(axis=1)
        sampled_delta = (recovered_joint - recovered_control)[faint_draws].sum(axis=1)
        valid = sampled_counts > 0
        results['negative_diagonal_recall'] = _effect(recovered_control.sum() / total, recovered_joint.sum() / total,
                                                        sampled_delta[valid] / sampled_counts[valid])
    else:
        results['negative_diagonal_recall'] = dict.fromkeys(('control', 'joint', 'difference', 'difference_ci95'))
    return results
