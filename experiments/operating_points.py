"""Measure known-location thin-line sensitivity at matched template false-positive rates."""

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt


LINE_IDS = (1, 3)
MODE_COUNT = 3


def line_scores(faint, blank, target, labels):
    """Apply each faint tile's signed line templates to it and its same-mode blank tile.

    Inputs are aligned (tile, height, width) arrays. Image intensities use the
    [0, 1] scale. The blank tile can be an independent draw within the same mode.
    The returned (tile, line, population) array gives sensitivity-test scores in
    population 0 and null scores in population 1, in 8-bit gray levels. The two
    line slots follow LINE_IDS. Ineligible lines are NaN in both populations.

    This is a known-location and known-polarity observer. The null response uses
    the faint template's core, background mask and polarity on the blank output.
    It measures false positives per tested template, rather than anywhere in a tile.
    """
    faint, blank, target, labels = (np.asarray(value) for value in (faint, blank, target, labels))
    if faint.ndim != 3 or not faint.size or any(value.shape != faint.shape for value in (blank, target, labels)):
        raise ValueError('Expected nonempty aligned (tile, height, width) arrays')
    if any(not np.isfinite(value).all() for value in (faint, blank, target, labels)):
        raise ValueError('Image intensities and labels must be finite')

    scores = np.full((len(faint), len(LINE_IDS), 2), np.nan)
    for tile, (faint_image, blank_image, clean, mask) in enumerate(zip(faint, blank, target, labels)):
        outputs = np.stack((faint_image, blank_image))
        for slot, line_id in enumerate(LINE_IDS):
            line = mask == line_id
            if not line.any():
                continue
            core = binary_erosion(line)
            if not core.any():
                core = line
            distance = distance_transform_edt(~line)
            background = (mask == 0) & (distance >= 2) & (distance <= 8)
            if not background.any():
                continue
            target_contrast = float(clean[core].mean()) - float(np.median(clean[background]))
            if abs(target_contrast) < 2 / 255:
                continue
            output_contrast = outputs[:, core].mean(axis=1) - np.median(outputs[:, background], axis=1)
            scores[tile, slot] = 255 * np.sign(target_contrast) * output_contrast
    return scores


def _threshold(sorted_null, counts, false_positive_rate):
    """Exclude ties at the largest score that must remain below detection."""
    allowed = np.floor(np.asarray(counts) * false_positive_rate).astype(int)
    index = np.maximum(sorted_null.shape[-1] - allowed - 1, 0)
    index = np.broadcast_to(index, sorted_null.shape[:-1])[..., None]
    threshold = np.take_along_axis(sorted_null, index, axis=-1)[..., 0]
    return np.where(allowed >= counts, -np.inf, threshold)


def _curve(faint, null, sorted_null):
    limits = np.linspace(0, 1, 101)
    thresholds = _threshold(np.broadcast_to(sorted_null, (len(limits), len(null))), len(null), limits)
    return {
        'fpr': np.mean(null > thresholds[:, None], axis=1).tolist(),
        'sensitivity': np.mean(faint > thresholds[:, None], axis=1).tolist(),
    }


def compare(scores, reference='control', *, false_positive_rate=0.10, n_bootstrap=2_000, seed=1741):
    """Compare score arrays on equal-sized fixed, mixed and novel tile blocks.

    Each method receives the same eligible templates. For each method, choose
    its own threshold from the pooled null scores on the supplied test set and
    count detections strictly above it. Ties are kept below detection, so the
    achieved false-positive rate can fall below the requested ceiling. These
    are descriptive empirical operating points from this set.

    Bootstrap draws resample eligible tile pairs with replacement within each
    corruption mode, sharing the draw across methods and keeping each tile's
    line scores together. Null thresholds are re-estimated on every draw. The
    percentile intervals describe paired sensitivity differences from reference.
    """
    if reference not in scores or not 0 <= false_positive_rate < 1 or n_bootstrap < 1:
        raise ValueError('Expected a reference method, an FPR in [0, 1), and bootstrap draws')
    methods = {name: np.asarray(method, dtype=float) for name, method in scores.items()}
    reference_scores = methods[reference]
    if (reference_scores.ndim != 3 or reference_scores.shape[1:] != (len(LINE_IDS), 2)
            or len(reference_scores) == 0 or len(reference_scores) % MODE_COUNT):
        raise ValueError('Expected (tile, line, population) arrays with three equal-sized mode blocks')

    valid = np.isfinite(reference_scores[..., 0])
    expected_missing = np.broadcast_to(~valid[..., None], reference_scores.shape)
    for method in methods.values():
        if method.shape != reference_scores.shape or np.isinf(method).any():
            raise ValueError('All methods must provide the same aligned array shape and finite scores or NaN')
        if not np.array_equal(np.isnan(method), expected_missing):
            raise ValueError('All methods and both populations must share the same eligible templates')
    if not valid.any():
        raise ValueError('No eligible line templates in the supplied tiles')

    rng = np.random.default_rng(seed)
    eligible_tiles = np.flatnonzero(valid.any(axis=1))
    mode_ends = np.arange(1, MODE_COUNT) * (len(valid) // MODE_COUNT)
    mode_tiles = np.split(eligible_tiles, np.searchsorted(eligible_tiles, mode_ends))
    indices = np.concatenate([rng.choice(tiles, size=(n_bootstrap, len(tiles)))
                              for tiles in mode_tiles if len(tiles)], axis=1)
    bootstrap_counts = valid[indices].sum(axis=(1, 2))
    n_templates = int(valid.sum())
    n_tiles = len(eligible_tiles)
    result, bootstrap_sensitivity = {}, {}
    for name, method in methods.items():
        faint, null = method[valid].T
        sorted_null = np.sort(null)
        threshold = _threshold(sorted_null, n_templates, false_positive_rate)
        result[name] = {
            'threshold_gray': float(threshold),
            'fpr': float(np.mean(null > threshold)),
            'sensitivity': float(np.mean(faint > threshold)),
            'n': n_templates,
            'n_tiles': n_tiles,
            'curve': _curve(faint, null, sorted_null),
        }

        draw = method[indices].reshape(n_bootstrap, -1, 2)
        sorted_bootstrap_null = np.sort(np.nan_to_num(draw[..., 1], nan=-np.inf), axis=1)
        bootstrap_thresholds = _threshold(sorted_bootstrap_null, bootstrap_counts, false_positive_rate)
        bootstrap_sensitivity[name] = (draw[..., 0] > bootstrap_thresholds[:, None]).sum(axis=1) / bootstrap_counts

    for name, row in result.items():
        row['sensitivity_difference'] = row['sensitivity'] - result[reference]['sensitivity']
        paired_difference = bootstrap_sensitivity[name] - bootstrap_sensitivity[reference]
        row['difference_ci95'] = np.quantile(paired_difference, (0.025, 0.975)).tolist()
    return result
