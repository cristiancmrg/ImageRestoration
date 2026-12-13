"""Reference-based shape, grayscale and repeat-noise measurements for 2D images."""

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt


def perimeter_length(mask):
    """Length of the exposed pixel edges, including edges on the image border."""
    padded = np.pad(mask, 1)
    return int(np.count_nonzero(np.diff(padded, axis=0)) + np.count_nonzero(np.diff(padded, axis=1)))


def _boundary(mask):
    return mask & ~binary_erosion(mask)


def _boundary_agreement(target, estimate, tolerance):
    if not estimate.any():
        return 0.0, 0.0, 0.0
    precision = float(np.mean(distance_transform_edt(~target)[estimate] <= tolerance))
    recall = float(np.mean(distance_transform_edt(~estimate)[target] <= tolerance))
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def describe_object(target, restored, labels, object_id, *, tolerance_px=1.0, gray_tolerance=8.0):
    """Score one known object in a local search region and return its predicted mask."""
    if target.ndim != 2 or restored.shape != target.shape or labels.shape != target.shape:
        raise ValueError('Expected aligned 2D reference, reconstruction, and object labels')
    obj = labels == object_id
    if object_id == 0 or not obj.any() or tolerance_px < 0 or gray_tolerance < 0:
        raise ValueError('Use a visible foreground object and nonnegative tolerances')
    core = binary_erosion(obj)
    if not core.any():
        core = obj
    boundary = _boundary(obj)
    distance = distance_transform_edt(~obj)
    background = (labels == 0) & (distance >= 2) & (distance <= 8)
    search = (distance <= 4) & ((labels == 0) | obj)
    band = (distance_transform_edt(~boundary) <= tolerance_px) & ((labels == 0) | obj)
    error = 255 * np.abs(restored - target)
    result = {
        'visible_pixels': int(obj.sum()), 'target_perimeter_px_edges': perimeter_length(obj),
        'boundary_gray_match': float(np.mean(error[band] <= gray_tolerance)),
        'interior_gray_match': float(np.mean(error[core] <= gray_tolerance)),
        'boundary_gray_mae': float(np.mean(error[band])),
        'target_contrast_gray': None, 'output_contrast_gray': None, 'signed_contrast_retention': None,
        'silhouette_iou': None, 'output_perimeter_px_edges': None,
        'boundary_precision': None, 'boundary_recall': None, 'boundary_f1': None,
    }
    if not background.any():
        return result, None
    target_bg = float(np.median(target[background]))
    output_bg = float(np.median(restored[background]))
    reference_contrast = float(np.mean(target[core])) - target_bg
    output_contrast = float(np.mean(restored[core])) - output_bg
    result.update(target_contrast_gray=255 * reference_contrast, output_contrast_gray=255 * output_contrast)
    if abs(reference_contrast) < 2 / 255:
        return result, None
    selected = search & ((restored - output_bg) * np.sign(reference_contrast) >= 0.5 * abs(reference_contrast))
    precision, recall, f1 = _boundary_agreement(boundary, _boundary(selected), tolerance_px)
    result.update(signed_contrast_retention=output_contrast / reference_contrast,
                  silhouette_iou=float(np.count_nonzero(selected & obj) / np.count_nonzero(selected | obj)),
                  output_perimeter_px_edges=perimeter_length(selected), boundary_precision=precision,
                  boundary_recall=recall, boundary_f1=f1)
    return result, selected


def repeat_error_components(target, replicas, mask=None):
    """Decompose empirical squared error into repeat variance and fixed error."""
    replicas = np.asarray(replicas, dtype=np.float64)
    if replicas.ndim != target.ndim + 1 or replicas.shape[1:] != target.shape or len(replicas) < 2:
        raise ValueError('Expected multiple aligned repeats of the same reference')
    if mask is not None:
        if mask.shape != target.shape or not mask.any():
            raise ValueError('The evaluation mask must select reference pixels')
        target, replicas = target[mask], replicas[:, mask]
    average = replicas.mean(axis=0)
    variance = float(np.mean(np.var(replicas, axis=0)))
    fixed = float(np.mean((average - target) ** 2))
    return {'repeat_variance': variance, 'fixed_error_mse': fixed, 'repeat_mse': variance + fixed,
            'random_rms_gray': 255 * float(np.sqrt(variance))}


def percent_reduction(before, after):
    return 100 * (1 - after / before) if before > 0 else None
