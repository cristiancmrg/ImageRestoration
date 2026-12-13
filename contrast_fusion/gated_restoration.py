"""Periodic subtraction and bounded weak-detail reinjection for grayscale images."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import expit


@dataclass(frozen=True)
class PeriodicFit:
    corrected: np.ndarray
    confidence: np.ndarray
    residual_scale: np.ndarray


def _harmonics(coordinate, frequencies):
    phase = coordinate[:, None] * (2 * np.pi * frequencies)
    return np.stack((np.sin(phase), np.cos(phase)), axis=-1)


def _beginnings(length, width, hop):
    width = min(length, width)
    return sorted({*range(0, length - width + 1, hop), length - width}), width


@lru_cache(maxsize=8)
def _windows(shape):
    starts_y, height = _beginnings(shape[0], 36, 18)
    starts_x, width = _beginnings(shape[1], 36, 18)
    y, x = np.indices((height, width), dtype=np.float64)
    plane = np.column_stack((np.ones(y.size), (x.ravel() - x.mean()) / width, (y.ravel() - y.mean()) / height))
    x_freq = np.linspace(1 / 7, 1 / 3.4, 15)
    y_freq = np.linspace(1 / 18, 1 / 8, 13)
    x_atoms = _harmonics(x.ravel(), x_freq)
    x_half = _harmonics(x.ravel(), x_freq / 2)
    y_atoms = _harmonics(y.ravel(), y_freq)
    taper = 0.08 + 0.92 * np.outer(np.hanning(height), np.hanning(width))
    windows = []
    for row in starts_y:
        for col in starts_x:
            blocks = (((y + row) // 4 + (x + col) // 4) % 3).ravel()
            slices = (slice(row, row + height), slice(col, col + width))
            windows.append((slices, blocks, plane, x_atoms, x_half, y_atoms, taper))
    return windows


def _scale(values):
    return 1.4826 * np.median(np.abs(values - np.median(values))) + 1e-3


def _huber_fit(design, values, regularization):
    weights = np.ones(len(values))
    penalty = np.diag(regularization)
    for _ in range(3):
        weighted = design * weights[:, None]
        coefficients = np.linalg.solve(design.T @ weighted + penalty, weighted.T @ values)
        residual = values - design @ coefficients
        weights = np.minimum(1, (1.5 * _scale(residual)) / np.maximum(np.abs(residual), 1e-8))
    return coefficients


def _choose_frequency(atoms, residual, first, second):
    """Compare sine/cosine phases estimated on two fitting block groups."""
    groups = []
    for subset in (first, second):
        basis = atoms[subset]
        centered = basis - basis.mean(axis=0)
        groups.append(np.einsum('nfc,n->fc', centered, residual[subset]) / len(basis))
    phase_agreement = (groups[0] * groups[1]).sum(axis=-1)
    idx = int(np.argmax(phase_agreement))
    norm = np.linalg.norm(groups[0][idx]) * np.linalg.norm(groups[1][idx])
    return idx, float(np.clip(phase_agreement[idx] / max(norm, 1e-10), 0, 1))


def _fit_tile(values, flat, blocks, plane, x_atoms, x_half, y_atoms):
    valid = (flat <= np.quantile(flat, 0.65)) & (values > 0.015) & (values < 0.985)
    first, second, held = (valid & (blocks == group) for group in range(3))
    if min(first.sum(), second.sum(), held.sum()) < 24:
        return np.zeros_like(values), 0.0, 0.1
    fit = first | second
    background = _huber_fit(plane[fit], values[fit], [1e-6, 0.05, 0.05])
    residual = values - plane @ background
    x_idx, x_phase = _choose_frequency(x_atoms, residual, first, second)
    y_idx, y_phase = _choose_frequency(y_atoms, residual, first, second)
    candidates = ((x_phase, x_atoms[:, x_idx], x_half[:, x_idx]), (y_phase, y_atoms[:, y_idx]))
    supported = [parts for phase, *parts in candidates if phase >= 0.60]
    noise_floor = _scale(residual[held])
    if not supported:
        return np.zeros_like(values), 0.0, noise_floor

    harmonic = np.column_stack([atom for parts in supported for atom in parts])
    design = np.column_stack((plane, harmonic))
    matrix = design[fit]
    if np.linalg.cond(matrix) > 40:
        return np.zeros_like(values), 0.0, noise_floor
    coefficients = _huber_fit(matrix, values[fit], [1e-6, 0.05, 0.05] + [0.4] * harmonic.shape[1])
    validation = values[held] - design[held] @ coefficients
    baseline_error = np.mean(np.abs(residual[held]))
    gain = 1 - np.mean(np.abs(validation)) / max(baseline_error, 1e-6)
    phase = min(q for q in (x_phase, y_phase) if q >= 0.60)
    confidence = phase * float(np.clip((gain - 0.05) / 0.45, 0, 1))
    return harmonic @ coefficients[3:], confidence, _scale(validation) if confidence > 0 else noise_floor


def local_periodic_subtraction(noisy, baseline):
    """Estimate a combined nuisance field using held-out background support."""
    if noisy.ndim != 2 or noisy.shape != baseline.shape or min(noisy.shape) < 12:
        raise ValueError('Expected matching grayscale arrays at least 12 pixels wide and high')
    flatness = np.abs(baseline - gaussian_filter(baseline, 1.4))
    correction = np.zeros(noisy.shape, dtype=np.float64)
    confidence = np.zeros_like(correction)
    noise = np.zeros_like(correction)
    blend = np.zeros_like(correction)
    for slices, blocks, plane, x_atoms, x_half, y_atoms, taper in _windows(noisy.shape):
        values = noisy[slices].ravel()
        estimate, score, scale = _fit_tile(values, flatness[slices].ravel(), blocks, plane, x_atoms, x_half, y_atoms)
        correction[slices] += taper * score * estimate.reshape(taper.shape)
        confidence[slices] += taper * score
        noise[slices] += taper * scale
        blend[slices] += taper
    return PeriodicFit(np.clip(noisy - correction / blend, 0, 1).astype(np.float32),
                       (confidence / blend).astype(np.float32), (noise / blend).astype(np.float32))


def fixed_frequency_notch(noisy):
    """Project out three fixed sinusoidal components with an affine trend."""
    y, x = np.indices(noisy.shape, dtype=np.float64)
    atoms = np.column_stack((_harmonics(x.ravel(), np.array([1 / 4.52, 1 / 9.04])).reshape(x.size, 4),
                             _harmonics(y.ravel(), np.array([1 / 13.43])).reshape(y.size, 2)))
    design = np.column_stack((np.ones(x.size), x.ravel() / noisy.shape[1], y.ravel() / noisy.shape[0], atoms))
    coefficients = np.linalg.lstsq(design, noisy.ravel(), rcond=None)[0]
    nuisance = (atoms @ coefficients[3:]).reshape(noisy.shape)
    return np.clip(noisy - nuisance, 0, 1).astype(np.float32)


def detail_reinjection(noisy, baseline, fit, *, threshold=1.0, strength=0.75, cap=0.06):
    """Return a capped band residual where the correction has compatible sign."""
    scales = (1.0, 2.0, 4.0, 8.0)
    source = [gaussian_filter(fit.corrected, scale) for scale in scales]
    base = [gaussian_filter(baseline, scale) for scale in scales]
    bands = [fine - coarse for fine, coarse in zip(source, source[1:])]
    baseline_bands = [fine - coarse for fine, coarse in zip(base, base[1:])]
    support = 1 - gaussian_filter(((noisy <= 0.015) | (noisy >= 0.985)).astype(np.float32), 1.0)
    correction = np.zeros_like(baseline)
    for index, (detail, current) in enumerate(zip(bands, baseline_bands)):
        adjacent = bands[index + 1 if index + 1 < len(bands) else index - 1]
        candidate = detail - current
        compatible = (detail * adjacent > 0) & (detail * candidate > 0)
        band_scale = np.maximum(fit.residual_scale * 0.5, 0.005)
        evidence = np.abs(detail) / band_scale
        gate = compatible * expit((evidence - threshold) / 0.35)
        correction += gate * candidate
    bounded = np.clip(strength * fit.confidence * support * correction, -cap, cap)
    return np.clip(baseline + bounded, 0, 1)
