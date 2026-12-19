"""Mid-infrared spectra, one soil per row."""

import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import savgol_filter


def resample(wavenumber, scans, grid):
    """Interpolate onto an increasing grid in cm⁻¹, within the instrument range."""
    x = np.asarray(wavenumber, dtype=float)
    y = np.asarray(scans, dtype=float)
    grid = np.asarray(grid, dtype=float)
    if x.ndim != 1 or x.size < 2 or y.ndim != 2 or y.shape[1] != x.size:
        raise ValueError("Expected one wavenumber per column of a 2D matrix.")
    if grid.ndim != 1 or grid.size < 2 or not np.all(np.diff(grid) > 0):
        raise ValueError("The target grid must be strictly increasing.")
    if not all(np.isfinite(a).all() for a in (x, y, grid)):
        raise ValueError("Scans and wavenumbers must be finite.")
    if np.all(np.diff(x) < 0):
        x, y = x[::-1], y[:, ::-1]
    if not np.all(np.diff(x) > 0):
        raise ValueError("Check for duplicate or out-of-order wavenumbers.")
    return interp1d(x, y, assume_sorted=True, bounds_error=True)(grid)


def snv(scans):
    """Standard normal variate correction, independent for each spectrum."""
    y = np.asarray(scans, dtype=float)
    if y.ndim != 2 or not np.isfinite(y).all():
        raise ValueError("Expected a finite matrix of spectra.")
    scale = y.std(axis=1, keepdims=True)
    if np.any(scale == 0):
        raise ValueError("Cannot standardize a flat spectrum.")
    return (y - y.mean(axis=1, keepdims=True)) / scale


def sg1_snv(scans, grid):
    """Take the first Savitzky–Golay derivative, then standardize each row."""
    spacing = np.diff(grid)
    if len(grid) < 11 or spacing[0] <= 0 or not np.allclose(spacing, spacing[0]):
        raise ValueError("Use at least 11 evenly spaced, increasing wavenumbers.")
    y = np.asarray(scans, dtype=float)
    if y.ndim != 2 or y.shape[1] != len(grid) or np.any(np.ptp(y, axis=1) == 0):
        raise ValueError("Expected one non-flat spectrum per row on the given grid.")
    derivative = savgol_filter(y, 11, 2, deriv=1, delta=spacing[0], mode="mirror")
    return snv(derivative)
