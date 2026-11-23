"""Electrode positions on a flat head, for scalp maps (topomaps).

MNE supplies standard 3D electrode positions (10-05 system). We fit a sphere
to them and unroll it like a map of the globe seen from above the north pole
(azimuthal equidistant projection): Cz lands in the middle, the nose points
up, and the ring of electrodes around the ears lands on radius 1.
"""
import warnings

import numpy as np
from scipy.interpolate import griddata


def _montage_positions():
    import mne
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        try:
            montage = mne.channels.make_standard_montage("colin27_1005")
        except ValueError:          # older MNE only knows the old name
            montage = mne.channels.make_standard_montage("standard_1005")
    return {name.upper(): xyz for name, xyz in montage.get_positions()["ch_pos"].items()}


def _fit_sphere(points):
    """Least-squares sphere: |p - c|^2 = r^2 is linear in (c, r^2 - |c|^2)."""
    a = np.c_[2 * points, np.ones(len(points))]
    sol, *_ = np.linalg.lstsq(a, (points ** 2).sum(axis=1), rcond=None)
    return sol[:3]


def electrode_xy(channels):
    """2D position of each channel, shape (n_channels, 2); x = right, y = nose.

    Channel names are matched case-insensitively ("Fc5" in the EDF = "FC5").
    """
    lookup = _montage_positions()
    pts = np.array([lookup[name.upper()] for name in channels])
    centred = pts - _fit_sphere(pts)
    x, y, z = centred.T
    r = np.linalg.norm(centred, axis=1)
    theta = np.arccos(np.clip(z / r, -1, 1)) / (np.pi / 2)  # 0 at top, 1 at the ears
    phi = np.arctan2(y, x)
    return np.c_[theta * np.cos(phi), theta * np.sin(phi)]


def interpolate(values, xy, n=60):
    """Smooth map of per-electrode values on an n x n grid.

    Returns grid_x (n,), grid_y (n,), z (n, n) with NaN outside the head.
    """
    edge = np.abs(xy).max() * 1.02
    gx = gy = np.linspace(-edge, edge, n)
    mx, my = np.meshgrid(gx, gy)
    z = griddata(xy, values, (mx, my), method="cubic")
    gaps = np.isnan(z)
    if gaps.any():   # just inside the outer electrodes cubic leaves holes
        z[gaps] = griddata(xy, values, (mx[gaps], my[gaps]), method="nearest")
    z[np.hypot(mx, my) > edge] = np.nan
    return gx, gy, z
