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


# The 10-20 "equator": the ring of electrodes through the nasion side, the
# ears and the back of the head. Drawn scalp maps put this ring on the head
# outline (radius 1), as MNE and EEGLAB do.
RING = ["FPZ", "FP1", "FP2", "F7", "F8", "T7", "T8", "P7", "P8", "O1", "O2", "OZ"]


def electrode_xy(channels):
    """2D position of each channel, shape (n_channels, 2); x = right, y = nose.

    Channel names are matched case-insensitively ("Fc5" in the EDF = "FC5").
    The geometry comes from the 10-20 ring of the standard montage, not from
    the channels passed in, so a channel lands in the same place whatever
    else is in the list. The ring lands on radius 1 (the head outline);
    electrodes below it (T9, T10, Iz) land just outside, as in MNE's maps.
    """
    lookup = _montage_positions()
    ring = np.array([lookup[name] for name in RING])
    centre = _fit_sphere(np.array(list(lookup.values())))
    # "Up" is the normal of the plane that best fits the ring, pointing to Cz.
    _, _, vt = np.linalg.svd(ring - ring.mean(axis=0))
    up = vt[2] * np.sign(vt[2] @ (lookup["CZ"] - centre))
    right = lookup["T8"] - lookup["T7"]
    right -= (right @ up) * up
    right /= np.linalg.norm(right)
    nose = np.cross(up, right)

    def project(p):
        d = p - centre
        d = d / np.linalg.norm(d, axis=-1, keepdims=True)
        return np.arccos(np.clip(d @ up, -1, 1)), np.arctan2(d @ nose, d @ right)

    # A head is not a sphere (longer front to back), so the ring's angle from
    # the top varies with direction. Divide by the ring's angle in each
    # direction (interpolated around the circle) to put the ring on radius 1.
    ring_theta, ring_phi = project(ring)
    order = np.argsort(ring_phi)
    theta, phi = project(np.array([lookup[name.upper()] for name in channels]))
    theta = theta / np.interp(phi, ring_phi[order], ring_theta[order], period=2 * np.pi)
    return np.c_[theta * np.cos(phi), theta * np.sin(phi)]


def interpolate(values, xy, n=60, radius=1.0):
    """Smooth map of per-electrode values on an n x n grid covering the head.

    Electrodes whose value is NaN (e.g. flat ones) are left out, so the map
    is interpolated from their neighbours instead of showing a fake value.
    Returns grid_x (n,), grid_y (n,), z (n, n) with NaN outside the circle of
    the given radius (the head outline).
    """
    values = np.asarray(values, dtype=float)
    ok = np.isfinite(values)
    xy, values = xy[ok], values[ok]
    edge = radius * 1.02
    gx = gy = np.linspace(-edge, edge, n)
    mx, my = np.meshgrid(gx, gy)
    z = griddata(xy, values, (mx, my), method="cubic")
    gaps = np.isnan(z)
    if gaps.any():   # just inside the outer electrodes cubic leaves holes
        z[gaps] = griddata(xy, values, (mx[gaps], my[gaps]), method="nearest")
    z[np.hypot(mx, my) > edge] = np.nan
    return gx, gy, z
