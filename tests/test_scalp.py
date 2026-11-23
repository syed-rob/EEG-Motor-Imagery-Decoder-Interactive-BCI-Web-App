"""The flat-head electrode layout must put known electrodes where they belong."""
import numpy as np

from eeg_bci.scalp import electrode_xy, interpolate

CHANNELS = ["Cz", "C3", "C4", "Fz", "Pz", "Oz", "T7", "T8", "Fc5", "Cp6"]


def test_layout_left_right_front_back():
    xy = dict(zip(CHANNELS, electrode_xy(CHANNELS)))
    assert np.hypot(*xy["Cz"]) < 0.1          # top of the head = centre
    assert xy["C3"][0] < 0 < xy["C4"][0]      # C3 left, C4 right
    assert xy["Fz"][1] > 0 > xy["Pz"][1]      # front up, back down
    assert xy["Oz"][1] < xy["Pz"][1]
    assert 0.8 < np.hypot(*xy["T7"]) < 1.2    # ears near radius 1


def test_interpolation_reproduces_a_linear_field():
    xy = electrode_xy(CHANNELS)
    gx, gy, z = interpolate(xy[:, 0], xy, n=41)   # value = x position
    mid = len(gx) // 2
    assert abs(z[mid, mid]) < 0.05
    assert np.isnan(z[0, 0])                       # corner is outside the head
