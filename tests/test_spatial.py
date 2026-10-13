import numpy as np

from eeg_bci.spatial import laplacian

CHANNELS = ["Fc3", "C5", "C3", "C1", "Cp3", "Fc4", "C6", "C4", "C2", "Cp4"]


def test_activity_shared_by_all_electrodes_cancels():
    """A signal that is identical everywhere (e.g. far-away activity) is removed."""
    shared = np.sin(np.linspace(0, 20, 500))
    signal = np.tile(shared, (len(CHANNELS), 1))
    assert np.allclose(laplacian(signal, CHANNELS), 0.0)


def test_local_activity_is_kept():
    """A signal present only on C3 survives at C3 and does not leak into C4."""
    local = np.sin(np.linspace(0, 20, 500))
    signal = np.zeros((len(CHANNELS), 500))
    signal[CHANNELS.index("C3")] = local
    out = laplacian(signal, CHANNELS)
    assert np.allclose(out[0], local)
    assert np.allclose(out[1], 0.0)
