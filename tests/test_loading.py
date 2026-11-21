import numpy as np

from eeg_bci.loading import cut_trials

FS = 160.0


def ramp_signal(n_channels=2, n_samples=1000):
    """Each value equals its own sample index (plus 1000 per channel), so a
    trial's contents show exactly which samples were cut out."""
    return np.arange(n_samples) + 1000.0 * np.arange(n_channels)[:, None]


def test_cut_trials_shapes_and_labels():
    events = [(200, "left"), (500, "right")]
    trials, labels, times = cut_trials(ramp_signal(), FS, events, tmin=-1, tmax=2)
    # -1 s to +2 s at 160 Hz = 480 samples
    assert trials.shape == (2, 2, 480)
    assert times.shape == (480,)
    assert list(labels) == ["left", "right"]


def test_cut_trials_takes_the_right_samples():
    """Window for a cue at 200 runs from 200-160 to 200+320 on every channel."""
    trials, _, times = cut_trials(ramp_signal(), FS, [(200, "left")], tmin=-1, tmax=2)
    assert np.array_equal(trials[0, 0], np.arange(40, 520))
    assert np.array_equal(trials[0, 1], np.arange(40, 520) + 1000)
    # The sample at t=0 is the cue sample itself.
    assert times[0] == -1.0
    assert trials[0, 0, np.flatnonzero(times == 0)[0]] == 200


def test_cut_trials_drops_cues_too_close_to_either_edge():
    events = [
        (100, "right"),   # needs 160 samples before it: starts at -60, dropped
        (500, "left"),    # fits
        (900, "right"),   # needs 320 after it: ends at 1220 > 1000, dropped
    ]
    trials, labels, _ = cut_trials(ramp_signal(), FS, events, tmin=-1, tmax=2)
    assert trials.shape[0] == 1
    assert list(labels) == ["left"]


def test_cut_trials_keeps_window_that_exactly_fits():
    """Boundary case: start == 0 and stop == n_samples are both allowed."""
    events = [(160, "left"), (680, "right")]   # 160-160 = 0;  680+320 = 1000
    trials, labels, _ = cut_trials(ramp_signal(), FS, events, tmin=-1, tmax=2)
    assert list(labels) == ["left", "right"]
