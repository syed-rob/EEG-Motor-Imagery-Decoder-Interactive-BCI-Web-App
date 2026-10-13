"""Checks the ERD code against synthetic signals whose answer is known by hand.

A 10 Hz sine whose amplitude drops from 1 to 0.5 has power (amplitude^2)
dropping from 1 to 0.25, i.e. to 25% of baseline, so ERD must be -75%.
A channel whose amplitude never changes must give ERD near 0%.
"""
import numpy as np

from eeg_bci.erd import bandpass, erd_percent
from eeg_bci.loading import cut_trials

FS = 160.0
TIMES = np.arange(-1.0, 4.0, 1 / FS)


def synthetic_trials(n_trials=60, drop_to=0.5, seed=0):
    """Channel 0: 10 Hz sine that drops to `drop_to` amplitude at t=0.
    Channel 1: the same sine at constant amplitude (the control)."""
    rng = np.random.default_rng(seed)
    trials = np.zeros((n_trials, 2, TIMES.size))
    for i in range(n_trials):
        # A random phase per trial, like real EEG, so trial-averaged power is
        # smooth instead of following the peaks of one sine wave.
        wave = np.sin(2 * np.pi * 10 * TIMES + rng.uniform(0, 2 * np.pi))
        amplitude = np.where(TIMES < 0, 1.0, drop_to)
        trials[i, 0] = amplitude * wave
        trials[i, 1] = wave
    return trials


def task_window_mean(erd, start=0.5, end=3.5):
    """Average ERD away from the step at t=0 and the edges of the window."""
    mask = (TIMES >= start) & (TIMES < end)
    return erd[:, mask].mean(axis=1)


def test_half_amplitude_gives_minus_75_percent():
    erd = erd_percent(synthetic_trials(), TIMES)
    changed, control = task_window_mean(erd)
    assert abs(changed - (-75.0)) < 1.0
    assert abs(control) < 1.0


def test_no_change_gives_zero():
    erd = erd_percent(synthetic_trials(drop_to=1.0), TIMES)
    assert np.all(np.abs(task_window_mean(erd)) < 1.0)


def test_still_minus_75_after_mu_bandpass():
    """Filtering to 8-13 Hz must not distort a 10 Hz signal's ERD."""
    filtered = bandpass(synthetic_trials(), FS, 8, 13)
    erd = erd_percent(filtered, TIMES, smooth_samples=int(0.5 * FS))
    changed, control = task_window_mean(erd)
    assert abs(changed - (-75.0)) < 2.0
    assert abs(control) < 2.0


def test_bandpass_removes_out_of_band_signal():
    """A 40 Hz sine should be almost entirely removed by an 8-13 Hz filter."""
    t = np.arange(0, 10, 1 / FS)
    out = bandpass(np.sin(2 * np.pi * 40 * t), FS, 8, 13)
    assert np.std(out[200:-200]) < 0.01


def test_cut_trials_shapes_and_edge_drop():
    signal = np.arange(2 * 1000, dtype=float).reshape(2, 1000)
    # The last cue is too close to the end to fit 4 s after it, so it is dropped.
    events = [(200, "left"), (500, "right"), (900, "left")]
    trials, labels, times = cut_trials(signal, FS, events, tmin=-1, tmax=2)
    assert trials.shape == (2, 2, 480)
    assert list(labels) == ["left", "right"]
    assert times[0] == -1.0
    # The sample at the cue (t=0) must be the cue sample itself.
    assert trials[0, 0, np.argmin(np.abs(times))] == 200
