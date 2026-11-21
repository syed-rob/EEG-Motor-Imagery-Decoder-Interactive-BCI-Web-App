"""Checks the ERD code against synthetic signals whose answer is known by hand.

If a 10 Hz sine's amplitude changes from 1 to `a` at the cue, its power
(amplitude^2) changes from 1 to a^2, so ERD must be (a^2 - 1) * 100 %.
  a = 0.5 -> -75 %   (desynchronization, the effect we look for)
  a = 1.0 ->   0 %   (no change)
  a = 1.5 -> +125 %  (synchronization, ERD must be able to go positive)
"""
import numpy as np
import pytest

from eeg_bci.erd import bandpass, erd_percent, smooth

FS = 160.0
TIMES = np.arange(-160, 640) / FS   # integer steps: exactly 800 samples, t=0 exact


def synthetic_trials(n_trials=60, drop_to=0.5, seed=0):
    """Channel 0: 10 Hz sine whose amplitude becomes `drop_to` at t=0.
    Channel 1: the same sine at constant amplitude (the control).

    Each trial gets a random phase, like real EEG, so trial-averaged power is
    smooth instead of following the peaks of one sine wave.
    """
    rng = np.random.default_rng(seed)
    phases = rng.uniform(0, 2 * np.pi, size=(n_trials, 1))
    wave = np.sin(2 * np.pi * 10 * TIMES + phases)          # (n_trials, n_times)
    amplitude = np.where(TIMES < 0, 1.0, drop_to)           # (n_times,)
    return np.stack([amplitude * wave, wave], axis=1)       # (n_trials, 2, n_times)


def task_window_mean(erd, start=0.5, end=3.5):
    """Average ERD away from the step at t=0 and the edges of the window."""
    mask = (TIMES >= start) & (TIMES < end)
    return erd[:, mask].mean(axis=1)


@pytest.mark.parametrize("drop_to, expected", [(0.5, -75.0), (1.0, 0.0), (1.5, 125.0)])
def test_erd_matches_hand_calculation(drop_to, expected):
    erd = erd_percent(synthetic_trials(drop_to=drop_to), TIMES)
    changed, control = task_window_mean(erd)
    assert changed == pytest.approx(expected, abs=1.0)
    assert control == pytest.approx(0.0, abs=1.0)


def test_erd_output_shape():
    """One ERD curve per channel, one value per time point."""
    erd = erd_percent(synthetic_trials(n_trials=5), TIMES)
    assert erd.shape == (2, TIMES.size)


def test_baseline_averages_to_zero():
    """ERD is measured relative to the baseline, so over the baseline window
    it must average to exactly 0 % (true by definition, for any data)."""
    noise = np.random.default_rng(1).normal(size=(10, 3, TIMES.size)) + 5.0
    erd = erd_percent(noise, TIMES)
    baseline = TIMES < 0
    assert np.allclose(erd[:, baseline].mean(axis=1), 0.0)


def test_still_minus_75_after_mu_bandpass():
    """Filtering to 8-13 Hz must not distort a 10 Hz signal's ERD."""
    filtered = bandpass(synthetic_trials(), FS, 8, 13)
    erd = erd_percent(filtered, TIMES, smooth_samples=int(0.5 * FS))
    changed, control = task_window_mean(erd)
    assert changed == pytest.approx(-75.0, abs=2.0)
    assert control == pytest.approx(0.0, abs=2.0)


def _sine(freq, seconds=10):
    t = np.arange(0, seconds * FS) / FS
    return np.sin(2 * np.pi * freq * t)


def test_bandpass_keeps_in_band_signal():
    """A 10 Hz sine is inside 8-13 Hz, so it should pass almost unchanged."""
    wave = _sine(10)
    out = bandpass(wave, FS, 8, 13)
    assert np.allclose(out[200:-200], wave[200:-200], atol=0.02)


@pytest.mark.parametrize("freq", [2, 40])
def test_bandpass_removes_out_of_band_signal(freq):
    """Sines well below and above 8-13 Hz should be almost entirely removed."""
    out = bandpass(_sine(freq), FS, 8, 13)
    assert np.std(out[200:-200]) < 0.01


def test_smooth_constant_stays_constant_at_edges():
    """Edge correction: averaging a constant must give that constant
    everywhere, including where the window hangs off the ends."""
    x = np.full((2, 100), 3.0)
    assert np.allclose(smooth(x, 21), 3.0)


def test_smooth_window_of_one_is_identity():
    x = np.random.default_rng(2).normal(size=(2, 50))
    assert np.array_equal(smooth(x, 1), x)
