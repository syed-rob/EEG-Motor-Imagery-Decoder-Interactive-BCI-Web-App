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


def test_per_trial_shape():
    erd = erd_percent(synthetic_trials(n_trials=5), TIMES, per_trial=True)
    assert erd.shape == (5, 2, TIMES.size)


def test_per_trial_and_pooled_agree_on_synthetic_sine():
    """Every synthetic trial has the same baseline power, so each trial's own
    ERD is -75 %, and the average of them matches the pooled result."""
    trials = synthetic_trials()
    pooled = task_window_mean(erd_percent(trials, TIMES))
    singles = erd_percent(trials, TIMES, per_trial=True)            # (60, 2, 800)
    per_trial_means = np.stack([task_window_mean(e) for e in singles])  # (60, 2)

    # Each single trial already gives the hand-calculated answer.
    assert np.allclose(per_trial_means[:, 0], -75.0, atol=1.0)
    assert np.allclose(per_trial_means[:, 1], 0.0, atol=1.0)
    # And averaging them agrees with the pooled method.
    assert per_trial_means.mean(axis=0) == pytest.approx(pooled, abs=1.0)


def test_pooled_is_baseline_weighted_mean_of_per_trial():
    """Exact identity, for any data: pooled ERD = per-trial ERDs averaged with
    each trial's baseline power as its weight. Trials here have very different
    baseline power, so a plain mean would NOT match."""
    rng = np.random.default_rng(3)
    scale = rng.uniform(0.3, 5.0, size=(20, 1, 1))     # 100x spread in power
    trials = scale * rng.normal(size=(20, 2, TIMES.size))
    pooled = erd_percent(trials, TIMES, smooth_samples=80)
    singles = erd_percent(trials, TIMES, smooth_samples=80, per_trial=True)

    power = smooth(trials ** 2, 80)
    weights = power[..., TIMES < 0].mean(axis=-1)       # (20, 2) baseline power
    weighted = (singles * weights[..., None]).sum(axis=0) / weights.sum(axis=0)[:, None]
    assert np.allclose(weighted, pooled)


@pytest.mark.parametrize("flat_amplitude", [0.0, 1e-9])
def test_flat_channel_gives_nan_and_warns(flat_amplitude):
    """A dead electrode (exactly zero, or only tiny numerical noise) must not
    produce an ERD number; the healthy channel must be unaffected."""
    trials = synthetic_trials()
    trials[:, 1] *= flat_amplitude
    with pytest.warns(RuntimeWarning, match=r"channel \[\(1,\)\]"):
        erd = erd_percent(trials, TIMES)
    assert np.all(np.isnan(erd[1]))
    assert task_window_mean(erd)[0] == pytest.approx(-75.0, abs=1.0)


def test_flat_trial_only_blanks_that_trial_in_per_trial_mode():
    trials = synthetic_trials(n_trials=5)
    trials[3, 0] = 0.0                       # trial 3, channel 0 goes flat
    with pytest.warns(RuntimeWarning, match=r"\(3, 0\)"):
        erd = erd_percent(trials, TIMES, per_trial=True)
    assert np.all(np.isnan(erd[3, 0]))
    assert not np.isnan(np.delete(erd.reshape(10, -1), 3 * 2 + 0, axis=0)).any()


def test_small_but_real_baseline_is_not_flagged():
    """Weak real channels (here 0.05 µV amplitude, 0.00125 µV² power, far below
    anything in the dataset) must pass without a warning."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")       # any warning fails the test
        erd = erd_percent(0.05 * synthetic_trials(), TIMES)
    assert task_window_mean(erd)[0] == pytest.approx(-75.0, abs=1.0)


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


def test_causal_smooth_is_the_trailing_mean():
    x = np.random.default_rng(0).standard_normal((2, 50))
    y = smooth(x, 5, causal=True)
    assert np.allclose(y[:, 10], x[:, 6:11].mean(axis=1))
    assert np.allclose(y[:, 2], x[:, :3].mean(axis=1))   # fewer samples at the start


def test_causal_erd_shows_nothing_before_the_cue():
    # Centred smoothing smears the post-cue drop into the last 0.25 s before
    # the cue; trailing smoothing must not.
    trials = synthetic_trials(drop_to=0.5)
    pre = (TIMES >= -0.25) & (TIMES < 0)
    centred = erd_percent(trials, TIMES, smooth_samples=80)
    causal = erd_percent(trials, TIMES, smooth_samples=80, causal=True)
    assert centred[0, pre].min() < -20
    assert np.abs(causal[0, pre]).max() < 10
    assert task_window_mean(causal)[0] == pytest.approx(-75, abs=3)
