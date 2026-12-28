"""Step 2: event-related desynchronization (ERD), written directly in NumPy.

ERD% = (power during task - baseline power) / baseline power * 100

A negative value means the rhythm got weaker after the cue (desynchronized).
Following Pfurtscheller & Lopes da Silva (1999):
  1. band-pass filter to the rhythm of interest (e.g. mu, 8-13 Hz)
  2. square every sample to get instantaneous power
  3. average that power across trials
  4. compare each moment to the average power in a pre-cue baseline
"""
import warnings

import numpy as np
from scipy.signal import butter, sosfiltfilt

MU_BAND = (8.0, 13.0)
BETA_BAND = (13.0, 30.0)


def bandpass(signal, fs, low, high, order=4):
    """Keep only frequencies between low and high Hz (along the last axis).

    A Butterworth filter is applied forward and then backward (filtfilt), so
    the output is not shifted in time relative to the input. This is the one
    step that uses a library routine: designing a filter is standard signal
    processing, not the method this project is about.
    """
    sos = butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, signal, axis=-1)


def band_power(trials):
    """Instantaneous power: the square of each filtered sample."""
    return trials ** 2


def smooth(x, n_samples, causal=False):
    """Moving average along the last axis, so the ERD curve is readable.

    Squared oscillations ripple at twice the rhythm's frequency; averaging
    over a short window (e.g. 0.5 s) leaves the slow change in power.

    By default the window is centred on each sample, so a drop in power
    starts to show n_samples/2 *before* it happens (e.g. 0.25 s before the
    cue). With causal=True each sample is the mean of itself and the
    n_samples - 1 before it: nothing after a moment leaks into it, at the
    cost of the curve lagging by about n_samples/2.
    """
    if n_samples <= 1:
        return x
    if causal:
        csum = np.cumsum(x, axis=-1)
        total = csum.copy()
        total[..., n_samples:] -= csum[..., :-n_samples]
        count = np.minimum(np.arange(1, x.shape[-1] + 1), n_samples)
        return total / count
    kernel = np.ones(n_samples)
    total = np.apply_along_axis(np.convolve, -1, x, kernel, mode="same")
    # Near the edges the window hangs off the data; divide by how many real
    # samples it covered there, instead of averaging in zeros.
    count = np.convolve(np.ones(x.shape[-1]), kernel, mode="same")
    return total / count


def erd_percent(filtered_trials, times, baseline=(-1.0, 0.0), smooth_samples=1,
                per_trial=False, min_baseline_power=1e-6, causal=False):
    """ERD% for every channel and time point.

    Parameters
    ----------
    filtered_trials : array (n_trials, n_channels, n_times), already band-passed
    times : array (n_times,), seconds relative to the cue
    baseline : (start, end) in seconds, the reference period before the cue
    smooth_samples : width of the moving-average window, in samples
    per_trial : if False (default), average power across trials first and
        return one ERD curve per channel (the classic Pfurtscheller method).
        If True, return an ERD curve for every trial, each relative to that
        trial's own baseline.
    min_baseline_power : baseline power (in the input's units squared, µV²
        for this project) at or below which a channel counts as flat. Its ERD
        is returned as NaN with a RuntimeWarning. Real mu baselines here are
        about 0.3-30 µV², so the default only catches dead electrodes.
    causal : smooth with a trailing window (see smooth), so the pre-cue
        baseline contains no post-cue power and no ERD appears before the cue.

    Returns
    -------
    erd : array (n_channels, n_times), or (n_trials, n_channels, n_times)
        when per_trial=True, in percent

    The two are related exactly: the default result equals the average of the
    per-trial results weighted by each trial's baseline power. Trials with a
    strong rhythm before the cue therefore count more in the default result.
    """
    power = band_power(filtered_trials)          # (trials, channels, times)
    if not per_trial:
        power = power.mean(axis=0)               # (channels, times)
    power = smooth(power, smooth_samples, causal=causal)

    in_baseline = (times >= baseline[0]) & (times < baseline[1])
    ref = power[..., in_baseline].mean(axis=-1, keepdims=True)  # (..., channels, 1)

    # A flat or disconnected electrode has (almost) no baseline power, and
    # dividing by it gives inf/NaN or huge meaningless percentages. Mark those
    # curves as NaN, so they show up as gaps instead of fake ERD, and warn.
    # `not (ref > min)` also catches a NaN baseline.
    bad = ~(ref > min_baseline_power)
    if bad.any():
        where = [tuple(int(i) for i in idx) for idx in np.argwhere(bad[..., 0])]
        what = "(trial, channel)" if per_trial else "channel"
        warnings.warn(
            f"Baseline power <= {min_baseline_power:g} for {what} {where}; "
            "flat electrode? ERD set to NaN there.",
            RuntimeWarning, stacklevel=2)
        ref = np.where(bad, np.nan, ref)
    return (power - ref) / ref * 100.0
