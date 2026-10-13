"""Step 2: event-related desynchronization (ERD), written by hand.

ERD% = (power during task - baseline power) / baseline power * 100

A negative value means the rhythm got weaker after the cue (desynchronized).
Following Pfurtscheller & Lopes da Silva (1999):
  1. band-pass filter to the rhythm of interest (e.g. mu, 8-13 Hz)
  2. square every sample to get instantaneous power
  3. average that power across trials
  4. compare each moment to the average power in a pre-cue baseline
"""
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


def smooth(x, n_samples):
    """Moving average along the last axis, so the ERD curve is readable.

    Squared oscillations ripple at twice the rhythm's frequency; averaging
    over a short window (e.g. 0.5 s) leaves the slow change in power.
    """
    if n_samples <= 1:
        return x
    kernel = np.ones(n_samples)
    total = np.apply_along_axis(np.convolve, -1, x, kernel, mode="same")
    # Near the edges the window hangs off the data; divide by how many real
    # samples it covered there, instead of averaging in zeros.
    count = np.convolve(np.ones(x.shape[-1]), kernel, mode="same")
    return total / count


def erd_percent(filtered_trials, times, baseline=(-1.0, 0.0), smooth_samples=1):
    """ERD% for every channel and time point.

    Parameters
    ----------
    filtered_trials : array (n_trials, n_channels, n_times), already band-passed
    times : array (n_times,), seconds relative to the cue
    baseline : (start, end) in seconds, the reference period before the cue
    smooth_samples : width of the moving-average window, in samples

    Returns
    -------
    erd : array (n_channels, n_times), in percent
    """
    power = band_power(filtered_trials)          # (trials, channels, times)
    mean_power = power.mean(axis=0)              # (channels, times)
    mean_power = smooth(mean_power, smooth_samples)

    in_baseline = (times >= baseline[0]) & (times < baseline[1])
    ref = mean_power[:, in_baseline].mean(axis=1, keepdims=True)  # (channels, 1)
    return (mean_power - ref) / ref * 100.0
