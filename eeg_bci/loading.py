"""Step 1: load PhysioNet EEG recordings and cut them into trials.

MNE is used only to *read* the EDF file format. Everything after that is
plain NumPy, so the analysis steps can be checked line by line.
"""
from pathlib import Path

import numpy as np
import mne

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Runs in the eegmmidb dataset that contain left/right fist trials.
REAL_RUNS = (3, 7, 11)      # actually opening/closing the left or right fist
IMAGINED_RUNS = (4, 8, 12)  # only imagining it

# In these runs the annotations mean:
#   T0 = rest, T1 = left fist, T2 = right fist
LABELS = {"T1": "left", "T2": "right"}


def edf_path(subject, run):
    """Path to one recording, e.g. edf_path(1, 4) -> data/S001R04.edf"""
    return DATA_DIR / f"S{subject:03d}R{run:02d}.edf"


def load_run(subject, run):
    """Read one EDF file.

    Returns
    -------
    signal : array, shape (n_channels, n_samples), in microvolts
    fs : float, sampling rate in Hz (160 for this dataset)
    channels : list of channel names, e.g. ["Fc5", ..., "C3", ...]
    events : list of (sample_index, label) for every left/right cue
    """
    raw = mne.io.read_raw_edf(edf_path(subject, run), preload=True, verbose=False)
    fs = raw.info["sfreq"]
    signal = raw.get_data() * 1e6  # MNE gives volts; convert to microvolts
    # The file pads names with dots ("C3.."); strip them so we can ask for "C3".
    channels = [name.strip(".") for name in raw.ch_names]

    events = []
    for onset_sec, code in zip(raw.annotations.onset, raw.annotations.description):
        if code in LABELS:  # skip T0 (rest) cues
            events.append((int(round(onset_sec * fs)), LABELS[code]))
    return signal, fs, channels, events


def cut_trials(signal, fs, events, tmin=-1.0, tmax=4.0):
    """Slice a window around every cue.

    A window from tmin to tmax seconds (cue at 0) is cut out of the
    continuous signal for each event. Events too close to the start or end
    of the recording to fit a full window are dropped.

    Returns
    -------
    trials : array, shape (n_trials, n_channels, n_times)
    labels : array of strings, "left" or "right", one per trial
    times : array, shape (n_times,), seconds relative to the cue
    """
    start_offset = int(round(tmin * fs))   # e.g. -160 samples
    stop_offset = int(round(tmax * fs))    # e.g. +640 samples
    n_samples = signal.shape[1]

    trials, labels = [], []
    for cue_sample, label in events:
        start, stop = cue_sample + start_offset, cue_sample + stop_offset
        if start < 0 or stop > n_samples:
            continue
        trials.append(signal[:, start:stop])
        labels.append(label)

    times = np.arange(start_offset, stop_offset) / fs
    return np.stack(trials), np.array(labels), times
