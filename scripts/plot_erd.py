"""Step 3: plot mu-band ERD at C3 and C4 for left vs right trials.

Usage:  .venv/bin/python scripts/plot_erd.py [subject] [band]
        e.g. .venv/bin/python scripts/plot_erd.py 1 mu
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eeg_bci.loading import load_run, cut_trials, REAL_RUNS, IMAGINED_RUNS
from eeg_bci.erd import bandpass, erd_percent, MU_BAND, BETA_BAND
from eeg_bci.spatial import laplacian

BANDS = {"mu": MU_BAND, "beta": BETA_BAND}


def subject_erd(subject, runs, band):
    """Filter each run, cut trials, pool the runs, and return ERD by class."""
    all_trials, all_labels = [], []
    for run in runs:
        signal, fs, channels, events = load_run(subject, run)
        # Keep only C3 and C4, each with its neighbours' average subtracted.
        signal = laplacian(signal, channels, centres=("C3", "C4"))
        # Filter the continuous recording *before* cutting trials, so the
        # filter's start-up wobble lands outside the trial windows.
        filtered = bandpass(signal, fs, *band)
        trials, labels, times = cut_trials(filtered, fs, events)
        all_trials.append(trials)
        all_labels.append(labels)
    trials = np.concatenate(all_trials)
    labels = np.concatenate(all_labels)

    erd = {}
    for side in ("left", "right"):
        erd[side] = erd_percent(trials[labels == side], times,
                                smooth_samples=int(0.5 * fs))
        erd[side + "_n"] = int((labels == side).sum())
    return erd, times


def main():
    subject = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    band_name = sys.argv[2] if len(sys.argv) > 2 else "mu"
    band = BANDS[band_name]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, (condition, runs) in zip(axes, [("Real movement", REAL_RUNS),
                                             ("Imagined movement", IMAGINED_RUNS)]):
        erd, times = subject_erd(subject, runs, band)
        c3, c4 = 0, 1  # row order returned by laplacian()
        for side, color in (("left", "tab:blue"), ("right", "tab:red")):
            n = erd[side + "_n"]
            ax.plot(times, erd[side][c3], color=color, lw=2,
                    label=f"{side} hand, C3 (n={n})")
            ax.plot(times, erd[side][c4], color=color, lw=2, ls="--",
                    label=f"{side} hand, C4")
            print(f"S{subject:03d} {condition:18s} {side:5s} hand: "
                  f"mean ERD 0.5-2.5 s  C3 {window_mean(erd[side][c3], times):6.1f}%  "
                  f"C4 {window_mean(erd[side][c4], times):6.1f}%")
        ax.axhline(0, color="gray", lw=0.8)
        ax.axvline(0, color="gray", lw=0.8, ls=":")
        ax.set_title(condition)
        ax.set_xlabel("Time from cue (s)")
    axes[0].set_ylabel(f"{band_name} ERD (%)  [{band[0]:.0f}-{band[1]:.0f} Hz]")
    axes[1].legend(fontsize=8)
    fig.suptitle(f"Subject S{subject:03d}: solid = C3 (left hemisphere), "
                 f"dashed = C4 (right hemisphere), Laplacian-filtered")
    fig.tight_layout()

    out = Path(__file__).resolve().parent.parent / "figures" / \
        f"erd_S{subject:03d}_{band_name}.png"
    fig.savefig(out, dpi=130)
    print("saved", out)


def window_mean(curve, times, start=0.5, end=2.5):
    return curve[(times >= start) & (times < end)].mean()


if __name__ == "__main__":
    main()
