"""Is the decoder reading the motor cortex, or something else?

Usage:  .venv/bin/python scripts/channel_check.py

In this dataset the target appears on the left or right of a screen. Shifting
attention to one side changes the 8-13 Hz alpha rhythm over the visual cortex
(back of the head), which CSP could pick up instead of motor imagery. This
script reruns the default decoder (8-30 Hz, 0.5-2.5 s, 4 CSP filters, mean of
10 random 5-fold splits) on three electrode sets:
  - all 64 electrodes
  - motor strip: the 21 FC, C and CP electrodes over the motor cortex
  - back of head: the 18 P, PO, O and Iz electrodes over parietal/visual cortex

If the motor strip alone does as well as all 64, the decoder doesn't need the
visual signal. Takes about 15 s.
"""
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from eeg_bci.decoder import (
    DEFAULT_BAND, DEFAULT_WINDOW, crop, load_trials, repeated_cv_accuracy,
)
from eeg_bci.loading import DATA_DIR, IMAGINED_RUNS, REAL_RUNS

CONDITIONS = {"real": REAL_RUNS, "imagined": IMAGINED_RUNS}
SETS = {
    "all 64": r".+",
    "motor strip": r"(Fc|C|Cp)[1-6z]",
    "back of head": r"(P|Po|O)[0-9z]+|Iz",
}


def main():
    subjects = sorted({int(p.name[1:4]) for p in DATA_DIR.glob("S*R*.edf")})
    print(f"{'subject':8}{'task':10}" + "".join(f"{name:>14}" for name in SETS))
    results = {(c, name): [] for c in CONDITIONS for name in SETS}
    for condition, runs in CONDITIONS.items():
        for s in subjects:
            trials, labels, times, channels, _ = load_trials(s, runs, DEFAULT_BAND)
            x = crop(trials, times, DEFAULT_WINDOW)
            line = f"S{s:03d}    {condition:10}"
            for name, pattern in SETS.items():
                keep = [i for i, c in enumerate(channels) if re.fullmatch(pattern, c)]
                acc = repeated_cv_accuracy(x[:, keep], labels).mean()
                results[condition, name].append(acc)
                line += f"{acc:14.1%}"
            print(line)
    print("\nMean over subjects:")
    for condition in CONDITIONS:
        print(f"{'':8}{condition:10}"
              + "".join(f"{np.mean(results[condition, n]):14.1%}" for n in SETS))


if __name__ == "__main__":
    main()
