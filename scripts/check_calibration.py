"""Is the decoder's confidence honest on a recording it never saw?

Usage:  .venv/bin/python scripts/check_calibration.py

For every subject and task, the decoder is fitted on the first two recording
runs and predicts the third, exactly as the API does. Three ways of turning
its scores into probabilities are compared:
  - raw score      : the LDA score read directly as log-odds
  - shuffled folds : Platt scaling on 5-fold scores within the two training
                     runs (what the API uses)
  - run by run     : Platt scaling on scores from training on one of the two
                     runs and predicting the other

"gap" is the expected calibration error: the average distance between stated
confidence and actual accuracy, over five confidence bins. Brier is the mean
squared error of P(right). Lower is better for both.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eeg_bci.decoder import (
    DEFAULT_BAND, DEFAULT_WINDOW, crop, cross_val_predict, decision_scores,
    fit_decoder, fit_platt, load_runs,
)
from eeg_bci.loading import DATA_DIR, IMAGINED_RUNS, REAL_RUNS


def held_out_probabilities(per_run):
    """P(right) for each trial of the last run, one array per method."""
    *train, (test_x, _) = per_run
    x = np.concatenate([a for a, _ in train])
    y = np.concatenate([b for _, b in train])
    scores = decision_scores(fit_decoder(x, y), test_x)
    _, shuffled = cross_val_predict(x, y)
    (x0, y0), (x1, y1) = train
    by_run = np.concatenate([decision_scores(fit_decoder(x1, y1), x0),
                             decision_scores(fit_decoder(x0, y0), x1)])
    lines = {"raw score": (1.0, 0.0), "shuffled folds": fit_platt(shuffled, y),
             "run by run": fit_platt(by_run, y)}
    return {name: 1 / (1 + np.exp(-(a * scores + b))) for name, (a, b) in lines.items()}


def calibration_gap(confidence, correct, n_bins=5):
    bins = np.minimum(((confidence - 0.5) * 2 * n_bins).astype(int), n_bins - 1)
    return sum((bins == k).mean() * abs(confidence[bins == k].mean() - correct[bins == k].mean())
               for k in np.unique(bins))


def main():
    subjects = sorted({int(p.name[1:4]) for p in DATA_DIR.glob("S*R*.edf")})
    p_right, is_right = {}, []
    for s in subjects:
        for runs in (REAL_RUNS, IMAGINED_RUNS):
            per_run, times, _, _ = load_runs(s, runs, DEFAULT_BAND)
            per_run = [(crop(x, times, DEFAULT_WINDOW), y) for x, y in per_run]
            for name, p in held_out_probabilities(per_run).items():
                p_right.setdefault(name, []).append(p)
            is_right.append(per_run[-1][1] == "right")
    is_right = np.concatenate(is_right)

    print(f"{len(is_right)} held-out trials from {len(subjects)} subjects, two tasks each.\n")
    print(f"{'method':16}{'accuracy':>9}{'confidence':>12}{'gap':>7}{'Brier':>8}"
          "   when at least 80% sure")
    for name, parts in p_right.items():
        p = np.concatenate(parts)
        confidence, correct = np.maximum(p, 1 - p), (p > 0.5) == is_right
        sure = confidence >= 0.8
        print(f"{name:16}{correct.mean():9.1%}{confidence.mean():12.1%}"
              f"{calibration_gap(confidence, correct):7.3f}{np.mean((p - is_right) ** 2):8.3f}"
              f"   {correct[sure].sum()}/{sure.sum()} right ({correct[sure].mean():.0%}),"
              f" stated {confidence[sure].mean():.0%}")


if __name__ == "__main__":
    main()
