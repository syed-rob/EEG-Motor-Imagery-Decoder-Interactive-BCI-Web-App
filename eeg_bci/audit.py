"""Check the published accuracy numbers against the raw EEG recordings.

These are ordinary functions with fixed answers: no AI here. They are used in
two ways by scripts/accuracy_agent.py: run in order over every subject, or
handed to an AI agent as the tools it investigates with.

"Published" means the results table in README.md and figures/decoding_results.csv.

What this can and can't show: recomputing uses the project's own decoder, so it
catches numbers that are stale, mistyped or don't match the recordings. A
mistake in the decoder itself would show up in both. The shuffle control is
the check for that: with scrambled labels there is nothing to learn, so an
accuracy well above 50% would mean test answers are leaking into training.
"""
import csv
import re

import numpy as np

from eeg_bci import history
from eeg_bci.decoder import (
    DEFAULT_BAND, DEFAULT_WINDOW, accuracy, crop, cross_val_predict, leave_one_run_out,
    load_runs, repeated_cv_accuracy,
)
from eeg_bci.loading import DATA_DIR, load_run

ROOT = DATA_DIR.parent
TASKS = history.TASKS

# Largest difference that rounding alone can explain (plus a hair for floats).
CSV_TOLERANCE = 0.00005 + 1e-9          # stored to 4 decimals
README_CV_TOLERANCE = 0.0005 + 1e-9     # printed as 56.9%
README_RUN_OUT_TOLERANCE = 0.005 + 1e-9  # printed as 64%
SHUFFLE_LIMIT = 0.60   # mean accuracy on scrambled labels should stay under this

README_ROW = re.compile(
    r"^\| (S\d{3}) \| ([\d.]+)% \[[^\]]*\][^|]*\| (\d+)% \| ([\d.]+)% \[[^\]]*\][^|]*\| (\d+)% \|",
    re.MULTILINE)


# ------------------------------------------------------ published numbers ----

def read_csv_claims(path=None):
    """{(subject, task): {'cv_mean', 'cv_seed0', 'run_out', 'n'}} from the CSV."""
    with open(path or ROOT / "figures" / "decoding_results.csv", newline="") as f:
        return {(int(r["subject"][1:]), r["condition"]):
                {"cv_mean": float(r["cv_mean"]), "cv_seed0": float(r["cv_seed0"]),
                 "run_out": float(r["run_out"]), "n": int(r["n"])}
                for r in csv.DictReader(f)}


def read_readme_claims(text=None):
    """{(subject, task): {'cv_mean', 'run_out'}} from the README results table."""
    if text is None:
        text = (ROOT / "README.md").read_text(encoding="utf-8")
    claims = {}
    for code, real_cv, real_out, imag_cv, imag_out in README_ROW.findall(text):
        for task, cv, out in (("real", real_cv, real_out), ("imagined", imag_cv, imag_out)):
            claims[int(code[1:]), task] = {"cv_mean": float(cv) / 100, "run_out": float(out) / 100}
    return claims


# ----------------------------------------------------------------- checks ----

def _load(subject, task):
    per_run, times, _, _ = load_runs(subject, TASKS[task], DEFAULT_BAND)
    return [(crop(x, times, DEFAULT_WINDOW), y) for x, y in per_run]


def _pool(per_run):
    return np.concatenate([x for x, _ in per_run]), np.concatenate([y for _, y in per_run])


def inspect_recordings(subject, task):
    """What is actually in the EDF files: length, sampling rate, channels, cues."""
    runs = []
    for run in TASKS[task]:
        signal, fs, channels, events = load_run(subject, run)
        hands = [hand for _, hand in events]
        runs.append({"run": run, "seconds": round(signal.shape[1] / fs, 1),
                     "sampling_rate_hz": fs, "channels": len(channels),
                     "left_cues": hands.count("left"), "right_cues": hands.count("right"),
                     "flat_channels": int((signal.std(axis=1) == 0).sum())})
    return {"subject": subject, "task": task, "runs": runs}


def recompute_accuracy(subject, task, csv_claims=None, readme_claims=None):
    """Retrain and retest from the recordings, then compare with both published
    sources. `matches` is True only when every number agrees within rounding."""
    in_csv = (read_csv_claims() if csv_claims is None else csv_claims).get((subject, task))
    in_readme = (read_readme_claims() if readme_claims is None else readme_claims).get(
        (subject, task))
    per_run = _load(subject, task)
    x, y = _pool(per_run)
    cv = repeated_cv_accuracy(x, y)
    measured = {"n": len(y), "cv_seed0": float(cv[0]), "cv_mean": float(cv.mean()),
                "run_out": float(leave_one_run_out(per_run).mean())}

    problems = []
    if in_csv is None:
        problems.append("missing from decoding_results.csv")
    else:
        problems += [f"csv {k}: published {in_csv[k]}, measured {measured[k]:.4f}"
                     for k in ("n", "cv_seed0", "cv_mean", "run_out")
                     if abs(in_csv[k] - measured[k]) > CSV_TOLERANCE]
    if in_readme is None:
        problems.append("missing from the README table")
    else:
        problems += [f"README {k}: published {in_readme[k]:.1%}, measured {measured[k]:.1%}"
                     for k, tol in (("cv_mean", README_CV_TOLERANCE),
                                    ("run_out", README_RUN_OUT_TOLERANCE))
                     if abs(in_readme[k] - measured[k]) > tol]
    return {"subject": subject, "task": task,
            "measured": {k: round(v, 4) for k, v in measured.items()},
            "csv": in_csv, "readme": in_readme, "matches": not problems, "problems": problems}


def shuffle_control(subject, task, n_shuffles=20, seed=0):
    """Accuracy after scrambling the left/right labels; should be about 50%."""
    x, y = _pool(_load(subject, task))
    rng = np.random.default_rng(seed)
    accs = []
    for _ in range(n_shuffles):
        shuffled = rng.permutation(y)
        accs.append(accuracy(cross_val_predict(x, shuffled)[0], shuffled))
    mean = float(np.mean(accs))
    return {"subject": subject, "task": task, "n_shuffles": n_shuffles,
            "mean_accuracy": round(mean, 4), "sd": round(float(np.std(accs, ddof=1)), 4),
            "passes": mean < SHUFFLE_LIMIT}


def check_database(subject, task, path=None):
    """Compare the stored true hands with the recordings, and the accuracy SQL
    computes from the stored predictions with a fresh cross-validation."""
    per_run = _load(subject, task)
    x, y = _pool(per_run)
    fresh = accuracy(cross_val_predict(x, y)[0], y)
    recorded = {(run, k): str(hand) for run, (_, hands) in zip(TASKS[task], per_run)
                for k, hand in enumerate(hands, 1)}
    with history.connect(path) as conn:
        stored = {(r["run"], r["trial_no"]): r["true_hand"] for r in conn.execute(
            "SELECT run, trial_no, true_hand FROM trials WHERE subject_id = ? AND task = ?",
            (subject, task))}
        n, in_sql = conn.execute(
            """SELECT COUNT(*), AVG(p.predicted_hand = t.true_hand)
               FROM predictions p JOIN trials t ON t.trial_id = p.trial_id
               WHERE t.subject_id = ? AND t.task = ? AND p.source = 'cross-validation'""",
            (subject, task)).fetchone()
    return {"subject": subject, "task": task, "stored_predictions": n,
            "sql_accuracy": None if in_sql is None else round(in_sql, 4),
            "fresh_accuracy": round(fresh, 4), "labels_match_recordings": stored == recorded,
            "matches": stored == recorded and n == len(y) and abs(in_sql - fresh) < 1e-9}
