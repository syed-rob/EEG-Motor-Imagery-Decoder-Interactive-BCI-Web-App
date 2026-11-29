"""Step 5: decoding accuracy for every subject, real vs imagined movement.

Usage:  .venv/bin/python scripts/decode_all.py

For each subject and task (default decoder: 8-30 Hz, 0.5-2.5 s, 4 CSP filters)
it reports three accuracies:
  - cv seed 0 : one 5-fold cross-validation, the split the app's game uses
  - cv mean   : mean (and range) over 10 different random 5-fold splits
  - run-out   : train on two runs, test on the third, averaged over the 3 runs

Chance is 50%. With 45 trials a coin-flipper reaches 64% only 5% of the time
(one-sided binomial test); with 20 tests (10 subjects x 2 tasks), a Bonferroni
correction raises that to 73%. Saves figures/decoding_accuracy.png and
figures/decoding_results.csv.
"""
import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import binomtest, ttest_1samp, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from eeg_bci.decoder import (
    DEFAULT_BAND, DEFAULT_N_FILTERS, DEFAULT_WINDOW, N_SEEDS, chance_threshold,
    crop, leave_one_run_out, load_runs, repeated_cv_accuracy,
)
from eeg_bci.loading import DATA_DIR, IMAGINED_RUNS, REAL_RUNS

CONDITIONS = {"real": REAL_RUNS, "imagined": IMAGINED_RUNS}
COLORS = {"real": "#eb6834", "imagined": "#2a78d6"}   # validated colorblind-safe pair


def evaluate(subject, runs):
    per_run, times, _, _ = load_runs(subject, runs, DEFAULT_BAND)
    per_run = [(crop(x, times, DEFAULT_WINDOW), y) for x, y in per_run]
    trials = np.concatenate([x for x, _ in per_run])
    labels = np.concatenate([y for _, y in per_run])
    cv = repeated_cv_accuracy(trials, labels, DEFAULT_N_FILTERS)
    n = len(labels)
    return {
        "n": n,
        "n_left": int((labels == "left").sum()),
        "cv_seed0": cv[0],
        "cv_mean": cv.mean(), "cv_min": cv.min(), "cv_max": cv.max(),
        "p_seed0": binomtest(int(round(cv[0] * n)), n, 0.5, alternative="greater").pvalue,
        "run_out": leave_one_run_out(per_run, DEFAULT_N_FILTERS).mean(),
    }


def mark(acc, thr, thr_corrected):
    return "**" if acc >= thr_corrected else "*" if acc >= thr else ""


def main():
    subjects = sorted({int(p.name[1:4]) for p in DATA_DIR.glob("S*R*.edf")})
    rows = []
    for s in subjects:
        for cond, runs in CONDITIONS.items():
            if sys.stdout.isatty():
                print(f"  scoring S{s:03d} {cond}...", end="\r", flush=True)
            rows.append({"subject": f"S{s:03d}", "condition": cond, **evaluate(s, runs)})
    if sys.stdout.isatty():
        print(" " * 40, end="\r")

    n = rows[0]["n"]
    n_tests = len(rows)
    thr = chance_threshold(n)
    thr_c = chance_threshold(n, n_tests=n_tests)

    print(f"Default decoder: {DEFAULT_BAND[0]:g}-{DEFAULT_BAND[1]:g} Hz, "
          f"{DEFAULT_WINDOW[0]:g}-{DEFAULT_WINDOW[1]:g} s, {DEFAULT_N_FILTERS} CSP filters.")
    print(f"Chance 50%.  * = cv mean >= {thr:.1%} (p<0.05),  "
          f"** = >= {thr_c:.1%} (Bonferroni, {n_tests} tests).\n")
    header = (f"{'subject':8}{'task':10}{'n':>4}{'L/R':>7}{'cv seed0':>10}{'p':>8}"
              f"{'cv mean [min-max]':>22}{'run-out':>9}")
    print(header)
    print("-" * len(header))
    for r in rows:
        spread = f"{r['cv_mean']:.1%} [{r['cv_min']:.0%}-{r['cv_max']:.0%}]"
        print(f"{r['subject']:8}{r['condition']:10}{r['n']:4d}"
              f"{r['n_left']:>4}/{r['n'] - r['n_left']:<2}{r['cv_seed0']:10.0%}"
              f"{r['p_seed0']:8.3f}{spread:>20}{mark(r['cv_mean'], thr, thr_c):2}"
              f"{r['run_out']:9.0%}")

    print("\nAcross subjects (cv mean over seeds):")
    means = {}
    for cond in CONDITIONS:
        a = np.array([r["cv_mean"] for r in rows if r["condition"] == cond])
        means[cond] = a
        t = ttest_1samp(a, 0.5, alternative="greater")
        print(f"  {cond:9} mean {a.mean():.1%} (sd {a.std(ddof=1):.1%}); "
              f"{(a >= thr).sum()}/{len(a)} >= {thr:.1%}, {(a >= thr_c).sum()}/{len(a)} >= {thr_c:.1%}; "
              f"vs 50%: t({len(a) - 1}) = {t.statistic:.2f}, one-sided p = {t.pvalue:.3f}")
    w = wilcoxon(means["real"], means["imagined"])
    print(f"  real vs imagined (paired Wilcoxon): p = {w.pvalue:.3f}")

    figures = ROOT / "figures"
    figures.mkdir(exist_ok=True)
    with open(figures / "decoding_results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k: (round(v, 4) if isinstance(v, float) else v)
                          for k, v in r.items()} for r in rows)

    plot(rows, subjects, thr, thr_c, figures / "decoding_accuracy.png")
    print(f"\nsaved {figures / 'decoding_accuracy.png'}")
    print(f"saved {figures / 'decoding_results.csv'}")


def plot(rows, subjects, thr, thr_c, out):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(subjects))
    width = 0.38
    for k, cond in enumerate(CONDITIONS):
        sub = [r for r in rows if r["condition"] == cond]
        mean = np.array([r["cv_mean"] for r in sub])
        err = np.array([mean - [r["cv_min"] for r in sub], [r["cv_max"] for r in sub] - mean])
        pos = x + (k - 0.5) * (width + 0.02)
        ax.bar(pos, mean, width, color=COLORS[cond],
               label=f"{cond} movement")
        ax.errorbar(pos, mean, yerr=err, fmt="none", ecolor="#333", elinewidth=1, capsize=2)
        ax.scatter(pos, [r["run_out"] for r in sub], marker="D", s=28, color="white",
                   edgecolor="#222", linewidth=1.2, zorder=3,
                   label="train on 2 runs, test on the 3rd" if k == 1 else None)
    for y, text, style in ((0.5, "chance 50%", ":"),
                           (thr, f"p<0.05: {thr:.1%}", "--"),
                           (thr_c, f"corrected: {thr_c:.1%}", "-")):
        ax.axhline(y, color="#777", lw=1, ls=style, zorder=0)
        ax.text(len(subjects) - 0.45, y, f" {text}", va="center", fontsize=8, color="#444")
    ax.set_xticks(x, [f"S{s:03d}" for s in subjects])
    ax.set_xlim(-0.6, len(subjects) - 0.4)
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_ylabel("Left vs right accuracy")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title(f"Decoding accuracy per subject: bars = mean of {N_SEEDS} random 5-fold splits, "
                 "whiskers = min-max", fontsize=10, loc="left", pad=28)
    ax.legend(fontsize=8, loc="upper left", ncol=3, frameon=False, bbox_to_anchor=(0, 1.1))
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
