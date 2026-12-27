"""Step 4: decode left vs right hand from single trials (CSP + band power + LDA).

ERD (step 2) showed that imagining a hand weakens the mu/beta rhythm over the
opposite hemisphere. A decoder turns that into a yes/no guess for one trial:

  1. band-pass all 64 channels (e.g. 8-30 Hz) and cut a window after the cue
  2. CSP (Common Spatial Patterns): find a few weighted sums of channels whose
     power is as different as possible between left and right trials
  3. band power: the log-variance of each CSP signal in the window
  4. LDA: a straight line through feature space separating left from right

Everything here is NumPy plus one SciPy eigen-solver, so each step can be read
line by line. Accuracy is always measured with cross-validation: CSP and LDA
are fitted on training trials only, then asked about trials they never saw.
"""
import numpy as np
from scipy.linalg import eigh
from scipy.stats import binom

from eeg_bci.erd import bandpass
from eeg_bci.loading import load_run, cut_trials

CLASSES = ("left", "right")

DEFAULT_BAND = (8.0, 30.0)     # mu + beta
DEFAULT_WINDOW = (0.5, 2.5)    # seconds after the cue
DEFAULT_N_FILTERS = 4


# ---------------------------------------------------------------- data -----

def load_runs(subject, runs, band, tmin=-1.0, tmax=4.0):
    """Band-passed trials for one subject, kept separate for each run.

    Returns per_run (a list of (trials, labels), one entry per run), times,
    channels, fs.
    """
    per_run = []
    for run in runs:
        signal, fs, channels, events = load_run(subject, run)
        filtered = bandpass(signal, fs, *band)   # filter before cutting
        trials, labels, times = cut_trials(filtered, fs, events, tmin, tmax)
        per_run.append((trials, labels))
    return per_run, times, channels, fs


def load_trials(subject, runs, band, tmin=-1.0, tmax=4.0):
    """All-channel band-passed trials for one subject, pooled over runs.

    Returns trials (n_trials, n_channels, n_times), labels, times, channels, fs.
    """
    per_run, times, channels, fs = load_runs(subject, runs, band, tmin, tmax)
    return (np.concatenate([t for t, _ in per_run]),
            np.concatenate([l for _, l in per_run]), times, channels, fs)


def crop(trials, times, window):
    """Keep the samples with window[0] <= t < window[1]."""
    keep = (times >= window[0]) & (times < window[1])
    return trials[..., keep]


# ----------------------------------------------------------------- CSP -----

def covariance(trial):
    """Channel covariance of one trial, scaled to trace 1 so loud trials
    don't outweigh quiet ones."""
    x = trial - trial.mean(axis=-1, keepdims=True)
    c = x @ x.T
    return c / np.trace(c)


def _shrink(c, amount):
    """Pull a covariance toward a scaled identity. With 64 channels and ~45
    short trials the raw estimate is noisy; a little shrinkage stops CSP
    from fitting that noise."""
    n = c.shape[0]
    return (1 - amount) * c + amount * np.trace(c) / n * np.eye(n)


def fit_csp(trials, labels, n_filters=DEFAULT_N_FILTERS, shrinkage=0.1):
    """Learn CSP spatial filters.

    Solves  C_left w = lambda (C_left + C_right) w.  lambda near 1 means the
    filtered signal has nearly all its power in left trials, near 0 nearly
    all in right trials. We keep n_filters // 2 from each end.

    Returns
    -------
    filters : array (n_filters, n_channels), one spatial filter per row
    patterns : array (n_filters, n_channels), what each filtered source looks
        like on the scalp (the rows of inv(W)); these are what to plot
    eigenvalues : array (n_filters,)
    """
    if n_filters < 2 or n_filters % 2:
        raise ValueError("n_filters must be an even number >= 2")
    labels = np.asarray(labels)
    c_left = _shrink(np.mean([covariance(t) for t in trials[labels == "left"]], axis=0), shrinkage)
    c_right = _shrink(np.mean([covariance(t) for t in trials[labels == "right"]], axis=0), shrinkage)

    evals, w = eigh(c_left, c_left + c_right)   # ascending eigenvalues
    half = n_filters // 2
    pick = np.r_[np.arange(half), np.arange(len(evals) - half, len(evals))]

    # Sources are s = W.T x, so x = inv(W.T) s: the scalp pattern of source i
    # is column i of inv(W.T), which is row i of inv(W).
    patterns = np.linalg.inv(w)                  # row i = pattern of filter i
    return w[:, pick].T, patterns[pick], evals[pick]


def csp_features(trials, filters):
    """Band power of each CSP signal: log of its share of the total variance."""
    z = np.einsum("fc,nct->nft", filters, trials)
    var = np.maximum(z.var(axis=-1), 1e-12)      # a silent signal must not give log(0)
    return np.log(var / var.sum(axis=1, keepdims=True))


# ----------------------------------------------------------------- LDA -----

def fit_lda(features, labels, shrinkage=0.05):
    """Linear discriminant: weights w and bias b so that w.x + b > 0 means
    'right'. Assumes both classes share one covariance (pooled)."""
    labels = np.asarray(labels)
    x0, x1 = features[labels == "left"], features[labels == "right"]
    m0, m1 = x0.mean(axis=0), x1.mean(axis=0)
    residuals = np.vstack([x0 - m0, x1 - m1])
    # Two class means were estimated, so N - 2 degrees of freedom remain.
    pooled = residuals.T @ residuals / max(len(residuals) - 2, 1)
    pooled = _shrink(pooled, shrinkage)
    w = np.linalg.solve(pooled, m1 - m0)
    b = -w @ (m0 + m1) / 2 + np.log(len(x1) / len(x0))
    return w, b


# ------------------------------------------------------------- decoder -----

def fit_decoder(trials, labels, n_filters=DEFAULT_N_FILTERS):
    """CSP + LDA fitted on (already cropped) training trials."""
    filters, patterns, evals = fit_csp(trials, labels, n_filters)
    w, b = fit_lda(csp_features(trials, filters), labels)
    return {"filters": filters, "patterns": patterns, "eigenvalues": evals,
            "w": w, "b": b}


def decision_scores(model, trials):
    """Signed distance from the LDA line; > 0 means 'right'."""
    return csp_features(trials, model["filters"]) @ model["w"] + model["b"]


def predict(model, trials):
    return np.where(decision_scores(model, trials) > 0, "right", "left")


def stratified_folds(labels, k=5, seed=0):
    """Split trial indices into k folds with the same left/right mix in each."""
    rng = np.random.default_rng(seed)
    fold_of = np.empty(len(labels), dtype=int)
    for cls in CLASSES:
        idx = np.flatnonzero(np.asarray(labels) == cls)
        rng.shuffle(idx)
        fold_of[idx] = np.arange(len(idx)) % k
    return fold_of


def cross_val_predict(trials, labels, n_filters=DEFAULT_N_FILTERS, k=5, seed=0):
    """Out-of-fold prediction and score for every trial.

    Each trial is predicted by a decoder that was fitted without it, so the
    accuracy of these predictions is an honest estimate.
    """
    labels = np.asarray(labels)
    fold_of = stratified_folds(labels, k, seed)
    preds = np.empty(len(labels), dtype=object)
    scores = np.empty(len(labels))
    for f in range(k):
        test = fold_of == f
        model = fit_decoder(trials[~test], labels[~test], n_filters)
        scores[test] = decision_scores(model, trials[test])
        preds[test] = np.where(scores[test] > 0, "right", "left")
    return preds.astype(str), scores


def accuracy(preds, labels):
    return float(np.mean(np.asarray(preds) == np.asarray(labels)))


# ---------------------------------------------------------- evaluation -----

N_SEEDS = 10   # repeated cross-validation: one 5-fold split is noisy


def repeated_cv_accuracy(trials, labels, n_filters=DEFAULT_N_FILTERS, k=5,
                         seeds=range(N_SEEDS)):
    """Cross-validated accuracy for several random fold splits.

    With ~45 trials a single 5-fold split can swing by 10-15 points depending
    only on which trials land in which fold, so report the mean of these.
    """
    return np.array([accuracy(cross_val_predict(trials, labels, n_filters, k, seed)[0], labels)
                     for seed in seeds])


def leave_one_run_out(per_run, n_filters=DEFAULT_N_FILTERS):
    """Train on all runs but one, test on the held-out run; one accuracy per run.

    per_run is a list of (trials, labels), already cropped. This is closer to
    real BCI use than shuffled folds: the decoder is tested on a later (or
    earlier) recording than the ones it learned from.
    """
    accs = []
    for i, (test_x, test_y) in enumerate(per_run):
        train_x = np.concatenate([x for j, (x, _) in enumerate(per_run) if j != i])
        train_y = np.concatenate([y for j, (_, y) in enumerate(per_run) if j != i])
        accs.append(accuracy(predict(fit_decoder(train_x, train_y, n_filters), test_x), test_y))
    return np.array(accs)


# --------------------------------------------------------- calibration -----

def fit_platt(scores, labels, n_iter=50):
    """Turn decoder scores into probabilities: P(right) = 1 / (1 + exp(-(a*s + b))).

    The raw LDA score is not a trustworthy log-odds here: with 64 channels and
    ~36 training trials the decoder overfits, so its scores are far too
    confident. Platt scaling fits a and b by logistic regression (Newton's
    method) on scores the decoder produced for trials it did *not* train on.
    The targets are pulled slightly off 0/1 (Platt, 1999), so a perfectly
    separable set still gives finite a and b.
    """
    y = (np.asarray(labels) == "right").astype(float)
    n1, n0 = y.sum(), len(y) - y.sum()
    t = np.where(y == 1, (n1 + 1) / (n1 + 2), 1 / (n0 + 2))
    x = np.c_[scores, np.ones(len(scores))]
    ab = np.zeros(2)
    for _ in range(n_iter):
        p = 1 / (1 + np.exp(-x @ ab))
        grad = x.T @ (p - t)
        hess = x.T @ (x * (p * (1 - p))[:, None]) + 1e-6 * np.eye(2)
        step = np.linalg.solve(hess, grad)
        ab -= step
        if np.abs(step).max() < 1e-8:
            break
    return ab


def cross_val_proba(trials, labels, n_filters=DEFAULT_N_FILTERS, k=5, seed=0, inner_k=5):
    """Calibrated out-of-fold P(right hand) for every trial.

    Uses the same outer folds as cross_val_predict(seed=seed), so the scores
    match. Inside each training set, an inner cross-validation produces scores
    for trials the inner decoder did not see; Platt scaling is fitted on those
    and then applied to the outer test trials. The test trials are never used
    to fit the decoder or the calibration.
    """
    labels = np.asarray(labels)
    fold_of = stratified_folds(labels, k, seed)
    proba = np.empty(len(labels))
    for f in range(k):
        test = fold_of == f
        _, inner_scores = cross_val_predict(trials[~test], labels[~test], n_filters,
                                            inner_k, seed)
        a, b = fit_platt(inner_scores, labels[~test])
        model = fit_decoder(trials[~test], labels[~test], n_filters)
        proba[test] = 1 / (1 + np.exp(-(a * decision_scores(model, trials[test]) + b)))
    return proba


# ------------------------------------------------------------ nested CV -----

TUNING_GRID = {
    "band": [(8.0, 30.0), (8.0, 13.0), (13.0, 30.0)],
    "window": [(0.5, 2.5), (1.0, 3.0), (0.5, 3.5)],
    "n_filters": [4, 2, 6],
}  # defaults first, so ties go to the default settings


def nested_cv(trials_by_band, labels, times, grid=TUNING_GRID, k=5, inner_k=4, seed=0):
    """Honest accuracy for a decoder that tunes its own settings.

    trials_by_band maps each band in grid["band"] to (uncropped) band-passed
    trials. For every outer fold, an inner cross-validation on the training
    trials alone picks the best band, window and number of CSP filters; a
    decoder with those settings is then fitted on all training trials and
    tested on the outer fold. The outer fold never influences the choice, so
    unlike picking the best slider setting by hand, the accuracy is not
    inflated by trying many settings.

    Returns (accuracy, predictions, chosen) where chosen lists the settings
    picked in each outer fold.
    """
    labels = np.asarray(labels)
    fold_of = stratified_folds(labels, k, seed)
    preds = np.empty(len(labels), dtype=object)
    chosen = []
    combos = [(b, w, n) for b in grid["band"] for w in grid["window"] for n in grid["n_filters"]]
    for f in range(k):
        test = fold_of == f
        best, best_acc = None, -1.0
        for band, window, n_filters in combos:
            x = crop(trials_by_band[band][~test], times, window)
            p, _ = cross_val_predict(x, labels[~test], n_filters, inner_k, seed)
            acc = accuracy(p, labels[~test])
            if acc > best_acc:
                best, best_acc = (band, window, n_filters), acc
        band, window, n_filters = best
        model = fit_decoder(crop(trials_by_band[band][~test], times, window),
                            labels[~test], n_filters)
        preds[test] = predict(model, crop(trials_by_band[band][test], times, window))
        chosen.append({"band": band, "window": window, "n_filters": n_filters,
                       "inner_accuracy": best_acc})
    preds = preds.astype(str)
    return accuracy(preds, labels), preds, chosen


def chance_threshold(n, alpha=0.05, n_tests=1):
    """Lowest accuracy on n trials that a coin-flipper reaches with probability
    at most alpha / n_tests (one-sided binomial test, Bonferroni-corrected
    when n_tests > 1)."""
    return (binom.ppf(1 - alpha / n_tests, n, 0.5) + 1) / n
