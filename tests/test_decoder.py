"""Checks the CSP + LDA decoder on synthetic trials whose answer is known.

Left trials: channel 0 is loud (variance 4), the rest quiet (variance 1).
Right trials: channel 1 is loud instead. A correct CSP must put its extreme
filters on channels 0 and 1, and the decoder must then classify near-perfectly.
"""
import numpy as np
import pytest

from eeg_bci.decoder import (
    accuracy, chance_threshold, covariance, crop, cross_val_predict,
    csp_features, fit_csp, fit_decoder, fit_lda, leave_one_run_out, predict,
    repeated_cv_accuracy, stratified_folds,
)


def synthetic(n_per_class=30, n_channels=6, n_times=200, seed=0):
    rng = np.random.default_rng(seed)
    trials, labels = [], []
    for label, loud in (("left", 0), ("right", 1)):
        for _ in range(n_per_class):
            x = rng.standard_normal((n_channels, n_times))
            x[loud] *= 2.0
            trials.append(x)
            labels.append(label)
    return np.array(trials), np.array(labels)


def test_covariance_has_unit_trace_and_is_symmetric():
    c = covariance(np.random.default_rng(1).standard_normal((5, 300)))
    assert np.trace(c) == pytest.approx(1.0)
    assert np.allclose(c, c.T)


def test_csp_extreme_filters_pick_the_loud_channels():
    trials, labels = synthetic()
    filters, patterns, evals = fit_csp(trials, labels, n_filters=2)
    assert filters.shape == patterns.shape == (2, 6)
    # First filter: most power in right trials -> channel 1. Last: channel 0.
    assert np.argmax(np.abs(patterns[0])) == 1
    assert np.argmax(np.abs(patterns[-1])) == 0
    assert evals[0] < 0.5 < evals[-1]


def test_csp_rejects_odd_filter_count():
    trials, labels = synthetic()
    with pytest.raises(ValueError):
        fit_csp(trials, labels, n_filters=3)


def test_features_shape():
    trials, labels = synthetic()
    filters, _, _ = fit_csp(trials, labels, n_filters=4)
    assert csp_features(trials, filters).shape == (60, 4)


def test_csp_features_stay_finite_for_a_silent_signal():
    trials = np.random.default_rng(5).standard_normal((3, 2, 100))
    trials[0] = 0.0       # every channel silent
    trials[1, 0] = 0.0    # one channel silent
    assert np.isfinite(csp_features(trials, np.eye(2))).all()


def test_lda_matches_a_hand_calculation():
    # Class means 1 and 6; squared residuals sum to 2 + 8 = 10. With N - 2 = 4
    # degrees of freedom the pooled variance is 2.5, so w = (6 - 1) / 2.5 = 2.
    # The line sits halfway between the means, at 3.5, so b = -2 * 3.5 = -7.
    features = np.array([[0.0], [1], [2], [4], [6], [8]])
    w, b = fit_lda(features, ["left"] * 3 + ["right"] * 3, shrinkage=0)
    assert w == pytest.approx([2.0])
    assert b == pytest.approx(-7.0)


def test_decoder_separates_easy_classes():
    trials, labels = synthetic()
    preds, scores = cross_val_predict(trials, labels, n_filters=2)
    assert accuracy(preds, labels) > 0.9
    assert ((scores > 0) == (preds == "right")).all()


def test_decoder_is_near_chance_with_shuffled_labels():
    trials, labels = synthetic(seed=2)
    shuffled = np.random.default_rng(3).permutation(labels)
    preds, _ = cross_val_predict(trials, shuffled, n_filters=2)
    assert accuracy(preds, shuffled) < 0.75


def test_folds_are_stratified_and_cover_every_trial():
    labels = np.array(["left"] * 20 + ["right"] * 25)
    fold_of = stratified_folds(labels, k=5)
    for f in range(5):
        in_fold = labels[fold_of == f]
        assert (in_fold == "left").sum() == 4
        assert (in_fold == "right").sum() == 5


def test_fit_and_predict_returns_labels():
    trials, labels = synthetic()
    model = fit_decoder(trials, labels, n_filters=2)
    assert set(predict(model, trials)) <= {"left", "right"}


def test_crop_keeps_half_open_window():
    times = np.arange(-160, 640) / 160.0
    out = crop(np.zeros((3, 2, len(times))), times, (0.5, 2.5))
    assert out.shape[-1] == 320


def test_chance_threshold_matches_binomial():
    # 45 trials: 29/45 = 64% is the first count a coin reaches < 5% of the time.
    assert chance_threshold(45) == pytest.approx(29 / 45)
    # Bonferroni over 20 tests (alpha 0.0025) needs 33/45 = 73%.
    assert chance_threshold(45, n_tests=20) == pytest.approx(33 / 45)


def test_repeated_cv_gives_one_accuracy_per_seed():
    trials, labels = synthetic()
    accs = repeated_cv_accuracy(trials, labels, n_filters=2, seeds=range(3))
    assert accs.shape == (3,)
    assert (accs > 0.9).all()


def test_leave_one_run_out_tests_each_run_once():
    trials, labels = synthetic()
    order = np.random.default_rng(4).permutation(len(labels))
    runs = [(trials[order[i::3]], labels[order[i::3]]) for i in range(3)]
    accs = leave_one_run_out(runs, n_filters=2)
    assert accs.shape == (3,)
    assert (accs > 0.9).all()


# ------------------------------------------------- calibration and nested CV

from eeg_bci.decoder import cross_val_proba, fit_platt, nested_cv  # noqa: E402


def test_platt_recovers_a_known_logistic_curve():
    rng = np.random.default_rng(0)
    s = rng.normal(0, 3, 4000)
    p_true = 1 / (1 + np.exp(-(0.5 * s - 0.3)))
    labels = np.where(rng.random(4000) < p_true, "right", "left")
    a, b = fit_platt(s, labels)
    assert a == pytest.approx(0.5, abs=0.05)
    assert b == pytest.approx(-0.3, abs=0.1)


def test_platt_stays_finite_when_scores_separate_perfectly():
    a, b = fit_platt(np.array([-3.0, -2, -1, 1, 2, 3]), np.array(["left"] * 3 + ["right"] * 3))
    assert np.isfinite(a) and np.isfinite(b) and a > 0


def test_calibrated_proba_is_confident_on_easy_classes():
    trials, labels = synthetic()
    p = cross_val_proba(trials, labels, n_filters=2)
    assert ((p > 0.5) == (labels == "right")).mean() > 0.9
    assert np.all((p > 0) & (p < 1))


def test_calibrated_proba_is_humble_with_shuffled_labels():
    # No real signal: a calibrated decoder should say "about 50/50", unlike
    # the raw LDA score, which is confidently wrong when it overfits.
    trials, labels = synthetic(n_per_class=25, n_channels=20, n_times=60)
    shuffled = np.random.default_rng(3).permutation(labels)
    p = cross_val_proba(trials, shuffled, n_filters=4)
    assert np.mean(np.abs(p - 0.5)) < 0.15


def _two_band_data(seed=0):
    """Band 'A' carries the left/right signal; band 'B' is pure noise."""
    good, labels = synthetic(n_per_class=20, seed=seed)
    noise = np.random.default_rng(seed + 1).standard_normal(good.shape)
    times = np.arange(good.shape[-1]) / 100.0
    return {"A": good, "B": noise}, labels, times


def test_nested_cv_picks_the_informative_band_without_seeing_test_trials():
    by_band, labels, times = _two_band_data()
    grid = {"band": ["B", "A"], "window": [(0.0, 2.0)], "n_filters": [2]}
    acc, preds, chosen = nested_cv(by_band, labels, times, grid=grid)
    assert [c["band"] for c in chosen] == ["A"] * 5
    assert acc > 0.9 and len(preds) == len(labels)


def test_nested_cv_is_near_chance_when_no_setting_has_signal():
    by_band, labels, times = _two_band_data()
    shuffled = np.random.default_rng(7).permutation(labels)
    grid = {"band": ["A", "B"], "window": [(0.0, 1.0), (1.0, 2.0)], "n_filters": [2, 4]}
    acc, _, _ = nested_cv(by_band, shuffled, times, grid=grid)
    assert acc < chance_threshold(len(labels))
