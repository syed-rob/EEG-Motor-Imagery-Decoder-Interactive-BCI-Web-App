"""Checks the SQLite prediction history on a small database with known answers."""
import sqlite3

import numpy as np
import pytest

from eeg_bci import audit, history
from tests.test_decoder import synthetic


@pytest.fixture
def db(tmp_path):
    """S001 imagined run 4 = left, right, left, right. The decoder gets 3 of 4;
    the player, who played two of the trials, gets 1 of 2."""
    path = tmp_path / "test.db"
    with history.connect(path) as conn:
        history.add_trials(conn, 1, "imagined", 4, ["left", "right", "left", "right"])
        for k, hand in enumerate(["left", "right", "right", "right"], 1):
            history.save_prediction(conn, 1, 4, k, history.BASELINE, hand, 0.5, 0.0)
        history.save_prediction(conn, 1, 4, 1, history.GAME, "left", 0.2, -1.0, "left")
        history.save_prediction(conn, 1, 4, 2, history.GAME, "right", 0.9, 2.0, "left")
    return path


def test_accuracy_query_matches_hand_count(db):
    with history.connect(db) as conn:
        assert history.accuracy_by_subject(conn) == [
            {"subject": "S001", "task": "imagined", "predictions": 4, "correct": 3,
             "accuracy": 0.75}]


def test_player_vs_decoder_counts_only_game_rounds(db):
    with history.connect(db) as conn:
        assert history.player_vs_decoder(conn) == (2, 1, 2)
        assert history.count_by_source(conn) == {"cross-validation": 4, "game": 2}


def test_player_vs_decoder_is_zero_before_any_game(tmp_path):
    with history.connect(tmp_path / "empty.db") as conn:
        assert history.player_vs_decoder(conn) == (0, 0, 0)


def test_recent_predictions_newest_first_with_filters(db):
    with history.connect(db) as conn:
        rows = history.recent_predictions(conn, limit=2)
        assert [r["trial_no"] for r in rows] == [2, 1]
        assert rows[0]["player_guess"] == "left" and rows[0]["correct"] == 1
        assert len(history.recent_predictions(conn, source="cross-validation")) == 4
        assert history.recent_predictions(conn, subject=2) == []
        assert history.recent_predictions(conn, task="real") == []


def test_adding_the_same_trials_twice_keeps_one_copy(db):
    with history.connect(db) as conn:
        history.add_trials(conn, 1, "imagined", 4, ["left", "right", "left", "right"])
        assert conn.execute("SELECT COUNT(*) FROM trials").fetchone()[0] == 4


def test_second_baseline_prediction_for_a_trial_is_rejected(db):
    with pytest.raises(sqlite3.IntegrityError), history.connect(db) as conn:
        history.save_prediction(conn, 1, 4, 1, history.BASELINE, "left", 0.5, 0.0)


@pytest.mark.parametrize("bad", [
    dict(predicted_hand="foot"), dict(p_right=1.5), dict(source="made up"),
])
def test_database_rejects_impossible_values(db, bad):
    values = dict(source=history.API, predicted_hand="left", p_right=0.5, score=0.0) | bad
    with pytest.raises(sqlite3.IntegrityError), history.connect(db) as conn:
        history.save_prediction(conn, 1, 4, 1, **values)


def test_foreign_keys_are_enforced(db):
    with pytest.raises(sqlite3.IntegrityError), history.connect(db) as conn:
        conn.execute("""INSERT INTO predictions (trial_id, source, predicted_hand, p_right, score)
                        VALUES (999, 'api', 'left', 0.5, 0)""")


def test_unknown_trial_is_an_error(db):
    with history.connect(db) as conn, pytest.raises(LookupError):
        history.save_prediction(conn, 1, 4, 99, history.API, "left", 0.5, 0.0)


def test_failed_transaction_leaves_nothing_behind(db):
    with pytest.raises(RuntimeError), history.connect(db) as conn:
        history.save_prediction(conn, 1, 4, 1, history.API, "left", 0.5, 0.0)
        raise RuntimeError("crash halfway")
    with history.connect(db) as conn:
        assert "api" not in history.count_by_source(conn)


def test_fill_baseline_stores_each_trial_once_and_can_be_repeated(tmp_path, monkeypatch):
    def fake_runs(subject, runs, band):
        x, y = synthetic(n_per_class=30)
        # one third of the trials per run, at 160 Hz from the cue onwards
        parts = np.array_split(np.random.default_rng(0).permutation(len(y)), 3)
        return [(x[i], y[i]) for i in parts], 0.5 + np.arange(x.shape[-1]) / 160, None, 160

    monkeypatch.setattr(history, "load_runs", fake_runs)
    with history.connect(tmp_path / "test.db") as conn:
        assert history.fill_baseline(conn, [1]) == 120        # 60 trials x 2 tasks
        assert history.fill_baseline(conn, [1]) == 0
        rows = history.accuracy_by_subject(conn)
        assert [r["predictions"] for r in rows] == [60, 60]
        assert min(r["accuracy"] for r in rows) > 0.9          # easy synthetic data
        # a lost prediction is noticed and that task is filled again
        conn.execute("DELETE FROM predictions WHERE prediction_id = 1")
        assert history.fill_baseline(conn, [1]) == 60
        assert history.count_by_source(conn) == {"cross-validation": 120}


def test_saved_baseline_loads_once_and_matches_the_published_results(tmp_path):
    published = audit.read_csv_claims()
    with history.connect(tmp_path / "test.db") as conn:
        assert history.load_baseline(conn) == 900
        assert history.load_baseline(conn) == 0
        rows = history.accuracy_by_subject(conn)
        assert len(rows) == 20
        for r in rows:
            claim = published[int(r["subject"][1:]), r["task"]]
            assert r["accuracy"] == pytest.approx(claim["cv_seed0"], abs=0.0001)


def test_export_then_load_gives_the_same_predictions(db, tmp_path):
    with history.connect(db) as conn:
        history.export_baseline(conn, tmp_path / "saved.csv")
        before = history.accuracy_by_subject(conn)
    with history.connect(tmp_path / "copy.db") as conn:
        assert history.load_baseline(conn, tmp_path / "saved.csv") == 4
        assert history.accuracy_by_subject(conn) == before
