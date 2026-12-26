"""Prediction history: a small SQLite database, written with plain SQL.

Three tables, each fact stored once:

  subjects     one row per volunteer
  trials       one row per recorded trial, with the true hand
  predictions  one row per guess the decoder made about a trial

A prediction points at its trial (trial_id) and a trial points at its subject
(subject_id). Whether a guess was right is not stored: it is worked out in the
query by comparing the prediction with its trial, so the two can't disagree.

SQLite keeps the whole database in one file and ships with Python, so there is
no server to run. Values are always passed as ? parameters, never pasted into
the SQL text, which is what prevents SQL injection.
"""
import csv
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from eeg_bci.decoder import (
    DEFAULT_BAND, DEFAULT_WINDOW, crop, cross_val_predict, cross_val_proba, load_runs,
)
from eeg_bci.loading import DATA_DIR, IMAGINED_RUNS, REAL_RUNS

DB_PATH = Path(os.environ.get("EEG_DB", DATA_DIR.parent / "predictions.db"))
TASKS = {"real": REAL_RUNS, "imagined": IMAGINED_RUNS}
# The 900 baseline predictions, saved so the app can load them in an instant
# instead of retraining. scripts/build_database.py --export writes this file.
BASELINE_CSV = DATA_DIR.parent / "figures" / "baseline_predictions.csv"

# Where a prediction came from.
BASELINE = "cross-validation"   # one per trial, made by a decoder that never saw it
GAME = "game"                   # a round of "Read my mind" in the app
API = "api"                     # POST /predict/recorded

SCHEMA = """
CREATE TABLE IF NOT EXISTS subjects (
    subject_id  INTEGER PRIMARY KEY,
    code        TEXT NOT NULL UNIQUE              -- e.g. 'S007'
);

CREATE TABLE IF NOT EXISTS trials (
    trial_id    INTEGER PRIMARY KEY,
    subject_id  INTEGER NOT NULL REFERENCES subjects(subject_id),
    task        TEXT NOT NULL CHECK (task IN ('real', 'imagined')),
    run         INTEGER NOT NULL,                 -- recording run (3, 4, 7, ...)
    trial_no    INTEGER NOT NULL,                 -- 1, 2, ... within the run
    true_hand   TEXT NOT NULL CHECK (true_hand IN ('left', 'right')),
    UNIQUE (subject_id, run, trial_no)
);

CREATE TABLE IF NOT EXISTS predictions (
    prediction_id   INTEGER PRIMARY KEY,
    trial_id        INTEGER NOT NULL REFERENCES trials(trial_id),
    source          TEXT NOT NULL CHECK (source IN ('cross-validation', 'game', 'api')),
    predicted_hand  TEXT NOT NULL CHECK (predicted_hand IN ('left', 'right')),
    p_right         REAL NOT NULL CHECK (p_right BETWEEN 0 AND 1),
    score           REAL NOT NULL,
    player_guess    TEXT CHECK (player_guess IN ('left', 'right')),  -- game only
    created_at      TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP          -- UTC
);

-- Finding a trial's predictions is the most common lookup.
CREATE INDEX IF NOT EXISTS idx_predictions_trial ON predictions(trial_id);

-- At most one cross-validation prediction per trial, so filling the table
-- twice can't double-count.
CREATE UNIQUE INDEX IF NOT EXISTS idx_one_baseline_per_trial
    ON predictions(trial_id) WHERE source = 'cross-validation';
"""


@contextmanager
def connect(path=None):
    """Open the database (creating it if needed); commit on success, undo on error."""
    conn = sqlite3.connect(path or DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys = ON")   # off by default in SQLite
        conn.executescript(SCHEMA)
        with conn:
            yield conn
    finally:
        conn.close()


# --------------------------------------------------------------- writing ----

def add_trials(conn, subject, task, run, true_hands):
    """Register one run's trials. Safe to call again: existing rows are kept."""
    conn.execute("INSERT OR IGNORE INTO subjects (subject_id, code) VALUES (?, ?)",
                 (int(subject), f"S{subject:03d}"))
    conn.executemany(
        """INSERT INTO trials (subject_id, task, run, trial_no, true_hand)
           VALUES (?, ?, ?, ?, ?)
           ON CONFLICT (subject_id, run, trial_no) DO NOTHING""",
        [(int(subject), task, int(run), k, str(hand)) for k, hand in enumerate(true_hands, 1)])


def save_prediction(conn, subject, run, trial_no, source, predicted_hand, p_right, score,
                    player_guess=None):
    """Store one prediction and return its id. The trial must already exist."""
    row = conn.execute(
        "SELECT trial_id FROM trials WHERE subject_id = ? AND run = ? AND trial_no = ?",
        (int(subject), int(run), int(trial_no))).fetchone()
    if row is None:
        raise LookupError(f"No trial {trial_no} in S{subject:03d} run {run}.")
    return conn.execute(
        """INSERT INTO predictions
               (trial_id, source, predicted_hand, p_right, score, player_guess)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (row["trial_id"], source, str(predicted_hand), float(p_right), float(score),
         player_guess)).lastrowid


def fill_baseline(conn, subjects):
    """Predict every recorded trial once and store the result.

    Each trial is predicted by a decoder trained without it (the same 5-fold
    split as the app's "Trial by trial" tab). Subjects and tasks that are
    already complete are skipped. Returns the number of predictions added.
    """
    added = 0
    for subject in subjects:
        for task, runs in TASKS.items():
            missing, total = conn.execute(
                """SELECT COUNT(*) - COUNT(p.prediction_id), COUNT(*)
                   FROM trials t
                   LEFT JOIN predictions p
                          ON p.trial_id = t.trial_id AND p.source = 'cross-validation'
                   WHERE t.subject_id = ? AND t.task = ?""", (int(subject), task)).fetchone()
            n_runs = conn.execute(
                "SELECT COUNT(DISTINCT run) FROM trials WHERE subject_id = ? AND task = ?",
                (int(subject), task)).fetchone()[0]
            if total and not missing and n_runs == len(runs):
                continue
            per_run, times, _, _ = load_runs(subject, runs, DEFAULT_BAND)
            x = crop(np.concatenate([t for t, _ in per_run]), times, DEFAULT_WINDOW)
            y = np.concatenate([labels for _, labels in per_run])
            hands, scores = cross_val_predict(x, y)
            p_right = cross_val_proba(x, y)
            keys = [(run, k) for run, (_, labels) in zip(runs, per_run)
                    for k in range(1, len(labels) + 1)]
            for run, (_, labels) in zip(runs, per_run):
                add_trials(conn, subject, task, run, labels)
            conn.execute(
                """DELETE FROM predictions
                   WHERE source = 'cross-validation' AND trial_id IN
                         (SELECT trial_id FROM trials WHERE subject_id = ? AND task = ?)""",
                (int(subject), task))
            for (run, k), hand, p, s in zip(keys, hands, p_right, scores):
                save_prediction(conn, subject, run, k, BASELINE, hand, p, s)
            added += len(keys)
    return added


def load_baseline(conn, path=None):
    """Fill the baseline from the saved CSV. Trials that already have a baseline
    prediction are left alone. Returns the number of predictions added."""
    before = count_by_source(conn).get(BASELINE, 0)
    with open(path or BASELINE_CSV, newline="") as f:
        rows = list(csv.DictReader(f))
    conn.executemany("INSERT OR IGNORE INTO subjects (subject_id, code) VALUES (:subject_id, :code)",
                     [{**r, "code": f"S{int(r['subject_id']):03d}"} for r in rows])
    conn.executemany(
        """INSERT INTO trials (subject_id, task, run, trial_no, true_hand)
           VALUES (:subject_id, :task, :run, :trial_no, :true_hand)
           ON CONFLICT (subject_id, run, trial_no) DO NOTHING""", rows)
    conn.executemany(
        """INSERT INTO predictions (trial_id, source, predicted_hand, p_right, score)
           SELECT trial_id, 'cross-validation', :predicted_hand, :p_right, :score
           FROM trials
           WHERE subject_id = :subject_id AND run = :run AND trial_no = :trial_no
           ON CONFLICT DO NOTHING""",
        [{**r, "p_right": float(r["p_right"]), "score": float(r["score"])} for r in rows])
    return count_by_source(conn).get(BASELINE, 0) - before


def export_baseline(conn, path=None):
    """Write the baseline predictions to the CSV that load_baseline reads."""
    cursor = conn.execute(
        """SELECT t.subject_id, t.task, t.run, t.trial_no, t.true_hand, p.predicted_hand,
                  ROUND(p.p_right, 4) AS p_right, ROUND(p.score, 4) AS score
           FROM predictions p JOIN trials t ON t.trial_id = p.trial_id
           WHERE p.source = 'cross-validation'
           ORDER BY t.subject_id, t.run, t.trial_no""")
    with open(path or BASELINE_CSV, "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow([column[0] for column in cursor.description])
        writer.writerows(cursor)


# --------------------------------------------------------------- reading ----

def accuracy_by_subject(conn, source=BASELINE):
    """Accuracy per subject and task, best first."""
    return [dict(r) for r in conn.execute(
        """SELECT s.code AS subject, t.task,
                  COUNT(*) AS predictions,
                  SUM(p.predicted_hand = t.true_hand) AS correct,
                  AVG(p.predicted_hand = t.true_hand) AS accuracy
           FROM predictions p
           JOIN trials t   ON t.trial_id = p.trial_id
           JOIN subjects s ON s.subject_id = t.subject_id
           WHERE p.source = ?
           GROUP BY s.subject_id, t.task
           ORDER BY accuracy DESC, subject, t.task""", (source,))]


def recent_predictions(conn, limit=50, subject=None, task=None, source=None):
    """Newest predictions first. Each filter is skipped when it is None."""
    return [dict(r) for r in conn.execute(
        """SELECT p.prediction_id, p.created_at, p.source, s.code AS subject, t.task,
                  t.run, t.trial_no, t.true_hand, p.predicted_hand,
                  p.predicted_hand = t.true_hand AS correct,
                  p.p_right, p.player_guess
           FROM predictions p
           JOIN trials t   ON t.trial_id = p.trial_id
           JOIN subjects s ON s.subject_id = t.subject_id
           WHERE (:subject IS NULL OR s.subject_id = :subject)
             AND (:task IS NULL OR t.task = :task)
             AND (:source IS NULL OR p.source = :source)
           ORDER BY p.prediction_id DESC
           LIMIT :limit""",
        {"subject": subject, "task": task, "source": source, "limit": limit})]


def count_by_source(conn):
    """How many predictions are stored, e.g. {'cross-validation': 900, 'game': 12}."""
    return {r["source"]: r["n"] for r in conn.execute(
        "SELECT source, COUNT(*) AS n FROM predictions GROUP BY source")}


def player_vs_decoder(conn):
    """All game rounds ever played: (rounds, player correct, decoder correct)."""
    return tuple(conn.execute(
        """SELECT COUNT(*),
                  COALESCE(SUM(p.player_guess = t.true_hand), 0),
                  COALESCE(SUM(p.predicted_hand = t.true_hand), 0)
           FROM predictions p JOIN trials t ON t.trial_id = p.trial_id
           WHERE p.source = 'game'""").fetchone())
