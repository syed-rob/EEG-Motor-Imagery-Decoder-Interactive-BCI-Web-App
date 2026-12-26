"""FastAPI inference endpoint for the left/right hand decoder.

Run:   .venv/bin/uvicorn api:app --reload
Docs:  http://127.0.0.1:8000/docs  (interactive, try the endpoints in the browser)

POST /predict takes preprocessed EEG trials and returns a predicted hand and a
calibrated confidence for each one. "Preprocessed" means exactly what the
decoder is trained on: all 64 channels in microvolts, band-passed to 8-30 Hz,
and cut 0.5-2.5 s after the cue (2 s at 160 Hz = 320 samples per channel).
GET /example/{subject}/{task} returns trials in that format to try it with.

One decoder per subject and task (CSP + LDA from eeg_bci/decoder.py, default
settings). It is fitted on the first two recording runs only; the third run is
held out, and /example serves trials from it, so the predictions you see are
for trials the decoder never trained on (the README's "run-out" test).
POST /predict/recorded predicts one of those trials and saves the result to the
SQLite history (eeg_bci/history.py), which GET /history and /history/accuracy read.
Confidence comes from Platt scaling fitted on out-of-fold scores of the
training trials, as in the app.
"""
from functools import lru_cache
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from eeg_bci import history
from eeg_bci.decoder import (
    DEFAULT_BAND, DEFAULT_N_FILTERS, DEFAULT_WINDOW, crop, cross_val_predict,
    decision_scores, fit_decoder, fit_platt, load_runs,
)
from eeg_bci.loading import DATA_DIR, IMAGINED_RUNS, REAL_RUNS

TASKS = {"real": REAL_RUNS, "imagined": IMAGINED_RUNS}
SUBJECTS = sorted({int(p.name[1:4]) for p in DATA_DIR.glob("S*R*.edf")})
FS = 160.0
N_CHANNELS = 64
N_TIMES = int(round((DEFAULT_WINDOW[1] - DEFAULT_WINDOW[0]) * FS))   # 320

Task = Literal["real", "imagined"]
Source = Literal["cross-validation", "game", "api"]

app = FastAPI(
    title="EEG motor-imagery decoder",
    description="Left vs right hand from one preprocessed EEG trial "
                "(CSP + LDA in NumPy, PhysioNet eegmmidb S001-S010).",
    version="1.0",
)


# --------------------------------------------------------------- models -----

def _check_subject(subject):
    if subject not in SUBJECTS:
        raise HTTPException(404, f"No data for subject {subject}; choose from {SUBJECTS}.")


def _held_out_split(subject, task):
    """Cropped trials per run; the last run is held out."""
    per_run, times, _, _ = load_runs(subject, TASKS[task], DEFAULT_BAND)
    per_run = [(crop(x, times, DEFAULT_WINDOW), y) for x, y in per_run]
    train_x = np.concatenate([x for x, _ in per_run[:-1]])
    train_y = np.concatenate([y for _, y in per_run[:-1]])
    return train_x, train_y, per_run[-1]


@lru_cache(maxsize=None)
def get_model(subject, task):
    """Fit (once, then cached) the decoder and its calibration."""
    train_x, train_y, _ = _held_out_split(subject, task)
    model = fit_decoder(train_x, train_y, DEFAULT_N_FILTERS)
    _, oof_scores = cross_val_predict(train_x, train_y, DEFAULT_N_FILTERS)
    model["platt"] = fit_platt(oof_scores, train_y)
    model["n_train"] = len(train_y)
    model["train_runs"] = list(TASKS[task][:-1])
    model["held_out_run"] = TASKS[task][-1]
    return model


@lru_cache(maxsize=None)
def get_examples(subject, task):
    _, _, held_out = _held_out_split(subject, task)
    return held_out


# -------------------------------------------------------------- schemas -----

class PredictRequest(BaseModel):
    subject: int = Field(description="Which subject's decoder to use, e.g. 7.", examples=[7])
    task: Task = Field(description="'imagined' or 'real' movement.", examples=["imagined"])
    trials: list[list[list[float]]] = Field(
        description=f"Preprocessed trials, shape (n_trials, {N_CHANNELS} channels, "
                    f"{N_TIMES} samples): microvolts, band-passed "
                    f"{DEFAULT_BAND[0]:g}-{DEFAULT_BAND[1]:g} Hz, "
                    f"{DEFAULT_WINDOW[0]:g}-{DEFAULT_WINDOW[1]:g} s after the cue.")


class Prediction(BaseModel):
    label: Literal["left", "right"]
    confidence: float = Field(description="Calibrated probability of the predicted label (0.5-1).")
    p_right: float = Field(description="Calibrated probability of 'right'.")
    score: float = Field(description="Raw LDA score; > 0 means 'right'.")


class RecordedRequest(BaseModel):
    subject: int = Field(description="Which subject, e.g. 7.", examples=[7])
    task: Task = Field(description="'imagined' or 'real' movement.", examples=["imagined"])
    trial_no: int = Field(ge=1, description="Trial number in the held-out run, from 1.",
                          examples=[1])


class RecordedPrediction(Prediction):
    prediction_id: int
    run: int
    trial_no: int
    true_hand: Literal["left", "right"]


class PredictResponse(BaseModel):
    subject: int
    task: Task
    predictions: list[Prediction]


def _predictions(model, trials):
    scores = decision_scores(model, trials)
    a, b = model["platt"]
    p_right = 1 / (1 + np.exp(-(a * scores + b)))
    return [Prediction(label="right" if p > 0.5 else "left", confidence=float(max(p, 1 - p)),
                       p_right=float(p), score=float(s))
            for p, s in zip(p_right, scores)]


# ------------------------------------------------------------ endpoints -----

@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/models")
def models():
    """What the API can decode and the input format it expects."""
    return {
        "subjects": SUBJECTS,
        "tasks": list(TASKS),
        "input_shape": ["n_trials", N_CHANNELS, N_TIMES],
        "sampling_rate_hz": FS,
        "band_hz": list(DEFAULT_BAND),
        "window_s": list(DEFAULT_WINDOW),
        "n_csp_filters": DEFAULT_N_FILTERS,
        "train_runs": {t: list(r[:-1]) for t, r in TASKS.items()},
        "held_out_run": {t: r[-1] for t, r in TASKS.items()},
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    _check_subject(req.subject)
    try:
        trials = np.asarray(req.trials, dtype=float)
    except ValueError:
        raise HTTPException(422, "trials must be a rectangular 3-D array of numbers.")
    model = get_model(req.subject, req.task)
    n_channels = model["filters"].shape[1]
    if trials.ndim != 3 or trials.shape[0] == 0 or trials.shape[1] != n_channels:
        raise HTTPException(
            422, f"trials must have shape (n_trials, {n_channels}, n_samples); got {trials.shape}.")
    if trials.shape[2] < 2:
        raise HTTPException(422, "each trial needs at least 2 samples per channel.")
    if not np.isfinite(trials).all():
        raise HTTPException(422, "trials contain NaN or infinite values.")
    if (np.ptp(trials, axis=2) == 0).all(axis=1).any():
        raise HTTPException(422, "a trial is completely flat, so there is no signal to decode.")

    return PredictResponse(subject=req.subject, task=req.task,
                           predictions=_predictions(model, trials))


@app.post("/predict/recorded", response_model=RecordedPrediction, status_code=201)
def predict_recorded(req: RecordedRequest):
    """Predict one trial of the held-out run and save the result to the history.

    Only recorded trials are saved: their true hand is known, so the stored
    accuracy means something. Trials sent to /predict are not stored.
    """
    _check_subject(req.subject)
    x, y = get_examples(req.subject, req.task)
    if req.trial_no > len(y):
        raise HTTPException(404, f"The held-out run has trials 1-{len(y)}.")
    k = req.trial_no - 1
    p = _predictions(get_model(req.subject, req.task), x[[k]])[0]
    run = TASKS[req.task][-1]
    with history.connect() as conn:
        history.add_trials(conn, req.subject, req.task, run, y)
        prediction_id = history.save_prediction(
            conn, req.subject, run, req.trial_no, history.API, p.label, p.p_right, p.score)
    return RecordedPrediction(**p.model_dump(), prediction_id=prediction_id, run=run,
                              trial_no=req.trial_no, true_hand=str(y[k]))


@app.get("/history")
def get_history(subject: int | None = None, task: Task | None = None,
                source: Source | None = None, limit: int = Query(50, ge=1, le=1000)):
    """Stored predictions, newest first, with optional filters."""
    with history.connect() as conn:
        return history.recent_predictions(conn, limit, subject, task, source)


@app.get("/history/accuracy")
def get_history_accuracy(source: Source = history.BASELINE):
    """Accuracy per subject and task, computed in SQL from the stored predictions."""
    with history.connect() as conn:
        return history.accuracy_by_subject(conn, source)


@app.get("/example/{subject}/{task}")
def example(subject: int, task: Task, n: int = 5):
    """n trials from the held-out run, preprocessed and ready to POST to /predict,
    with their true labels."""
    _check_subject(subject)
    x, y = get_examples(subject, task)
    n = max(1, min(n, len(y)))
    return {"subject": subject, "task": task, "run": TASKS[task][-1],
            "trials": np.round(x[:n], 4).tolist(), "labels": y[:n].tolist()}
