"""Checks the FastAPI inference endpoint (api.py).

Most tests swap in a decoder fitted on the synthetic trials from
test_decoder.py (channel 0 loud = left, channel 1 loud = right), so the right
answer is known. The last test runs the real pipeline on one subject's
held-out run.
"""
import numpy as np
import pytest
from fastapi.testclient import TestClient

import api
from eeg_bci.decoder import cross_val_predict, fit_decoder, fit_platt
from tests.test_decoder import synthetic

client = TestClient(api.app)


@pytest.fixture
def synthetic_model(monkeypatch):
    trials, labels = synthetic()
    model = fit_decoder(trials, labels, n_filters=2)
    _, scores = cross_val_predict(trials, labels, n_filters=2)
    model["platt"] = fit_platt(scores, labels)
    monkeypatch.setattr(api, "get_model", lambda subject, task: model)
    monkeypatch.setattr(api, "N_TIMES", trials.shape[2])
    test_x, test_y = synthetic(n_per_class=10, seed=1)   # unseen trials
    return test_x, test_y


def post(trials, subject=1, task="imagined"):
    if isinstance(trials, np.ndarray):
        trials = trials.tolist()
    return client.post("/predict", json={"subject": subject, "task": task, "trials": trials})


def test_health_and_models():
    assert client.get("/health").json() == {"status": "ok"}
    info = client.get("/models").json()
    assert info["input_shape"] == ["n_trials", 64, 320]
    assert set(info["tasks"]) == {"real", "imagined"}
    assert info["held_out_run"] == {"real": 11, "imagined": 12}


def test_predict_labels_unseen_synthetic_trials(synthetic_model):
    test_x, test_y = synthetic_model
    r = post(test_x)
    assert r.status_code == 200
    preds = r.json()["predictions"]
    assert len(preds) == len(test_y)
    assert np.mean([p["label"] for p in preds] == test_y) > 0.9


def test_confidence_is_probability_of_predicted_label(synthetic_model):
    test_x, _ = synthetic_model
    for p in post(test_x).json()["predictions"]:
        assert 0.5 <= p["confidence"] <= 1
        assert 0 <= p["p_right"] <= 1
        expected = p["p_right"] if p["label"] == "right" else 1 - p["p_right"]
        assert p["confidence"] == pytest.approx(expected)


@pytest.mark.parametrize("bad", [
    np.zeros((2, 5, 200)),        # wrong channel count (model has 6)
    np.zeros((6, 200)),           # one trial without the trial axis
    np.zeros((0, 6, 200)),        # no trials
    np.random.default_rng(0).normal(size=(1, 6, 800)),   # not cut to the decoder's window
    np.full((1, 6, 200), 5.0),    # flat signal: nothing to decode
])
def test_predict_rejects_wrong_shape(synthetic_model, bad):
    assert post(bad).status_code == 422


def test_predict_rejects_ragged_trials(synthetic_model):
    ragged = [[[0.0, 1.0], [0.0]] + [[0.0, 1.0]] * 4]
    assert post(ragged).status_code == 422


def test_predict_rejects_unknown_subject_and_task():
    assert post(np.zeros((1, 64, 320)), subject=999).status_code == 404
    assert post(np.zeros((1, 64, 320)), task="dreamed").status_code == 422


def test_real_held_out_run_end_to_end():
    """S007 imagined decodes at ~90% in run-out tests; on its held-out run the
    API trained on the other two runs should do clearly better than chance."""
    ex = client.get("/example/7/imagined", params={"n": 15}).json()
    assert ex["run"] == 12
    assert np.shape(ex["trials"]) == (15, 64, 320)
    r = client.post("/predict", json={"subject": 7, "task": "imagined",
                                      "trials": ex["trials"]})
    labels = [p["label"] for p in r.json()["predictions"]]
    assert np.mean(np.array(labels) == np.array(ex["labels"])) >= 0.7


# ---------------------------------------------------------------- history ----

@pytest.fixture
def temp_db(tmp_path, monkeypatch):
    monkeypatch.setattr(api.history, "DB_PATH", tmp_path / "test.db")


def test_recorded_prediction_is_saved_and_listed(temp_db):
    body = {"subject": 7, "task": "imagined", "trial_no": 3}
    r = client.post("/predict/recorded", json=body)
    assert r.status_code == 201
    saved = r.json()
    rows = client.get("/history", params={"subject": 7, "source": "api"}).json()
    assert len(rows) == 1
    assert rows[0]["prediction_id"] == saved["prediction_id"]
    assert (rows[0]["run"], rows[0]["trial_no"]) == (12, 3)
    assert rows[0]["predicted_hand"] == saved["label"]
    assert rows[0]["true_hand"] == saved["true_hand"]
    accuracy = client.get("/history/accuracy", params={"source": "api"}).json()
    assert accuracy[0]["accuracy"] == float(saved["label"] == saved["true_hand"])


def test_history_starts_empty_and_plain_predict_is_not_stored(temp_db, synthetic_model):
    test_x, _ = synthetic_model
    assert post(test_x).status_code == 200
    assert client.get("/history").json() == []


@pytest.mark.parametrize("change, status", [
    ({"trial_no": 0}, 422), ({"trial_no": 99}, 404), ({"subject": 999}, 404)])
def test_recorded_rejects_bad_requests(temp_db, change, status):
    body = {"subject": 7, "task": "imagined", "trial_no": 1} | change
    assert client.post("/predict/recorded", json=body).status_code == status


def test_history_rejects_bad_filters(temp_db):
    assert client.get("/history", params={"limit": 0}).status_code == 422
    assert client.get("/history", params={"source": "made up"}).status_code == 422
