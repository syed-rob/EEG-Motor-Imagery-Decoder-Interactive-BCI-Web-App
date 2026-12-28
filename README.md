# EEG Motor-Imagery Decoder & Interactive BCI Web App

[![tests](https://github.com/syed-rob/EEG-Motor-Imagery-Decoder-Interactive-BCI-Web-App/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/syed-rob/EEG-Motor-Imagery-Decoder-Interactive-BCI-Web-App/actions/workflows/tests.yml)

![EEG Motor-Imagery Decoder & Interactive BCI Web App](figures/cover.png)

**Live app: https://mind-to-motion.streamlit.app**

*Can a computer tell which hand someone is imagining moving, from one 2-second brainwave
recording?* This project is a brain-computer interface you can play against: a decoder written
from scratch in NumPy, served through a web app, a REST API and a SQL database.

## Highlights

- **Decoder built from the math up.** Common Spatial Patterns, linear discriminant analysis and
  confidence calibration are written directly in NumPy, not taken from a machine-learning
  library. It reaches **90% and 96%** on the two people whose imagined movements decode best,
  and averages 61.7% over all 10.
- **Honest evaluation.** Every accuracy is measured on trials the decoder never trained on, with
  repeated and nested cross-validation, a held-out recording run and a shuffled-label control.
- **Interactive web app** with a guess-the-hand game, live retraining and animated scalp maps.
- **REST API** (FastAPI) with input validation and automatic docs.
- **SQL database** (SQLite) of 900+ predictions in three linked tables.
- **AI agent** that can check the published accuracies against the raw recordings, with code that
  refuses any report its measurements contradict.
- **97 automated tests**, plus a script that recomputes all 20 published accuracies from the
  recordings. GitHub runs both on every change.

**Built with** Python, NumPy, SciPy, SQLite, FastAPI, Streamlit, Plotly, Matplotlib, MNE,
the Claude API and pytest. I directed, reviewed and tested the work, and
[Claude Code](#how-i-used-claude-code) helped write the code.

<table>
  <tr>
    <td width="50%" valign="top"><b>Guess the hand, then see the decoder's answer</b><br><img src="figures/app_game.png" alt="The game: brain activity from one trial, with the player's and the decoder's guesses"></td>
    <td width="50%" valign="top"><b>Watch the brain respond</b><br><img src="figures/app_movie.png" alt="Animated scalp map of beta power"></td>
  </tr>
  <tr>
    <td width="50%" valign="top"><b>Compare all 10 volunteers</b><br><img src="figures/app_leaderboard.png" alt="Leaderboard of decoding accuracy per volunteer"></td>
    <td width="50%" valign="top"><b>Browse the predictions, straight from SQL</b><br><img src="figures/app_history.png" alt="Prediction history table with filters"></td>
  </tr>
</table>

## How it fits together

```mermaid
flowchart TD
    EDF[("60 EEG recordings<br>data/")] --> LOAD["Load and filter<br>loading.py, erd.py"]
    LOAD --> DEC["Decoder: CSP + LDA<br>decoder.py"]
    DEC --> APP["Web app<br>app.py"]
    DEC --> API["REST API<br>api.py"]
    APP <--> DB[("SQLite<br>history.py")]
    API <--> DB
    EDF --> AUDIT["Accuracy checks<br>audit.py"]
    DB --> AUDIT
    AUDIT <--> AGENT["AI agent<br>agent.py"]
```

| Folder | What's in it |
|---|---|
| `eeg_bci/` | The library: loading, filtering, decoder, scalp maps, database, checks and agent |
| `scripts/` | Command-line tools that reproduce every number and figure here |
| `tests/` | 97 tests |
| `docs/` | [How the code works](docs/how_it_works.md), step by step in plain language |

**Try it:** play with the [live app](https://mind-to-motion.streamlit.app), or
[run it on your own computer](#run-it-on-your-own-computer).

## The science in one paragraph

When you move a hand, or only imagine moving it, the 8–30 Hz "mu" and "beta" rhythms
over the opposite side of the brain get weaker for a moment (event-related
desynchronization, ERD). Electrode C3 sits over the left hemisphere (right hand), C4 over
the right (left hand). This program measures that drop and trains a decoder that looks at
one trial it has never seen and guesses "left" or "right". A brain-computer interface
works the same way when it moves a cursor for someone who is paralysed.

## The data

[PhysioNet EEG Motor Movement/Imagery Dataset v1.0.0](https://physionet.org/content/eegmmidb/1.0.0/)
(Schalk et al. 2004, open access): 64 scalp electrodes recorded at 160 Hz. In each trial a
target appears on the left or right of a screen, and the volunteer opens and closes that
fist (runs 3, 7, 11: **real** movement) or only imagines doing it (runs 4, 8, 12:
**imagined**). This repo uses subjects S001–S010: 3 runs × 15 trials = 45 trials per
subject and task, about 22 per hand. The recordings are in `data/`
(60 files, 154 MB), so nothing needs downloading.

## How the decoder works

The ERD measurement, CSP and the classifier are written directly in NumPy (`eeg_bci/`). Libraries
are used only to read the EDF files (MNE), for the band-pass filter (SciPy Butterworth)
and for the eigenvalue solver (SciPy `eigh`).

1. **Load** each EDF file into a NumPy array (electrodes × time) with the cue times and
   left/right labels (`loading.py`).
2. **Band-pass** to 8–30 Hz so only the mu and beta rhythms remain (`erd.py`).
3. **Cut** a 2-second window, 0.5–2.5 s after each cue (`decoder.py`).
4. **CSP (Common Spatial Patterns):** from the left and right trials' average covariance
   matrices, solve a generalized eigenvalue problem to find 4 electrode weightings whose
   power differs most between the two hands.
5. **Band power:** the log of the power through each of those 4 filters gives 4 numbers
   per trial.
6. **Classify** with linear discriminant analysis (LDA): a weighted sum of the 4 numbers,
   above 0 means "right", below 0 means "left". Platt scaling turns that score into a
   calibrated confidence.

Steps 4–6 are always fit on training trials only and scored on held-out trials.

## The app (`app.py`)

- **Read my mind**: guess left or right hand from one EEG trial, then see the
  decoder's guess, its calibrated confidence and the truth, with a running
  score of you vs the decoder.
- **Tune the decoder**: sliders for frequency band, time window and number of
  CSP filters retrain the decoder live, with topomaps of the CSP patterns. A
  nested cross-validation shows what self-tuning honestly gains.
- **Brain movie**: animated scalp map of mu/beta power over time for one trial
  or the average of one hand's trials.
- **Trial by trial**: the decoder's score for every trial, true vs predicted.
- **Leaderboard**: decoder accuracy for all 10 subjects, real vs imagined,
  averaged over 10 cross-validation splits, plus accuracy on a held-out run.
- **History**: browse and filter the predictions stored in the SQLite database,
  with accuracy per volunteer computed in SQL.

Every tab measures accuracy the same way: the mean of 10 random 5-fold splits, plus
training on two recording runs and testing on the third. The confidence is Platt-calibrated
inside the training data. In cross-validation, guesses it calls 50-60% sure are right 54% of the
time, and guesses it calls at least 80% sure are right 91% of the time.

## The inference API (`api.py`)

A FastAPI service puts the same decoder behind HTTP. Start it with
`.venv/bin/uvicorn api:app`, then open http://127.0.0.1:8000/docs to try every
endpoint in the browser.

| Endpoint | What it does |
|---|---|
| `POST /predict` | Takes preprocessed trials and returns, for each trial, the predicted hand, a calibrated confidence, P(right) and the raw LDA score |
| `GET /example/{subject}/{task}?n=5` | Real trials from the held-out run, already preprocessed, with their true labels |
| `POST /predict/recorded` | Predicts one trial of the held-out run and saves the result to the database |
| `GET /history?subject=7&source=api` | Stored predictions, newest first, with optional filters |
| `GET /history/accuracy` | Accuracy per subject and task, computed in SQL |
| `GET /models` | The subjects and tasks it can decode, and the input format it expects |
| `GET /health` | Liveness check |

"Preprocessed" means what the decoder trains on: all 64 channels in microvolts,
band-passed 8–30 Hz, cut 0.5–2.5 s after the cue, so each trial is 64 × 320 samples.
`/predict` returns a 422 error for any other shape, for NaN values, or for a completely flat signal. Example request:

```json
{"subject": 7, "task": "imagined", "trials": [[[0.12, -0.53, ...], ...]]}
```

The response looks like this:

```json
{"subject": 7, "task": "imagined",
 "predictions": [{"label": "right", "confidence": 0.87, "p_right": 0.87, "score": 1.9}]}
```

There is one decoder per subject and task. Each is fitted on the first two
recording runs only, and `/example` serves trials from the third, so the API
always predicts trials the decoder never trained on. On S002 imagined, it gets
12 of 15 held-out trials right. Confidence uses Platt scaling fitted on
out-of-fold scores of the training trials, the same as in the app. On the held-out run it
is still too confident: guesses it calls at least 80% sure are right 74% of the time
(35 of 47). `scripts/check_calibration.py` measures this and an alternative, and
[docs §4](docs/how_it_works.md) explains the choice.

## The prediction history (`eeg_bci/history.py`)

Predictions are stored in a SQLite database with three tables, written in plain SQL:

```
subjects                trials                       predictions
--------                ------                       -----------
subject_id  PK  <----   subject_id  FK               prediction_id   PK
code                    trial_id    PK       <----   trial_id        FK
                        task, run, trial_no          source, predicted_hand
                        true_hand                    p_right, score
                                                     player_guess, created_at
```

`scripts/build_database.py` stores one prediction for each of the 900 recorded trials
(10 subjects × 2 tasks × 45), each made by a decoder that never saw that trial. Rounds
played in the app and calls to `/predict/recorded` add more. Whether a prediction was
right is not stored but computed by joining it with its trial:

```sql
SELECT s.code, t.task, COUNT(*) AS predictions,
       AVG(p.predicted_hand = t.true_hand) AS accuracy
FROM predictions p
JOIN trials t   ON t.trial_id = p.trial_id
JOIN subjects s ON s.subject_id = t.subject_id
WHERE p.source = 'cross-validation'
GROUP BY s.subject_id, t.task
ORDER BY accuracy DESC;
```

The app loads those 900 from `figures/baseline_predictions.csv`, so visitors don't wait for
training, and `scripts/accuracy_agent.py --no-ai` checks the stored values against the recordings.

The database is a local file, `predictions.db`, that is not in git. On the live site it is
rebuilt whenever the server restarts, so game rounds played there are not permanent.

## The accuracy agent (`eeg_bci/agent.py`)

An AI agent that checks whether the accuracy numbers in this README hold up against the
raw recordings. A Claude model gets five tools, four that run checks and one that
hands in the report, and decides what to look into:

| Tool | What it does |
|---|---|
| `recompute_accuracy` | Retrains and retests the decoder from the EDF files and compares with the README and `decoding_results.csv` |
| `inspect_recordings` | Reports sampling rate, channels and left/right cue counts in the raw files |
| `shuffle_control` | Scrambles the labels; accuracy should fall to about 50%, or answers are leaking |
| `check_database` | Compares the stored true hands and the SQL accuracy with the recordings |
| `submit_report` | Hands in the final report, with a verdict and explanation for each subject and task |

The model picks the checks and explains the results, but it can't change a number: a report
that skips a subject, or whose verdict contradicts the measurement, is refused and sent back.
Only summary numbers are sent to the model, never the EEG. Recomputing uses this project's own
decoder, so it catches stale or mistyped numbers; the shuffle control is what tests for leakage.

The same checks also run without any AI, free and offline:

```
.venv/bin/python scripts/accuracy_agent.py --no-ai
```

All 20 published accuracies match the recordings, and S007 imagined falls from 96% to 44% when
the labels are scrambled. To run the agent itself (paid Claude API):

```
.venv/bin/pip install -r requirements-agent.txt
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
.venv/bin/python scripts/accuracy_agent.py --subjects 2 7
```

## Results

Left vs right decoding accuracy with the default decoder (8-30 Hz, 0.5-2.5 s after
the cue, 4 CSP filters), 45 trials per subject and task. **cv mean** is the mean of
10 random 5-fold cross-validation splits, with the range in brackets. **run-out**
trains on two recording runs and tests on the third. Chance is 50%. ★ = above 64.4%
(p < 0.05, one-sided binomial). ★★ = above 73.3% (Bonferroni-corrected for 20 tests).

| Subject | Real: cv mean | Real: run-out | Imagined: cv mean | Imagined: run-out |
|---|---|---|---|---|
| S001 | 56.9% [49-69] | 64% | 73.1% [67-80] ★ | 76% |
| S002 | 52.4% [44-62] | 56% | 90.0% [87-93] ★★ | 91% |
| S003 | 53.8% [44-62] | 56% | 58.7% [49-64] | 58% |
| S004 | 49.6% [44-58] | 58% | 54.4% [40-62] | 56% |
| S005 | 51.3% [40-67] | 51% | 62.7% [56-73] | 62% |
| S006 | 44.7% [31-56] | 47% | 35.1% [27-40] | 47% |
| S007 | 86.2% [78-91] ★★ | 84% | 96.0% [93-98] ★★ | 89% |
| S008 | 39.1% [31-47] | 51% | 53.6% [44-60] | 64% |
| S009 | 43.3% [33-56] | 42% | 30.4% [18-40] | 38% |
| S010 | 75.6% [69-84] ★★ | 69% | 63.3% [56-73] | 64% |
| **Mean** | **55.3%** | | **61.7%** | |

![Decoding accuracy per subject](figures/decoding_accuracy.png)

**Summary.** Single-trial left/right decoding works very well for some people: S002
and S007 imagined at 90-96%, which carries over to a held-out recording run. It
doesn't work for most. Across the 10 subjects neither average is significantly above
chance (one-sided t-test vs 50%: imagined p = 0.055, real p = 0.14), which matches
the "BCI inefficiency" reported in the literature.

- **Real movement did not decode better than imagined, contrary to my hypothesis.**
  Real movement gives a *stronger* ERD, but on both hemispheres at once, so there is
  less left-vs-right difference to decode. Imagery gives a weaker but one-sided drop
  (61.7% vs 55.3%; the difference is not significant, Wilcoxon p = 0.28).
- **Below-chance scores (S006, S009 imagined) are not a bug.** With shuffled labels
  the pipeline scores 52% ± 8%, so it has no built-in bias. These subjects' decoders
  fit their training trials (~90%) but not new ones. That is overfitting with 64
  channels and ~36 training trials when there is no real signal.

Reproduce with `.venv/bin/python scripts/decode_all.py` (about 10 s). It also writes
`figures/decoding_results.csv`. `scripts/channel_check.py` (about 15 s) checks that the
well-decoded subjects decode just as well from the 21 motor-strip electrodes alone (e.g. S002
imagined 92.2%), so the decoder doesn't depend on visual signals from the back of the head. [`docs/how_it_works.md`](docs/how_it_works.md)
explains the full pipeline and these results in detail.

## Validation checks and what I found

I planned four ways to check the model before building it. Here is each one and the result.

| Check | Where | Result |
|---|---|---|
| **Science:** imagining the right hand lowers mu/beta more at C3 than C4, and the reverse for the left hand | `scripts/plot_erd.py`, [docs §3](docs/how_it_works.md) | **Yes for imagery.** S002 imagined mu ERD: right hand C3 −61% vs C4 −23%; left hand C4 −51% vs C3 −26%. Averaged over the 10 volunteers, the drop opposite the hand is about 13 points bigger than on the same side. Not every person shows it (S001 drops more at C3 for both hands). |
| **Science:** real movement gives a stronger ERD than imagined | [docs §7](docs/how_it_works.md) | **Yes**, about 24% vs 12% mean mu drop at C3/C4. But real movement drops on *both* sides, so it decodes *worse* (55.3% vs 61.7%). I did not measure the post-movement beta rebound. |
| **Solved by hand:** a 10 Hz sine whose amplitude halves gives ERD = −75%; no change gives 0% | `tests/test_erd.py` | **Pass** (−75%, 0% and +125% within 1 point, also after the 8–13 Hz band-pass). Band-pass keeps 10 Hz and removes 2 Hz and 40 Hz; the Laplacian cancels activity shared by all electrodes (`tests/test_spatial.py`). |
| **Solved by hand:** clearly separable synthetic left/right data decodes at ~100% | `tests/test_decoder.py` | **Pass** (> 90% required). |
| **Negative control:** shuffled left/right labels give ~50% | `tests/test_decoder.py`, [docs §7](docs/how_it_works.md) | **Pass.** The test checks it on synthetic data. On real EEG, 200 label shuffles give about 52% ± 8%. |
| **Published values:** per-subject imagery accuracy about 60–85% | Results table above | **Partly.** Mean 61.7%, at the bottom of that range. 3 of 10 subjects fall inside it (S001, S005, S010), 2 are above it (S002 90%, S007 96%), and 5 are below 60%. The spread between people is wider than the range I expected. |

## Run it on your own computer

You need Python 3.12 or newer and git.

```
git clone https://github.com/syed-rob/EEG-Motor-Imagery-Decoder-Interactive-BCI-Web-App.git
cd EEG-Motor-Imagery-Decoder-Interactive-BCI-Web-App
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Then:

| What | Command | Time |
|---|---|---|
| Run the app (opens in your browser) | `.venv/bin/streamlit run app.py` | ~10 s to start |
| Run the inference API (docs at http://127.0.0.1:8000/docs) | `.venv/bin/uvicorn api:app` | ~2 s to start |
| Run the tests | `.venv/bin/python -m pytest` | ~10 s |
| Fill the prediction database | `.venv/bin/python scripts/build_database.py` | ~10 s |
| Check the published accuracies (no AI) | `.venv/bin/python scripts/accuracy_agent.py --no-ai` | ~15 s |
| Decoding table and figure above | `.venv/bin/python scripts/decode_all.py` | ~10 s |
| Motor-strip-only check | `.venv/bin/python scripts/channel_check.py` | ~15 s |
| Is the confidence honest on a new recording? | `.venv/bin/python scripts/check_calibration.py` | ~5 s |
| ERD curves at C3/C4 for one subject | `.venv/bin/python scripts/plot_erd.py 2 mu` | a few s |

On Windows, use `.venv\Scripts\python` instead of `.venv/bin/python`.

## Tests

`.venv/bin/python -m pytest` runs 97 tests, about 10 s. Most use synthetic data with
known answers; a few run the real pipeline on S007's recordings. The database tests use a
temporary file, and the agent tests use a scripted stand-in for the AI model, so they are
free and offline.

<details>
<summary>Deploy your own copy on Streamlit Community Cloud</summary>

1. Go to https://share.streamlit.io and sign in with GitHub.
2. Click **Create app** → **Deploy a public app from GitHub**.
3. Repository: `syed-rob/EEG-Motor-Imagery-Decoder-Interactive-BCI-Web-App`, branch: `main`, main file: `app.py`.
4. Under **Advanced settings**, pick the newest Python version offered.
5. Click **Deploy**.

</details>

## How I used Claude Code

I built this project with [Claude Code](https://code.claude.com/docs), an AI coding tool.

- **Me:** I decided what to build, directed the work, reviewed it and tested it.
- **Claude Code:** wrote code to my direction, reviewed code and created tests.

The results don't rest on trusting either of us: the tests and the accuracy check above can be
rerun by anyone.
