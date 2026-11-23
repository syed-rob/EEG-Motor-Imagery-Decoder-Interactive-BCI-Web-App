# 02-120-Project-EEG-

EEG motor-imagery analysis and brain-computer interface demo (PhysioNet
eegmmidb, subjects S001–S010, runs 3/4/7/8/11/12). The EDF recordings are in
`data/` (each about 2.6 MB, 172 MB total), so the app needs no downloads.

## The app (`app.py`)

*Can a computer tell which hand you're imagining moving, just from your brainwaves?*

- **Read my mind**: guess left or right hand from one EEG trial, then see the
  decoder's guess and the truth, with a running score of you vs the decoder.
- **Tune the decoder**: sliders for frequency band, time window and number of
  CSP filters retrain the decoder live; shows the accuracy change and topomaps
  of the CSP patterns.
- **Brain movie**: animated scalp map of mu/beta power over time for one trial
  or the average of one hand's trials.
- **Trial by trial**: the decoder's score for every trial, true vs predicted.
- **Leaderboard**: decoder accuracy for all 10 subjects, real vs imagined.

The decoder (`eeg_bci/decoder.py`) is Common Spatial Patterns + log band power
+ linear discriminant analysis, written in NumPy. Accuracy is always 5-fold
cross-validated, so no trial is predicted by a model that trained on it.

## Run the app locally

```
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Go to https://share.streamlit.io and sign in with GitHub.
2. Click **Create app** → **Deploy a public app from GitHub**.
3. Repository: `syed-rob/02-120-Project-EEG-`, branch: `main`, main file: `app.py`.
4. Under **Advanced settings**, pick the newest Python version offered.
5. Click **Deploy**.
