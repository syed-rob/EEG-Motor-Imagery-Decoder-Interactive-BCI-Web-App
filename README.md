**Live app: https://mind-to-motion.streamlit.app**

# 02-120-Project-EEG-

EEG motor-imagery analysis and brain-computer interface demo (PhysioNet
eegmmidb, subjects S001–S010, runs 3/4/7/8/11/12). The EDF recordings are in
`data/` (each about 2.6 MB, 172 MB total), so the app needs no downloads.

## The app (`app.py`)

*Can a computer tell which hand you're imagining moving, just from your brainwaves?*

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

The decoder (`eeg_bci/decoder.py`) is Common Spatial Patterns + log band power
+ linear discriminant analysis, written in NumPy. Every accuracy is measured on
trials the decoder never trained on, the same way in every tab: the mean of 10
random 5-fold splits, plus train-on-two-runs, test-on-the-third. Its
confidence is Platt-calibrated inside the training data, so when it says 70%,
it is right about 70% of the time.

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
| S006 | 44.7% [31-56] | 47% | 34.9% [27-40] | 47% |
| S007 | 86.2% [78-91] ★★ | 84% | 96.0% [93-98] ★★ | 89% |
| S008 | 39.1% [31-47] | 51% | 53.6% [44-60] | 64% |
| S009 | 43.3% [33-56] | 42% | 30.7% [18-42] | 38% |
| S010 | 75.6% [69-84] ★★ | 69% | 63.3% [56-73] | 64% |
| **Mean** | **55.3%** | | **61.7%** | |

![Decoding accuracy per subject](figures/decoding_accuracy.png)

**Summary.** Single-trial left/right decoding works very well for some people: S002
and S007 imagined at 90-96%, which carries over to a held-out recording run. It
doesn't work for most. Across the 10 subjects neither average is significantly above
chance (one-sided t-test vs 50%: imagined p = 0.055, real p = 0.14), which matches
the "BCI inefficiency" reported in the literature.

- **Real movement did not decode better than imagined, contrary to the proposal.**
  Real movement gives a *stronger* ERD, but on both hemispheres at once, so there is
  less left-vs-right difference to decode. Imagery gives a weaker but one-sided drop
  (61.7% vs 55.3%; the difference is not significant, Wilcoxon p = 0.32).
- **Below-chance scores (S006, S009 imagined) are not a bug.** With shuffled labels
  the pipeline scores 52% ± 8%, so it has no built-in bias. These subjects' decoders
  fit their training trials (~90%) but not new ones. That is overfitting with 64
  channels and ~36 training trials when there is no real signal.

Reproduce with `.venv/bin/python scripts/decode_all.py` (about 10 s). It also writes
`figures/decoding_results.csv`. `scripts/channel_check.py` (about 15 s) checks that the
well-decoded subjects decode just as well from the 21 motor-strip electrodes alone (e.g. S002
imagined 92.2%), so the decoder doesn't depend on visual signals from the back of the head. [`docs/how_it_works.md`](docs/how_it_works.md)
explains the full pipeline and these results in detail.

## Tests

`.venv/bin/python -m pytest` runs 48 tests on synthetic data with known answers
(about 2 s).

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
