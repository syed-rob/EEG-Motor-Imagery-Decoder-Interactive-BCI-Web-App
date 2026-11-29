# How the code works

This explains every part of the project in the order the data flows through it, what the
results are, and how to read them. The question is: **can a computer tell which hand someone
is moving or imagining moving, from their EEG?**

The project has two branches that share the same first steps:

```
                              ┌─► spatial.py ─► erd.py ─────────────► ERD curves at C3/C4   (scripts/plot_erd.py)
EDF file ─► loading.py ─► erd.bandpass ─┤                                       + scalp maps (scalp.py, in the app)
 raw EEG     NumPy array      filter     └─► decoder.py: CSP ─► band power ─► LDA ─► left / right guess
                                                                               (scripts/decode_all.py, app.py)
```

- **ERD branch (Steps 1-3):** *does* the brain signal change after the cue, and on which side?
  This is an average over many trials, so it is clear but cannot be used in real time.
- **Decoder branch (Step 4):** can that change be read from *one single trial*? That is what a
  brain-computer interface (BCI) needs.

The data are from the PhysioNet EEG Motor Movement/Imagery dataset: 10 volunteers (S001-S010),
64 electrodes at 160 samples per second. Runs 3, 7 and 11 are **real** movement (opening and closing
the left or right fist). Runs 4, 8 and 12 are **imagined** movement. Each run has about 15 cues,
so each volunteer has **45 trials per task, about 22 per hand**.

---

## 1. `eeg_bci/loading.py`: get the data into NumPy

**`load_run(subject, run)`** opens one file such as `data/S002R04.edf`.

- MNE is used only to read the EDF format. After this line, everything is plain NumPy.
- `signal` is an array of shape **(64 channels, ~20,000 samples)**, about 2 minutes of EEG. It
  is multiplied by 1e6 to turn volts into microvolts.
- Channel names come padded with dots (`"C3.."`), so `.strip(".")` turns them into `"C3"`.
- The file stores **annotations**: a time in seconds plus a code. We keep `T1` (left fist) and
  `T2` (right fist), skip `T0` (rest), and turn each time into a sample number (`seconds × 160`).

**`cut_trials(signal, fs, events, tmin=-1, tmax=4)`** slices out one window per cue.

- For a cue at sample 800, it takes samples 800−160 to 800+640: 1 s before to 4 s after.
- Stacking the windows gives an array of shape **(trials, channels, time)**.
- A cue too close to either end of the recording for a full window is skipped.
- `times` is the matching time axis, from −1.0 to 3.99 s; time 0 is the cue.

## 2. `eeg_bci/spatial.py`: the Laplacian filter

Each electrode picks up activity from a wide area, so C3 and C4 share a lot of the same far-away
signal. That shared signal hides the left/right difference.

```
C3_local = C3 − mean(FC3, C5, C1, CP3)
C4_local = C4 − mean(FC4, C6, C2, CP4)
```

Subtracting the four neighbours removes what they all share and keeps what is local to the hand
area under C3 (left hemisphere, controls the **right** hand) or C4 (right hemisphere, controls the
**left** hand). Without this step, S002's imagined left/right pattern was mostly hidden.

## 3. `eeg_bci/erd.py`: measure ERD

When a hand moves, or a person only imagines moving it, the 8-30 Hz rhythms over the opposite
motor cortex get weaker for a moment. This is **event-related desynchronization (ERD)**.

**`bandpass(signal, fs, 8, 13)`** keeps only the mu rhythm (8-13 Hz; beta is 13-30 Hz). It uses a
Butterworth filter run forward and then backward (`sosfiltfilt`), so the output is not shifted in
time. The whole 2-minute recording is filtered *before* cutting trials, so the filter's start-up
wobble lands outside the trial windows.

**`erd_percent(filtered_trials, times)`** is the ERD formula:

| Step | Code | Shape after |
|---|---|---|
| Power = amplitude squared | `power = trials ** 2` | (trials, channels, time) |
| Average over trials | `power.mean(axis=0)` | (channels, time) |
| Smooth over 0.5 s | `smooth(...)` | (channels, time) |
| Compare to the baseline from −1 to 0 s | `(power − ref) / ref × 100` | (channels, time) |

- **Why square?** A filtered wave goes up and down around zero, so its average is zero. Squaring
  makes every value positive, so the average measures how strong the rhythm is.
- **Why average across trials?** One trial is noisy. Averaging ~22 trials keeps what happens
  reliably after the cue.
- **Why smooth?** A squared 10 Hz wave ripples at 20 Hz. A 0.5 s moving average removes the ripple.
  At the edges, `smooth()` divides by the number of real samples the window covered, instead of
  averaging in zeros.
- **Why divide by the baseline?** Every person and electrode has a different overall power. As a
  percentage, −50% means "half the power of rest" for everyone.

With `per_trial=True` it returns one ERD curve per trial instead, each relative to its own
baseline. The app uses this for single trials. A flat (dead) electrode has no baseline power to
divide by. Its ERD is set to NaN with a warning instead of producing a meaningless huge number.

### ERD results (`scripts/plot_erd.py`)

`scripts/plot_erd.py 2 mu` runs Steps 1-3 for one subject and saves `figures/erd_S002_mu.png`.
Mean ERD 0.5-2.5 s after the cue, Laplacian-filtered:

```
Real movement      left  hand:  C3 -68.3%  C4 -78.3%
Real movement      right hand:  C3 -67.4%  C4 -77.0%
Imagined movement  left  hand:  C3 -25.5%  C4 -51.0%
Imagined movement  right hand:  C3 -61.0%  C4 -22.7%
```

- **Imagined movement is cleanly one-sided.** Imagining the left hand drops power about twice as
  much at C4 as at C3, and the right hand does the reverse: the opposite-side ERD the science
  predicts.
- **Real movement is stronger but on both sides** (70-80% at C3 and C4 alike). Moving a hand also
  involves the other hemisphere (bracing, balance, attention). The bigger ERD fits the proposal's
  prediction, but the missing left/right difference matters for decoding (see Section 7).
- **People differ.** S001 is one-sided only for the right hand; S003 barely shows any ERD.

In the figure, blue is left-hand trials and red is right-hand trials. Solid lines are C3, dashed
lines are C4, and the dotted vertical line is the cue. Below zero means the rhythm weakened.

## 4. `eeg_bci/decoder.py`: guess the hand from one trial

ERD shows the pattern in an *average*. A BCI has to decide from *one* trial, so the decoder
learns which weighted mix of all 64 electrodes separates left from right best.

1. **Filter and crop.** `load_trials` band-passes all 64 channels to 8-30 Hz (mu + beta) and cuts
   trials. `crop` keeps 0.5-2.5 s after the cue, when the ERD is strongest.
2. **CSP (Common Spatial Patterns), `fit_csp`.** For each trial it computes the 64×64 channel
   covariance. Then it solves `C_left w = λ (C_left + C_right) w`. Each solution `w` is a spatial
   filter, a weighted sum of electrodes. λ near 1 means the filtered signal has almost all its
   power in left-hand trials, and λ near 0 means right-hand trials. The 2 most extreme filters
   from each end are kept (4 in total). A little *shrinkage* pulls the covariances towards a
   plain identity matrix: with 64 channels and only ~36 training trials, the raw estimates are
   noisy.
3. **Band-power features, `csp_features`.** The log of each CSP signal's share of the total
   variance. That gives 4 numbers per trial.
4. **LDA (linear discriminant analysis), `fit_lda`.** Draws a straight line through those 4
   numbers: `w·x + b > 0` means "right hand".
5. **Cross-validation, `cross_val_predict`.** The trials are split into 5 groups ("folds") with the
   same left/right mix in each. CSP and LDA are trained on 4 folds and tested on the fifth, five
   times over. So every trial is predicted by a decoder that never saw it, and the accuracy is
   honest.

**Patterns vs filters.** A filter says how to *combine* electrodes. A *pattern* (a row of the
inverse of the filter matrix) says how that source *looks* on the scalp. Patterns are what the
app plots, and for good subjects they light up over C3/C4.

**Evaluation helpers** (added for the results in Section 7):
- `repeated_cv_accuracy`: runs the 5-fold cross-validation with 10 different random splits. With
  45 trials, a single split can be 10-15 points luckier or unluckier than another.
- `leave_one_run_out`: trains on two recording runs and tests on the third. This is closer to real
  BCI use, where the decoder must work on a recording it was not trained on.
- `chance_threshold`: the accuracy a coin-flipper reaches only 5% of the time (one-sided binomial
  test). It can be Bonferroni-corrected for several tests.

## 5. `eeg_bci/scalp.py`: scalp maps

To draw the head from above, each electrode needs a 2D position. `electrode_xy` takes MNE's standard
3D electrode positions and fits a sphere to them. It then "unrolls" the sphere like a map of the
globe seen from above the North Pole: Cz in the middle, nose at the top, ears on radius 1.
`interpolate` fills a smooth grid between the 64 electrodes (cubic, with nearest-neighbour
filling the gaps just inside the outer ring). The app uses these maps for the CSP patterns and
for the animated "brain movie" of ERD.

## 6. `app.py`: the interactive demo

A Streamlit app with five tabs, all for the volunteer and task chosen in the sidebar:

- **Read my mind:** you and the decoder both guess the hand from one trial's mu power at C3 and C4.
  The decoder's guess is from cross-validation, so it never trained on that trial.
- **Tune the decoder:** sliders for the band, time window and number of CSP filters, plus the CSP
  pattern maps. *These scores are optimistic:* if you try many settings and keep the best, part of
  the gain is luck, because the same trials both choose the settings and score them. The default
  settings were fixed in advance, so their score is the fair one.
- **Brain movie:** an animated scalp map of ERD over time.
- **Trial by trial:** the decoder's score for every trial.
- **Leaderboard:** the results in Section 7, averaged over 10 cross-validation splits.

## 7. Results: decoding accuracy for every subject

`scripts/decode_all.py` prints this table and saves `figures/decoding_accuracy.png` and
`figures/decoding_results.csv` (about 10 s). Default decoder: 8-30 Hz, 0.5-2.5 s, 4 CSP
filters. Chance is 50%.

- **cv seed 0:** one 5-fold cross-validation, the split the app's game uses. *p* is a one-sided
  binomial test against 50%.
- **cv mean:** the mean over 10 random 5-fold splits, with the lowest and highest split.
- **run-out:** train on two runs, test on the third, averaged over the three runs.
- On 45 trials, a coin-flipper reaches **64.4%** only 5% of the time (★). Testing 10 subjects ×
  2 tasks = 20 times makes a lucky result likely somewhere, so the Bonferroni-corrected line is
  **73.3%** (★★). Stars refer to the cv mean.

| Subject | Task | cv seed 0 | p | cv mean [range] | run-out |
|---|---|---|---|---|---|
| S001 | real | 53% | 0.383 | 56.9% [49-69] | 64% |
| S001 | imagined | 71% | 0.003 | **73.1%** [67-80] ★ | 76% |
| S002 | real | 53% | 0.383 | 52.4% [44-62] | 56% |
| S002 | imagined | 91% | <0.001 | **90.0%** [87-93] ★★ | 91% |
| S003 | real | 58% | 0.186 | 53.8% [44-62] | 56% |
| S003 | imagined | 62% | 0.068 | 58.7% [49-64] | 58% |
| S004 | real | 58% | 0.186 | 49.6% [44-58] | 58% |
| S004 | imagined | 40% | 0.932 | 54.4% [40-62] | 56% |
| S005 | real | 56% | 0.276 | 51.3% [40-67] | 51% |
| S005 | imagined | 69% | 0.008 | 62.7% [56-73] | 62% |
| S006 | real | 53% | 0.383 | 44.7% [31-56] | 47% |
| S006 | imagined | 36% | 0.982 | 34.9% [27-40] | 47% |
| S007 | real | 87% | <0.001 | **86.2%** [78-91] ★★ | 84% |
| S007 | imagined | 96% | <0.001 | **96.0%** [93-98] ★★ | 89% |
| S008 | real | 40% | 0.932 | 39.1% [31-47] | 51% |
| S008 | imagined | 49% | 0.617 | 53.6% [44-60] | 64% |
| S009 | real | 38% | 0.964 | 43.3% [33-56] | 42% |
| S009 | imagined | 40% | 0.932 | 30.7% [18-42] | 38% |
| S010 | real | 84% | <0.001 | **75.6%** [69-84] ★★ | 69% |
| S010 | imagined | 62% | 0.068 | 63.3% [56-73] | 64% |

![Decoding accuracy per subject](../figures/decoding_accuracy.png)

### What the results say

- **The decoder works very well for a few people and not at all for most.** For imagined movement,
  S002 (90%) and S007 (96%) clear even the corrected threshold, and S001 (73.1%) clears the
  uncorrected one. For real movement only S007 (86%) and S010 (76%) do. The rest are close to 50%.
- **On average it is not reliably better than chance.** Across the 10 subjects, the mean is 61.7%
  for imagined movement (one-sided t-test vs 50%: p = 0.055) and 55.3% for real movement
  (p = 0.14). With 10 subjects and this spread (sd 15-21 points), the group result is not
  significant. The honest claim is *"left vs right can be decoded from single trials for some
  people"*, not *"for people in general"*. This matches what BCI research calls **BCI
  inefficiency**: a sizeable minority of people produce no decodable motor-imagery signal with
  standard methods.
- **The train-on-two-runs score agrees** with cross-validation for the good subjects (S002 91%,
  S007 84-89%). So the decoder carries over to a recording it never saw, which is what a real
  BCI needs.

### Real movement was *not* easier to decode, against the proposal

The proposal predicted that real movement would give a stronger signal than imagined movement.
For the ERD itself that is true: real movement weakens the rhythm by 70-80% versus 25-60% for
imagery (Section 3). For *decoding left vs right*, it is the other way round: real 55.3% vs imagined
61.7% on average (the difference is not significant, paired Wilcoxon p = 0.32).

The reason is in the ERD numbers. Real movement weakens the rhythm **on both sides of the brain
at once**, at C3 and C4 alike. The decoder needs a *difference* between left- and right-hand trials,
and a strong but symmetric drop gives it very little. Imagined movement gives a weaker but
**one-sided** drop, which is exactly what CSP picks up. Real movement probably also adds muscle
and movement artifacts that look similar for either hand (not tested here).

### Why are some scores *below* 50%?

S006 imagined (35%) and S009 imagined (31%) are well below chance, which looks like a bug at
first. Two checks say it isn't:

- **No built-in bias.** Shuffling the left/right labels 200 times and re-running cross-validation
  gives scores centred on about 52% with a spread of ±8%. So the pipeline does not push results
  below 50% on its own. Those subjects sit in the lower tail: S006's single-split 36% is lower
  than 97% of the shuffles.
- **The decoder memorises noise.** On its own training trials it scores about 90% for these
  subjects, but on new trials it fails. With 64 electrodes and only ~36 training trials, CSP can
  always find *some* channel mix that separates the training trials. When there is no real
  left/right signal, that mix is noise, and it can point the wrong way for the held-out trials.
  For S009 the train-on-two-runs score is also below chance (38%), which suggests the brain
  signal drifts between recording runs.

Out of 20 results, a few low ones are expected by chance. They are evidence that there is no
usable signal for these subjects, not that the decoder is inverted.

### Caveats

- The thresholds come from a binomial test on 45 trials. The cv mean averages several splits of
  the same 45 trials, so the lines are a guide rather than an exact test.
- The default settings were chosen before looking at these results. Scores from the app's Tune
  tab are optimistic for the reason in Section 6.

## 8. `tests/`: proving the code is right

You can't check ERD or CSP on real brains, because nobody knows the true answer. So the tests build
**synthetic data where the answer is known by hand**. `.venv/bin/python -m pytest` runs all
**38 tests** (about 2 s).

| File | Tests | What they check |
|---|---|---|
| `test_erd.py` | 18 | A 10 Hz sine whose amplitude halves at the cue gives **−75%** ERD, no change gives **0%**, and amplitude ×1.5 gives **+125%**. The baseline averages to exactly 0. Per-trial and pooled ERD agree, and pooled = the baseline-weighted mean of per-trial. Flat electrodes give NaN with a warning, but weak real ones don't. The 8-13 Hz filter keeps 10 Hz and removes 2 Hz and 40 Hz without distorting ERD. `smooth` is correct at the edges. |
| `test_decoder.py` | 12 | On fake trials where channel 0 is loud for left and channel 1 for right, CSP's extreme filters land on exactly those channels, and the decoder scores > 90%. With shuffled labels it stays near chance. Folds keep the left/right mix. Covariances have trace 1. Cropping, the chance thresholds (64.4% and 73.3% for 45 trials), repeated CV and leave-one-run-out work. |
| `test_loading.py` | 4 | `cut_trials` gives the right shapes and labels, takes the right samples (cue at t = 0), and drops cues too close to either edge while keeping a window that exactly fits. |
| `test_spatial.py` | 2 | Activity shared by all electrodes cancels in the Laplacian; activity only at C3 survives and does not leak into C4. |
| `test_scalp.py` | 2 | The flat-head layout puts C3 left of C4, Fz in front of Pz and Cz in the middle. Interpolating a linear field gives that field back. |

**A bug the tests caught:** the first version of the ERD code gave −72% instead of −75%. The
smoothing step averaged zeros in past the edges of the window, which made the baseline look
smaller than it was. The fix divides by how many real samples the window covered.
