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
the left or right fist). Runs 4, 8 and 12 are **imagined** movement. Each run has 15 cues, so
each volunteer has **45 trials per task, about 22 per hand**.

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
- **Centred or trailing?** By default the 0.5 s window is centred on each moment, so the curve
  starts dropping 0.25 s *before* the cue, and the end of the baseline picks up some of the
  response. With `causal=True` each point averages only the 0.5 s *before* it: nothing leaks
  backwards in time, at the cost of the curve lagging slightly. The app uses `causal=True`;
  `scripts/plot_erd.py` (the figures below) uses the centred default. Because a trailing window
  needs history, the app cuts its trials from −1.5 s and shows them from −1 s. Otherwise the first
  points would average only a few samples and the curve would jump at −1 s. The baseline then
  effectively draws on −1.5 to 0 s, all of it rest (every cue comes after at least 4.1 s of rest).
- **Why divide by the baseline?** Every person and electrode has a different overall power. As a
  percentage, −50% means "half the power of rest" for everyone.

With `per_trial=True` it returns one ERD curve per trial instead, each relative to its own
baseline. The app uses this for single trials. A flat (dead) electrode has no baseline power to
divide by. Its ERD is set to NaN with a warning instead of producing a meaningless huge number.

### ERD results (`scripts/plot_erd.py`)

`scripts/plot_erd.py 2 mu` runs Steps 1-3 for one subject and saves `figures/erd_S002_mu.png`.
Mean mu ERD 0.5-2.5 s after the cue for **S002**, Laplacian-filtered:

```
Real movement      left  hand:  C3 -68.3%  C4 -78.3%
Real movement      right hand:  C3 -67.4%  C4 -77.0%
Imagined movement  left  hand:  C3 -25.5%  C4 -51.0%
Imagined movement  right hand:  C3 -61.0%  C4 -22.7%
```

- **Imagined movement is cleanly one-sided.** Imagining the left hand drops power about twice as
  much at C4 as at C3, and the right hand does the reverse: the opposite-side ERD the science
  predicts.
- **Real movement is stronger but on both sides** (67-78% at C3 and C4 alike). Moving a hand also
  involves the other hemisphere (bracing, balance, attention). The bigger ERD fits my original
  prediction, but the missing left/right difference matters for decoding (see Section 7).
- **People differ.** S001's imagined ERD is stronger at C3 for *both* hands, so only its
  right-hand trials show the expected side. S003 barely shows any ERD (within about ±7%).
- **Without the Laplacian, S002's imagined pattern disappears.** On the raw C3/C4 electrodes,
  left-hand imagery drops more at C3 (−28%) than at C4 (−11%), the wrong side.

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
app plots. Not all of them sit over C3/C4: for S002, pattern #4 peaks at CP3/CP1/C3 (left motor
cortex), but #1 and #2 peak at O2/PO4/POz, at the back of the head. Section 7 checks what that
means.

**Evaluation helpers** (added for the results in Section 7):
- `repeated_cv_accuracy`: runs the 5-fold cross-validation with 10 different random splits. With
  45 trials, a single split can be 10-15 points luckier or unluckier than another.
- `leave_one_run_out`: trains on two recording runs and tests on the third. This is closer to real
  BCI use, where the decoder must work on a recording it was not trained on.
- `chance_threshold`: the accuracy a coin-flipper reaches only 5% of the time (one-sided binomial
  test). It can be Bonferroni-corrected for several tests.

**Calibrated confidence, `cross_val_proba`.** The LDA score looks like a log-odds, but the decoder
overfits (64 channels, ~36 training trials), so turning the score straight into a probability is
far too confident. Across all 900 trials, guesses that this would call "100% sure" were right only
78% of the time. `fit_platt` fits `P(right) = 1 / (1 + exp(−(a·score + b)))` by logistic
regression (Platt scaling) on scores from an *inner* cross-validation inside each training set,
so the test trials are never used. Afterwards, guesses it calls 50-60% sure are right 54% of the
time, 60-70% → 61%, 70-80% → 64%, 80-90% → 91% and 90%+ → 92%.

**Does the confidence hold up on a new recording?** (`scripts/check_calibration.py`) The numbers
above come from shuffled folds, where training and test trials share recording runs. The API faces
a harder case: it trains on two runs and predicts the third. Over those 300 held-out trials:

| How scores become probabilities | Accuracy | Mean confidence | Calibration gap | Brier score | At least 80% sure |
|---|---|---|---|---|---|
| Raw LDA score | 62.0% | 87.8% | 0.269 | 0.295 | 150 of 220 right |
| Platt on shuffled folds (used) | 65.7% | 63.3% | 0.085 | 0.231 | 35 of 47 right |
| Platt run by run | 60.7% | 57.6% | 0.035 | 0.230 | 12 of 13 right |

The gap is the average distance between stated confidence and actual accuracy. Platt scaling removes
most of it, but the API is still overconfident when it is very sure: about 90% stated against 74%
right. Fitting Platt on scores from one training run predicting the other closes more of the gap.
But each of those decoders learns from only 15 trials, so it is confident far less often, and it got
fewer trials right here. The Brier score, which rewards both accuracy and honest confidence, is the
same for both. That is no clear improvement on 300 trials, so the API keeps the shuffled folds.

**Honest self-tuning, `nested_cv`.** Picking the best slider settings by hand and reporting their
accuracy is optimistic, because the same trials choose the settings and score them. `nested_cv`
fixes this. For each outer test fold, an inner cross-validation on the *training* trials alone
picks the best combination from `TUNING_GRID` (3 bands × 3 windows × 2/4/6 filters). Only then is
a decoder with those settings scored on the outer fold. The result is the accuracy you could
expect from tuning the decoder on a volunteer's own training trials and then using it on new
trials from the same volunteer. For S001 imagined it is 77.8%, against 71.1%
for the default settings on the same folds. The chosen settings change from fold to fold, which
shows how unstable "the best setting" is with 45 trials.

## 5. `eeg_bci/scalp.py`: scalp maps

To draw the head from above, each electrode needs a 2D position. `electrode_xy` takes MNE's standard
3D electrode positions and fits a sphere to them. It then "unrolls" the sphere like a map of the
globe seen from above the North Pole: Cz in the middle, nose at the top. "Up" is the axis of the
10-20 ring (Fpz, T7, Oz, T8 and the electrodes between them), and the ring is scaled onto radius 1
(the drawn head outline). That is EEGLAB's convention, which MNE offers as `sphere="eeglab"`. A
head is longer front-to-back than a sphere, so the scaling is done per direction. C3, C4, Fz and
Pz then land about halfway out, and only T9, T10 and Iz, which sit below the ring, fall clearly
outside the outline. (The first version used a tilted
sphere, which put 20 of the 64 electrodes outside the drawn head.) `interpolate` fills a smooth
grid inside the head (cubic, with nearest-neighbour filling the gaps just inside the outer ring).
It skips electrodes whose value is NaN, so a flat electrode is filled in from its neighbours
instead of showing up as a fake "0% change". The app uses these maps for the CSP patterns and for
the animated "brain movie" of ERD.

## 6. `app.py`: the interactive demo

Every accuracy in the app is measured the same way as Section 7: the mean of 10 random 5-fold
splits, plus train-on-two-runs, test-on-the-third. The game and the trial-by-trial view need one
prediction per trial, so they use the first of those splits (seed 0). Only the open tab runs
(`st.tabs(..., on_change="rerun")`), so a slow tab doesn't delay the first page. The leaderboard and
the history load saved results instead of retraining 20 decoders for every new server.

The app has six tabs. All but the last two use the volunteer and task chosen in the sidebar:

- **Read my mind:** you guess the hand from one trial's mu power at C3 and C4 (Laplacian, as in
  Section 3). The decoder guesses from the same trial in its own way: CSP on all 64 electrodes at
  8-30 Hz (Section 4). Its guess is from cross-validation, so it never trained on that trial.
  After you guess, it shows the decoder's *calibrated* probability. Trials are dealt from a
  shuffled deck, so none repeats until all 45 have been shown. The brain movie hides the game
  trial's hand until you guess, and the trial-by-trial tab doesn't open on it. That tab's chart
  still colours every trial by its true hand, though, so don't look there mid-game.
- **Tune the decoder:** sliders for the band, time window and number of CSP filters. They show
  the 10-split accuracy and the new-run accuracy against the defaults, plus the CSP pattern maps.
  *Slider scores are optimistic:* if you try many settings and keep the best, part of the gain is
  luck. The **"Let the decoder tune itself, honestly"** section runs `nested_cv` and shows the
  honest tuned accuracy, plus the settings chosen in each fold.
- **Brain movie:** an animated scalp map of ERD over time. Trailing smoothing means the response
  can't be pulled earlier than the cue, though single trials still wobble before it. The map uses
  the raw electrodes, with no Laplacian. The mu drop spreads over much of the head, so in **mu**
  the left/right pattern at C3/C4 doesn't show for any of the 10 volunteers. In **beta** it does,
  most clearly for S002 imagined (right hand: C3 −25% vs C4 −8%; left hand: C4 −17% vs C3 −8%)
  and S007 real. This is the reason the game's plot uses the Laplacian and the decoder uses CSP:
  spatial filtering is what pulls the hand signal out.
- **Trial by trial:** the decoder's score and calibrated P(right) for every trial.
- **Leaderboard:** the results in Section 7. Bars are the 10-split mean, diamonds are the
  new-run accuracy.
- **History:** the predictions stored in the SQLite database (Section 9), with filters. Each round
  of the game adds a row.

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
| S006 | imagined | 36% | 0.982 | 35.1% [27-40] | 47% |
| S007 | real | 87% | <0.001 | **86.2%** [78-91] ★★ | 84% |
| S007 | imagined | 96% | <0.001 | **96.0%** [93-98] ★★ | 89% |
| S008 | real | 40% | 0.932 | 39.1% [31-47] | 51% |
| S008 | imagined | 49% | 0.617 | 53.6% [44-60] | 64% |
| S009 | real | 38% | 0.964 | 43.3% [33-56] | 42% |
| S009 | imagined | 40% | 0.932 | 30.4% [18-40] | 38% |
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

### Real movement was *not* easier to decode, against my hypothesis

I predicted that real movement would give a stronger signal than imagined movement.
For the ERD itself that is true. For S002, real movement weakens the rhythm by 67-78% versus
23-61% for imagery (Section 3). Across all 10 volunteers, mu at the Laplacian C3/C4 drops by about
24% on average for real movement versus 12% for imagery. For *decoding left vs right*, it is the
other way round: real 55.3% vs imagined 61.7% on average (the difference is not significant,
paired Wilcoxon p = 0.28).

The reason is in the ERD numbers. Real movement weakens the rhythm **on both sides of the brain
at once**. Averaged over the 10 volunteers, the drop on the side opposite the hand is only about
1.5 points bigger than on the same side for real movement, against about 13 points for imagery.
The decoder needs a *difference* between left- and right-hand trials, and a strong but symmetric
drop gives it very little. Imagined movement gives a weaker but **one-sided** drop, which is
exactly what CSP picks up. Volunteers vary a lot. The two real-movement results that decode well,
S007 (86.2%) and S010 (75.6%), both have a one-sided real-movement ERD. But S005 and S006 do too
and still decode at chance, so a one-sided drop at C3/C4 is needed but not enough. Real movement probably also adds muscle
and movement artifacts that look similar for either hand (not tested here).

### Why are some scores *below* 50%?

S006 imagined (35%) and S009 imagined (30%) are well below chance, which looks like a bug at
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

### Is the decoder reading the motor cortex? (`scripts/channel_check.py`)

In this dataset the target appears on the **left or right of a screen**. Shifting attention to
one side changes the 8-13 Hz *alpha* rhythm over the visual cortex at the back of the head, and
CSP could learn that instead of motor imagery. S002's strongest CSP patterns do peak there
(Section 4). The script reruns the default decoder on three electrode sets (mean of 10 splits,
about 15 s):

| | All 64 | Motor strip (21 FC/C/CP) | Back of head (18 P/PO/O/Iz) |
|---|---|---|---|
| S002 imagined | 90.0% | **92.2%** | 74.0% |
| S007 imagined | 96.0% | **92.4%** | 81.3% |
| S007 real | 86.2% | **88.9%** | 61.3% |
| S010 real | 75.6% | **80.7%** | 59.8% |
| Mean, imagined | 61.7% | 61.8% | 59.9% |
| Mean, real | 55.3% | 60.5% | 58.7% |

- **The motor strip alone is enough.** For every well-decoded result it does as well as all 64
  electrodes (88-92%), so the decoder doesn't *need* anything from the back of the head.
- **But the back of the head isn't empty.** On its own it still reaches 74% for S002 and 81% for
  S007 imagined. Some left/right information is there, possibly from visual attention to the
  side of the screen, or from parietal activity near the motor areas. This experiment can't
  separate the two: the cue is always on the same side as the hand.
- **Fewer electrodes might help real movement** (55.3% → 60.5% on average), plausibly because
  the decoder has less room to overfit. With 10 subjects the difference is not significant
  (paired Wilcoxon p = 0.13), so it's a hint to test, not a result. For imagined movement it
  makes no difference (p = 1.0).

### Caveats

- The thresholds come from a binomial test on 45 trials. The cv mean averages several splits of
  the same 45 trials, so the lines are a guide rather than an exact test.
- The default settings were chosen before looking at these results. Slider scores in the app's
  Tune tab are optimistic for the reason in Section 6; its nested-CV section is not.
- The band-pass filter runs forward and backward, so a little post-cue power leaks into the end
  of the pre-cue baseline (for the 8-13 Hz filter, 90% of the smearing is within ±0.1 s). That's fine offline;
  a real-time BCI would need a causal filter.

## 8. `tests/`: proving the code is right

You can't check ERD or CSP on real brains, because nobody knows the true answer. So the tests build
**synthetic data where the answer is known by hand**. `.venv/bin/python -m pytest` runs all
**97 tests** (about 10 s). The table covers the core library.

| File | Tests | What they check |
|---|---|---|
| `test_erd.py` | 20 | A 10 Hz sine whose amplitude halves at the cue gives **−75%** ERD, no change gives **0%**, and amplitude ×1.5 gives **+125%**. The baseline averages to exactly 0. Per-trial and pooled ERD agree, and pooled = the baseline-weighted mean of per-trial. Flat electrodes give NaN with a warning, but weak real ones don't. The 8-13 Hz filter keeps 10 Hz and removes 2 Hz and 40 Hz without distorting ERD. `smooth` is correct at the edges. Trailing (`causal=True`) smoothing equals the mean of past samples, and unlike centred smoothing it shows no ERD before the cue. |
| `test_decoder.py` | 20 | On fake trials where channel 0 is loud for left and channel 1 for right, CSP's extreme filters land on exactly those channels, and the decoder scores > 90%. With shuffled labels it stays near chance. Folds keep the left/right mix. Covariances have trace 1. LDA matches a worked example solved by hand, and a silent signal gives finite features. Cropping, the chance thresholds (64.4% and 73.3% for 45 trials), repeated CV and leave-one-run-out work. Platt scaling recovers a known logistic curve and stays finite when classes separate perfectly. Calibrated probabilities are confident on easy data and close to 50/50 with shuffled labels (the old raw-score confidence fails this). Nested CV picks the band that carries the signal in every fold, and stays below the chance threshold when no setting has signal. |
| `test_loading.py` | 4 | `cut_trials` gives the right shapes and labels, takes the right samples (cue at t = 0), and drops cues too close to either edge while keeping a window that exactly fits. |
| `test_spatial.py` | 2 | Activity shared by all electrodes cancels in the Laplacian; activity only at C3 survives and does not leak into C4. |
| `test_scalp.py` | 4 | The flat-head layout puts C3 left of C4, Fz in front of Pz and Cz in the middle. The 10-20 ring lands on radius 1, C3/C4/Fz/Pz land halfway out, and a channel's position doesn't depend on the other channels in the list. Interpolating a linear field gives that field back, also when one electrode is NaN. |

**A bug the tests caught:** the first version of the ERD code gave −72% instead of −75%. The
smoothing step averaged zeros in past the edges of the window, which made the baseline look
smaller than it was. The fix divides by how many real samples the window covered.

## 9. `eeg_bci/history.py`: the prediction database

SQLite keeps a whole database in one file and comes with Python, so there is no server to set up.
There are three tables because there are three kinds of things: volunteers, trials and predictions.

- **Primary key (PK):** a number that identifies one row, like `trial_id`.
- **Foreign key (FK):** a column that points at a row in another table. `predictions.trial_id` says
  which trial a prediction is about. SQLite refuses a prediction for a trial that doesn't exist.
- **JOIN:** follows those pointers to put rows back together. To know if a guess was right, the query
  joins `predictions` to `trials` and compares `predicted_hand` with `true_hand`.
- **GROUP BY:** makes one result row per subject and task. `AVG(p.predicted_hand = t.true_hand)` is
  the accuracy, because each comparison is 1 (right) or 0 (wrong).

**Why not one big table?** The true hand would be repeated for every prediction of the same trial, and
the copies could disagree. Storing each fact once is called *normalization*. For the same reason there
is no "correct" column.

**What the database itself guarantees.** `CHECK` rules reject impossible values (a hand that isn't left
or right, a probability above 1). A unique index allows only one cross-validation prediction per trial,
so filling the table twice can't double-count. Each block of writes is a *transaction*: if something
fails halfway, all of it is undone. Values are passed as `?` parameters instead of being pasted into the
SQL text, which prevents SQL injection.

## 10. `eeg_bci/audit.py` and `eeg_bci/agent.py`: the accuracy agent

`audit.py` holds the checks, and there is no AI in it. The most important one retrains the decoder from the
EDF files and compares the result with the README and the CSV, allowing only for rounding.

`agent.py` lets an AI model use those four checks as *tools*, plus a fifth, `submit_report`, that hands
in the result. It is a loop: send the conversation and the list of tools to the model, run the tools it
asks for on this computer, add the results to the conversation, and repeat until it hands in a report.
What makes it an agent, not a script, is that the model decides which checks to run next based on what it
has seen so far.

**Why the model isn't trusted with the numbers.** Language models can state wrong things confidently. So
`submit_report` compares each verdict with what `recompute_accuracy` measured, and refuses the report if
they disagree or if a subject was skipped. The script's pass or fail also comes from the measurements,
not from the model's text. A limit of 25 turns stops a confused run from going on forever.

**What it can't catch.** Recomputing uses the same decoder code, so a mistake in that code would give the
same wrong number twice. The shuffle control covers one important kind of mistake: if test answers leaked
into training, accuracy would stay high even with scrambled labels. For S007 imagined it drops from 96%
to 44%.
