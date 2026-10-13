# How the code works (Step 1: ERD at C3/C4)

This explains what each file does, in the order the data flows through them,
and what the output you saw means.

```
EDF file ──► loading.py ──► spatial.py ──► erd.py (bandpass) ──► loading.py (cut_trials) ──► erd.py (erd_percent) ──► plot
 raw EEG     NumPy array     C3, C4 only    8–13 Hz only          trials × channels × time      ERD% over time
```

---

## 1. `eeg_bci/loading.py`: get the data into NumPy

**`load_run(subject, run)`** opens one file such as `data/S002R04.edf`.

- MNE is used only to read the EDF format. After this line, everything is plain NumPy.
- `signal` is an array of shape **(64 channels, ~20,000 samples)**. At 160 samples per
  second, that is about 2 minutes of EEG. It is multiplied by 1e6 to turn volts into microvolts.
- Channel names come padded with dots (`"C3.."`), so `.strip(".")` turns them into `"C3"`.
- The file stores **annotations**, which are a time in seconds plus a code. We keep only
  `T1` (left fist) and `T2` (right fist), skip `T0` (rest), and convert each time to a
  sample number: `seconds × 160`.

**`cut_trials(signal, fs, events, tmin=-1, tmax=4)`** slices out one window per cue.

- For a cue at sample 800, it takes samples 800−160 to 800+640, which is 1 s before to 4 s after.
- Stacking all windows gives an array of shape **(trials, channels, time)**, for example (23, 2, 800).
- If a cue is too close to the end of the recording for a full window, it is skipped.
- `times` is the matching time axis, from −1.0 to 3.99 s, so time 0 is the moment the cue appeared.

## 2. `eeg_bci/spatial.py`: the Laplacian filter

Each electrode picks up brain activity from a wide area, so C3 and C4 share a lot of the same
far-away signal. That shared signal hides the left/right difference.

```
C3_local = C3 − mean(FC3, C5, C1, CP3)
C4_local = C4 − mean(FC4, C6, C2, CP4)
```

Subtracting the four neighbours removes whatever they all share and leaves what is local to the
hand area under C3 or C4. Without this step, S002's imagined left/right pattern was mostly
hidden. With it, the pattern is clear.

## 3. `eeg_bci/erd.py`: measure ERD

**`bandpass(signal, fs, 8, 13)`** keeps only the mu rhythm (8–13 Hz). It uses SciPy's Butterworth
filter, run forward and then backward (`sosfiltfilt`), so the output is not shifted in time.
We filter the whole 2-minute recording *before* cutting trials, so the filter's start-up
wobble lands outside the trial windows.

**`erd_percent(filtered_trials, times)`** is the ERD formula, in four lines:

| Step | Code | Shape after |
|---|---|---|
| Power = amplitude squared | `power = trials ** 2` | (trials, channels, time) |
| Average over trials | `power.mean(axis=0)` | (channels, time) |
| Smooth over 0.5 s | `smooth(...)` | (channels, time) |
| Compare to the baseline from −1 to 0 s | `(power − ref) / ref × 100` | (channels, time) |

**Why square?** A filtered wave goes up and down around zero, so its average is zero. Squaring
makes every value positive, so the average tells you how strong the rhythm is.

**Why average across trials?** One trial is noisy. Averaging about 22 trials leaves the part
that happens reliably after the cue.

**Why smooth?** A squared 10 Hz wave ripples at 20 Hz. A 0.5 s moving average removes the
ripple and leaves the slow rise or fall in power.

**Why divide by the baseline?** Every person and electrode has a different overall power. As a
percentage, −50% means "half the power of rest" for everyone, so the numbers can be compared.

## 4. `tests/`: proving the code is right

You can't check ERD on real brains, because nobody knows the true answer. So the tests build
**synthetic EEG where the answer is known by hand**:

| Test | Fake signal | Correct answer |
|---|---|---|
| `test_half_amplitude_gives_minus_75_percent` | 10 Hz sine whose amplitude drops from 1 to 0.5 at t=0 | Power drops to 0.5² = 0.25, so ERD = **−75%** |
| `test_no_change_gives_zero` | Sine that never changes | ERD = **0%** |
| `test_still_minus_75_after_mu_bandpass` | Same as the first, but filtered to 8–13 Hz first | Still **−75%**, so the filter doesn't distort it |
| `test_bandpass_removes_out_of_band_signal` | 40 Hz sine | Almost nothing left after an 8–13 Hz filter |
| `test_cut_trials_shapes_and_edge_drop` | Numbered fake samples | Right shapes, and the cue lands at t=0 |
| `test_activity_shared_by_all_electrodes_cancels` | Same wave on every electrode | Laplacian output is **0** |
| `test_local_activity_is_kept` | Wave only on C3 | Survives at C3, does not leak into C4 |

**A bug the tests caught:** the first version gave −72% instead of −75%. The smoothing step
averaged zeros in past the edges of the window, which made the baseline look smaller than it
was. The fix in `smooth()` divides by how many real samples the window covered.

## 5. `scripts/plot_erd.py`: put it together

For one subject, it runs steps 1–3 on the 3 real-movement runs (3, 7, 11) and the 3 imagined runs
(4, 8, 12), pools the runs, and computes ERD separately for left-hand and right-hand trials. It
prints the average ERD between 0.5 and 2.5 s after the cue and saves the figure.

---

## What your output means

### The test output
`7 passed` means every check above came out right. `PASSED [14%]` is just progress through the 7 tests.

### The ERD numbers for S002

```
Real movement      left  hand:  C3 -68.3%  C4 -78.3%
Real movement      right hand:  C3 -67.4%  C4 -77.0%
Imagined movement  left  hand:  C3 -25.5%  C4 -51.0%
Imagined movement  right hand:  C3 -61.0%  C4 -22.7%
```

Read each number as "how much the mu rhythm dropped compared with rest".

- **Imagined movement (bottom two rows) is the main result.** Imagining the left hand drops power
  twice as much at C4 (right hemisphere) as at C3. Imagining the right hand does the reverse. That
  is exactly the opposite-side ERD the science predicts, and it is what the decoder will use.
- **Real movement (top two rows) is stronger but not one-sided.** Power drops about 70–80% on both
  sides. Moving a hand also involves both hemispheres (balance, attention, the other hand bracing).
  This fits your proposal's prediction that real movement gives a stronger ERD than imagined.
- **Other subjects differ.** S001 is one-sided only for the right hand. S003 barely shows any ERD.
  That spread between people is your "BCI inefficiency" question.

### The figure
Blue is left-hand trials and red is right-hand trials. Solid lines are C3, dashed lines are C4.
The dotted vertical line is the cue. Below zero means the rhythm dropped. In the imagined panel,
the blue dashed line (C4) sits below the blue solid line, and the red solid line (C3) sits below
the red dashed line: each hand drops the opposite side more.

### The `dquote>` lines
Those were the earlier pasting problem: the shell was waiting for a closing `"`. Once you pressed
Control + C and used the `\ ` version, everything ran normally. They don't affect anything.
