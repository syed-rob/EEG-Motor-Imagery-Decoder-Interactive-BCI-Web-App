"""Interactive brain-computer interface demo (Streamlit).

Run locally:   .venv/bin/streamlit run app.py
On Streamlit Community Cloud, set the main file to app.py.

All EEG comes from the EDF files in the repo's data/ folder (PhysioNet
eegmmidb, subjects S001-S010), so nothing is downloaded at runtime.
"""
import csv
import sqlite3
import warnings

import matplotlib
matplotlib.use("Agg")  # no display on the server
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from eeg_bci import history
from eeg_bci.decoder import (
    DEFAULT_BAND, DEFAULT_N_FILTERS, DEFAULT_WINDOW, N_SEEDS, TUNING_GRID,
    accuracy, chance_threshold, crop, cross_val_predict, cross_val_proba,
    fit_decoder, leave_one_run_out, load_runs, nested_cv, repeated_cv_accuracy,
)
from eeg_bci.erd import BETA_BAND, MU_BAND, erd_percent
from eeg_bci.loading import DATA_DIR, IMAGINED_RUNS, REAL_RUNS
from eeg_bci.scalp import electrode_xy, interpolate
from eeg_bci.spatial import laplacian

# erd_percent warns when an electrode is flat and returns NaN there; the scalp
# maps then leave that electrode out. Hide only that notice; other warnings
# stay visible.
warnings.filterwarnings("ignore", message=r"Baseline power <= .*flat electrode",
                        category=RuntimeWarning)

st.set_page_config(page_title="Read my mind: EEG BCI demo", layout="wide")

CONDITIONS = {"Imagined movement": IMAGINED_RUNS, "Real movement": REAL_RUNS}
SUBJECTS = sorted({int(p.name[1:4]) for p in DATA_DIR.glob("S*R*.edf")})
TASK_KEYS = {"Imagined movement": "imagined", "Real movement": "real"}   # names in the database
COLORS = {"left": "#1f77b4", "right": "#d62728"}
SMOOTH_S = 0.5   # ERD smoothing window, seconds (trailing, so nothing leaks before the cue)
# Trials are cut SMOOTH_S earlier than the -1 s baseline start, so the trailing
# window already has a full 0.5 s of history at -1 s. Without this, the first
# points average only a few samples and the curve jumps at -1 s. The decoder
# crops its own window after the cue, so it is unaffected.
SHOW_FROM = -1.0
TMIN = SHOW_FROM - SMOOTH_S


def band_text(band):
    return f"{band[0]:g}-{band[1]:g} Hz"


def window_text(window):
    return f"{window[0]:g}-{window[1]:g} s"


# ------------------------------------------------------------ cached work --

@st.cache_data(max_entries=8, show_spinner="Reading and filtering EEG...")
def trials_for(subject, condition, band):
    """All-channel trials band-passed to `band`, pooled over the three runs.

    Returns (trials, labels, times, channels, fs, run_of), where run_of says
    which recording run (0, 1, 2) each trial came from.
    """
    per_run, times, channels, fs = load_runs(subject, CONDITIONS[condition], band, tmin=TMIN)
    trials = np.concatenate([t for t, _ in per_run])
    labels = np.concatenate([l for _, l in per_run])
    run_of = np.concatenate([np.full(len(l), r) for r, (_, l) in enumerate(per_run)])
    return trials, labels, times, channels, fs, run_of


def scores_for(trials, labels, times, run_of, window, n_filters):
    """The three accuracy measures, all on trials the decoder never trained on."""
    x = crop(trials, times, window)
    per_run = [(x[run_of == r], labels[run_of == r]) for r in np.unique(run_of)]
    accs = repeated_cv_accuracy(x, labels, n_filters)
    return {"cv_mean": accs.mean(), "cv_low": accs.min(), "cv_high": accs.max(),
            "run_out": leave_one_run_out(per_run, n_filters).mean()}


@st.cache_data(show_spinner="Training and testing the decoder...")
def evaluate(subject, condition, band, window, n_filters):
    """Accuracy (mean of N_SEEDS 5-fold splits, and leave-one-run-out), plus the
    out-of-fold prediction and score of every trial from one split (seed 0)."""
    trials, labels, times, _, _, run_of = trials_for(subject, condition, band)
    preds, scores = cross_val_predict(crop(trials, times, window), labels, n_filters)
    return {"preds": preds, "scores": scores,
            **scores_for(trials, labels, times, run_of, window, n_filters)}


@st.cache_data(show_spinner="Calibrating the decoder's confidence...")
def calibrated_proba(subject, condition):
    """Calibrated P(right hand) per trial, default settings, same folds as evaluate."""
    trials, labels, times, *_ = trials_for(subject, condition, DEFAULT_BAND)
    return cross_val_proba(crop(trials, times, DEFAULT_WINDOW), labels)


@st.cache_data(show_spinner="Letting the decoder tune itself (about 5 s)...")
def self_tuned(subject, condition):
    """Nested cross-validation over TUNING_GRID: (accuracy, chosen settings)."""
    loaded = {b: trials_for(subject, condition, b) for b in TUNING_GRID["band"]}
    _, labels, times, *_ = loaded[DEFAULT_BAND]
    acc, _, chosen = nested_cv({b: v[0] for b, v in loaded.items()}, labels, times)
    return acc, chosen


@st.cache_data(show_spinner="Fitting CSP on all trials...")
def csp_patterns(subject, condition, band, window, n_filters):
    trials, labels, times, *_ = trials_for(subject, condition, band)
    model = fit_decoder(crop(trials, times, window), labels, n_filters)
    return model["patterns"], model["eigenvalues"]


@st.cache_data
def leaderboard():
    """Default-settings accuracy for every subject and task, saved by
    scripts/decode_all.py (scoring everyone live takes over a minute on the
    server). scripts/accuracy_agent.py checks the file against the recordings."""
    names = {task: condition for condition, task in TASK_KEYS.items()}
    with open(DATA_DIR.parent / "figures" / "decoding_results.csv", newline="") as f:
        return [{"subject": r["subject"], "condition": names[r["condition"]],
                 "trials": int(r["n"]), "cv_mean": float(r["cv_mean"]),
                 "cv_low": float(r["cv_min"]), "cv_high": float(r["cv_max"]),
                 "run_out": float(r["run_out"])} for r in csv.DictReader(f)]


@st.cache_data
def scalp_xy(channels):
    return electrode_xy(list(channels))


@st.cache_data(max_entries=16)
def trial_erd(subject, condition, band, which):
    """ERD% (channels, times) for one trial index, or the mean of one hand's
    trials when `which` is "left"/"right"."""
    trials, labels, times, _, fs, _ = trials_for(subject, condition, band)
    kw = dict(smooth_samples=int(SMOOTH_S * fs), causal=True)
    if isinstance(which, str):
        erd = erd_percent(trials[labels == which], times, **kw)
    else:
        erd = erd_percent(trials[[which]], times, per_trial=True, **kw)[0]
    shown = times >= SHOW_FROM          # drop the padding used only to warm up smoothing
    return erd[:, shown], times[shown]


# ------------------------------------------------------ prediction history --

@st.cache_resource(show_spinner="Building the prediction database...")
def fill_history():
    """Store one held-out prediction for every recorded trial (once per server start)."""
    with history.connect() as conn:
        history.load_baseline(conn)


def save_round(subject, condition, index, hand, p_right, score, guess, labels, run_of):
    """Store one round of the game. The game goes on if the database can't be written."""
    r = run_of[index]
    in_run = np.flatnonzero(run_of == r)
    run = CONDITIONS[condition][r]
    try:
        with history.connect() as conn:
            history.add_trials(conn, subject, TASK_KEYS[condition], run, labels[in_run])
            history.save_prediction(conn, subject, run, index - in_run[0] + 1, history.GAME,
                                    hand, p_right, score, player_guess=guess)
    except sqlite3.Error as e:
        st.toast(f"This round wasn't saved to the history ({e}).")


# ---------------------------------------------------------------- figures --

def head_outline(fig, row=None, col=None):
    t = np.linspace(0, 2 * np.pi, 100)
    kw = dict(row=row, col=col) if row else {}
    style = dict(mode="lines", line=dict(color="#555", width=1.5),
                 hoverinfo="skip", showlegend=False)
    fig.add_trace(go.Scatter(x=np.cos(t), y=np.sin(t), **style), **kw)
    fig.add_trace(go.Scatter(x=[-0.1, 0, 0.1], y=[0.99, 1.12, 0.99], **style), **kw)


def scalp_heatmap(values, xy, zmax, colorbar_title):
    gx, gy, z = interpolate(values, xy)
    return go.Heatmap(x=gx, y=gy, z=z, zmin=-zmax, zmax=zmax, colorscale="RdBu_r",
                      colorbar=dict(title=colorbar_title), hoverinfo="skip")


def square_axes(fig):
    fig.update_xaxes(visible=False, scaleanchor="y", range=[-1.45, 1.45])
    fig.update_yaxes(visible=False, range=[-1.42, 1.42])


def single_trial_figure(subject, condition, index):
    """What the player sees: mu power at C3 and C4 for one trial."""
    trials, _, times, channels, fs, _ = trials_for(subject, condition, MU_BAND)
    local = laplacian(trials[index], channels)          # (2, n_times): C3, C4
    erd = erd_percent(local[None], times, smooth_samples=int(SMOOTH_S * fs),
                      per_trial=True, causal=True)[0]
    shown = times >= SHOW_FROM          # drop the padding used only to warm up smoothing
    erd, times = erd[:, shown], times[shown]
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(times, erd[0], lw=2.5, color="#6a3d9a", label="C3 (left brain: controls RIGHT hand)")
    ax.plot(times, erd[1], lw=2.5, color="#ff7f00", label="C4 (right brain: controls LEFT hand)")
    ax.axhline(0, color="gray", lw=0.8)
    ax.axvspan(*DEFAULT_WINDOW, color="gray", alpha=0.1)
    ax.axvline(0, color="k", lw=1, ls=":")
    ax.text(0.03, ax.get_ylim()[1], " cue", va="top", fontsize=9)
    ax.set_xlabel("Seconds from cue")
    ax.set_ylabel("mu power change (%)")
    ax.legend(fontsize=8, loc="lower left", bbox_to_anchor=(0, 1), ncol=2, frameon=False)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------- page --

st.image(str(DATA_DIR.parent / "figures" / "cover.png"), width="stretch")
st.title("Can a computer tell which hand you're imagining moving, just from your brainwaves?")
st.markdown(
    "When you move your hand, or only **imagine** moving it, the 8-30 Hz rhythms over "
    "the opposite side of your brain go quiet for a moment. EEG electrodes on the scalp "
    "can pick that up. This app uses recordings of 10 volunteers from the "
    "[PhysioNet EEG Motor Movement/Imagery dataset](https://physionet.org/content/eegmmidb/1.0.0/). "
    "Each one either opened and closed a fist or just imagined it: 45 trials in total "
    "per task, about 22 per hand. "
    "A **decoder** (Common Spatial Patterns + band power + a linear classifier) learns "
    "to guess the hand from 2 seconds of EEG. Can you beat it?"
)

with st.sidebar:
    st.header("Volunteer")
    subject = st.selectbox("Subject", SUBJECTS, format_func=lambda s: f"S{s:03d}")
    condition = st.radio("Task", list(CONDITIONS))
    st.caption("Every tab uses this volunteer and task, except the leaderboard and history.")
    with st.expander("How accuracy is measured"):
        st.markdown(
            "Every number in this app comes from trials the decoder **never trained on**.\n\n"
            f"- **Cross-validated (headline):** split the 45 trials into 5 groups, train on 4, "
            f"test on the 5th, rotate. Repeated with {N_SEEDS} random splits and averaged, "
            "because one split can be 10-15 points lucky or unlucky.\n"
            "- **New recording run:** train on two of the three recording runs, test on "
            "the third. Closest to real BCI use.\n"
            "- The game and the trial-by-trial view need one prediction per trial, so they "
            "use the first of those splits.")

default = evaluate(subject, condition, DEFAULT_BAND, DEFAULT_WINDOW, DEFAULT_N_FILTERS)
default_preds, default_scores = default["preds"], default["scores"]
p_right = calibrated_proba(subject, condition)
_, labels, times, channels, fs, run_of = trials_for(subject, condition, MU_BAND)
n_trials = len(labels)

# Game state, kept across reruns. Trials are dealt from a shuffled deck, so
# none repeats until all have been shown. A new volunteer/task starts a new deck.
state = st.session_state
state.setdefault("score", {"you": 0, "model": 0, "rounds": 0})
state.setdefault("rng", np.random.default_rng())


def deal():
    if not state.get("deck"):
        state.deck = [int(i) for i in state.rng.permutation(n_trials)]
    state.trial = state.deck.pop()
    state.guess = None


if state.get("dataset") != (subject, condition):
    state.dataset = (subject, condition)
    state.deck = None
    deal()

tab_game, tab_tune, tab_movie, tab_trials, tab_board, tab_history = st.tabs(
    ["Read my mind", "Tune the decoder", "Brain movie", "Trial by trial", "Leaderboard",
     "History"],
    key="tab", on_change="rerun")   # only the open tab runs, so slow tabs don't block

# ---- Read my mind ---------------------------------------------------------
if tab_game.open:
    with tab_game:
        score = state.score
        c1, c2, c3 = st.columns(3)
        c1.metric("You", f"{score['you']} / {score['rounds']}")
        c2.metric("Decoder", f"{score['model']} / {score['rounds']}")
        c3.metric("Rounds played", score["rounds"])

        i = state.trial
        st.subheader(f"Trial {i + 1} of {n_trials} - left hand or right hand?")
        st.pyplot(single_trial_figure(subject, condition, i))
        plt.close("all")
        with st.expander("Hint: how to read this"):
            st.markdown(
                "Each side of the brain controls the **opposite** hand. If the volunteer "
                "imagines their **left** hand, power usually drops (goes below 0) at **C4** "
                "(orange), and for the **right** hand at **C3** (purple). Look at the shaded "
                "0.5-2.5 s window. Single trials are noisy, so even the decoder gets "
                "some wrong!\n\n"
                f"Each point on the curves is the average power over the {SMOOTH_S:g} s "
                "*before* it, so smoothing can't make the response appear before the cue; "
                "the curves lag a little behind the brain instead. Single trials still "
                "wobble before the cue: that's normal resting noise.")

        if state.guess is None:
            b1, b2, _ = st.columns([1, 1, 3])
            for button, hand in ((b1, "left"), (b2, "right")):
                if button.button(f"{hand.capitalize()} hand", key=f"guess_{hand}",
                                 width="stretch", type="primary"):
                    state.guess = hand
                    truth, model_guess = labels[i], default_preds[i]
                    score["rounds"] += 1
                    score["you"] += int(hand == truth)
                    score["model"] += int(model_guess == truth)
                    save_round(subject, condition, i, model_guess, p_right[i],
                               default_scores[i], hand, labels, run_of)
                    st.rerun()
        else:
            truth, model_guess = labels[i], default_preds[i]
            r1, r2, r3 = st.columns(3)
            r1.metric("Truth", f"{truth} hand")
            r2.metric("Your guess", f"{state.guess} hand",
                      "correct" if state.guess == truth else "wrong",
                      delta_color="normal" if state.guess == truth else "inverse", delta_arrow="off")
            r3.metric("Decoder's guess", f"{model_guess} hand",
                      "correct" if model_guess == truth else "wrong",
                      delta_color="normal" if model_guess == truth else "inverse", delta_arrow="off")
            st.caption(
                f"The decoder put a **{p_right[i]:.0%}** chance on *right hand* for this "
                "trial. That probability is calibrated: across all subjects, guesses it is "
                "at least 80% sure of are right about 90% of the time. The decoder never saw this "
                "trial while training (5-fold cross-validation).")
            if st.button("Next trial", type="primary"):
                deal()
                st.rerun()
        if st.button("Reset score"):
            state.score = {"you": 0, "model": 0, "rounds": 0}
            deal()   # don't re-ask a trial whose answer was just shown
            st.rerun()

# ---- Tune the decoder -----------------------------------------------------
if tab_tune.open:
    with tab_tune:
        st.markdown("Move the sliders. The decoder is retrained and re-tested on trials it "
                    f"never saw, {N_SEEDS} times over, every time.")
        s1, s2, s3 = st.columns(3)
        band = s1.slider("Frequency band (Hz)", 4.0, 40.0, DEFAULT_BAND, step=1.0,
                         help="mu is 8-13 Hz, beta is 13-30 Hz")
        window = s2.slider("Time window after the cue (s)", 0.0, 4.0, DEFAULT_WINDOW, step=0.25)
        n_filters = s3.select_slider("Number of CSP filters", [2, 4, 6, 8, 10], DEFAULT_N_FILTERS)

        if band[1] - band[0] < 2:
            st.warning("Make the band at least 2 Hz wide.")
        elif window[1] - window[0] < 0.5:
            st.warning("Make the time window at least 0.5 s long.")
        else:
            mine = evaluate(subject, condition, band, window, n_filters)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Your settings", f"{mine['cv_mean']:.1%}",
                      f"{(mine['cv_mean'] - default['cv_mean']) * 100:+.1f} points vs default",
                      help=f"Mean of {N_SEEDS} 5-fold cross-validations "
                           f"(range {mine['cv_low']:.0%}-{mine['cv_high']:.0%})")
            m2.metric("Default settings", f"{default['cv_mean']:.1%}",
                      help=f"{band_text(DEFAULT_BAND)}, {window_text(DEFAULT_WINDOW)}, "
                           f"{DEFAULT_N_FILTERS} filters")
            m3.metric("Your settings on a new recording run", f"{mine['run_out']:.1%}",
                      f"{(mine['run_out'] - default['run_out']) * 100:+.1f} points vs default",
                      help="Trained on two recording runs, tested on the third")
            m4.metric("Beats coin flipping (p < 0.05) above", f"{chance_threshold(n_trials):.1%}")
            st.caption(
                "Careful: if you try many settings and keep the best one, part of the gain "
                "is luck, because the same trials both pick the settings and score them. "
                "The section below does this the honest way.")

            st.subheader("Let the decoder tune itself, honestly")
            st.markdown(
                f"The decoder tries {len(TUNING_GRID['band'])} bands x "
                f"{len(TUNING_GRID['window'])} windows x {len(TUNING_GRID['n_filters'])} "
                "filter counts, but picks the winner using **only its training trials** "
                "(a cross-validation inside the cross-validation, called *nested* "
                "cross-validation). Then it is scored on test trials that played no part "
                "in choosing. This is the accuracy you could expect from tuning the decoder "
                "on this volunteer's trials and then using it on new ones.")
            if st.toggle("Run it (about 5 s per volunteer)", key="run_nested"):
                tuned_acc, chosen = self_tuned(subject, condition)
                base_acc = accuracy(default_preds, labels)
                n1, n2 = st.columns(2)
                n1.metric("Self-tuned (nested)", f"{tuned_acc:.1%}",
                          f"{(tuned_acc - base_acc) * 100:+.1f} points vs default")
                n2.metric("Default settings, same test trials", f"{base_acc:.1%}")
                st.dataframe(
                    [{"test fold": f + 1, "band": band_text(c["band"]),
                      "window": window_text(c["window"]), "CSP filters": c["n_filters"],
                      "accuracy inside training trials": f"{c['inner_accuracy']:.0%}"}
                     for f, c in enumerate(chosen)], hide_index=True, width="stretch")
                st.caption(
                    "Each row is one of the 5 test folds and the settings chosen without "
                    "it. If the choice keeps changing from fold to fold, no setting is "
                    "really better for this volunteer, and the default is as good a bet "
                    "as any. Both numbers use one 5-fold split, so they are directly "
                    "comparable but noisier than the 10-split means above.")

            st.subheader("What CSP learned: where on the scalp each filter looks")
            st.caption(
                "Each map is a CSP pattern: how one learned source shows up across the 64 "
                "electrodes. The first half are strongest in right-hand trials, the second "
                "half in left-hand trials. Look for hot spots over C3/C4 (the hand areas). "
                "Some maps peak at the back of the head instead (S002's first two do): the "
                "target appears on the left or right of the screen, which can shift the "
                "visual alpha rhythm there. For the well-decoded volunteers, using only the "
                "motor-strip electrodes works just as well, so the decoder doesn't depend on "
                "it. The sign is arbitrary: red and blue only show opposite polarity.")
            patterns, evals = csp_patterns(subject, condition, band, window, n_filters)
            xy = scalp_xy(tuple(channels))
            cols = st.columns(len(patterns))
            for k, (col, pat, ev) in enumerate(zip(cols, patterns, evals)):
                fig = go.Figure(scalp_heatmap(pat / np.abs(pat).max(), xy, 1, ""))
                fig.update_traces(showscale=False)
                head_outline(fig)
                fig.add_trace(go.Scatter(x=xy[:, 0], y=xy[:, 1], mode="markers",
                                         marker=dict(size=3, color="black"),
                                         text=channels, hoverinfo="text", showlegend=False))
                square_axes(fig)
                hand = "right" if ev < 0.5 else "left"
                fig.update_layout(height=230, margin=dict(l=0, r=0, t=30, b=0),
                                  title=dict(text=f"#{k + 1}: more power for {hand}",
                                             font=dict(size=12)))
                col.plotly_chart(fig, width="stretch", key=f"pattern_{k}")

# ---- Brain movie ----------------------------------------------------------
if tab_movie.open:
    with tab_movie:
        mc1, mc2 = st.columns([2, 1])
        show = mc1.radio("Show", ["The trial from the game", "Average of all left-hand trials",
                                  "Average of all right-hand trials"], horizontal=True)
        band_name = mc2.radio("Rhythm", ["mu (8-13 Hz)", "beta (13-30 Hz)"], horizontal=True)
        movie_band = MU_BAND if band_name.startswith("mu") else BETA_BAND
        which = {"The trial from the game": state.trial,
                 "Average of all left-hand trials": "left",
                 "Average of all right-hand trials": "right"}[show]
        if isinstance(which, int):
            reveal = labels[which] if state.guess is not None else "hidden until you guess"
            st.caption(f"Trial {which + 1}, true hand: **{reveal}**. One trial is noisy; "
                       "the averages show the pattern more clearly.")

        erd, t = trial_erd(subject, condition, movie_band, which)
        xy = scalp_xy(tuple(channels))
        zmax = 60 if isinstance(which, str) else 100
        frame_times = np.arange(-0.5, 3.76, 0.25)
        frames = []
        for ft in frame_times:
            idx = int(np.argmin(np.abs(t - ft)))
            frames.append(go.Frame(name=f"{ft:.2f}",
                                   data=[scalp_heatmap(erd[:, idx], xy, zmax,
                                                       "power vs<br>baseline (%)")]))
        first = int(np.argmin(np.abs(frame_times - 1.5)))   # open mid-response, not before the cue
        fig = go.Figure(data=[frames[first].data[0]], frames=frames)
        head_outline(fig)
        c34 = [channels.index("C3"), channels.index("C4")]
        fig.add_trace(go.Scatter(x=xy[:, 0], y=xy[:, 1], mode="markers",
                                 marker=dict(size=4, color="black"),
                                 text=channels, hoverinfo="text", showlegend=False))
        fig.add_trace(go.Scatter(x=xy[c34, 0], y=xy[c34, 1], mode="markers+text",
                                 text=["C3", "C4"], textposition="top center",
                                 marker=dict(size=9, color="gold", line=dict(color="black", width=1)),
                                 hoverinfo="skip", showlegend=False))
        square_axes(fig)
        fig.update_layout(
            height=580, margin=dict(l=0, r=0, t=10, b=0),
            updatemenus=[dict(type="buttons", direction="left", x=0, y=0, xanchor="left",
                              yanchor="top", pad=dict(t=45),
                              buttons=[dict(label="Play", method="animate",
                                            args=[None, dict(mode="immediate",
                                                             frame=dict(duration=400, redraw=True),
                                                             transition=dict(duration=0),
                                                             fromcurrent=True)]),
                                       dict(label="Pause", method="animate",
                                            args=[[None], dict(mode="immediate")])])],
            sliders=[dict(active=first, x=0.2, len=0.8,
                          currentvalue=dict(prefix="Time from cue: ", suffix=" s"), pad=dict(t=30),
                          steps=[dict(label=f.name, method="animate",
                                      args=[[f.name], dict(mode="immediate",
                                                           frame=dict(duration=0, redraw=True))])
                                 for f in frames])])
        st.plotly_chart(fig, width="stretch")
        st.caption("Blue = the rhythm got weaker than before the cue (that brain area got busy). "
                   "Red = stronger. Press Play and watch the hand areas around C3 and C4. "
                   f"Each frame averages the {SMOOTH_S:g} s before it, so smoothing can't "
                   "make the response appear before the cue (single trials still wobble "
                   "at rest).")

# ---- Trial by trial -------------------------------------------------------
if tab_trials.open:
    with tab_trials:
        acc = accuracy(default_preds, labels)
        st.markdown(
            f"Every trial for S{subject:03d}, {condition.lower()}: the decoder's score for "
            "each one, predicted by a decoder that never saw it. Above 0 = it guesses "
            f"**right hand**, below 0 = **left hand**. On this split it gets **{acc:.1%}** "
            f"({int(round(acc * n_trials))} of {n_trials}); averaged over {N_SEEDS} splits, "
            f"**{default['cv_mean']:.1%}**.")
        correct = default_preds == labels
        fig = go.Figure()
        for hand in ("left", "right"):
            for ok, symbol in ((True, "circle"), (False, "x")):
                m = (labels == hand) & (correct == ok)
                fig.add_trace(go.Scatter(
                    x=np.flatnonzero(m) + 1, y=default_scores[m], mode="markers",
                    marker=dict(color=COLORS[hand], symbol=symbol, size=10),
                    name=f"truly {hand}, {'correct' if ok else 'wrong'}",
                    customdata=p_right[m],
                    hovertemplate="trial %{x}<br>score %{y:.2f}<br>"
                                  "P(right) %{customdata:.0%}<extra></extra>"))
        fig.add_hline(y=0, line_color="gray")
        fig.update_layout(height=420, xaxis_title="Trial", yaxis_title="Decoder score",
                          margin=dict(t=10), legend=dict(orientation="h", y=1.1))
        st.plotly_chart(fig, width="stretch")
        st.caption("Big scores do not mean the decoder is sure: an overfitted decoder gives "
                   "big scores to wrong guesses too. The calibrated P(right) is the "
                   "trustworthy confidence.")

        # Start on the game's trial only once it's been guessed, so this tab doesn't
        # give away the answer.
        start = state.trial + 1 if state.guess is not None else 1
        pick = st.number_input("Predict this trial", 1, n_trials, start) - 1
        p1, p2, p3, p4 = st.columns(4)
        p1.metric("True movement", f"{labels[pick]} hand")
        p2.metric("Predicted movement", f"{default_preds[pick]} hand",
                  "correct" if correct[pick] else "wrong",
                  delta_color="normal" if correct[pick] else "inverse", delta_arrow="off")
        p3.metric("Decoder score", f"{default_scores[pick]:+.2f}")
        p4.metric("Calibrated P(right hand)", f"{p_right[pick]:.0%}")

# ---- Leaderboard ----------------------------------------------------------
if tab_board.open:
    with tab_board:
        rows = leaderboard()
        st.markdown(
            f"Decoder accuracy for every volunteer with the default settings "
            f"({band_text(DEFAULT_BAND)}, {window_text(DEFAULT_WINDOW)} after the cue, "
            f"{DEFAULT_N_FILTERS} CSP filters). Each bar is the mean of {N_SEEDS} different "
            "random 5-fold cross-validation splits; the whisker shows the lowest and highest "
            "split, because with 45 trials one split can be 10-15 points luckier or unluckier "
            "than another. The diamonds train on two recording runs and test on the third.")
        n_board = min(r["trials"] for r in rows)
        threshold = chance_threshold(n_board)
        corrected = chance_threshold(n_board, n_tests=len(rows))
        fig = go.Figure()
        for cond, color in (("Real movement", "#eb6834"), ("Imagined movement", "#2a78d6")):
            sub = [r for r in rows if r["condition"] == cond]
            acc = np.array([r["cv_mean"] for r in sub])
            fig.add_trace(go.Bar(
                x=[r["subject"] for r in sub], y=acc, name=cond, marker_color=color,
                offsetgroup=cond,
                error_y=dict(type="data", symmetric=False, color="#444", thickness=1,
                             array=[r["cv_high"] for r in sub] - acc,
                             arrayminus=acc - [r["cv_low"] for r in sub]),
                customdata=[[r["cv_low"], r["cv_high"], r["run_out"]] for r in sub],
                hovertemplate="%{x}: %{y:.1%} (splits %{customdata[0]:.0%}-"
                              "%{customdata[1]:.0%}; new run %{customdata[2]:.0%})"
                              "<extra>" + cond + "</extra>"))
            fig.add_trace(go.Scatter(
                x=[r["subject"] for r in sub], y=[r["run_out"] for r in sub],
                mode="markers", name=f"{cond}: new recording run", offsetgroup=cond,
                marker=dict(symbol="diamond", size=9, color="white",
                            line=dict(color=color, width=2)),
                hovertemplate="%{x}: %{y:.1%} on a new run<extra></extra>"))
        fig.add_hline(y=0.5, line_dash="dot", line_color="gray",
                      annotation_text="coin flip:<br>50%", annotation_position="right")
        fig.add_hline(y=threshold, line_dash="dash", line_color="#666",
                      annotation_text=f"beats chance<br>(p<0.05): {threshold:.1%}",
                      annotation_position="right", annotation_yshift=-7)
        fig.add_hline(y=corrected, line_color="#222", line_width=1,
                      annotation_text=f"corrected for<br>{len(rows)} tests: {corrected:.1%}",
                      annotation_position="right", annotation_yshift=9)
        fig.update_layout(barmode="group", scattermode="group", height=440,
                          yaxis=dict(tickformat=".0%", range=[0, 1]),
                          margin=dict(t=10, r=110),
                          legend=dict(orientation="h", yanchor="bottom", y=1.02))
        fig.update_annotations(align="left")
        st.plotly_chart(fig, width="stretch")

        def verdict(acc):
            if acc >= corrected:
                return f"yes, even after correction (>= {corrected:.1%})"
            return f"yes (>= {threshold:.1%})" if acc >= threshold else "no"

        table = sorted(rows, key=lambda r: -r["cv_mean"])
        st.dataframe([{"rank": k + 1, "subject": r["subject"], "task": r["condition"],
                       "accuracy": f"{r['cv_mean']:.1%}",
                       "range over splits": f"{r['cv_low']:.0%}-{r['cv_high']:.0%}",
                       "new recording run": f"{r['run_out']:.1%}",
                       "trials": r["trials"], "beats chance": verdict(r["cv_mean"])}
                      for k, r in enumerate(table)], hide_index=True, width="stretch")
        mean_real = np.mean([r["cv_mean"] for r in rows if r["condition"] == "Real movement"])
        mean_imag = np.mean([r["cv_mean"] for r in rows if r["condition"] == "Imagined movement"])
        st.markdown(
            f"**Average:** real movement {mean_real:.1%}, imagined movement {mean_imag:.1%}. "
            "Neither average is reliably above 50%: the decoder works very well for a few "
            "volunteers and not at all for others. Some people's EEG is easy to decode and "
            "some isn't; BCI research calls this \"BCI inefficiency\".\n\n"
            "**Why are some scores below 50%?** A decoder that has nothing real to learn "
            "still scores around 50% ± 8% just by luck (we checked by shuffling the labels "
            "200 times). Scores a bit below that range mean the decoder memorised noise: "
            "with 64 electrodes and only ~36 training trials, it fits the training trials "
            "almost perfectly (about 90%) but the pattern doesn't carry over to new ones, "
            "and for some volunteers the brain signal drifts from one recording run to the "
            "next.\n\n"
            "**Why is real movement not easier?** Actually moving the hand weakens the "
            "rhythm *more* than imagining it, but on both sides of the brain at once, so "
            "there is less left-vs-right difference for the decoder to use. Averaged over "
            "the 10 volunteers, real movement weakens mu at C3/C4 about twice as much as "
            "imagery, but the drop on the opposite side is only ~1.5 points bigger than on "
            "the same side, against ~13 points for imagery. It varies a lot between "
            "volunteers.\n\n"
            f"A note on the thresholds: they come from a binomial test on {n_board} trials. The "
            "bars average several splits of the same trials, so treat the lines as a "
            "guide rather than an exact test.")

# ---- History --------------------------------------------------------------
if tab_history.open:
    with tab_history:
        fill_history()
        st.markdown(
            "This app keeps its predictions in a **SQLite database** with three tables: `subjects`, "
            "`trials` and `predictions`. It starts with one prediction per recorded trial, made "
            "by a decoder that never saw that trial, and each round of *Read my mind* adds one "
            "more. The numbers below come straight from SQL queries.")
        with history.connect() as conn:
            counts = history.count_by_source(conn)
            by_subject = history.accuracy_by_subject(conn)
            rounds, player_ok, decoder_ok = history.player_vs_decoder(conn)
        h1, h2, h3 = st.columns(3)
        h1.metric("Predictions stored", sum(counts.values()))
        h2.metric("Players, all games", f"{player_ok} / {rounds}")
        h3.metric("Decoder, same trials", f"{decoder_ok} / {rounds}")

        st.subheader("Browse the predictions")
        f1, f2, f3 = st.columns(3)
        who = f1.selectbox("Volunteer", [None, *SUBJECTS], key="history_subject",
                           format_func=lambda s: "All" if s is None else f"S{s:03d}")
        what = f2.selectbox("Movement", [None, *TASK_KEYS.values()], key="history_task",
                            format_func=lambda t: "All" if t is None else t.capitalize())
        origin = f3.selectbox(
            "Came from", [None, history.GAME, history.BASELINE, history.API], key="history_source",
            format_func=lambda s: {None: "All", history.API: "API"}.get(s) or s.capitalize())
        with history.connect() as conn:
            found = history.recent_predictions(conn, 200, who, what, origin)
        if found:
            st.dataframe(
                [{"saved (UTC)": r["created_at"], "from": r["source"], "volunteer": r["subject"],
                  "task": r["task"], "run": r["run"], "trial": r["trial_no"],
                  "true hand": r["true_hand"], "decoder": r["predicted_hand"],
                  "decoder correct": bool(r["correct"]), "P(right)": f"{r['p_right']:.0%}",
                  "player": r["player_guess"] or ""} for r in found],
                hide_index=True, width="stretch")
            st.caption(
                f"Newest {len(found)} matching predictions (200 at most). P(right) is calibrated "
                "separately from the guess, so when the decoder is unsure (near 50%) the two "
                "can point to different hands.")
        else:
            st.info("No predictions match these filters yet.")

        st.subheader("Accuracy per volunteer, computed in SQL")
        st.dataframe([{"volunteer": r["subject"], "task": r["task"],
                       "correct": f"{r['correct']} of {r['predictions']}",
                       "accuracy": f"{r['accuracy']:.1%}"} for r in by_subject],
                     hide_index=True, width="stretch")
        st.caption(
            "These use a single 5-fold split, like the Trial by trial tab, so they differ a "
            f"little from the Leaderboard, which averages {N_SEEDS} splits. The live site's "
            "database is rebuilt when the server restarts, so game rounds there don't last "
            "forever. Only the guesses are saved, nothing about who played.")
