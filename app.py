"""Interactive brain-computer interface demo (Streamlit).

Run locally:   .venv/bin/streamlit run app.py
On Streamlit Community Cloud, set the main file to app.py.

All EEG comes from the EDF files in the repo's data/ folder (PhysioNet
eegmmidb, subjects S001-S010), so nothing is downloaded at runtime.
"""
import warnings

import matplotlib
matplotlib.use("Agg")  # no display on the server
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from eeg_bci.decoder import (
    DEFAULT_BAND, DEFAULT_N_FILTERS, DEFAULT_WINDOW, N_SEEDS,
    accuracy, chance_threshold, crop, cross_val_predict, fit_decoder,
    load_trials, repeated_cv_accuracy,
)
from eeg_bci.erd import BETA_BAND, MU_BAND, erd_percent
from eeg_bci.loading import DATA_DIR, IMAGINED_RUNS, REAL_RUNS
from eeg_bci.scalp import electrode_xy, interpolate
from eeg_bci.spatial import laplacian

# erd_percent warns when an electrode is flat and returns NaN there (shown as a
# gap in the scalp maps). Hide only that notice; other warnings stay visible.
warnings.filterwarnings("ignore", message=r"Baseline power <= .*flat electrode",
                        category=RuntimeWarning)

st.set_page_config(page_title="Read my mind: EEG BCI demo", layout="wide")

CONDITIONS = {"Imagined movement": IMAGINED_RUNS, "Real movement": REAL_RUNS}
SUBJECTS = sorted({int(p.name[1:4]) for p in DATA_DIR.glob("S*R*.edf")})
COLORS = {"left": "#1f77b4", "right": "#d62728"}


# ------------------------------------------------------------ cached work --

@st.cache_data(max_entries=8, show_spinner="Reading and filtering EEG...")
def trials_for(subject, condition, band):
    """All-channel trials band-passed to `band`; (trials, labels, times, channels, fs)."""
    return load_trials(subject, CONDITIONS[condition], band)


@st.cache_data(show_spinner="Training the decoder...")
def evaluate(subject, condition, band, window, n_filters):
    """Cross-validated predictions with these settings."""
    trials, labels, times, _, _ = trials_for(subject, condition, band)
    preds, scores = cross_val_predict(crop(trials, times, window), labels, n_filters)
    return preds, scores, labels


@st.cache_data(show_spinner="Fitting CSP on all trials...")
def csp_patterns(subject, condition, band, window, n_filters):
    trials, labels, times, _, _ = trials_for(subject, condition, band)
    model = fit_decoder(crop(trials, times, window), labels, n_filters)
    return model["patterns"], model["eigenvalues"]


@st.cache_data(show_spinner="Scoring every subject (first load only)...")
def leaderboard():
    """Mean accuracy over N_SEEDS random 5-fold splits (one split is noisy)."""
    rows = []
    for s in SUBJECTS:
        for condition in CONDITIONS:
            trials, labels, times, _, _ = load_trials(s, CONDITIONS[condition], DEFAULT_BAND)
            accs = repeated_cv_accuracy(crop(trials, times, DEFAULT_WINDOW), labels)
            rows.append({"subject": f"S{s:03d}", "condition": condition,
                         "accuracy": accs.mean(), "low": accs.min(), "high": accs.max(),
                         "trials": len(labels)})
    return rows


@st.cache_data
def scalp_xy(channels):
    return electrode_xy(list(channels))


@st.cache_data(max_entries=16)
def trial_erd(subject, condition, band, which):
    """ERD% (channels, times) for one trial index, or the mean of one hand's
    trials when `which` is "left"/"right"."""
    trials, labels, times, _, fs = trials_for(subject, condition, band)
    smooth = int(0.5 * fs)
    if isinstance(which, str):
        return erd_percent(trials[labels == which], times, smooth_samples=smooth), times
    return erd_percent(trials[[which]], times, smooth_samples=smooth, per_trial=True)[0], times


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
    trials, _, times, channels, fs = trials_for(subject, condition, MU_BAND)
    local = laplacian(trials[index], channels)          # (2, n_times): C3, C4
    erd = erd_percent(local[None], times, smooth_samples=int(0.5 * fs), per_trial=True)[0]
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(times, erd[0], lw=2.5, color="#6a3d9a", label="C3 (left brain: controls RIGHT hand)")
    ax.plot(times, erd[1], lw=2.5, color="#ff7f00", label="C4 (right brain: controls LEFT hand)")
    ax.axhline(0, color="gray", lw=0.8)
    ax.axvspan(*DEFAULT_WINDOW, color="gray", alpha=0.1)
    ax.axvline(0, color="k", lw=1, ls=":")
    ax.text(0.03, ax.get_ylim()[1], " cue", va="top", fontsize=9)
    ax.set_xlabel("Seconds from cue")
    ax.set_ylabel("mu power change (%)")
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------- page --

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
    st.caption("Every tab uses this volunteer and task, except the leaderboard.")

trials, labels, times, channels, fs = trials_for(subject, condition, MU_BAND)
n_trials = len(labels)
default_preds, default_scores, _ = evaluate(subject, condition, DEFAULT_BAND,
                                            DEFAULT_WINDOW, DEFAULT_N_FILTERS)

# Game state, kept across reruns. A new volunteer/task starts a new trial.
state = st.session_state
state.setdefault("score", {"you": 0, "model": 0, "rounds": 0})
state.setdefault("rng", np.random.default_rng())
if state.get("dataset") != (subject, condition):
    state.dataset = (subject, condition)
    state.trial = int(state.rng.integers(n_trials))
    state.guess = None

tab_game, tab_tune, tab_movie, tab_trials, tab_board = st.tabs(
    ["Read my mind", "Tune the decoder", "Brain movie", "Trial by trial", "Leaderboard"])

# ---- Read my mind ---------------------------------------------------------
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
            "some wrong!")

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
                st.rerun()
    else:
        truth, model_guess = labels[i], default_preds[i]
        confidence = 1 / (1 + np.exp(-abs(default_scores[i])))
        r1, r2, r3 = st.columns(3)
        r1.metric("Truth", f"{truth} hand")
        r2.metric("Your guess", f"{state.guess} hand",
                  "correct" if state.guess == truth else "wrong",
                  delta_color="normal" if state.guess == truth else "inverse")
        r3.metric("Decoder's guess", f"{model_guess} hand",
                  f"{'correct' if model_guess == truth else 'wrong'} ({confidence:.0%} sure)",
                  delta_color="normal" if model_guess == truth else "inverse")
        st.caption("The decoder never saw this trial while training (5-fold cross-validation).")
        if st.button("Next trial", type="primary"):
            state.trial = int(state.rng.integers(n_trials))
            state.guess = None
            st.rerun()
    if st.button("Reset score"):
        state.score = {"you": 0, "model": 0, "rounds": 0}
        state.guess = None
        st.rerun()

# ---- Tune the decoder -----------------------------------------------------
with tab_tune:
    st.markdown("Move the sliders. The decoder is retrained and re-tested (5-fold "
                "cross-validation) every time.")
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
        preds, _, _ = evaluate(subject, condition, band, window, n_filters)
        acc, base = accuracy(preds, labels), accuracy(default_preds, labels)
        m1, m2, m3 = st.columns(3)
        m1.metric("Accuracy with your settings", f"{acc:.0%}",
                  f"{(acc - base) * 100:+.0f} points vs default")
        m2.metric("Default settings (8-30 Hz, 0.5-2.5 s, 4 filters)", f"{base:.0%}")
        m3.metric("Beats coin flipping (p < 0.05) above", f"{chance_threshold(n_trials):.0%}")
        st.caption(
            "Careful: these scores are optimistic. If you try many settings and keep the "
            "best one, part of the gain is luck, because the same trials both pick the "
            "settings and score them. An honest test would choose settings on one set of "
            "trials and measure accuracy on trials never used for choosing. The default "
            "settings were fixed in advance, so their score is the fair one.")

        st.subheader("What CSP learned: where on the scalp each filter looks")
        st.caption(
            "Each map is a CSP pattern: how one learned source shows up across the 64 "
            "electrodes. The first half are strongest in right-hand trials, the second "
            "half in left-hand trials. Good subjects show hot spots over C3/C4 (the hand "
            "areas). The sign is arbitrary: red and blue only show opposite polarity.")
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
                               data=[scalp_heatmap(np.nan_to_num(erd[:, idx]), xy, zmax,
                                                   "power vs<br>baseline (%)")]))
    fig = go.Figure(data=[frames[0].data[0]], frames=frames)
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
        height=560, margin=dict(l=0, r=0, t=10, b=0),
        updatemenus=[dict(type="buttons", x=0.05, y=0, xanchor="right", yanchor="top",
                          buttons=[dict(label="Play", method="animate",
                                        args=[None, dict(frame=dict(duration=400, redraw=True),
                                                         transition=dict(duration=0),
                                                         fromcurrent=True)]),
                                   dict(label="Pause", method="animate",
                                        args=[[None], dict(mode="immediate")])])],
        sliders=[dict(currentvalue=dict(prefix="Time from cue: ", suffix=" s"), pad=dict(t=30),
                      steps=[dict(label=f.name, method="animate",
                                  args=[[f.name], dict(mode="immediate",
                                                       frame=dict(duration=0, redraw=True))])
                             for f in frames])])
    st.plotly_chart(fig, width="stretch")
    st.caption("Blue = the rhythm got weaker than before the cue (that brain area got busy). "
               "Red = stronger. Press Play and watch the hand areas around C3 and C4.")

# ---- Trial by trial -------------------------------------------------------
with tab_trials:
    acc = accuracy(default_preds, labels)
    st.markdown(f"Every trial for S{subject:03d}, {condition.lower()}: the decoder's score "
                f"for each one, predicted by a decoder that never saw it. Above 0 = it "
                f"guesses **right hand**, below 0 = **left hand**. "
                f"Overall: **{acc:.0%} correct** ({int(round(acc * n_trials))} of {n_trials}).")
    correct = default_preds == labels
    fig = go.Figure()
    for hand in ("left", "right"):
        for ok, symbol in ((True, "circle"), (False, "x")):
            m = (labels == hand) & (correct == ok)
            fig.add_trace(go.Scatter(
                x=np.flatnonzero(m) + 1, y=default_scores[m], mode="markers",
                marker=dict(color=COLORS[hand], symbol=symbol, size=10),
                name=f"truly {hand}, {'correct' if ok else 'wrong'}",
                hovertemplate="trial %{x}<br>score %{y:.2f}<extra></extra>"))
    fig.add_hline(y=0, line_color="gray")
    fig.update_layout(height=420, xaxis_title="Trial", yaxis_title="Decoder score",
                      margin=dict(t=10), legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, width="stretch")

    pick = st.number_input("Predict this trial", 1, n_trials, state.trial + 1) - 1
    p1, p2, p3 = st.columns(3)
    p1.metric("True movement", f"{labels[pick]} hand")
    p2.metric("Predicted movement", f"{default_preds[pick]} hand",
              "correct" if correct[pick] else "wrong",
              delta_color="normal" if correct[pick] else "inverse")
    p3.metric("Decoder score", f"{default_scores[pick]:+.2f}")

# ---- Leaderboard ----------------------------------------------------------
with tab_board:
    rows = leaderboard()
    st.markdown("Decoder accuracy for every volunteer with the default settings "
                "(8-30 Hz, 0.5-2.5 s after the cue, 4 CSP filters). Each bar is the mean "
                f"of {N_SEEDS} different random 5-fold cross-validation splits; the whisker "
                "shows the lowest and highest split, because with 45 trials one split "
                "can be 10-15 points luckier or unluckier than another.")
    n_board = min(r["trials"] for r in rows)
    threshold = chance_threshold(n_board)
    corrected = chance_threshold(n_board, n_tests=len(rows))
    fig = go.Figure()
    for cond, color in (("Real movement", "#eb6834"), ("Imagined movement", "#2a78d6")):
        sub = [r for r in rows if r["condition"] == cond]
        acc = np.array([r["accuracy"] for r in sub])
        fig.add_trace(go.Bar(
            x=[r["subject"] for r in sub], y=acc, name=cond, marker_color=color,
            error_y=dict(type="data", symmetric=False, color="#444", thickness=1,
                         array=[r["high"] for r in sub] - acc,
                         arrayminus=acc - [r["low"] for r in sub]),
            customdata=[[r["low"], r["high"]] for r in sub],
            hovertemplate="%{x}: %{y:.1%} (splits %{customdata[0]:.0%}-%{customdata[1]:.0%})"
                          "<extra>" + cond + "</extra>"))
    fig.add_hline(y=0.5, line_dash="dot", line_color="gray",
                  annotation_text="coin flip (50%)", annotation_position="bottom right")
    fig.add_hline(y=threshold, line_dash="dash", line_color="#666",
                  annotation_text=f"better than chance, p<0.05: {threshold:.1%}",
                  annotation_position="top right")
    fig.add_hline(y=corrected, line_color="#222", line_width=1,
                  annotation_text=f"still better after correcting for {len(rows)} tests: "
                                  f"{corrected:.1%}",
                  annotation_position="top left")
    fig.update_layout(barmode="group", height=440, yaxis=dict(tickformat=".0%", range=[0, 1]),
                      margin=dict(t=10), legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, width="stretch")

    def verdict(acc):
        if acc >= corrected:
            return f"yes, even after correction (>= {corrected:.1%})"
        return f"yes (>= {threshold:.1%})" if acc >= threshold else "no"

    table = sorted(rows, key=lambda r: -r["accuracy"])
    st.dataframe([{"rank": k + 1, "subject": r["subject"], "task": r["condition"],
                   "accuracy": f"{r['accuracy']:.1%}",
                   "range over splits": f"{r['low']:.0%}-{r['high']:.0%}",
                   "trials": r["trials"], "beats chance": verdict(r["accuracy"])}
                  for k, r in enumerate(table)], hide_index=True, width="stretch")
    mean_real = np.mean([r["accuracy"] for r in rows if r["condition"] == "Real movement"])
    mean_imag = np.mean([r["accuracy"] for r in rows if r["condition"] == "Imagined movement"])
    st.markdown(
        f"**Average:** real movement {mean_real:.0%}, imagined movement {mean_imag:.0%}. "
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
        "there is less left-vs-right difference for the decoder to use.\n\n"
        f"A note on the thresholds: they come from a binomial test on {n_board} trials. The "
        "bars average several splits of the same trials, so treat the lines as a "
        "guide rather than an exact test.")
