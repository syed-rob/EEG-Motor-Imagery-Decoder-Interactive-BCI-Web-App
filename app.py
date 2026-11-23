"""Streamlit app: mu/beta ERD at C3 and C4 for left vs right fist trials.

Run locally:   .venv/bin/streamlit run app.py
On Streamlit Community Cloud, set the main file to app.py.

The EDF recordings are read from the repo's data/ folder (see
eeg_bci/loading.py), so nothing is downloaded at runtime.
"""
import matplotlib
matplotlib.use("Agg")  # no display on the server
import matplotlib.pyplot as plt
import streamlit as st

from eeg_bci.loading import DATA_DIR, REAL_RUNS, IMAGINED_RUNS
from scripts.plot_erd import subject_erd, window_mean, BANDS

st.set_page_config(page_title="EEG motor imagery ERD", layout="wide")

# Subjects whose recordings are in data/ (S001R03.edf -> 1).
SUBJECTS = sorted({int(p.name[1:4]) for p in DATA_DIR.glob("S*R*.edf")})


@st.cache_data(show_spinner="Loading EEG and computing ERD...")
def cached_erd(subject, runs, band_name):
    return subject_erd(subject, runs, BANDS[band_name])


st.title("Motor imagery ERD (PhysioNet eegmmidb)")
st.write(
    "Event-related desynchronization at C3 (left hemisphere) and C4 (right "
    "hemisphere), Laplacian-filtered, for left vs right fist trials. "
    "Negative values mean band power dropped after the cue."
)

col1, col2 = st.columns(2)
subject = col1.selectbox("Subject", SUBJECTS, format_func=lambda s: f"S{s:03d}")
band_name = col2.radio("Band", list(BANDS), horizontal=True,
                       format_func=lambda b: f"{b} ({BANDS[b][0]:.0f}-{BANDS[b][1]:.0f} Hz)")

fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
rows = []
for ax, (condition, runs) in zip(axes, [("Real movement", REAL_RUNS),
                                         ("Imagined movement", IMAGINED_RUNS)]):
    erd, times = cached_erd(subject, runs, band_name)
    c3, c4 = 0, 1  # row order returned by laplacian()
    for side, color in (("left", "tab:blue"), ("right", "tab:red")):
        n = erd[side + "_n"]
        ax.plot(times, erd[side][c3], color=color, lw=2, label=f"{side} hand, C3 (n={n})")
        ax.plot(times, erd[side][c4], color=color, lw=2, ls="--", label=f"{side} hand, C4")
        rows.append({
            "condition": condition,
            "hand": side,
            "trials": n,
            "C3 ERD 0.5-2.5 s (%)": round(window_mean(erd[side][c3], times), 1),
            "C4 ERD 0.5-2.5 s (%)": round(window_mean(erd[side][c4], times), 1),
        })
    ax.axhline(0, color="gray", lw=0.8)
    ax.axvline(0, color="gray", lw=0.8, ls=":")
    ax.set_title(condition)
    ax.set_xlabel("Time from cue (s)")
axes[0].set_ylabel(f"{band_name} ERD (%)")
axes[1].legend(fontsize=8)
fig.tight_layout()

st.pyplot(fig)
plt.close(fig)

st.subheader("Mean ERD, 0.5-2.5 s after the cue")
st.dataframe(rows, hide_index=True, width="stretch")
