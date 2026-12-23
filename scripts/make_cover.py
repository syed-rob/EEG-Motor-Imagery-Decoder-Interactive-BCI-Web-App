"""Draw the README cover image (figures/cover.png) from real EEG.

The two scalp maps are S002's imagined-movement mu (8-13 Hz) ERD: how much the
rhythm weakens 0.5-2.5 s after the cue, relative to -1-0 s. Each map shows one
hand's ERD minus the average of both hands, which removes the drop both hands
share (mostly visual alpha at the back of the head) and leaves the left/right
difference: each hand weakens the opposite hemisphere.

Run: .venv/bin/python scripts/make_cover.py   (a few seconds)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eeg_bci.decoder import load_trials          # noqa: E402
from eeg_bci.loading import IMAGINED_RUNS         # noqa: E402
from eeg_bci.scalp import electrode_xy, interpolate  # noqa: E402

SUBJECT = 2
BG = "#0b1020"


def erd_per_channel(trials, times):
    """Percent change in power, cue window vs baseline, one value per channel."""
    power = trials ** 2
    base = power[:, :, (times >= -1.0) & (times < 0.0)].mean(axis=(0, 2))
    task = power[:, :, (times >= 0.5) & (times < 2.5)].mean(axis=(0, 2))
    return 100 * (task - base) / base


def draw_head(ax, values, xy, title, lim):
    gx, gy, z = interpolate(values, xy, n=200)
    ax.contourf(gx, gy, np.clip(z, -lim, lim), levels=np.linspace(-lim, lim, 41), cmap="RdBu")
    ax.add_patch(Circle((0, 0), 1.02, fill=False, lw=2.5, ec="#7dd3fc"))
    ax.add_patch(Polygon([[-0.12, 1.0], [0, 1.16], [0.12, 1.0]], closed=False,
                         fill=False, lw=2.5, ec="#7dd3fc"))
    inside = np.hypot(*xy.T) <= 1.0
    ax.scatter(*xy[inside].T, s=5, c="#e0f2fe", alpha=0.6, lw=0)
    ax.set_title(title, color="#e0f2fe", fontsize=15, pad=8)
    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-1.2, 1.25)
    ax.set_aspect("equal")
    ax.axis("off")


def main():
    trials, labels, times, channels, _ = load_trials(SUBJECT, IMAGINED_RUNS, (8.0, 13.0))
    xy = electrode_xy(channels)

    fig = plt.figure(figsize=(16, 5.2), facecolor=BG)
    text = fig.add_axes([0.03, 0.05, 0.55, 0.9])
    text.axis("off")
    text.text(0, 0.80, "EEG Motor-Imagery Decoder", color="white", fontsize=34,
              weight="bold", transform=text.transAxes)
    text.text(0, 0.64, "& Interactive BCI Web App", color="#7dd3fc", fontsize=28,
              transform=text.transAxes)
    text.text(0, 0.44, "Decoding imagined left vs right hand movement\n"
                       "from a single 2-second EEG trial",
              color="#cbd5e1", fontsize=16, transform=text.transAxes, linespacing=1.5)
    text.text(0, 0.12, "CSP + LDA in NumPy   ·   up to 96% accuracy   ·   "
                       "Streamlit app   ·   FastAPI",
              color="#94a3b8", fontsize=13, transform=text.transAxes)

    erd = {hand: erd_per_channel(trials[labels == hand], times) for hand in ("left", "right")}
    shared = (erd["left"] + erd["right"]) / 2
    lim = np.nanpercentile(np.abs(erd["left"] - shared), 95)
    for i, hand in enumerate(("left", "right")):
        ax = fig.add_axes([0.58 + i * 0.205, 0.08, 0.2, 0.78])
        draw_head(ax, erd[hand] - shared, xy, f"Imagine {hand} hand", lim)
    fig.text(0.785, 0.04, f"Real EEG, S{SUBJECT:03d}: blue = mu rhythm weakens more than for the other hand",
             color="#64748b", fontsize=10, ha="center")

    out = ROOT / "figures" / "cover.png"
    fig.savefig(out, dpi=110, facecolor=BG)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
