"""The figures of the claimset tbats-boxcox-shift, drawn from the run's recorded outputs:
figure 1 from the pairs of RN1 (lab/runs/RN1/pairs.csv), figure 2 from its results
(lab/runs/RN1/results.json). Usage: python figures.py <study folder> <output folder>."""

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = {"backcasting": ("#257de0", "o"), "optimal": ("#f47230", "^")}
LAMBDAS = ["0.0", "0.1", "0.25", "0.5", "0.75", "0.9", "1.0", "estimated"]
FLOOR = 1e-17  # where the exact zeros are drawn
plt.rcParams.update({"font.size": 9, "text.color": TEXT, "axes.labelcolor": TEXT,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": MUTED})


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


LABELS = {"backcasting": "initial states by backcasting", "optimal": "initial states estimated by the optimiser"}


def violins(ax, groups, positions, colour):
    """Violins of log10 of the non-zero values, with boxplots on top."""
    for values, x in zip(groups, positions):
        nonzero = np.log10(values[values > 0])
        if len(nonzero) < 2:
            continue
        body = ax.violinplot(nonzero, [x], widths=0.36, showextrema=False)["bodies"][0]
        body.set_facecolor(colour)
        body.set_edgecolor(colour)
        body.set_alpha(0.35)
        ax.boxplot(nonzero, positions=[x], widths=0.1, showfliers=False, patch_artist=True,
                   boxprops={"facecolor": "white", "edgecolor": colour, "linewidth": 1.2},
                   medianprops={"color": colour, "linewidth": 1.6},
                   whiskerprops={"color": colour}, capprops={"color": colour})


def figure_pairs(study, out):
    """Top: violins and boxplots of the non-zero maximum relative differences of RN1's pairs, by lambda
    and initialisation. Bottom: the share of pairs whose fits are identical to the last bit."""
    rows = list(csv.DictReader(open(study / "lab/runs/RN1/pairs.csv")))
    fig, (ax, bottom) = plt.subplots(2, 1, figsize=(7.2, 4.6), dpi=200, sharex=True,
                                     gridspec_kw={"height_ratios": [4, 1.2]})
    for k, (initial, (colour, _)) in enumerate(SERIES.items()):
        groups = [np.array([float(r["all"]) for r in rows if r["lambda"] == lam and r["initial"] == initial])
                  for lam in LAMBDAS]
        positions = [i + (k - 0.5) * 0.4 for i in range(len(LAMBDAS))]
        violins(ax, groups, positions, colour)
        shares = [np.mean(g == 0) for g in groups]
        bottom.bar(positions, shares, width=0.34, color=colour, alpha=0.8, label=LABELS[initial])
        ax.scatter([], [], color=colour, s=30, label=LABELS[initial])
    ax.axhline(-6, color=TEXT, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(len(LAMBDAS) - 0.5, -5.8, "tolerance $10^{-6}$", ha="right", va="bottom", color=TEXT)
    ax.set_ylim(-16, -4)
    ax.set_yticks(range(-16, -3, 2), [f"$10^{{{k}}}$" for k in range(-16, -3, 2)])
    ax.set_ylabel("largest relative difference\nbetween the two fits")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    bottom.set_ylim(0, 1)
    bottom.set_yticks([0, 0.5, 1], ["0", "50%", "100%"])
    bottom.set_ylabel("identical\nto the last bit")
    bottom.set_xticks(range(len(LAMBDAS)), [lam.rstrip("0").rstrip(".") if lam != "estimated" else "estimated"
                                            for lam in LAMBDAS])
    bottom.set_xlabel("$\\lambda$")
    bottom.set_xlim(-0.6, len(LAMBDAS) - 0.4)
    for a in (ax, bottom):
        style(a)
    fig.tight_layout()
    fig.savefig(out / "fig1-pairs.png")


def figure_optimiser(study, out):
    """RN2: violins and boxplots of the non-zero maximum relative differences at identical parameters and
    after estimation, by initialisation; below, the share of pairs identical to the last bit."""
    rows = [r for r in csv.DictReader(open(study / "lab/runs/RN2/pairs.csv")) if not r["failed"]]
    fits = ("identical parameters", "after estimation")
    fig, (ax, bottom) = plt.subplots(2, 1, figsize=(7.2, 4.4), dpi=200, sharex=True,
                                     gridspec_kw={"height_ratios": [4, 1.2]})
    for k, (initial, (colour, _)) in enumerate(SERIES.items()):
        groups = [np.array([float(r[f]) for r in rows if r["initial"] == initial]) for f in fits]
        positions = [i + (k - 0.5) * 0.4 for i in range(len(fits))]
        violins(ax, groups, positions, colour)
        bottom.bar(positions, [np.mean(g == 0) for g in groups], width=0.34, color=colour, alpha=0.8)
        ax.scatter([], [], color=colour, s=30, label=LABELS[initial])
    ax.axhline(-6, color=TEXT, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(len(fits) - 0.5, -5.8, "tolerance $10^{-6}$", ha="right", va="bottom", color=TEXT)
    ax.set_ylim(-16, -4)
    ax.set_yticks(range(-16, -3, 2), [f"$10^{{{k}}}$" for k in range(-16, -3, 2)])
    ax.set_ylabel("largest relative difference\nbetween the two fits")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    bottom.set_ylim(0, 1)
    bottom.set_yticks([0, 0.5, 1], ["0", "50%", "100%"])
    bottom.set_ylabel("identical\nto the last bit")
    bottom.set_xticks(range(len(fits)), ["at identical parameters", "after estimation"])
    bottom.set_xlim(-0.6, len(fits) - 0.4)
    for a in (ax, bottom):
        style(a)
    fig.tight_layout()
    fig.savefig(out / "fig2-optimiser.png")


if __name__ == "__main__":
    study, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    figure_pairs(study, out)
    figure_optimiser(study, out)
