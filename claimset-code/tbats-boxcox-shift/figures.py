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


def figure_pairs(study, out):
    rows = list(csv.DictReader(open(study / "lab/runs/RN1/pairs.csv")))
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=200)
    rng = np.random.default_rng(1)
    for k, (initial, (colour, marker)) in enumerate(SERIES.items()):
        for i, lam in enumerate(LAMBDAS):
            values = np.array([float(r["all"]) for r in rows
                               if r["lambda"] == lam and r["initial"] == initial])
            x = i + (k - 0.5) * 0.36 + rng.uniform(-0.12, 0.12, len(values))
            ax.scatter(x, np.maximum(values, FLOOR), s=9, marker=marker, color=colour, alpha=0.55,
                       linewidths=0, label=initial if i == 0 else None)
    ax.axhline(1e-6, color=TEXT, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(len(LAMBDAS) - 0.5, 1.6e-6, "tolerance $10^{-6}$", ha="right", va="bottom", color=TEXT)
    ax.set_yscale("log")
    ax.set_ylim(FLOOR / 3, 1e-4)
    ax.set_yticks([FLOOR] + [10.0 ** k for k in range(-16, -3, 2)],
                  ["exactly 0"] + [f"$10^{{{k}}}$" for k in range(-16, -3, 2)])
    ax.minorticks_off()
    ax.set_xticks(range(len(LAMBDAS)), [lam.rstrip("0").rstrip(".") if lam != "estimated" else "estimated"
                                        for lam in LAMBDAS])
    ax.set_xlabel("$\\lambda$")
    ax.set_ylabel("maximum relative difference")
    ax.legend(title="initialisation", frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              ncol=2, markerscale=1.6)
    style(ax)
    fig.tight_layout()
    fig.savefig(out / "fig1-pairs.png")


def figure_tests(study, out):
    results = json.loads((study / "lab/runs/RN1/results.json").read_text())
    margins = {"loglik": 0.01, "sigma": 0.001, "forecast 1": 0.01}
    names = {"loglik": "log-likelihood", "sigma": "log sigma ratio", "forecast 1": "one-step forecast"}
    rows = []
    for lam in ("fixed", "estimated"):
        for m, delta in margins.items():
            r = next(e for e in results if e["variable"] == "mean paired difference"
                     and e["conditions"]["lambda"] == lam and e["conditions"]["measure"] == m
                     and e["conditions"]["initial"] == "all")
            rows.append((f"{names[m]}, $\\lambda$ {lam}", r["interval"]["lower"] / delta,
                         r["interval"]["upper"] / delta))
    fig, ax = plt.subplots(figsize=(7.2, 2.8), dpi=200)
    ax.axvspan(-1, 1, color="#eef3fb", zorder=0)
    for x in (-1, 1):
        ax.axvline(x, color=TEXT, linewidth=1, linestyle=(0, (4, 3)))
    for i, (label, lower, upper) in enumerate(rows):
        ax.plot([lower, upper], [i, i], color=SERIES["backcasting"][0], linewidth=2)
        ax.scatter([(lower + upper) / 2], [i], color=SERIES["backcasting"][0], s=18, zorder=3)
        ax.text(1.08, i, f"within {max(abs(lower), abs(upper)):.0e} of 0", va="center", color=MUTED)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(-1.3, 1.9)
    ax.set_xticks([-1, 0, 1], ["$-\\delta$", "0", "$\\delta$"])
    ax.set_xlabel("98% interval of the mean paired difference, in units of its margin $\\delta$")
    style(ax)
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(out / "fig2-equivalence.png")


if __name__ == "__main__":
    study, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    figure_pairs(study, out)
    figure_tests(study, out)
