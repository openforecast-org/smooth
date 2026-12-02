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


MEASURES = {  # column of RN1's pairs, axis label (the measure's formula)
    "loglik": ("d loglik", "$|\\ell_S - \\ell_B|$", "log-likelihood"),
    "fitted": ("fitted", "$\\max_t |\\hat{y}_{S,t} - \\hat{y}_{B,t}| \\,/\\, \\sigma_y$", "fitted values"),
    "errors": ("errors", "$\\max_t |e_{S,t} - e_{B,t}| \\,/\\, \\mathrm{sd}(e_B)$", "errors"),
    "forecast": ("forecast", "$\\max_h |\\hat{y}_{S,T+h} - \\hat{y}_{B,T+h}| \\,/\\, \\sigma_y$", "point forecasts"),
}


def panel(ax, groups, positions, colour, label, title):
    violins(ax, groups, positions, colour)
    for x, g in zip(positions, groups):
        if g.max() > 0:
            ax.scatter([x], [np.log10(g.max())], marker="D", s=14, color=TEXT, zorder=4)
    ax.axhline(-6, color=TEXT, linewidth=0.8, linestyle=(0, (4, 3)))
    ax.set_ylim(-17, -4)
    ax.set_yticks(range(-16, -3, 4), [f"$10^{{{k}}}$" for k in range(-16, -3, 4)])
    ax.set_ylabel(label, fontsize=8)
    ax.set_title(title, fontsize=9, loc="left")
    style(ax)


def figure_pairs(study, out):
    """RN1, one panel per measure: for each lambda, the differences of all pairs (both initialisations and
    structures) as a violin with a boxplot of the non-zero values; the diamond is the largest; the dashed line
    is the tolerance of 1e-6."""
    rows = list(csv.DictReader(open(study / "lab/runs/RN1/pairs.csv")))
    colour = SERIES["backcasting"][0]
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.2), dpi=200, sharex=True)
    for ax, (column, label, title) in zip(axes.ravel(), MEASURES.values()):
        groups = [np.abs(np.array([float(r[column]) for r in rows if r["lambda"] == lam])) for lam in LAMBDAS]
        panel(ax, groups, range(len(LAMBDAS)), colour, label, title)
    for ax in axes[1]:
        ax.set_xticks(range(len(LAMBDAS)), [lam.rstrip("0").rstrip(".") if lam != "estimated" else "est."
                                            for lam in LAMBDAS], fontsize=7)
        ax.set_xlabel("$\\lambda$")
    fig.tight_layout()
    fig.savefig(out / "fig1-pairs.png")


def figure_optimiser(study, out):
    """RN6 (RN2's pairs refitted measure by measure), one panel per measure: the differences at identical
    parameters and after estimation, by initialisation; the diamond is the largest."""
    rows = [r for r in csv.DictReader(open(study / "lab/runs/RN6/pairs-rn2.csv")) if not r["failed"]]
    fits = ("identical parameters", "after estimation")
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.2), dpi=200, sharex=True)
    for ax, (m, (_, label, title)) in zip(axes.ravel(), MEASURES.items()):
        for k, (initial, (colour, _)) in enumerate(SERIES.items()):
            groups = [np.abs(np.array([float(r[f"{f}: {m}"]) for r in rows if r["initial"] == initial]))
                      for f in fits]
            panel(ax, groups, [i + (k - 0.5) * 0.4 for i in range(len(fits))], colour, label, title)
    for ax in axes[1]:
        ax.set_xticks(range(len(fits)), ["at identical\nparameters", "after\nestimation"], fontsize=7)
    handles = [plt.scatter([], [], color=c, s=30) for c, _ in SERIES.values()]
    fig.legend(handles, [LABELS[k] for k in SERIES], frameon=False, loc="upper center", ncol=2, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out / "fig2-optimiser.png")


ADAM_MODELS = ["ETS(A,N,N)", "ETS(A,Ad,A)", "ARIMA(0,1,1)", "regression with an intercept",
               "ARMA(1,1) with a constant", "ARMA(1,1) without a constant", "AR(1) without a constant",
               "regression without an intercept"]
ADAM_LABELS = ["ETS\n(A,N,N)", "ETS\n(A,Ad,A)", "ARIMA\n(0,1,1)", "regr.\nintercept", "ARMA(1,1)\nconstant",
               "ARMA(1,1)\nno const.", "AR(1)\nno const.", "regr.\nno intercept"]


def figure_adam(study, out):
    """RN8, one panel per measure: the differences of ADAM's (and ALM's) fits to the BC and to the SBC of
    the series, lambda above 0, by model and initialisation; the diamond is the largest; models left of the
    grey line have a direction absorbing a constant."""
    rows = [r for r in csv.DictReader(open(study / "lab/runs/RN8/pairs.csv")) if not r["failed"]
            and r["lambda"] != "0.0"]
    fig, axes = plt.subplots(2, 1, figsize=(7.4, 5.4), dpi=200, sharex=True)
    panels = (("loglik", "$|\\ell_S - \\ell_B|$", "log-likelihood"),
              ("scaled", "maximum scaled difference", "fitted values, errors and point forecasts"))
    for ax, (column, label, title) in zip(axes, panels):
        for k, (initial, (colour, _)) in enumerate(SERIES.items()):
            groups = [np.array([float(r[column]) for r in rows if r["model"] == m and r["initial"] == initial])
                      for m in ADAM_MODELS]
            panel(ax, groups, [i + (k - 0.5) * 0.4 for i in range(len(ADAM_MODELS))], colour, label, title)
        ax.set_ylim(-17, 3)
        ax.set_yticks(range(-16, 3, 4), [f"$10^{{{k}}}$" for k in range(-16, 3, 4)])
        ax.axvline(3.5, color=MUTED, linewidth=0.8, linestyle=":")
    axes[1].set_xticks(range(len(ADAM_MODELS)), ADAM_LABELS, fontsize=7)
    handles = [plt.scatter([], [], color=c, s=30) for c, _ in SERIES.values()]
    fig.legend(handles, [LABELS[k] for k in SERIES], frameon=False, loc="upper center", ncol=2, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out / "fig3-adam.png")


if __name__ == "__main__":
    study, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    figure_pairs(study, out)
    figure_optimiser(study, out)
    figure_adam(study, out)
