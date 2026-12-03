"""Completes the claimset exported from the lab record of tbats-boxcox-shift: references, definitions, one
evidence object per analysis, the formal proof, assumptions, limitations, figures, contributors and paper
metadata. Usage, from the code checkout: python complete.py <exported claimset> [checks]; the second form adds
the independent checks after `claimset renumber`, as their notes use the final IDs."""

import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

STUDY = Path("claimset/tbats-boxcox-shift")
REPO = "https://github.com/openforecast-org/smooth"
ALL = {"comparison": "SBC vs BC", "initial": "all", "structure": "all", "scenario": "all"}
FIGURES = Path("/tmp/claude-0/-home-user-smooth/7044e402-46cb-5e41-bdf5-ea37cde1d779/scratchpad/figs")


def git_head(path="."):
    return subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


CODE_COMMIT, RECORD_COMMIT = git_head(), git_head(str(STUDY))


def sig(x, n=4):
    """A value to n significant digits."""
    if not isinstance(x, float) or x == 0 or not math.isfinite(x):
        return x
    return round(x, n - 1 - int(math.floor(math.log10(abs(x)))))


def run_results(run):
    return json.loads((STUDY / f"lab/runs/{run}/results.json").read_text())


RN1 = {(r["variable"], json.dumps(r["conditions"], sort_keys=True)): r for r in run_results("RN1")}


def get(variable, **conditions):
    cond = {**ALL, "lambda": "all", "measure": "all", **conditions}
    return RN1[(variable, json.dumps(cond, sort_keys=True))]


REFERENCES = [("B1", "10.1111/j.2517-6161.1964.tb00553.x"), ("B2", "10.1198/jasa.2011.tm09771"),
              ("B3", "10.1007/978-3-540-71918-2"), ("B4", "10.1201/9781003452652"),
              ("B5", "10.1007/BF01068419"), ("B6", "10.1214/ss/1032280304"), ("B7", "10.1093/biomet/26.4.404")]

SCALED_FORMULA = ("\\frac{\\max_t |\\hat{y}_{S,t} - \\hat{y}_{B,t}|}{\\sigma_y}, "
                  "\\frac{\\max_t |e_{S,t} - e_{B,t}|}{\\mathrm{sd}(e_B)}, "
                  "\\frac{\\max_{h \\le 12} |\\hat{y}_{S,T+h} - \\hat{y}_{B,T+h}|}{\\sigma_y}")
DEFINITIONS = [
    {"id": "D8", "term": "Box-Cox transform", "short": "BC", "kind": "method", "source": "B1",
     "definition": "The transform of the data that TBATS is fitted to, as smooth implements it "
     "(python/src/smooth/adam_general/core/tbats/structure.py): for a positive observation $y_t$ and "
     "the Box-Cox parameter $\\lambda \\in [0, 1]$,\n\n"
     "$$z_t = \\left\\{ \\begin{array}{ll} \\dfrac{y_t^{\\lambda} - 1}{\\lambda}, & 0 < \\lambda \\le 1, \\\\ "
     "\\log y_t, & \\lambda = 0, \\end{array} \\right.$$\n\n"
     "and its inverse, applied to fitted values, forecasts and their bounds,\n\n"
     "$$y_t = \\left\\{ \\begin{array}{ll} \\max(\\lambda z_t + 1, 0)^{1/\\lambda}, & 0 < \\lambda \\le 1, \\\\ "
     "\\exp(z_t), & \\lambda = 0. \\end{array} \\right.$$\n\n"
     "The floor at zero is smooth's rule where the inverse is undefined. The Jacobian "
     "$\\frac{\\partial z_t}{\\partial y_t} = y_t^{\\lambda - 1}$ enters the likelihood."},
    {"id": "D9", "term": "shifted Box-Cox transform", "short": "SBC", "kind": "method",
     "definition": "The [[D8:Box-Cox transform]] $z_t$ moved by the constant $\\lambda$,\n\n"
     "$$\\tilde{z}_t = z_t + \\lambda = \\left\\{ \\begin{array}{ll} \\dfrac{y_t^{\\lambda} - 1}{\\lambda} + \\lambda, "
     "& 0 < \\lambda \\le 1, \\\\ \\log y_t, & \\lambda = 0, \\end{array} \\right.$$\n\n"
     "with the inverse\n\n"
     "$$y_t = \\left\\{ \\begin{array}{ll} \\max\\big(\\lambda (\\tilde{z}_t - \\lambda) + 1, 0\\big)^{1/\\lambda}, "
     "& 0 < \\lambda < 1, \\\\ \\tilde{z}_t, & \\lambda = 1, \\\\ \\exp(\\tilde{z}_t), & \\lambda = 0, "
     "\\end{array} \\right.$$\n\n"
     "so that it is the identity at $\\lambda = 1$, where $\\frac{y_t - 1}{1} + 1 = y_t$, and the "
     "logarithm at $\\lambda = 0$; it is continuous in $\\lambda$ on $[0, 1]$, and its Jacobian is that "
     "of the Box-Cox transform. Its inverse at $\\lambda = 1$ has no floor at zero."},
    {"id": "D25", "term": "ADAM single-source-of-error state space model", "short": "ADAM SSOE model",
     "kind": "method", "source": "B4",
     "definition": "The pure additive model of the [[D22:ADAM framework]] for data $z_t$, $t = 1, \\dots, T$,\n\n"
     "$$\\begin{aligned} z_t &= \\mathbf{w}_t'\\mathbf{v}_{t-\\boldsymbol{l}} + \\epsilon_t, \\\\ "
     "\\mathbf{v}_t &= \\mathbf{F}\\mathbf{v}_{t-\\boldsymbol{l}} + \\mathbf{g}\\epsilon_t, \\end{aligned}$$\n\n"
     "where $\\mathbf{v}_t$ is the vector of states, $\\boldsymbol{l}$ the vector of their lags, "
     "$\\mathbf{v}_{t-\\boldsymbol{l}}$ the vector whose $i$-th element is the $i$-th state at time $t - l_i$, "
     "$\\mathbf{w}_t$ the measurement vector (constant, except for the values of explanatory variables), "
     "$\\mathbf{F}$ the transition matrix, $\\mathbf{g}$ the persistence vector and $\\epsilon_t$ the error, of "
     "scale $\\sigma$. The parameter vector $\\boldsymbol{\\theta}$ sets $\\mathbf{w}_t$, $\\mathbf{F}$, $\\mathbf{g}$ "
     "and $\\sigma$, and the initial states $\\mathbf{v}_0$ are the states before $t = 1$ at their lags. Given "
     "them, the filter computes the fitted values $\\hat{z}_t = \\mathbf{w}_t'\\mathbf{v}_{t-\\boldsymbol{l}}$, the "
     "errors $e_t = z_t - \\hat{z}_t$ and the states $\\mathbf{v}_t = \\mathbf{F}\\mathbf{v}_{t-\\boldsymbol{l}} + "
     "\\mathbf{g}e_t$, and the $h$-step point forecasts by the same recursion with zero errors. ETS with additive "
     "components, ARIMA, regression and TBATS in smooth are of this form."},
    {"id": "D22", "term": "ADAM framework", "kind": "theory", "source": "B4",
     "definition": "The single-source-of-error state-space framework of smooth, in which TBATS and ADAM are "
     "implemented."},
    {"id": "D10", "term": "TBATS", "kind": "method", "source": "B2",
     "definition": "smooth's Python TBATS (version 1.3.0 at the code commit of the runs), built on the "
     "[[D22:ADAM framework]]: ETS level and trend, trigonometric seasonality and ARMA errors fitted to "
     "the transformed data, by likelihood unless another loss is chosen. Its initial states are found by "
     "backcasting (`initial=\"backcasting\"`, the default, and `\"complete\"`), are the coefficients of a "
     "global regression with an intercept on the transformed data plus estimated deviations "
     "(`\"optimal\"`, `\"two-stage\"`), or minimise a profile of the loss (`\"gradient\"`)."},
    {"id": "D23", "term": "multiplicative ETS", "kind": "method", "source": "B3",
     "definition": "Exponential smoothing state-space models with multiplicative errors, used here only "
     "as data-generating processes."},
    {"id": "D11", "term": "simulated positive series", "kind": "data",
     "definition": "Positive monthly series of 120 observations, 15 from each of six data-generating "
     "processes for each set of seeds, simulated by claimset-code/tbats-boxcox-shift/compare.py with "
     "smooth's `sim_es()` and `sim_ssarima()` (seed $1000k + s$ for the $k$-th process, $k = 0, \\dots, 5$, "
     "and $s$ the seed within the process): ETS(M,N,N) with level smoothing 0.1 and initial level 100; "
     "ETS(M,Md,N) with level smoothing 0.1, trend smoothing 0.01, damping 0.95, initial level 100 and initial "
     "trend 1.005; ETS(M,N,M) with level smoothing 0.1, seasonal smoothing 0.05 and initial seasonal indices "
     "$1 + 0.2 \\sin\\frac{2 \\pi j}{12}$ for the months $j = 1, \\dots, 12$; ETS(M,Md,M) combining the two; all [[D23:multiplicative ETS]] "
     "with log-normal errors of standard deviation 0.02 on the log scale; ARMA(1,1) with AR 0.7 and MA "
     "0.3, and ARMA(2,1) with AR 0.5 and 0.2 and MA 0.3, both with constant 23.08 (mean 100) and normal "
     "errors of standard deviation 3, keeping the last 120 of 180 observations. Seeds 1 to 15 give the "
     "series of the first test, 16 to 30 those of the test of the optimiser, 31 to 45 those of the test "
     "of ADAM."},
    {"id": "D12", "term": "paired transform comparison", "kind": "design",
     "definition": "Each pair (a series of the [[D11:simulated positive series]], a value of "
     "$\\lambda$, an initialisation and a structure) is fitted once with the [[D8:Box-Cox transform]] "
     "and once with the [[D9:shifted Box-Cox transform]], all other settings equal: $\\lambda$ fixed "
     "at 0, 0.1, 0.25, 0.5, 0.75, 0.9 or 1 or estimated; initialisation backcasting or optimal; structure "
     "selected (trend, harmonics and ARMA orders chosen by AICc, the defaults) or fixed at the generating "
     "process's own (trend none or damped, one harmonic of period 12 for the seasonal processes, the ARMA "
     "orders of the ARMA processes); point forecasts 12 steps ahead from the end of each series."},
    {"id": "D13", "term": "maximum scaled difference (four measures)", "short": "max scaled diff (4)",
     "kind": "variable",
     "definition": "For a pair, the largest of four differences between its fit with the "
     "[[D9:shifted Box-Cox transform]] ($S$) and with the [[D8:Box-Cox transform]] ($B$), each divided "
     "by a scale:\n\n"
     f"$$\\max\\left( \\frac{{|\\ell_S - \\ell_B|}}{{\\max(1, |\\ell_B|)}}, {SCALED_FORMULA} \\right),$$\n\n"
     "with $\\ell$ the log-likelihood, $\\hat{y}_t$ the fitted values and $\\hat{y}_{T+h}$ the point "
     "forecasts in the space of the data, $e_t$ the errors in the transformed space, $T = 120$, "
     "$\\sigma_y = \\sqrt{\\frac{1}{T} \\sum_t (y_t - \\hat{y}_{B,t})^2}$ and $\\mathrm{sd}(e_B)$ the "
     "standard deviation of the errors of $B$ (divisor $T$); then the maximum over the pairs of a group. "
     "A pair where only one fit fails, or where values are missing in only one fit, is counted apart, "
     "among the units where only one transform failed."},
    {"id": "D17", "term": "absolute log-likelihood difference", "short": "abs log-lik diff", "kind": "variable",
     "definition": "For a pair, $|\\ell_S - \\ell_B|$, the absolute difference of the log-likelihoods of "
     "the fit with the [[D9:shifted Box-Cox transform]] ($S$) and with the [[D8:Box-Cox transform]] "
     "($B$), with no scaling: a difference of log-likelihoods is the log of a likelihood ratio."},
    {"id": "D18", "term": "maximum scaled difference (three measures)", "short": "max scaled diff (3)",
     "kind": "variable",
     "definition": f"For a pair,\n\n$$\\max\\left( {SCALED_FORMULA} \\right),$$\n\nthe largest difference "
     "of the fitted values, the errors and the point forecasts between the fit with the "
     "[[D9:shifted Box-Cox transform]] ($S$) and with the [[D8:Box-Cox transform]] ($B$), with the "
     "symbols of [[D13:maximum scaled difference (four measures)]]."},
    {"id": "D14", "term": "paired differences", "kind": "variable",
     "definition": "For a pair, the differences of the fit with the [[D9:shifted Box-Cox transform]] "
     "from that with the [[D8:Box-Cox transform]]: of the log-likelihood, $d_{\\ell} = \\ell_S - "
     "\\ell_B$; of the scale, $d_{\\sigma} = \\log \\frac{\\sigma_S}{\\sigma_B}$, $\\sigma$ being "
     "TBATS's standard deviation of the transformed-space residuals; and of the one-step-ahead point "
     "forecast, $d_f = \\frac{\\hat{y}_{S,T+1} - \\hat{y}_{B,T+1}}{\\sigma_y}$, with $\\sigma_y$ as in "
     "[[D13:maximum scaled difference (four measures)]]. Each series contributes the "
     "mean of each over its pairs."},
    {"id": "D24", "term": "intersection-union test", "kind": "method", "source": "B6",
     "definition": "A test of a hypothesis that holds only if each of several component hypotheses "
     "holds, rejecting when every component test rejects at level $\\alpha$, with no multiplicity "
     "correction."},
    {"id": "D20", "term": "two one-sided tests", "short": "TOST", "kind": "method", "source": "B5",
     "definition": "The test of equivalence of a mean $\\mu$ to zero within margins $\\pm \\delta$: two "
     "one-sided t-tests of the null hypotheses $\\mu \\le -\\delta$ and $\\mu \\ge \\delta$, each at "
     "level $\\alpha$, the p-value being the larger of the two; equivalence is shown when it is below "
     "$\\alpha$, that is, when the $1 - 2\\alpha$ confidence interval of the mean lies inside "
     "$(-\\delta, \\delta)$. Here it is applied to the 90 per-series means of each of the "
     "[[D14:paired differences]], at $\\alpha = 0.01$ (98% intervals), with margins 0.01 for $d_{\\ell}$, "
     "0.001 for $d_{\\sigma}$ and 0.01 for $d_f$; equivalence on all three is required, as an "
     "[[D24:intersection-union test]]."},
    {"id": "D21", "term": "Clopper-Pearson bounds", "kind": "method", "source": "B7",
     "definition": "Exact confidence bounds for a binomial share; here the one-sided 99% lower and "
     "upper bounds (the 98% interval) of a share among the 90 series."},
    {"id": "D15", "term": "share of divergent series", "kind": "variable",
     "definition": "The share of the series with at least one pair where $|d_{\\ell}| > 0.01$, "
     "$|d_{\\sigma}| > 0.001$ or $|d_f| > 0.01$ ([[D14:paired differences]]), or where only one "
     "transform failed, with its [[D21:Clopper-Pearson bounds]]."},
]
RN1_ROWS = {"C1": ["E1.T1.r1"], "C2": ["E1.T1.r2"], "C3": ["E1.T2.r1"], "C4": ["E1.T2.r2"]}
RECORD_TERMS = ("D16", "D19")  # from the record: evaluation at identical parameters, ADAM on transformed data
ORDER = ["D8", "D9", "D22", "D25", "D10", "D23", "D11", "D12", "D16", "D19", "D17", "D13", "D18", "D14", "D24",
         "D20", "D21", "D15"]
MARKERS = {"[[D9:SBC]]": "[[D9:shifted Box-Cox transform]]", "[[D8:BC]]": "[[D8:Box-Cox transform]]",
           "[[D13:maximum relative difference]]": "[[D13:maximum scaled difference (four measures)]]",
           "[[D18:maximum scaled difference]]": "[[D18:maximum scaled difference (three measures)]]"}
NUMBERS = {"1e-6": "$10^{-6}$", "1e-11": "$10^{-11}$"}


def typeset(text):
    """Term markers by their full names; lambda and the tolerances as mathematics outside formulas."""
    for old, new in MARKERS.items():
        text = text.replace(old, new)
    parts = re.split(r"(\$\$.*?\$\$|\$.*?\$|\[\[.*?\]\])", text, flags=re.S)
    for i in range(0, len(parts), 2):
        parts[i] = re.sub(r"\blambda\b", "$\\\\lambda$", parts[i])
        for old, new in NUMBERS.items():
            parts[i] = parts[i].replace(old, new)
    return "".join(parts)


# The evidence of the first test (RN1): its tables and results, built from the run's results
def table(tid, description, row_label, rows, columns, conditions=None):
    return {"id": tid, "artefact": "A1", "conditions": conditions or dict(ALL), "row_labels": [row_label],
            "description": description, "columns": columns, "rows": rows}


def rn1_tables():
    measures = ["loglik", "fitted", "errors", "forecast", "all"]
    columns = [{"variable": v, "conditions": {"measure": "all"}} for v in
               ("pairs compared", "units where only one transform failed", "pairs excluded by both failed")]
    columns += [{"variable": "D13", "conditions": {"measure": m}, "statistic": "max"} for m in measures]
    columns += [{"variable": "pairs with a different model", "conditions": {"measure": "all"}},
                {"variable": "maximum absolute difference in lambda", "conditions": {"measure": "all"},
                 "statistic": "max"}]
    name = lambda v: "maximum relative difference" if v == "D13" else v  # noqa: E731  (the run's name)
    t1 = [{"id": f"r{i}", "label": [lam], "values": [sig(get(name(c["variable"]), **{"lambda": lam,
                                                                                        **c["conditions"]})["value"])
                                                     for c in columns]}
          for i, lam in enumerate(("fixed", "estimated"), 1)]
    tests = ("loglik", "sigma", "forecast 1")
    t2 = [{"id": f"r{i}", "label": [lam], "values": [sig(float(get("TOST p-value", **{"lambda": lam, "measure": m})
                                                               ["value"])) for m in tests]}
          for i, lam in enumerate(("fixed", "estimated"), 1)]
    t3 = [{"id": f"r{i}", "label": [ini], "values": [sig(get(name("D13"), **{"lambda": lam, "initial": ini})["value"])
                                                     for lam in ("fixed", "estimated")]}
          for i, ini in enumerate(("backcasting", "optimal"), 1)]
    return [
        table("T1", "The identity check of the [[D9:shifted Box-Cox transform]] against the "
              "[[D8:Box-Cox transform]], for $\\lambda$ fixed and estimated, over all initialisations, "
              "structures and processes.", "lambda", t1, columns),
        table("T2", "The p-values of the [[D20:two one-sided tests]] of the 90 per-series means of the "
              "[[D14:paired differences]] of the log-likelihood, sigma and the one-step-ahead point "
              "forecast, for $\\lambda$ fixed and estimated.", "lambda", t2,
              [{"variable": "TOST p-value", "conditions": {"measure": m}, "statistic": "p_value"} for m in tests]),
    ]


def rn1_results():
    out = []
    for lam in ("fixed", "estimated"):
        for m in ("loglik", "sigma", "forecast 1"):
            r = get("mean paired difference", **{"lambda": lam, "measure": m})
            out.append({"variable": "D14", "value": sig(r["value"]), "statistic": "mean", "n": 90,
                        "conditions": {**ALL, "lambda": lam, "measure": m},
                        "interval": {"level": 0.98, "lower": sig(r["interval"]["lower"]),
                                     "upper": sig(r["interval"]["upper"]), "kind": "confidence"}})
        r = get("share of divergent series", **{"lambda": lam})
        out.append({"variable": "D15", "value": r["value"], "n": 90,
                    "conditions": {**ALL, "lambda": lam, "measure": "all"},
                    "interval": {"level": 0.98, "lower": r["interval"]["lower"],
                                 "upper": sig(r["interval"]["upper"]), "kind": "confidence"}})
    return [{"id": f"R{i}", "artefact": "A1", **r} for i, r in enumerate(out, 1)]


def merge(evidence, ids, new_id, extra):
    """One evidence object from several over the same runs: their tables and results, each once, and a map
    from the old pointers (E8.T1.r1, E9.R2) to the new ones."""
    tables, results, pointers, seen_t, seen_r = [], [], {}, {}, {}
    for e in (x for x in evidence if x["id"] in ids):
        for t in e.get("tables", []):
            key = json.dumps([t.get("description"), t.get("columns"), t.get("conditions")], sort_keys=True)
            if key not in seen_t:
                seen_t[key] = f"T{len(tables) + 1}"
                tables.append({**t, "id": seen_t[key]})
            pointers[f"{e['id']}.{t['id']}"] = f"{new_id}.{seen_t[key]}"
        for r in e.get("results", []):
            key = json.dumps([r.get("variable"), r.get("conditions")], sort_keys=True)
            if key not in seen_r:
                seen_r[key] = f"R{len(results) + 1}"
                results.append({**r, "id": seen_r[key]})
            pointers[f"{e['id']}.{r['id']}"] = f"{new_id}.{seen_r[key]}"
    base = next(x for x in evidence if x["id"] == ids[0])
    runs = sorted({r for x in evidence if x["id"] in ids for r in x.get("lab_runs", [])})
    merged = {**base, "id": new_id, "lab_runs": runs, "tables": tables, "results": results, **extra}
    return merged, pointers


def repoint(claim, pointers):
    for s in claim.get("support", []):
        if "results" in s:
            s["results"] = [next((v + p[len(k):] for k, v in pointers.items() if p == k or p.startswith(k + ".")), p)
                            for p in s["results"]]
        if s.get("evidence") and s["evidence"] + ".T1" in pointers:
            s["evidence"] = pointers[s["evidence"] + ".T1"].split(".")[0]
        elif s.get("evidence") and any(k.startswith(s["evidence"] + ".") for k in pointers):
            s["evidence"] = next(v for k, v in pointers.items() if k.startswith(s["evidence"] + ".")).split(".")[0]


ADAM_GROUPS = {"H12": "backcast state or intercept", "H13": "estimated by the optimiser", "H14": "none"}
ADAM_MODELS = ["ETS(A,N,N)", "ETS(A,Ad,A)", "ARIMA(0,1,1)", "regression with an intercept", "ARMA(1,1) with a constant",
               "ARMA(1,1) without a constant", "AR(1) without a constant", "regression without an intercept"]


def adam_tables():
    """RN8: the three groups of models, every value of each, and the models one by one."""
    res = run_results("RN8")
    val = lambda v, **c: next(r["value"] for r in res if r["variable"] == v and r["conditions"] == c)  # noqa: E731
    group_vars = [("pairs compared", "pairs compared"), ("maximum absolute log-likelihood difference",
                  "maximum absolute log-likelihood difference"), ("D18", "maximum scaled difference"),
                  ("share of pairs differing by more than 1e-6", "share of pairs differing by more than 1e-6"),
                  ("units where only one transform failed", "units where only one transform failed")]
    t1 = {"id": "T1", "artefact": "A1", "row_labels": ["hypothesis", "absorbing direction"],
          "description": "ADAM and ALM fitted to the [[D8:Box-Cox transform]] and to the "
          "[[D9:shifted Box-Cox transform]], by group of models as the absorbing direction is a backcast state or "
          "an intercept, is estimated by the optimiser, or is missing ($\\lambda > 0$ for the last).",
          "columns": [{"variable": v} for v, _ in group_vars],
          "rows": [{"id": f"r{i}", "label": [h, g], "values": [val(name, hypothesis=h) for _, name in group_vars]}
                   for i, (h, g) in enumerate(ADAM_GROUPS.items(), 1)]}
    cols = [(v, ini) for v in ("maximum absolute log-likelihood difference by model", "maximum scaled difference by model")
            for ini in ("backcasting", "optimal")]
    t2 = {"id": "T2", "artefact": "A1", "row_labels": ["model"],
          "description": "The largest [[D17:absolute log-likelihood difference]] and the largest "
          "[[D18:maximum scaled difference (three measures)]] of each model, by initialisation (the regressions, "
          "fitted by ALM, have none).",
          "columns": [{"variable": "D17" if "log-likelihood" in v else "D18", "conditions": {"initial": ini},
                       "statistic": "max"} for v, ini in cols],
          "rows": [{"id": f"r{i}", "label": [m], "values": [sig(float(val(v, model=m, initial=ini))) for v, ini in cols]}
                   for i, m in enumerate(ADAM_MODELS, 1)]}
    return [t1, t2]


ADAM_ROWS = {"C11": ["E11.T1.r1", "E11.T2.r1", "E11.T2.r2", "E11.T2.r3", "E11.T2.r4"],
             "C12": ["E11.T1.r2", "E11.T2.r1", "E11.T2.r2", "E11.T2.r3", "E11.T2.r5"],
             "C13": ["E11.T1.r3", "E11.T2.r6", "E11.T2.r7", "E11.T2.r8"]}


def rn6_evidence():
    """The exploratory reanalysis (RN6): the largest absolute log-likelihood difference and the largest scaled
    difference of each measure, by group."""
    res = run_results("RN6")
    groups = list(dict.fromkeys(r["conditions"]["group"] for r in res if "group" in r["conditions"]))
    measures = ("loglik", "fitted", "errors", "forecast")
    cell = lambda g, m: next(r["value"] for r in res if r["conditions"].get("group") == g  # noqa: E731
                             and r["conditions"].get("measure") == m)
    run = lambda g: next(r["conditions"]["run"] for r in res if r["conditions"].get("group") == g)  # noqa: E731
    rows = [{"id": f"r{i}", "label": [run(g), g], "values": [sig(cell(g, m)) for m in measures]}
            for i, g in enumerate(groups, 1)]
    columns = [{"variable": "D17", "statistic": "max"}] + \
              [{"variable": "D18", "conditions": {"measure": m}, "statistic": "max"} for m in measures[1:]]
    return {"id": "E15", "profile": "simulation", "planning": "exploratory",
            "description": "Exploratory reanalysis, after the tests were decided, of the first test's pairs "
            "(RN1) and of the optimiser test's pairs refitted (seeds 16 to 30), each measure kept apart and "
            "the log-likelihood difference taken absolute, with no division by $|\\ell_B|$.",
            "setup": {"studied": ["D8", "D9"], "cases": ["D11"], "procedure": ["D12", "D16", "D10"],
                      "lens": ["D17", "D18"]},
            "model": "TBATS fitted to each series with the Box-Cox and with the shifted Box-Cox transform",
            "parameters": "A3", "runs": 1, "availability": {"level": "public"}, "lab_runs": ["RN6"],
            "artefacts": ["A1", "A3"],
            "tables": [{"id": "T1", "artefact": "A1", "row_labels": ["run", "group"], "columns": columns,
                        "description": "The largest [[D17:absolute log-likelihood difference]] and the largest "
                        "scaled difference of the fitted values, errors and point forecasts, by run and group.",
                        "rows": rows}]}


THEOREM_PROOF = [  # C5: by C14 (i), C15 (ii), C16 (iii); a prime marks the model fitted to z_t + c
    ("S1", "Mark with a prime the quantities of the model fitted to $z_t + c$. Its initial states are "
     "$\\mathbf{v}'_0 = \\mathbf{v}_0 + c\\mathbf{u}$.", ["C15", "D25"], "assumption"),
    ("S2", "If the lagged states before $t$ are $\\mathbf{v}'_{t-\\boldsymbol{l}} = \\mathbf{v}_{t-\\boldsymbol{l}} + "
     "c\\mathbf{u}$, the fitted value and error at $t$ are\n\n$$\\hat{z}'_t = \\mathbf{w}_t'(\\mathbf{v}_{t-\\boldsymbol{l}} "
     "+ c\\mathbf{u}) = \\hat{z}_t + c, \\qquad e'_t = (z_t + c) - (\\hat{z}_t + c) = e_t.$$", ["C14"],
     "substitution"),
    ("S3", "The states at $t$ are then\n\n$$\\mathbf{v}'_t = \\mathbf{F}(\\mathbf{v}_{t-\\boldsymbol{l}} + c\\mathbf{u}) "
     "+ \\mathbf{g}e_t = \\mathbf{v}_t + c\\mathbf{u},$$\n\nso, by induction on $t$ from the initial states, $e'_t = e_t$ and "
     "$\\mathbf{v}'_t = \\mathbf{v}_t + c\\mathbf{u}$ for every $t$.", ["S1", "S2", "C14"], "induction"),
    ("S4", "The point forecasts follow the same recursion with zero errors, so\n\n"
     "$$\\hat{z}'_{T+h} = \\hat{z}_{T+h} + c \\quad \\text{for every horizon } h.$$", ["S3", "C14"], "induction"),
    ("S5", "Let $L(\\boldsymbol{\\theta})$ and $L'(\\boldsymbol{\\theta})$ be the losses of the model fitted to $z_t$ "
     "and to $z_t + c$. The steps above hold for every $\\boldsymbol{\\theta}$; the scale is a function of the errors, and "
     "the loss depends on the data only through the errors and terms free of $c$, so\n\n"
     "$$L'(\\boldsymbol{\\theta}) = L(\\boldsymbol{\\theta}) \\quad \\text{for every } \\boldsymbol{\\theta}.$$",
     ["S3", "C16"], "substitution"),
    ("S6", "Hence the minimiser, the minimum and every information criterion are the same, and so is any "
     "structure they select; at the minimiser the fitted values and forecasts move by $c$.",
     ["S5", "S2", "S4"], "substitution"),
]
ADAM_PROOF = [  # C21: the shifted transform in any ADAM model meeting the conditions of C5
    ("V1", "The shifted transform is $\\tilde{z}_t = z_t + \\lambda$, so fitting a model to it is fitting the "
     "model to the Box-Cox transform moved by the constant $c = \\lambda$; its Jacobian\n\n"
     "$$\\frac{\\partial \\tilde{z}_t}{\\partial y_t} = \\frac{\\partial z_t}{\\partial y_t} = y_t^{\\lambda - 1}$$"
     "\n\nis that of the Box-Cox transform, so the two log-likelihoods of the data $y_t$ differ only through "
     "the errors.", ["D8", "D9"], "substitution"),
    ("V2", "For each $\\lambda$ the theorem C5 applies with $c = \\lambda$: the loss is the same function of the "
     "other parameters for every $\\lambda$, hence of all parameters, $\\lambda$ included, and the joint minimiser "
     "is the same.", ["V1", "C5"], "substitution"),
    ("V3", "At the minimiser the transformed fitted values and forecasts of the shifted fit are $\\hat{z} + "
     "\\lambda$, with $\\hat{z}$ those of the Box-Cox fit, and\n\n"
     "$$\\lambda\\big((\\hat{z} + \\lambda) - \\lambda\\big) + 1 = \\lambda\\hat{z} + 1,$$\n\nso for "
     "$0 < \\lambda < 1$ the two inverses agree, floor included; at $\\lambda = 0$ both are $\\exp(\\hat{z})$; at "
     "$\\lambda = 1$ the shifted inverse is $\\hat{z} + 1$ and the Box-Cox inverse $\\max(\\hat{z} + 1, 0)$, "
     "equal where $\\hat{z} \\ge -1$.", ["V2", "D8", "D9"], "substitution"),
]
COROLLARY_PROOF = [  # C6: applies C5 to TBATS
    ("T1", "In smooth's TBATS the level has measurement weight 1, and the level's column of $\\mathbf{F}$ is "
     "$\\mathbf{e}_1$, the vector with 1 in the first position and 0 elsewhere: the trend, trigonometric, ARMA "
     "and regressor states load on their own columns only. So condition (i) holds with $\\mathbf{u} = "
     "\\mathbf{e}_1$.", ["D10", "D25"], "inspection of structure.py and fitter.py"),
    ("T2", "Let $\\mathbf{X}$ be the design matrix of TBATS's global regression, whose first column is the vector "
     "of ones $\\mathbf{1}$, and $\\hat{\\boldsymbol{\\beta}}$ the least-squares coefficients of $\\mathbf{z} = "
     "(z_1, \\dots, z_T)'$. Then\n\n$$(\\mathbf{X}'\\mathbf{X})^{-1}\\mathbf{X}'(\\mathbf{z} + c\\mathbf{1}) = "
     "\\hat{\\boldsymbol{\\beta}} + c\\,\\mathbf{e}_1,$$\n\nso the initial states of the optimal and two-stage "
     "initialisations, these coefficients with the intercept on the level plus estimated deviations, move by "
     "$c\\mathbf{e}_1$.", ["D10"], "linearity of least squares"),
    ("T3", "Backcasting (initialisations backcasting and complete) runs the filter with $\\mathbf{F}$ over the "
     "reversed data from the states of a forward pass, and between passes turns the states with zero errors and "
     "flips the sign of the trend, a diagonal matrix $\\mathbf{S}$ with $\\mathbf{S}\\mathbf{e}_1 = \\mathbf{e}_1$; "
     "by the induction of C5 each pass maps states moved by $c\\mathbf{e}_1$ to states moved by "
     "$c\\mathbf{e}_1$, so condition (ii) holds.", ["T1", "T2", "C5"], "induction"),
    ("T4", "The loss is the negative log-likelihood of the errors, of a location family with a scale, plus the "
     "Jacobian term\n\n$$(\\lambda - 1)\\sum_{t=1}^{T} \\log y_t,$$\n\nwhich depends on the data $y_t$ and not on "
     "the transformed data, or one of the built-in losses of the errors; the selections of harmonics, ARMA "
     "orders and outliers use the errors or the global regression. So condition (iii) holds.",
     ["D10", "D8"], "inspection of fitter.py and tbats_model.py"),
] + [(i.replace("V", "T").replace("1", "5").replace("2", "6").replace("3", "7"), st,
       [{"V1": "T5", "V2": "T6"}.get(b, b) for b in by] + (["T1", "T3", "T4"] if i == "V2" else []), rule)
      for i, st, by, rule in ADAM_PROOF]
COUNTEREXAMPLE_PROOF = [  # C7, in the ADAM form
    ("U1", "A regression on one explanatory variable $x_t$ without an intercept is the ADAM model with one state, "
     "its coefficient $\\beta$, $\\mathbf{w}_t = x_t$, $\\mathbf{F} = 1$ and $\\mathbf{g} = 0$; condition (i) "
     "needs $x_t u = 1$ for every $t$, impossible unless every $x_t$ is equal. Least squares gives\n\n"
     "$$\\hat{\\beta}(\\mathbf{z} + c\\mathbf{1}) = \\hat{\\beta}(\\mathbf{z}) + c\\,\\frac{\\sum_t x_t}{\\sum_t "
     "x_t^2},$$\n\nso the errors move by\n\n$$c\\left(1 - x_t\\,\\frac{\\sum_s x_s}{\\sum_s x_s^2}\\right),$$\n\n"
     "which is not zero unless every $x_t$ is equal.", ["D25"], "computation"),
    ("U2", "An ARMA(1,1) without a constant, with autoregressive coefficient $\\phi_1$, $|\\phi_1| < 1$, and moving "
     "average coefficient $\\theta_1$, is the ADAM model with one state of lag 1, $\\mathbf{w}_t = 1$, "
     "$\\mathbf{F} = \\phi_1$ and $\\mathbf{g} = \\phi_1 + \\theta_1$; condition (i) would need $\\phi_1 u = u$ and "
     "$u = 1$, impossible. Moving the initial state by $\\delta$, the first two errors of $z_t + c$ change by\n\n"
     "$$e'_1 - e_1 = c - \\delta, \\qquad e'_2 - e_2 = c - \\phi_1\\delta - (\\phi_1 + \\theta_1)(c - \\delta),$$\n\n"
     "and both vanish only if $\\delta = c$ and $c(1 - \\phi_1) = 0$: for $c \\neq 0$ no initial state keeps "
     "the errors.", ["D25"], "computation"),
]
CONDITIONS = [
    ("C14", "The state space model has a state direction $\\mathbf{u}$ with $\\mathbf{w}_t'\\mathbf{u} = 1$ for every $t$ and "
     "$\\mathbf{F}\\mathbf{u} = \\mathbf{u}$ for every parameter value (condition (i) of the theorem)."),
    ("C15", "When the data move by a constant $c$, the initial states the method gives move by $c\\mathbf{u}$ "
     "(condition (ii) of the theorem)."),
    ("C16", "The loss depends on the data only through the errors and terms that do not depend on $c$ "
     "(condition (iii) of the theorem)."),
]
ASSUMPTIONS = [
    ("C17", "methodological", "Replacing the functions `box_cox` and `box_cox_inverse` of the module "
     "structure.py of smooth's Python TBATS replaces the transform everywhere [[D10:TBATS]] uses it."),
    ("C18", "statistical", "The 90 series of each test are independent of one another."),
    ("C19", "statistical", "The per-series means of the [[D14:paired differences]] are close enough to normally "
     "distributed for the one-sample t-tests of the [[D20:two one-sided tests]]."),
]

TBATS_SCOPE = {"population": "smooth's Python TBATS (version 1.3.0)",
               "data_type": "simulated positive monthly series of 120 observations from multiplicative ETS "
                            "and ARMA processes",
               "excludes": ["series with zero or negative values", "R's `tbats()` in smooth",
                            "occurrence models, explanatory variables and losses other than the likelihood"]}
ADAM_SCOPE = {"population": "smooth's Python ADAM (version 1.3.0) and greybox's ALM",
              "data_type": "Box-Cox and shifted Box-Cox transforms of simulated positive monthly series of "
                           "120 observations",
              "conditions": ["Box-Cox parameter lambda fixed at 0, 0.1, 0.25, 0.5, 0.75, 0.9 or 1"]}
FORMAL_SCOPE = {"population": "linear single-source-of-error state-space models",
                "excludes": ["initial states or parameters provided by the user", "losses written by the user"]}
FIXED = "Box-Cox parameter lambda fixed at 0, 0.1, 0.25, 0.5, 0.75, 0.9 or 1"
TBATS_PRIOR = ("B2", "TBATS is defined there with the Box-Cox transform; this claim compares smooth's TBATS "
               "fitted with that transform and with the shifted one.")
PRIOR = {  # the closest earlier work each claim addresses, by pre-renumber ID
    "C5": [("B1", "The Box-Cox family is defined up to a constant for each lambda; this claim shows what a constant "
                  "does to a fitted state space model.")],
    "C21": [("B1", "The Box-Cox family is defined up to a constant for each lambda; this claim shows that the "
                   "constant lambda leaves the fit of an ADAM model unchanged.")],
    "C6": [TBATS_PRIOR], "C1": [TBATS_PRIOR], "C2": [TBATS_PRIOR],
}
ADAM_COROLLARY = {
    "id": "C21", "type": "formal", "role": "principal", "novelty": "no_prior_found",
    "statement": "For an [[D25:ADAM single-source-of-error state space model]] that meets the conditions of the "
                 "theorem, with a state absorbing a constant, such as a level, a unit root or an intercept, and "
                 "initial states that move with the data, and for every $\\lambda \\in [0, 1]$, fixed or "
                 "estimated, fitting the model to the [[D9:shifted Box-Cox transform]] of positive data gives the "
                 "same loss, minimiser, errors, fitted values and point forecasts at the minimum as fitting it to "
                 "the [[D8:Box-Cox transform]], the fitted values and forecasts in the space of the data except at "
                 "$\\lambda = 1$ where the inverse of the Box-Cox transform floors at zero.",
    "name": "The shifted Box-Cox transform gives an ADAM SSOE model the same fit",
    "summary": "An ADAM model or an ALM regression that meets the theorem's conditions has the same loss with the "
               "shifted and the original Box-Cox transform; the independent check found three phrases of the "
               "statement imprecise.",
    "about": {"subject": "D9", "relation": "gives the same fit as", "object": "D25", "comparator": "D8",
              "conditions": []},
    "scope": {"population": "smooth's ADAM single-source-of-error models and greybox's ALM regressions that meet the conditions of the theorem",
              "excludes": ["initial states or parameters provided by the user", "losses written by the user"]},
    "limitations": ["L9"],
}
EXTRA = {  # per claim: name, summary, role, scope, strength or verification, relations, assumptions
    "C1": ("Identical TBATS fits with lambda fixed", "With the Box-Cox parameter fixed at any of seven values, "
           "the shifted transform leaves TBATS's likelihood, fitted values, errors and forecasts unchanged up "
           "to rounding.", "principal", {**TBATS_SCOPE, "conditions": [FIXED]}, "moderate",
           "The planned test was met with the largest difference two orders of magnitude below its tolerance, "
           "in one run on simulated positive series of smooth's Python TBATS only (L1, L2, L3, L4, L6).",
           [("supports", "C6")], ["C17"]),
    "C2": ("Identical TBATS fits with lambda estimated", "When TBATS estimates the Box-Cox parameter, the "
           "shifted transform gives the same likelihood, fitted values, errors and forecasts up to rounding.",
           "principal", {**TBATS_SCOPE, "conditions": ["Box-Cox parameter lambda estimated in [0, 1]"]},
           "moderate", "The planned test was met with the largest difference four orders of magnitude below "
           "its tolerance, in one run on simulated positive series of smooth's Python TBATS only (L1, L2, "
           "L3, L4, L6).", [("supports", "C6")], ["C17"]),
    "C3": ("Statistically equivalent TBATS fits with lambda fixed", "With the Box-Cox parameter fixed, the "
           "log-likelihood, sigma and one-step forecast of the two transforms are statistically equivalent, "
           "and no series diverges.", "secondary", {**TBATS_SCOPE, "conditions": [FIXED]}, "moderate",
           "All three equivalence tests and the bound on divergent series met the planned rule, the bound only "
           "just, with 90 simulated series (L5, L2).", [("supports", "C1")], ["C17", "C18", "C19"]),
    "C4": ("Statistically equivalent TBATS fits with lambda estimated", "With the Box-Cox parameter "
           "estimated, the log-likelihood, sigma and one-step forecast of the two transforms are statistically "
           "equivalent, and no series diverges.", "secondary",
           {**TBATS_SCOPE, "conditions": ["Box-Cox parameter lambda estimated in [0, 1]"]}, "moderate",
           "All three equivalence tests and the bound on divergent series met the planned rule, the bound only "
           "just, with 90 simulated series (L5, L2).", [("supports", "C2")], ["C17", "C18", "C19"]),
    "C5": ("Theorem: a constant added to the data leaves a state space fit unchanged", "If a model has a state that "
           "absorbs a constant, and its initial states follow the data, adding a constant to the data changes "
           "no estimate and moves fitted values and forecasts by that constant.", "principal", FORMAL_SCOPE,
           None, None, [], ["C14", "C15", "C16"]),
    "C6": ("The shifted Box-Cox transform gives TBATS the same loss", "For TBATS, adding the Box-Cox parameter "
           "to the transformed data leaves the loss, its minimum and the fit at the minimum unchanged, under "
           "four of its five initialisations.", "principal",
           {"population": "smooth's Python TBATS (version 1.3.0)",
            "excludes": ["the gradient initialisation", "initial states or parameters provided by the user",
                         "losses written by the user", "occurrence models"]},
           None, None, [], ["C14", "C15", "C16"]),
    "C7": ("Counterexamples: without an absorbing state, a constant changes the fit", "A regression without an intercept or an "
           "ARMA without a constant fits a shifted series differently.", "secondary", FORMAL_SCOPE, None, None,
           [("qualifies", "C5")], []),
    "C8": ("TBATS fits at the same parameters agree to 1.2e-10, not to the planned 1e-11", "Evaluated at the same parameters, the two "
           "transforms differ by up to about one in ten billion, more than the planned bound of one in a "
           "hundred billion.", "secondary", {**TBATS_SCOPE, "conditions": ["fixed structure", "evaluation at the Box-Cox estimates"]}, "moderate",
           "The planned bound was exceeded by one order of magnitude, with optimised initial states, on 90 new "
           "series (L2, L6).", [("explains", "C1")], ["C17"]),
    "C9": ("Estimation enlarges the differences", "The optimiser carries the last-bit differences between the "
           "transforms further than evaluating the model at fixed parameters does, in about a quarter of the "
           "series.", "secondary", {**TBATS_SCOPE, "conditions": ["fixed structure", "estimation against evaluation at "
           "the Box-Cox estimates"]}, "moderate",
           "A planned sign test at the 1% level on 90 new series, with 67 series tied (L2).",
           [("explains", "C1")], ["C17", "C18"]),
    "C10": ("Optimised initial states give larger differences", "The differences between the transforms are "
            "larger when TBATS optimises its initial states than with backcasting.", "secondary",
            {**TBATS_SCOPE, "conditions": ["fixed structure", "optimised against backcast initial states"]},
            "moderate", "A planned sign test at the 1% level on 90 new series, 70 against 20 (L2, L6).",
            [("explains", "C1")], ["C17", "C18"]),
    "C11": ("ADAM and ALM fits identical when a state or intercept absorbs the shift", "ETS and ARIMA models "
            "with backcast initial states, and a regression with an intercept, give the same fit to the "
            "shifted and to the original Box-Cox transform.", "secondary",
            {**ADAM_SCOPE, "excludes": ["optimised initial states", "ARMA with a constant"]}, "moderate",
            "The planned test was met with the largest differences six orders of magnitude below the "
            "tolerance, on 90 new series, for the hypothesis suggested by one exploratory series (L2, L7).",
            [("supports", "C21")], []),
    "C12": ("ADAM fits differ when the optimiser estimates the absorbing direction", "With optimised initial "
            "states, or an ARMA constant, ADAM's fits to the two transforms differ in most cases.", "secondary",
            {**ADAM_SCOPE, "excludes": ["initial states by backcasting, except for ARMA with a constant"]}, "moderate", "The planned threshold was exceeded several times over, on 90 new series "
            "(L2, L7).", [("qualifies", "C5")], []),
    "C21": (ADAM_COROLLARY["name"], ADAM_COROLLARY["summary"], "principal", ADAM_COROLLARY["scope"], None, None, [],
            ["C14", "C15", "C16"]),
    "C13": ("Fits differ without an absorbing direction", "ARMA models without a constant and a regression "
            "without an intercept fit the two transforms differently.", "secondary",
            {**ADAM_SCOPE, "excludes": ["lambda = 0, where the two transforms coincide"]}, "moderate",
            "The planned threshold was met by almost every pair, on 90 new series (L2, L7).",
            [("supports", "C7")], []),
}
LIMITATIONS = [
    ("L1", "sampling", "Only the Python TBATS, ADAM and ALM were run; R's `tbats()` and `adam()` in smooth were "
     "not.", ["C1", "C2", "C3", "C4", "C8", "C9", "C10", "C11", "C12", "C13"], "reduces_transferability", "none"),
    ("L2", "sampling", "All series are simulated, positive, monthly and 120 observations long, from six processes "
     "with a mean near 100 and small noise; no real series was fitted.",
     ["C1", "C2", "C3", "C4", "C8", "C9", "C10", "C11", "C12", "C13", "C20"], "reduces_transferability", "none"),
    ("L3", "model_specification", "Of the five initialisations of TBATS only backcasting and optimal were fitted "
     "in the tests of the fits.", ["C1", "C2", "C3", "C4"], "reduces_transferability", "none"),
    ("L4", "model_specification", "Every TBATS fit used the default error distribution and the likelihood loss, "
     "with no occurrence model and no explanatory variables.", ["C1", "C2", "C3", "C4", "C8", "C9", "C10"],
     "reduces_transferability", "none"),
    ("L5", "sample_size", "With 90 series the bound on the share of divergent series is just below its threshold "
     "when no series diverges, so a single divergent series would have left the equivalence rule unmet.",
     ["C3", "C4"], "reduces_precision", "none"),
    ("L6", "measurement", "The planned measure of the first test and of the test at identical parameters divides "
     "the log-likelihood difference by $|\\ell_B|$, which carries no meaning as a scale; the exploratory "
     "reanalysis of C20 gives the absolute differences.", ["C1", "C2", "C8", "C10"], "could_bias_magnitude", "addressed", "E15"),
    ("L7", "model_specification", "The regressions are greybox's ALM, which has no initialisation, with one "
     "standard normal regressor; ADAM's own regression always includes an intercept "
     "(openforecast-org/smooth#448).", ["C11", "C13"], "reduces_transferability", "none"),
    ("L8", "computational", "Under the gradient initialisation with the losses solved by iteratively reweighted "
     "least squares (MAE, HAM, the Laplace and S likelihoods), the loss at fixed parameters agrees between the "
     "transforms only up to the rounding sensitivity of that solve, up to $7 \\times 10^{-4}$ relative in an "
     "independent check (openforecast-org/smooth#449); the gradient initialisation is left out of the claim.",
     ["C6"], "reduces_transferability", "none"),
    ("L9", "computational", "The equality holds for the loss and its minimiser, not for every optimiser run: with "
     "the two-stage initialisation a change of $10^{-14}$ in the start moved the returned optimum by up to 1% of "
     "the loss in an independent check, so returned fits can differ materially.", ["C6", "C5", "C21"],
     "reduces_transferability", "none"),
    ("L10", "deviation", "The proof's plan stated a symbolic check for a generic direction $\\mathbf{u}$; the "
     "direction was checked symbolically in the basis $\\mathbf{u} = \\mathbf{e}_1$ and numerically for random "
     "systems, and the ARMA counterexample's sums of squares numerically. The figure script was committed "
     "between that plan and its run, which flags the plan's code as changed; it is not analysis code.",
     ["C5", "C7"], "reduces_precision", "none"),
    ("L11", "model_specification", "The independent check of C21 found three phrases imprecise, which left its "
     "plan's verdict inconclusive: the other parameter estimates are the same only where the minimiser is unique, "
     "otherwise the sets of minimisers correspond; at $\\lambda = 1$ the values in the space of the data are equal "
     "wherever the inverse of the Box-Cox transform does not floor; and what the optimiser returns differed "
     "materially with optimised initial states. Which of smooth's models meet the conditions was found by the "
     "independent checks, not proved: pure additive ETS, alone or with ARMA, ARIMA with differencing and ALM with "
     "an intercept do; ARMA with a constant and an MA part under backcasting, and ADAM with regressors under "
     "non-normal distributions, only approximately; multiplicative components and the dgamma, dlnorm and "
     "dinvgauss distributions do not.", ["C21"], "reduces_precision", "none"),
]
REANALYSIS = {
    "id": "C20", "type": "descriptive", "role": "secondary", "planning": "exploratory", "novelty": "not_applicable",
    "statement": "With each measure kept apart, every difference "
                 "between the [[D10:TBATS]] fits with the [[D9:shifted Box-Cox transform]] and with the "
                 "[[D8:Box-Cox transform]] on the [[D11:simulated positive series]] of the first test and of the "
                 "test of the optimiser, the [[D17:absolute log-likelihood difference]] included, stays below "
                 "$10^{-6}$, the largest coming from the fitted values and point forecasts.",
    "name": "Absolute differences stay below the tolerance",
    "summary": "Measured without dividing by the likelihood, the differences between the two transforms remain "
               "far below one in a million.",
    "about": {"subject": "D9", "relation": "differs by less than the tolerance from", "object": "D17",
              "comparator": "D8", "conditions": ["D11"]},
    "support": [{"kind": "simulation", "evidence": "E15", "artefacts": ["A3"],
                 "results": [f"E15.T1.r{i}" for i in range(1, 7)]}],
    "provenance": "author_stated", "scope": {**TBATS_SCOPE, "conditions": ["first test and test of the optimiser"]},
    "assumptions": ["C17"], "relations": [{"type": "supports", "target": "C1", "id_type": "local"},
                                          {"type": "supports", "target": "C2", "id_type": "local"}],
    "assessments": [{"by": "author", "strength": "moderate", "rationale": "An exploratory reanalysis of two runs "
                     "after their tests were decided, on simulated positive series (L2)."}],
}
OPEN_QUESTIONS = [
    ("O1", "Whether the shifted and the original Box-Cox transforms give the same fits for series with zeros, "
     "under the losses other than the likelihood, is not established.", ["C6"]),
    ("O2", "Whether the gradient initialisation gives the same loss under both transforms once its inner solve "
     "is made insensitive to rounding is not established.", ["C6"]),
]
SUMMARY = (
    "The Box-Cox transform used by TBATS subtracts 1 from the data at lambda = 1 instead of leaving them "
    "unchanged. This study asks whether adding lambda to the transform, which makes it the identity at lambda = 1 "
    "and keeps it continuous in lambda, changes the fitted model. A proof shows that for any linear state space "
    "model with a state that absorbs a constant, such as a level or an intercept, and initial states that follow "
    "the data, adding a constant to the data leaves the errors, the likelihood, the estimates and the selected "
    "model unchanged. TBATS meets these conditions under four of its five initialisations. On simulated positive "
    "series, TBATS gave the same fits with both transforms, with scaled differences far below one in a million, "
    "the planned tolerance. These differences come from rounding, carried further by the optimiser. ADAM's ETS "
    "and ARIMA models with backcast initial states, and a regression with an intercept, behaved the same; models "
    "without such a state, and models whose absorbing state the optimiser estimates, did not. Adding a constant "
    "to the transform therefore does not change the fit, so the constant can be chosen to make lambda = 1 leave "
    "the data untransformed."
)


def figures():
    """The figures, packaged with the claimset: (artefact, file, description, rows shown)."""
    measures = ("the [[D17:absolute log-likelihood difference]] and, measure by measure, the "
                "[[D18:maximum scaled difference (three measures)]]")
    return [
        ("A6", "fig1-pairs.png", f"One panel per measure, for each $\\lambda$: {measures} between the TBATS fits "
         "with the two transforms over all pairs of the first test; violins and boxplots of the non-zero values on "
         "a log scale, the diamond the largest, the dashed line the tolerance $10^{-6}$. At $\\lambda = 0$ every "
         "pair is exactly 0. Drawn by claimset-code/tbats-boxcox-shift/figures.py from the run's pairs.",
         ["E1.T1.r1", "E1.T1.r2"]),
        ("A7", "fig2-optimiser.png", f"One panel per measure: {measures} between the TBATS fits with the two "
         "transforms at identical parameters and after estimation, by initialisation; drawn by "
         "claimset-code/tbats-boxcox-shift/figures.py from the pairs of the optimiser test refitted measure by "
         "measure.", ["E15.T1.r3", "E15.T1.r4", "E15.T1.r5", "E15.T1.r6"]),
        ("A8", "fig3-adam.png", "ADAM and ALM fitted to the two transforms, $\\lambda > 0$, by model and "
         "initialisation: top, the [[D17:absolute log-likelihood difference]]; bottom, the "
         "[[D18:maximum scaled difference (three measures)]]; models left of the dotted line have a backcast state "
         "or an intercept absorbing the constant. Drawn by claimset-code/tbats-boxcox-shift/figures.py from the "
         "run's pairs.", ["E11.T1"]),
    ]


def sha(path):
    return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()


def artefacts(d, out_dir):
    arts = [a for a in d["artefacts"] if a["id"] in ("A1", "A2")]
    for a in arts:
        a["licence"] = "CC-BY-4.0"
    arts += [
        {"id": "A3", "kind": "code", "licence": "LGPL-2.1-only", "availability": {"level": "public"},
         "uri": f"{REPO}/tree/{CODE_COMMIT}/claimset-code/tbats-boxcox-shift", "version": CODE_COMMIT,
         "description": "The study's scripts: compare.py (first test), optimiser.py, reanalysis.py, adam.py, "
                        "proof_check.py, figures.py and the independent checkers' scripts under check/, with "
                        "smooth's Python package in the same repository."},
        {"id": "A4", "kind": "data", "licence": "CC-BY-4.0", "availability": {"level": "public"},
         "uri": f"{REPO}/blob/{RECORD_COMMIT}/lab/runs/RN1/pairs.csv", "version": RECORD_COMMIT,
         "description": "One row per pair of the first test (2880 rows): the process, seed, lambda, "
                        "initialisation and structure, the four scaled differences and their maximum, the three "
                        "paired differences, whether the pair diverges, and the lambda of each fit."},
        {"id": "A5", "kind": "other", "licence": "CC-BY-4.0", "availability": {"level": "public"},
         "uri": f"{REPO}/blob/{CODE_COMMIT}/claimset-code/tbats-boxcox-shift/proof.md", "version": CODE_COMMIT,
         "description": "The written proof of the shift equivariance of linear state-space models, its "
                        "corollary for TBATS and the counterexamples."},
    ]
    (out_dir / "files").mkdir(exist_ok=True)
    for aid, name, description, shows in figures():
        shutil.copy(FIGURES / name, out_dir / "files" / name)
        arts.append({"id": aid, "kind": "figure", "function": "data_plot", "uri": f"files/{name}",
                     "version": sha(out_dir / "files" / name), "licence": "CC-BY-4.0",
                     "availability": {"level": "public"}, "description": description, "shows": shows})
    return arts


def complete(d, out_dir):
    ev = d["evidence"]
    rn1 = next(e for e in ev if e["lab_runs"] == ["RN1"])
    e1 = {"id": "E1", "profile": "simulation", "availability": {"level": "public"}, "lab_runs": ["RN1"],
          "description": "Each of 90 [[D11:simulated positive series]] (seeds 1 to 15) was fitted with smooth's "
          "[[D10:TBATS]] twice in every setting of the [[D12:paired transform comparison]], once with the "
          "[[D8:Box-Cox transform]] and once with the [[D9:shifted Box-Cox transform]] (5760 fits, one run). "
          "The per-pair values are in A4.",
          "setup": {"studied": ["D8", "D9"], "cases": ["D11"], "procedure": ["D12", "D10"],
                    "lens": ["D13", "D14", "D15", "D20", "D21"]},
          "model": "TBATS fitted to each series with the Box-Cox and with the shifted Box-Cox transform",
          "parameters": "A3", "runs": 1, "seeds": "1000 k + s for the k-th process (k = 0 to 5), s = 1 to 15",
          "artefacts": ["A1", "A3", "A4"], "execution": rn1.get("execution"),
          "tables": rn1_tables(), "results": rn1_results()}
    ids = lambda runs: [e["id"] for e in ev if set(e["lab_runs"]) & runs]  # noqa: E731
    pointers = {f"{e}.{k}": f"E1.{k}" for e in ids({"RN1"}) for k in ("T1", "T2", "T3")}
    cas, p1 = merge(ev, ids({"RN3"}), "E5", {"profile": "simulation", "parameters": "A3", "runs": 1,
                                            "setup": {"studied": ["D25", "D8", "D9"], "procedure": ["D10"],
                                                      "lens": ["D13"]},
                                            "model": "computer-algebra and numerical checks of the proof's steps"})
    cas3, p5 = merge(ev, ids({"RN14"}), "E19", {"profile": "simulation", "parameters": "A3", "runs": 1,
                                              "model": "computer-algebra and numerical checks of the ADAM corollary"})
    cas3["description"] = ("Lab runs RN14 and AC10.RN1, AC10.RN3, AC10.RN5, AC10.RN6 under plan PL11: the "
                           "computer-algebra check run again, and the independent agent's checks of the corollary: "
                           "ADAM at identical parameters with the initial states moved by $\\lambda\\mathbf{u}$, "
                           "the estimates of each transform evaluated on the other, ALM with an intercept and AR "
                           "terms, and the floor of the inverse.")
    cas2, p2 = merge(ev, ids({"RN12"}), "E6", {"profile": "simulation", "parameters": "A3", "runs": 1,
                                             "model": "computer-algebra and numerical checks of the corollary"})
    opt, p3 = merge(ev, ids({"RN2"}), "E8", {"profile": "simulation", "parameters": "A3", "runs": 1,
                                            "model": "TBATS fitted with both transforms, and the shifted one "
                                                     "evaluated at the Box-Cox estimates"})
    adam, p4 = merge(ev, ids({"RN8"}), "E11", {"profile": "simulation", "parameters": "A3", "runs": 1,
                                              "model": "ADAM and ALM fitted to both transforms"})
    big = {t["id"] for t in cas2["tables"] if len(t.get("columns", [])) > 20 or t.get("rows_file")}
    held3 = {t["id"] for t in cas3["tables"] if t.get("rows_file")}
    cas3["tables"] = [t for t in cas3["tables"] if t["id"] not in held3]
    dropped3 = {k for k, v in p5.items() if v.split(".")[-1] in held3}
    p5 = {k: v for k, v in p5.items() if k not in dropped3}
    for f in (out_dir / "files").glob("*.E*.T*.csv"):  # the raw check tables stay in the results file
        f.unlink()
    cas2["tables"] = [t for t in cas2["tables"] if t["id"] not in big]
    for e in (cas, cas2, cas3, opt, adam):
        e.pop("design", None)
        e["artefacts"] = ["A1", "A3"]
    proof = lambda eid, steps, assumptions, text: {  # noqa: E731
        "id": eid, "profile": "formal", "foundation": "linear algebra and least squares over the reals",
        "assumptions": assumptions, "availability": {"level": "public"}, "artefacts": ["A5"], "description": text,
        "steps": [{"id": i, "statement": st, "by": by, "rule": rule} for i, st, by, rule in steps]}
    proofs = [proof("E14", THEOREM_PROOF, ["C14", "C15", "C16"], "The proof of the theorem, as in A5."),
              proof("E16", COROLLARY_PROOF, ["C14", "C15", "C16"], "The proof of the corollary for TBATS, as in A5: "
                    "TBATS meets the three conditions, and the inverses map the shifted fit back."),
              proof("E17", COUNTEREXAMPLE_PROOF, [], "The counterexamples, as in A5."),
              proof("E18", ADAM_PROOF, ["C14", "C15", "C16"], "The proof of the corollary for ADAM models.")]
    big |= {t["id"] for t in cas2["tables"] if [r["values"] for r in t.get("rows", [])] ==
            [r["values"] for r in next(x for x in cas["tables"] if x["id"] == "T1").get("rows", [])]}
    cas2["tables"] = [t for t in cas2["tables"] if t["id"] not in big]
    for t in cas2["tables"]:
        keep = [i for i, col in enumerate(t["columns"]) if not any(w in json.dumps(col) for w in
                ("information criteria of the candidates", "maximum relative difference of the forecasts, selection"))]
        if len(keep) < len(t["columns"]) and any("cases compared" in json.dumps(col) for col in t["columns"]):
            t["columns"] = [t["columns"][i] for i in keep]
            t["rows"] = [{**r, "values": [r["values"][i] for i in keep]} for r in t["rows"]]
    cas["description"] = ("Lab runs RN3 and AC4.RN1 under plan PL2: the computer-algebra check of each step of "
                          "the proof of E14 (claimset-code/tbats-boxcox-shift/proof_check.py), symbolically for "
                          "generic $\\mathbf{w}$, $\\mathbf{F}$, $\\mathbf{g}$ with $\\mathbf{w}'\\mathbf{u} = 1$ "
                          "and $\\mathbf{F}\\mathbf{u} = \\mathbf{u}$ in the basis $\\mathbf{u} = \\mathbf{e}_1$ and "
                          "numerically for random systems, and the independent agent's re-derivation (AC4.RN1).")
    cas2["description"] = ("Lab runs RN12 and AC9.RN8 to AC9.RN11 under plan PL9: the computer-algebra check of "
                           "the proof run again, and the independent agent's checks of the corollary: the loss and "
                           "outputs at identical parameters across initialisations, losses and distributions, with "
                           "regressors, missing values and an occurrence model, and full fits with their "
                           "selections.")
    for e in (opt, adam):
        e["description"] = (e["description"].replace("python/.venv/bin/python claimset-code/tbats-boxcox-shift/", "")
                            .replace(", 4 worker processes", "").replace(" Maxima by model are reported as description.", ""))
    dropped = {k for k, v in p2.items() if v.split(".")[-1] in big} | dropped3
    p2 = {k: v for k, v in p2.items() if k not in dropped}
    pointers.update({**p1, **p2, **p3, **p4, **p5})
    adam["tables"] = adam_tables()
    d["evidence"] = [e1, cas, cas2, opt, adam, *proofs, rn6_evidence(), cas3]
    d["references"] = [{"id": b, "target": doi, "id_type": "doi"} for b, doi in REFERENCES]
    record = {x["id"]: x for x in d["definitions"] if x["id"] in RECORD_TERMS}
    record["D16"]["definition"] = record["D16"]["definition"].replace(
        "; its differences from the BC fit are measured as the maximum relative difference", "")
    d["definitions"] = sorted(DEFINITIONS + [{**record[i], "definition": typeset(record[i]["definition"])}
                                             for i in RECORD_TERMS], key=lambda x: ORDER.index(x["id"]))
    claims = []
    for c in d["claims"]:
        if c.get("hypothesis", {}).get("lab_event") == "H20":  # the ADAM corollary, after the export's last claim
            c["id"] = "C21"
            c["statement"] = c["statement"].replace("the theorem H5", "the theorem").replace(
                "For an ADAM single-source-of-error state space model",
                "For an [[D25:ADAM single-source-of-error state space model]]")
            c["about"] = ADAM_COROLLARY["about"]
            c["depends_on"] = ["C5"]
            for entry in d["paper"]["exploration"].get("not_claimed", []):
                entry["into"] = "C21" if entry["into"] == "C14" else entry["into"]
        name, summary, role, scope, strength, rationale, relations, assumptions = EXTRA[c["id"]]
        if c["id"] == "C5":
            c["statement"] = c["statement"].replace(
                "For a linear single-source-of-error state-space model of data $z_t$, $z_t = \\mathbf{w}' "
                "\\mathbf{v}_{t-1} + \\epsilon_t$ and $\\mathbf{v}_t = \\mathbf{F} \\mathbf{v}_{t-1} + "
                "\\mathbf{g} \\epsilon_t$, with",
                "For an [[D25:ADAM single-source-of-error state space model]] of data $z_t$, with")
            c["about"]["subject"] = "D25"
        if c["id"] in ("C5", "C7"):
            c["statement"] = c["statement"].replace("\\mathbf{w}' \\mathbf{u} = 1$ and",
                                                    "\\mathbf{w}_t' \\mathbf{u} = 1$ for every $t$ and").replace(
                "A linear single-source-of-error state-space model with no",
                "An [[D25:ADAM single-source-of-error state space model]] with no")
        c.update({"statement": typeset(c["statement"]), "name": name, "summary": summary, "role": role,
                  "scope": scope, "assumptions": assumptions})
        repoint(c, pointers)
        for sup in c["support"]:
            if "results" in sup:
                sup["results"] = [r for r in sup["results"] if not any(r.startswith(k) for k in dropped)]
        if c["id"] in ADAM_ROWS:
            c["support"] = [{"kind": "simulation", "evidence": "E11", "artefacts": ["A3"], "results": ADAM_ROWS[c["id"]]}]
        if c["id"] in RN1_ROWS:
            c["support"] = [{"kind": "simulation", "evidence": "E1", "artefacts": ["A3"], "results": RN1_ROWS[c["id"]]}]
        for q in c.get("test", {}).get("quantities", {}).values():
            q["variable"] = {"mean paired difference": "D14", "share of divergent series": "D15",
                             "maximum relative difference": "D13"}.get(q["variable"], q["variable"])
        c["relations"] = [{"type": t, "target": target, "id_type": "local"} for t, target in relations]
        c["relations"] += [{"type": "addresses", "reference": b, "note": note} for b, note in PRIOR.get(c["id"], [])]
        c["novelty"] = "no_prior_found"
        for sup in c["support"]:
            if sup["kind"] == "empirical_quant":
                sup["kind"] = "simulation"
                sup["artefacts"] = ["A3"]
        if c["id"] in ("C5", "C6", "C7", "C21"):
            for sup in c["support"]:
                sup["results"] = [r for r in sup.get("results", []) if ".R" not in r]
            c["type"] = "formal"
            c["support"] = [{"kind": "formal_proof", "evidence": {"C5": "E14", "C6": "E16", "C7": "E17", "C21": "E18"}[c["id"]]}] \
                + c["support"]
            c["verification"] = "unchecked"
            c.pop("assessments", None)
        else:
            c["assessments"] = [{"by": "author", "strength": strength, "rationale": rationale}]
        if c["id"] == "C6":
            c["depends_on"] = ["C5"]
        if c["id"] == "C6":
            for sup in c["support"]:
                if sup.get("evidence") == "E6":
                    sup["results"] = sorted(set(sup.get("results", [])) | {"E6.R1"})
        c["limitations"] = [lim[0] for lim in LIMITATIONS if c["id"] in lim[3]]
        claims.append(c)
    claims.append(REANALYSIS)
    claims += [{"id": i, "statement": s, "type": "formal", "role": "supporting", "support": [{"kind": "assumption"}],
                "assumption_category": "theorem_condition", "check": "untestable", "provenance": "author_stated"}
               for i, s in CONDITIONS]
    claims += [{"id": i, "statement": s, "type": "descriptive", "role": "secondary" if i != "C17" else "supporting",
                "support": [{"kind": "assumption"}], "assumption_category": cat, "check": "unchecked",
                "provenance": "author_stated"} for i, cat, s in ASSUMPTIONS]
    d["claims"] = claims
    d["limitations"] = [{"id": i, "category": cat, "statement": s, "affects": a, "impact": imp, "mitigation": mit,
                         **({"mitigation_evidence": rest[0]} if rest else {})}
                        for i, cat, s, a, imp, mit, *rest in LIMITATIONS]
    d["open_questions"] = [{"id": i, "question": q, "claims": c} for i, q, c in OPEN_QUESTIONS]
    d["artefacts"] = artefacts(d, out_dir)
    for m in d["models"]:
        m["weights"] = "api_only"
        m.setdefault("accessed", "2026-12-02")
    for p in d["contributors"]:
        if p["type"] == "human":
            p["positions"] = ["supervisor", "guarantor"]
            p["credit_roles"] = ["conceptualization", "supervision", "validation"]
        elif p["models"][0]["model"] == "M1":
            p.update({"label": "research and drafting", "tools": ["code_execution", "file_access", "web_search"],
                      "credit_roles": ["methodology", "software", "formal_analysis", "investigation",
                                       "writing_original_draft"],
                      "ai_tasks": [{"task": "analysis", "extent": "full"}, {"task": "writing", "extent": "full"},
                                   {"task": "json_preparation", "extent": "full"}]})
        else:
            p.update({"positions": ["contributor"], "label": "independent check", "credit_roles": ["validation"],
                      "ai_tasks": [{"task": "review", "extent": "full"}], "tools": ["code_execution", "file_access"]})
    for entry in d["paper"]["exploration"].get("not_claimed", []):
        entry["statement"] = {"H6": "TBATS with the shifted transform gives the same estimates and fit as with "
                                    "Box-Cox",
                              "H11": "The loss is the same under all five initialisations, gradient included",
                              "H15": "TBATS gives the same loss and minimiser with both transforms, its parameters "
                                     "unnamed",
                              "H16": "An ADAM model meeting the conditions gives the same minimiser with both "
                                     "transforms",
                              "H17": "The same for ADAM models named by example, additive-error ETS and ARMA with a "
                                     "constant included",
                              "H19": "The same for pure additive ETS, ARIMA with differencing and ALM with an "
                                     "intercept",
                              }.get(entry["lab_event"], entry["statement"])
    d["paper"].update({
        "licence": "CC-BY-4.0", "contributions": ["C5", "C21", "C6", "C1", "C2"], "autonomy": "human_supervised",
        "summary": SUMMARY,
        "title": "Does a shifted Box-Cox transform give the same state space model fits as the original? "
                 "A proof and a simulation study",
        "highlights": ["C5", "C6", "C1", "C2", "D9"],
        "sections": [
            {"title": "State space models and a constant added to the data",
             "claims": ["C5", "C21", "C7", "C11", "C12", "C13"]},
            {"title": "TBATS with the shifted Box-Cox transform", "claims": ["C6", "C1", "C2", "C3", "C4"]},
            {"title": "Where the small differences come from", "claims": ["C8", "C9", "C10", "C20"]},
        ],
        "classification": {"subfield": "openalex:subfields/2613",
                           "keywords": ["Box-Cox transformation", "TBATS", "state space models",
                                        "exponential smoothing", "equivalence testing", "time series forecasting"]},
        "declarations": {"funding": [], "competing_interests":
                         "Ivan Svetunkov develops and maintains the smooth package whose models are studied."},
    })
    return d


def add_checks(d):
    """The independent checks (by contributors that are not authors) on the claims of their hypotheses: the
    latest version of each check, the actor AC<k> being contributor P<k>."""
    claims = {c.get("hypothesis", {}).get("lab_event"): c for c in d["claims"]}
    events = [json.loads(line) for line in (STUDY / "lab/lab.jsonl").read_text().splitlines()]
    superseded = {e["supersedes"] for e in events if e.get("supersedes")}
    for e in events:
        b = e["body"]
        if e["type"] == "check" and e["id"] not in superseded and b["target"] in claims:
            claims[b["target"]].setdefault("checks", []).append(
                {"by": "P" + e["by"][2:], "outcome": b["outcome"], "extent": b["extent"], "notes": b["notes"]})
    for c in d["claims"]:
        if c.get("type") == "formal" and "verification" in c:
            full = [k for k in c.get("checks", []) if k["outcome"] == "confirmed" and k["extent"] == "full"]
            c["verification"] = "agent_checked" if full else "unchecked"
    return d


def section_order(d):
    """Claims numbered in the order of the paper's sections, then the assumptions; every reference rewritten with
    the claimset package's own rewrite (run with the interpreter that has the package)."""
    from claimset.renumber import rewrite
    listed = [c for sec in d["paper"]["sections"] for c in sec["claims"]]
    rest = [c["id"] for c in d["claims"] if c["id"] not in listed]
    mapping = {old: f"C{n}" for n, old in enumerate(listed + rest, 1)}
    out = rewrite(d, mapping)
    order = {new: i for i, new in enumerate(mapping.values())}
    out["claims"] = sorted(out["claims"], key=lambda c: order[c["id"]])
    out["paper"]["contributions"] = sorted(out["paper"]["contributions"], key=lambda x: order[x])
    return out


if __name__ == "__main__":
    path = Path(sys.argv[1])
    data = json.loads(path.read_text())
    mode = sys.argv[2] if len(sys.argv) > 2 else "complete"
    data = {"checks": add_checks, "order": section_order}.get(mode, lambda x: complete(x, path.parent))(data)
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
