"""
AutoADAM — automatic model selection wrapper for ADAM.

Provides automatic selection of:
- ARIMA orders (three-phase D→MA→AR search)
- Error distribution (tries each candidate; picks lowest IC)
- ETS model (delegated to ADAM's existing selection machinery)

Outlier detection is accepted as a parameter but not yet implemented;
a warning is issued when it is requested.
"""

import time
import warnings
from typing import Any, Dict, List, Literal, Optional, Union

import numpy as np
from numpy.typing import NDArray

from smooth.adam_general.core.adam import ADAM, LOSS_OPTIONS
from smooth.adam_general.core.checker.data_checks import _check_occurrence
from smooth.adam_general.core.estimator.arima_selector import (
    _normalize_lags_and_orders,
    arima_selector,
)

_POSITIVE_ONLY_DISTS = {"dlnorm", "dinvgauss", "dgamma"}

_ALL_DISTRIBUTIONS = [
    "dnorm",
    "dlaplace",
    "ds",
    "dgnorm",
    "dlnorm",
    "dinvgauss",
    "dgamma",
]


def _max_params_count(
    max_ar, max_i, max_ma, lags, ets_model, initial, xreg_number, regressors
):
    """Largest number of parameters the search could ask to estimate.

    Mirrors the ``nParamMax`` expression of R/autoadam.R:254-262, term for term:
    one for the scale, the ETS persistence and (for optimised initials) the ETS
    initial states, the ARIMA initial states plus its AR and MA coefficients,
    and the regressors. Returns the count together with the ARIMA initial-state
    count, which the caller needs to separate the ARIMA share from the rest.
    """
    initial_arima_number = max(
        sum((a + d) * lag for a, d, lag in zip(max_ar, max_i, lags)),
        sum(m * lag for m, lag in zip(max_ma, lags)),
    )

    ets_terms = 0
    if ets_model and ets_model != "NNN":
        e_type = ets_model[0] != "N"
        t_type = ets_model[1] != "N"
        s_type = ets_model[-1] != "N"
        damped = len(ets_model) == 4
        ets_terms = e_type + t_type + s_type * len(lags) + damped
        if initial in ("optimal", "two-stage"):
            ets_terms += e_type + t_type + s_type * sum(lags)

    arima_terms = initial_arima_number + sum(max_ar) + sum(max_ma)
    xreg_terms = xreg_number * (2 if regressors == "adapt" else 1)

    return 1 + ets_terms + arima_terms + xreg_terms, initial_arima_number


def _reduce_arima_orders(
    max_ar,
    max_i,
    max_ma,
    lags,
    obs_in_sample,
    ets_model,
    initial,
    xreg_number,
    regressors,
):
    """Trim the ARIMA search space until it fits the sample.

    Mirrors R/autoadam.R:264-321. Without it the selector can propose a model
    with more parameters than there are observations, at which point AICc's
    ``n - k - 1`` denominator turns negative and its correction term becomes a
    reward rather than a penalty -- so the most over-parameterised candidate
    wins by hundreds of units. R has always capped the orders here; Python did
    not, which is the whole of the difference between the two search paths.

    The reduction walks the highest lag first and takes one order off AR, then
    I, then MA, recomputing after each step, exactly as R does.
    """
    max_ar, max_i, max_ma = list(max_ar), list(max_i), list(max_ma)
    n_param_max, initial_arima_number = _max_params_count(
        max_ar, max_i, max_ma, lags, ets_model, initial, xreg_number, regressors
    )
    if n_param_max <= obs_in_sample:
        return max_ar, max_i, max_ma

    # Everything that is not ARIMA cannot be trimmed here; if it alone already
    # exhausts the sample there is nothing to gain, and R leaves the orders be.
    non_arima = n_param_max - (initial_arima_number + sum(max_ar) + sum(max_ma))
    if obs_in_sample <= non_arima:
        return max_ar, max_i, max_ma

    while n_param_max > obs_in_sample:
        tails = [
            idx
            for orders in (max_ar, max_i, max_ma)
            for idx in [max((j for j, v in enumerate(orders) if v != 0), default=-1)]
        ]
        arima_tail = max(tails)
        if arima_tail < 0:
            break

        for orders in (max_ar, max_i, max_ma):
            if n_param_max > obs_in_sample and orders[arima_tail] > 0:
                orders[arima_tail] -= 1
                n_param_max, initial_arima_number = _max_params_count(
                    max_ar,
                    max_i,
                    max_ma,
                    lags,
                    ets_model,
                    initial,
                    xreg_number,
                    regressors,
                )

    return max_ar, max_i, max_ma


class AutoADAM(ADAM):
    """
    Automatic ADAM model selection.

    Wraps :class:`ADAM` with automatic selection of ARIMA orders and error
    distribution.

    ETS model selection (ZZZ, ZXZ, FFF, CCC …) is handled by the underlying
    ADAM machinery and is not duplicated here.

    Parameters
    ----------
    model : Union[str, List[str]], default="ZXZ"
        ETS model specification passed to each internal ADAM fit.
        Supports all codes accepted by :class:`ADAM`.

    lags : Optional[List[int]], default=None
        Seasonal period(s). Lag 1 is prepended automatically when absent.

    ar_order, i_order, ma_order : Union[int, List[int], None], default=None
        Fixed ARIMA orders per lag, as in :class:`ADAM` (selected with
        ``arima_select=True``), used when ``orders`` is None.

    orders : Optional[Dict[str, Any]], default=None
        The ARIMA orders as in R's ``auto.adam()``: a dict with keys ``"ar"``,
        ``"i"``, ``"ma"`` (each an int or list) and optionally ``"select"``
        (bool); with ``select=True`` they are the maximum orders. When provided,
        ``ar_order`` / ``i_order`` / ``ma_order`` are ignored. Without any orders
        (the default) they are R's ``{"ar": [3, 3], "i": [2, 1], "ma": [3, 3],
        "select": True}``; pass ``{"ar": 0, "i": 0, "ma": 0}`` for no ARIMA.

    arima_select : bool, default=False
        The ``"select"`` of ``orders`` when it does not have one, or the
        selection of the fixed ``ar_order`` / ``i_order`` / ``ma_order``.

    distribution : Union[str, List[str]], default=(all 7 distributions)
        Distribution(s) to try. When a list is supplied every entry is
        fitted and the one with lowest IC is kept.  A single string uses
        only that distribution (no selection loop).

    outliers : Literal["ignore", "use", "select"], default="ignore"
        Outlier handling mode.  ``"use"`` and ``"select"`` are accepted but
        not yet implemented; a :class:`UserWarning` is issued.

    level : float, default=0.99
        Confidence level for outlier detection (placeholder for future use).

    ic : Literal["AIC", "AICc", "BIC", "BICc"], default="AICc"
        Information criterion used for all model comparisons.

    loss : LOSS_OPTIONS, default="likelihood"
        Loss function for parameter estimation.

    constant : Optional[Union[bool, float]], default=None
        Constant/drift term. Overridden by ARIMA selection when
        ``arima_select=True`` (the selection algorithm tests constant on/off).

    holdout : bool, default=False
        Whether to use a holdout sample.

    h : Optional[int], default=None
        Forecast horizon.

    bounds : Literal["usual", "admissible", "none"], default="usual"
        Parameter bounds type.

    initial : str or dict, default="backcasting"
        Initialisation method or fixed initial values.

    regressors : Literal["use", "select", "adapt"], default="use"
        How to handle external regressors.

    verbose : int, default=0
        Verbosity level for the *final* model fit. All intermediate
        selection fits are always silent.

    **kwargs
        Additional arguments forwarded to every internal :class:`ADAM` fit.

    See Also
    --------
    ADAM : Full ADAM model.
    ES : ETS-only wrapper.
    MSARIMA : Pure ARIMA wrapper.

    Examples
    --------
    Full automatic selection (ETS + ARIMA + distribution)::

        >>> from smooth import AutoADAM
        >>> import numpy as np
        >>> y = np.cumsum(np.random.randn(120)) + 100
        >>> model = AutoADAM(lags=[12])
        >>> model.fit(y)
        >>> print(model.model, model.distribution_)

    ARIMA-only automatic selection (no ETS)::

        >>> model = AutoADAM(model="NNN", lags=[1, 12])
        >>> model.fit(y)

    Fix the distribution, only select ARIMA orders::

        >>> model = AutoADAM(distribution="dnorm", lags=[1, 12])
        >>> model.fit(y)

    References
    ----------
    - Svetunkov, I. (2023). Forecasting and Analytics with the Augmented
      Dynamic Adaptive Model. https://openforecast.org/adam/
    """

    def __init__(
        self,
        model: Union[str, List[str]] = "ZXZ",
        lags: Optional[Union[int, List[int]]] = None,
        ar_order: Union[int, List[int], None] = None,
        i_order: Union[int, List[int], None] = None,
        ma_order: Union[int, List[int], None] = None,
        orders: Optional[Dict[str, Any]] = None,
        arima_select: bool = False,
        distribution: Union[str, List[str], None] = None,
        outliers: Literal["ignore", "use", "select"] = "ignore",
        level: float = 0.99,
        constant: Optional[Union[bool, float]] = None,
        ic: Literal["AIC", "AICc", "BIC", "BICc"] = "AICc",
        loss: LOSS_OPTIONS = "likelihood",
        h: Optional[int] = None,
        holdout: bool = False,
        bounds: Literal["usual", "admissible", "none"] = "usual",
        initial: Union[str, Dict[str, Any], None] = "backcasting",
        regressors: Literal["use", "select", "adapt"] = "use",
        verbose: int = 0,
        ets: Literal["conventional", "adam"] = "conventional",
        **kwargs,
    ) -> None:
        """Initialise AutoADAM.

        Notes on ``lags`` and ARIMA-order parameters
        --------------------------------------------
        ``lags`` accepts either a scalar (``lags=12``) or a list
        (``lags=[12]``); both are equivalent.

        The ARIMA-order specification follows a precedence rule shared with
        :class:`ADAM`:

        - If ``orders`` (dict) is supplied, it is used and the three scalar
          arguments ``ar_order`` / ``i_order`` / ``ma_order`` are **ignored**
          (a warning is emitted). Order selection is on iff
          ``orders.get("select", arima_select)`` is true.
        - Else if any of the three scalar order arguments has a non-zero value,
          they are used as **fixed** orders (no selection).
        - Else (the default, none of them given), the orders are selected up to
          R's ``auto.adam()`` defaults, ``{"ar": [3, 3], "i": [2, 1],
          "ma": [3, 3], "select": True}``. Pass ``orders={"ar": 0, "i": 0,
          "ma": 0}`` for no ARIMA.
        """
        # Normalise scalar lags to a list so downstream code is uniform.
        if isinstance(lags, (int, np.integer)):
            lags = [int(lags)]

        # Store AutoADAM-specific params before delegating to ADAM
        self._auto_distribution_spec: List[str] = (
            list(distribution)
            if isinstance(distribution, list)
            else (
                [distribution]
                if isinstance(distribution, str)
                else list(_ALL_DISTRIBUTIONS)
            )
        )
        unknown = set(self._auto_distribution_spec) - {"default", *_ALL_DISTRIBUTIONS}
        if unknown:
            # R stops via match.arg()
            raise ValueError(
                f"Unknown distribution(s): {', '.join(map(repr, sorted(unknown)))}. "
                f"They should be among {', '.join(map(repr, _ALL_DISTRIBUTIONS))}."
            )
        self._auto_outliers: str = outliers
        self._auto_level: float = level
        self._auto_verbose: int = verbose

        # Resolve the ARIMA order specification using the shared helper so
        # ADAM and AutoADAM share the same precedence rule.
        from smooth.adam_general.core.checker.arima_checks import (
            _R_ORDERS,
            resolve_arima_orders,
        )

        # Without any orders, R's auto.adam() selects them up to its defaults
        if orders is None and ar_order is None and i_order is None and ma_order is None:
            orders = dict(_R_ORDERS)
        resolved, select_flag = resolve_arima_orders(
            orders, ar_order, i_order, ma_order, arima_select=arima_select
        )

        # Decide search ranges for the selection loop. When the resolved dict
        # carries scalar values they get broadcast in ``arima_selector``.
        # When orders=None and triplet=empty, the resolver returned None →
        # AutoADAM is effectively pure ETS.
        self._auto_arima_select: bool = bool(select_flag)
        if resolved is not None:
            ar_val = resolved.get("ar", 0)
            i_val = resolved.get("i", 0)
            ma_val = resolved.get("ma", 0)
            self._auto_max_ar: List[int] = (
                list(ar_val) if isinstance(ar_val, (list, tuple)) else [int(ar_val)]
            )
            self._auto_max_i: List[int] = (
                list(i_val) if isinstance(i_val, (list, tuple)) else [int(i_val)]
            )
            self._auto_max_ma: List[int] = (
                list(ma_val) if isinstance(ma_val, (list, tuple)) else [int(ma_val)]
            )
        else:
            # No ARIMA at all — set placeholder zeros so existing code paths
            # that read these attributes don't break, but ``arima_select=False``
            # ensures the selection loop is skipped.
            self._auto_max_ar = [0]
            self._auto_max_i = [0]
            self._auto_max_ma = [0]

        # Pass placeholder values to ADAM.__init__ — fit() will override them
        super().__init__(
            model=model,
            lags=lags,
            ar_order=0,
            i_order=0,
            ma_order=0,
            orders=None,
            arima_select=False,
            constant=constant,
            distribution=None,
            ic=ic,
            loss=loss,
            h=h,
            holdout=holdout,
            bounds=bounds,
            initial=initial,
            regressors=regressors,
            verbose=verbose,
            ets=ets,
            **kwargs,
        )

    # ------------------------------------------------------------------
    # fit
    # ------------------------------------------------------------------

    def fit(self, y, X=None):
        """
        Fit the AutoADAM model.

        Runs distribution loop and (optionally) ARIMA order selection, then
        copies the best fitted model's state into this instance.

        Parameters
        ----------
        y : array-like
            Time series data.
        X : array-like, optional
            External regressor matrix.

        Returns
        -------
        self
        """
        auto_start = time.time()

        # Save AutoADAM-specific attributes so they survive the state copy
        _auto_keys = [k for k in self.__dict__ if k.startswith("_auto_")]
        _auto_state = {k: self.__dict__[k] for k in _auto_keys}

        # (outlier handling is applied after best-model selection below)

        y_arr = np.asarray(y, dtype=float).ravel()

        # Candidate distributions filtered for data properties
        candidates = self._filter_distributions(y_arr)

        # Adam kwargs forwarded to internal fits (everything except selection params)
        adam_kw = dict(
            loss=self.loss,
            h=self.h,
            holdout=self.holdout,
            bounds=self.bounds,
            initial=self.initial,
            regressors=self.regressors,
            verbose=0,  # always silent during selection
        )
        # Forward any extra kwargs stored in self (e.g. occurrence, arma), as
        # R's auto.adam() passes its ellipsis to every adam(). B, lb and ub of
        # nlopt_kwargs are left out: their length depends on the candidate model
        for attr in (
            "occurrence",
            "arma",
            "persistence",
            "phi",
            "n_iterations",
            "head_length",
            "fast",
            "smoother",
            "ets",
            "nlopt_kwargs",
            "lambda_param",
            "gnorm_shape",
            "step_size",
        ):
            val = getattr(self, attr, None)
            if val is not None:
                adam_kw[attr] = val

        # An unknown occurrence is an error, as in R, not a failure of every candidate
        _check_occurrence(y_arr, adam_kw.get("occurrence", "none"), silent=True)

        lags = self.lags  # may be None (handled by ADAM internally)

        # ------------------------------------------------------------------
        # Main selection loop over distributions
        # ------------------------------------------------------------------
        results: Dict[str, Any] = {}

        ets_model = self.model if isinstance(self.model, str) else self.model[0]
        has_ets = ets_model != "NNN"

        # Cap the ARIMA search space to what the sample can carry, once, before
        # the distribution loop -- the same place R does it (autoadam.R:264).
        # The maxima on self stay untouched: they are the user's request, and
        # fit() may be called again on different data.
        max_ar, max_i, max_ma = self._auto_max_ar, self._auto_max_i, self._auto_max_ma
        if self._auto_arima_select:
            norm_lags, max_ar, max_i, max_ma = _normalize_lags_and_orders(
                lags if lags else [1], max_ar, max_i, max_ma
            )
            obs_in_sample = len(y_arr) - (self.h or 0 if self.holdout else 0)
            max_ar, max_i, max_ma = _reduce_arima_orders(
                max_ar,
                max_i,
                max_ma,
                norm_lags,
                obs_in_sample,
                ets_model,
                self.initial if isinstance(self.initial, str) else "provided",
                X.shape[1] if X is not None and getattr(X, "ndim", 1) > 1 else 0,
                self.regressors,
            )

        verbose = bool(self._auto_verbose)
        if verbose:
            # Mirror R's autoadam.R style: one line, comma-separated as we go.
            print(
                "Evaluating models with different distributions... ",
                end="",
                flush=True,
            )

        for dist in candidates:
            if verbose:
                print(f"{dist}, ", end="", flush=True)
            if self._auto_arima_select:
                # ETS-first strategy (mirrors autoadam.R lines 392-423, 560-595):
                # When the model has ETS components, fit ETS-only first, then
                # use it as the baseline for ARIMA selection on its residuals.
                ets_baseline = None
                if has_ets:
                    try:
                        ets_baseline = ADAM(
                            model=ets_model,
                            lags=lags,
                            ar_order=0,
                            i_order=0,
                            ma_order=0,
                            distribution=dist,
                            **adam_kw,
                        ).fit(y_arr, X)
                    except Exception:
                        pass

                sel = arima_selector(
                    y=y_arr,
                    ets_model=ets_model,
                    max_ar_orders=max_ar,
                    max_i_orders=max_i,
                    max_ma_orders=max_ma,
                    lags=lags,
                    distribution=dist,
                    ic=self.ic,
                    X=X,
                    ets_baseline=ets_baseline,
                    **adam_kw,
                )
                fitted_model = sel["model"]
                ic_val = sel["ic_value"]

                if fitted_model is None:
                    continue

                # Store ARIMA orders for reference
                results[dist] = {
                    "model": fitted_model,
                    "ic": ic_val,
                    "ar_orders": sel["ar_orders"],
                    "i_orders": sel["i_orders"],
                    "ma_orders": sel["ma_orders"],
                    "constant": sel["constant"],
                }
            else:
                # Fixed ARIMA orders: just fit once per distribution
                try:
                    m = ADAM(
                        model=self.model,
                        lags=lags,
                        ar_order=self._auto_max_ar,
                        i_order=self._auto_max_i,
                        ma_order=self._auto_max_ma,
                        constant=self.constant,
                        distribution=dist,
                        **adam_kw,
                    ).fit(y, X)
                    ic_val = _get_ic(m, self.ic)
                    results[dist] = {"model": m, "ic": ic_val}
                except Exception:
                    continue

        if not results:
            if verbose:
                print("(no distribution succeeded)")
            raise RuntimeError(
                "AutoADAM: all candidate distributions failed. "
                "Check your data and model specification."
            )

        if verbose:
            print("Done!")

        # ------------------------------------------------------------------
        # Select best distribution
        # ------------------------------------------------------------------
        best_dist = min(results, key=lambda d: results[d]["ic"])
        best_entry = results[best_dist]
        best_model = best_entry["model"]

        if verbose:
            print(f"Selected distribution: {best_dist}")
            if self._auto_arima_select and "ar_orders" in best_entry:
                print(
                    f"Selected ARIMA orders: AR={best_entry['ar_orders']}, "
                    f"I={best_entry['i_orders']}, MA={best_entry['ma_orders']}"
                )

        # ------------------------------------------------------------------
        # Outlier handling: detect on best model, refit with dummies appended
        # ------------------------------------------------------------------
        if self._auto_outliers in ("use", "select"):
            od = best_model.outlierdummy(level=self._auto_level)
            if len(od.id) > 0:
                D = (
                    ADAM._expand_outlier_dummies(od.outliers)
                    if self._auto_outliers == "select"
                    else od.outliers
                )
                h_eff = len(y_arr) - best_model.nobs
                if h_eff > 0:
                    D = np.vstack([D, np.zeros((h_eff, D.shape[1]))])
                X_new = np.hstack([X, D]) if X is not None else D
                # best_model._config was built on the first fit; restore attrs
                # so that fit() can run again (fit() expects instance attrs).
                # Skip read-only properties (e.g. `orders`) with try/except.
                for k, v in best_model._config.items():
                    try:
                        setattr(best_model, k, v)
                    except AttributeError:
                        pass
                best_model.regressors = (
                    "select" if self._auto_outliers == "select" else "use"
                )
                best_model.outliers = "ignore"
                best_model.fit(y_arr, X_new)

        # ------------------------------------------------------------------
        # Copy fitted state from best_model into self
        # ------------------------------------------------------------------
        self.__dict__.update(best_model.__dict__)

        # Restore AutoADAM-specific state
        # (overwrite any same-named keys from best_model)
        self.__dict__.update(_auto_state)

        # Patch _config to reflect original outliers setting
        if self._auto_outliers in ("use", "select") and hasattr(self, "_config"):
            self._config["outliers"] = self._auto_outliers

        # Store selection metadata
        self._selected_distribution: str = best_dist
        self._all_ic_values: Dict[str, float] = {d: results[d]["ic"] for d in results}
        if self._auto_arima_select:
            self._selected_arima_orders: Dict[str, Any] = {
                k: best_entry.get(k)
                for k in ("ar_orders", "i_orders", "ma_orders", "constant")
            }

        # Update total elapsed time to include selection
        self.time_elapsed_ = time.time() - auto_start

        return self

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _filter_distributions(self, y: NDArray) -> List[str]:
        """Return candidate distributions appropriate for the data.

        Mirrors R/autoadam.R:159-180: the positive-only distributions are
        dropped for non-positive in-sample data without an occurrence model,
        and from the default set of seven for the pure ARIMA.
        """
        candidates = list(self._auto_distribution_spec)
        obs_in_sample = len(y) - ((self.h or 0) if self.holdout else 0)
        occurrence = self.occurrence if self.occurrence is not None else "none"
        no_occurrence = isinstance(occurrence, str) and occurrence == "none"
        models = [self.model] if isinstance(self.model, str) else list(self.model)
        ets_model = all(m != "NNN" for m in models)
        arima_model = any(
            o > 0 for o in [*self._auto_max_ar, *self._auto_max_i, *self._auto_max_ma]
        )

        # The second check sees the candidates left by the first, as in R
        checks = [
            (
                lambda c: bool(np.any(y[:obs_in_sample] <= 0)) and no_occurrence,
                "The data is not strictly positive, so not all distributions "
                "make sense.",
            ),
            (
                lambda c: (
                    arima_model
                    and not ets_model
                    and len(c) == len(_ALL_DISTRIBUTIONS)
                    and set(c) <= set(_ALL_DISTRIBUTIONS)
                ),
                "Not all distributions make sense for the pure ARIMA.",
            ),
        ]
        for applies, reason in checks:
            to_drop = [d for d in candidates if d in _POSITIVE_ONLY_DISTS]
            if to_drop and applies(candidates):
                warnings.warn(f"{reason} Dropping {', '.join(to_drop)}.", stacklevel=3)
                candidates = [d for d in candidates if d not in to_drop]

        if not candidates:
            raise ValueError(
                "All the provided distributions were dropped, so there is nothing "
                "to estimate. Provide at least one of dnorm, dlaplace, ds or dgnorm."
            )
        return candidates

    def __repr__(self) -> str:
        """Return string representation of fitted AutoADAM model."""
        try:
            self._check_is_fitted()
            return (
                f"AutoADAM: {self.model}\n"
                f"Distribution: {self._selected_distribution}\n"
                f"IC ({self.ic}): "
                f"{self._all_ic_values.get(self._selected_distribution, 'N/A'):.4f}"
            )
        except Exception:
            return "AutoADAM (not fitted)"


def _get_ic(model, ic_name: str) -> float:
    """Extract IC value from fitted ADAM model."""
    return float(getattr(model, ic_name.lower()))
