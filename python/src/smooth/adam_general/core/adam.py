import inspect
import time
import warnings
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import greybox as gb
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy import stats as scipy_stats

from smooth.adam_general._adam_general import adam_simulator
from smooth.adam_general.core.checker import parameters_checker
from smooth.adam_general.core.checker.parameters_checker import _validate_x
from smooth.adam_general.core.creator import architector, creator
from smooth.adam_general.core.estimator import (
    estimator,
    selector,
)
from smooth.adam_general.core.forecaster import forecaster, preparator
from smooth.adam_general.core.forecaster.forecaster import _check_fitted_values
from smooth.adam_general.core.forecaster.intervals import ensure_level_format
from smooth.adam_general.core.forecaster.result import ForecastResult
from smooth.adam_general.core.utils.ic import calculate_ic_weights, ic_function
from smooth.adam_general.core.utils.n_param import NParam, count_xreg_params
from smooth.adam_general.core.utils.printing import decorate_occurrence_name
from smooth.adam_general.core.utils.utils import (
    OUTLIER_NAMES,
    SMOOTHER_DEFAULT,
    SmootherType,
    _log_r,
    make_names,
    observed_mask,
    resolve_smoother,
    scale_debias,
    scale_variance,
)

# Note: adam_cpp instance is stored in self and passed to forecasting functions


# Type hint groups
DISTRIBUTION_OPTIONS = Literal[
    "default", "dnorm", "dlaplace", "ds", "dgnorm", "dlnorm", "dinvgauss", "dgamma"
]

LOSS_OPTIONS = Literal[
    "likelihood",
    "GPL",
    "MSE",
    "MAE",
    "HAM",
    "MSEh",
    "MAEh",
    "HAMh",
    "MSCE",
    "MACE",
    "CHAM",
    "TMSE",
    "TMAE",
    "THAM",
    "GTMSE",
    "GTMAE",
    "GTHAM",
    "LASSO",
    "RIDGE",
]

OCCURRENCE_OPTIONS = Literal[
    "none", "auto", "fixed", "general", "odds-ratio", "inverse-odds-ratio", "direct"
]

# ``str`` is included alongside the documented literals because wrapper classes
# (ES, MSARIMA, AutoADAM, …) accept arbitrary user strings and the value is
# validated at runtime by ``parameters_checker``.
INITIAL_OPTIONS = Optional[
    Union[
        Dict[str, Any],
        str,
        Tuple[str, ...],
    ]
]


@dataclass
class OutlierDummy:
    """Container returned by ADAM.outlierdummy()."""

    outliers: Optional[NDArray]  # (n, m) 0/1 matrix, one column per outlier, or None
    id: NDArray  # 0-based indices of outlier observations
    statistic: NDArray  # [lower, upper] quantile bounds
    level: float
    type: str  # "rstandard" or "rstudent"


def _adam_refit_one_replicate(
    actuals: NDArray,
    xreg: Optional[NDArray],
    occurrence: Optional[NDArray],
    idx_matrix: Union[NDArray, list[NDArray]],
    refit_cls_name: str,
    model_spec: Any,
    refit_kwargs: Dict[str, Any],
    k: int,
    include_model_kwarg: bool,
    i: int,
) -> Optional[NDArray]:
    """Refit one bootstrap replicate; return the coef vector or ``None``.

    Module-level so it can be pickled and sent to ``joblib.Parallel``
    workers. The class is resolved by name inside the worker (a local
    import) instead of pickling the class object itself — keeps the
    pickled payload small and avoids any class-identity issues across
    interpreters. ``i`` is the *last* positional argument so callers can
    bind everything else with :func:`functools.partial` and pass the
    integer index as the call site. The provided probabilities of occurrence are
    those of the observations of the replicate.
    """
    from smooth.adam_general.core.ces_model import CES as _CES
    from smooth.adam_general.core.om import OM as _OM

    refit_cls = {"OM": _OM, "CES": _CES}.get(refit_cls_name, ADAM)
    y_boot = actuals[idx_matrix[i]]
    if occurrence is not None:
        refit_kwargs = {**refit_kwargs, "occurrence": occurrence[idx_matrix[i]]}
    try:
        if include_model_kwarg:
            boot_model = refit_cls(model=model_spec, **refit_kwargs)
        else:
            boot_model = refit_cls(**refit_kwargs)
        if xreg is None:
            boot_model.fit(y_boot)
        else:
            boot_model.fit(y_boot, xreg[idx_matrix[i]])
        boot_coef = np.asarray(boot_model.coef, dtype=float)
    except Exception:
        return None
    if boot_coef.shape[0] != k or not np.all(np.isfinite(boot_coef)):
        return None
    return boot_coef


def _clip_ets_usual_smoothing(random_parameters: NDArray, idx: dict) -> None:
    """Closed-form ETS smoothing-parameter clipping (R/reapply.R:254-282).

    Enforces ``alpha ∈ [0, 1]``, ``beta ∈ [0, alpha]``, ``gamma ∈ [0,
    1 - alpha]`` (per seasonal index) and ``phi ∈ [0, 1]``. Mutates
    ``random_parameters`` in place. Separate from
    :func:`_clip_ets_multiplicative_states` so the admissible-bounds
    path can swap in eigen-based bounds while reusing the
    positivity check.
    """
    if "alpha" in idx:
        np.clip(
            random_parameters[:, idx["alpha"]],
            0.0,
            1.0,
            out=random_parameters[:, idx["alpha"]],
        )
    if "beta" in idx and "alpha" in idx:
        a = random_parameters[:, idx["alpha"]]
        b_col = idx["beta"]
        random_parameters[:, b_col] = np.clip(random_parameters[:, b_col], 0.0, a)
    gamma_cols = [v for k, v in idx.items() if k.startswith("gamma")]
    if gamma_cols and "alpha" in idx:
        a = random_parameters[:, idx["alpha"]]
        for c in gamma_cols:
            random_parameters[:, c] = np.clip(random_parameters[:, c], 0.0, 1.0 - a)
    if "phi" in idx:
        np.clip(
            random_parameters[:, idx["phi"]],
            0.0,
            1.0,
            out=random_parameters[:, idx["phi"]],
        )


def _clip_ets_multiplicative_states(
    random_parameters: NDArray, idx: dict, model_type: dict
) -> None:
    """Replace negative initial-state draws for multiplicative trend / season.

    Mirrors R/reapply.R:324-333. Required for **any** bounds mode
    because multiplicative states must be strictly positive — clipping
    them is a model-consistency check, not a bounds restriction.
    """
    if model_type.get("trend_type") == "M" and "trend" in idx:
        col = random_parameters[:, idx["trend"]]
        col[col < 0] = 1e-6
    if model_type.get("season_type") == "M":
        for k, v in idx.items():
            if k.startswith("seasonal"):
                col = random_parameters[:, v]
                col[col < 0] = 1e-6


def _clip_ets_usual(random_parameters: NDArray, idx: dict, model_type: dict) -> None:
    """Combined ``bounds="usual"`` ETS clipper (kept for backwards compat).

    Calls :func:`_clip_ets_usual_smoothing` then
    :func:`_clip_ets_multiplicative_states`. Mirrors R/reapply.R:254-333.
    """
    _clip_ets_usual_smoothing(random_parameters, idx)
    _clip_ets_multiplicative_states(random_parameters, idx, model_type)


def _clip_deltas(random_parameters: NDArray, idx: dict) -> None:
    """Clip xreg ``delta`` smoothing parameters to ``[0, 1]`` in place.

    Mirrors R/reapply.R:438-443. No-op when the model has no deltas.
    """
    for k, v in idx.items():
        if k.startswith("delta"):
            np.clip(
                random_parameters[:, v],
                0.0,
                1.0,
                out=random_parameters[:, v],
            )


def _level_bounds(levels, side, h):
    """Build per-horizon lower / upper quantile matrices for an interval.

    Mirrors R's ``levelLow`` / ``levelUp`` block in ``reforecast.adam``
    (R/reapply.R:1080-1098). Returns two ``(h, n_levels)`` numpy arrays.
    """
    n_levels = len(levels)
    level_arr = np.tile(np.asarray(levels, dtype=float), (h, 1))
    low = np.zeros((h, n_levels))
    high = np.zeros((h, n_levels))
    if side == "both":
        low[:] = (1.0 - level_arr) / 2.0
        high[:] = (1.0 + level_arr) / 2.0
    elif side == "upper":
        low[:] = 0.0
        high[:] = level_arr
    else:  # "lower"
        low[:] = 1.0 - level_arr
        high[:] = 1.0
    np.clip(low, 0.0, 1.0, out=low)
    np.clip(high, 0.0, 1.0, out=high)
    return low, high


def _column_names_for_levels(levels, side):
    """R-style bound-column labels for the lower / upper DataFrames."""
    if side == "both":
        lower = [f"Lower bound ({(1 - lvl) / 2 * 100:g}%)" for lvl in levels]
        upper = [f"Upper bound ({(1 + lvl) / 2 * 100:g}%)" for lvl in levels]
    elif side == "upper":
        lower = ["Lower 0%"] * len(levels)
        upper = [f"Upper bound ({lvl * 100:g}%)" for lvl in levels]
    else:  # "lower"
        lower = [f"Lower bound ({(1 - lvl) * 100:g}%)" for lvl in levels]
        upper = ["Upper 100%"] * len(levels)
    return lower, upper


def _forecast_index(fitted, h):
    """Build a ``h``-element pandas Index extrapolated from ``fitted.index``.

    Falls back to a ``RangeIndex`` if the in-sample index isn't a
    ``DatetimeIndex``-style monotonic step.
    """
    import pandas as _pd

    if not isinstance(fitted, _pd.Series) or len(fitted.index) < 2:
        return _pd.RangeIndex(start=0, stop=h)
    idx = fitted.index
    if isinstance(idx, _pd.DatetimeIndex):
        freq = idx.freq if idx.freq is not None else (idx[-1] - idx[-2])
        return _pd.date_range(start=idx[-1] + freq, periods=h, freq=freq)
    # Numeric index — extrapolate by the last step.
    try:
        step = idx[-1] - idx[-2]
        return _pd.Index([idx[-1] + step * (i + 1) for i in range(h)])
    except (TypeError, ValueError):
        return _pd.RangeIndex(start=len(idx), stop=len(idx) + h)


def _trim_mean(arr, trim):
    """Trimmed mean (R's ``mean(x, trim=...)``), NaN-safe.

    R trims the same proportion from each tail; ``scipy.stats.trim_mean``
    does the same, but ignores NaNs only when fed a filtered array.
    """
    a = np.asarray(arr, dtype=float).ravel()
    a = a[np.isfinite(a)]
    if a.size == 0:
        return float("nan")
    if trim <= 0:
        return float(a.mean())
    return float(scipy_stats.trim_mean(a, trim))


def _build_profiles_array(arr_vt_seed: NDArray, L: int, nsim: int) -> NDArray:
    """Stack the first-``L``-columns initial profile across ``nsim`` slices.

    Returns shape ``(n_components, L, nsim)``, F-ordered. The initial
    profile is the prefix of the fitted state matrix — R uses
    ``object$profileInitial`` for the same purpose (R/reapply.R:639).
    Built with ``np.zeros + assignment`` rather than ``np.repeat`` to
    match the layout the C++ kernel + carma expect across sequential
    reapply calls (see ``ADAM.reapply`` notes about heap corruption).
    """
    profile_seed = np.ascontiguousarray(arr_vt_seed[:, :L], dtype=np.float64)
    c = profile_seed.shape[0]
    profile = np.zeros((c, L, nsim), order="F")
    for i in range(nsim):
        profile[:, :, i] = profile_seed
    return profile


# Distributions written in terms of the ratio y/fitted rather than an error.
# ``residuals`` returns that ratio for them, as R's residuals.adam does.
_RATIO_RESIDUAL_DISTRIBUTIONS = (
    "dlnorm",
    "dllaplace",
    "dls",
    "dlgnorm",
    "dgamma",
    "dinvgauss",
)


class ADAM:
    """
    ADAM: Augmented Dynamic Adaptive Model for Time Series Forecasting.

    ADAM is an advanced state-space modeling framework that combines
    **ETS** (Error, Trend, Seasonal) and **ARIMA** components into a unified
    Single Source of Error (SSOE) model. It provides a flexible, data-driven
    approach to time series forecasting with automatic model selection,
    parameter estimation, and prediction intervals.

    **Mathematical Form**:

    The ADAM model is specified in state-space form as:

    .. math::

        y_t &= o_t(w(v_{t-l}) + h(x_t, a_{t-1}) + r(v_{t-l})\\epsilon_t)

        v_t &= f(v_{t-l}, a_{t-1}) + g(v_{t-l}, a_{t-1}, x_t)\\epsilon_t

    where:

    - :math:`y_t`: Observed value at time t
    - :math:`o_t`: Occurrence indicator (Bernoulli variable for intermittent
      data, 1 otherwise)
    - :math:`v_t`: State vector (level, trend, seasonal, ARIMA components)
    - :math:`l`: Vector of lags
    - :math:`x_t`: Vector of exogenous variables
    - :math:`a_t`: Parameters for exogenous variables
    - :math:`w(\\cdot)`: Measurement function
    - :math:`r(\\cdot)`: Error function (additive or multiplicative)
    - :math:`f(\\cdot)`: Transition function (state evolution)
    - :math:`g(\\cdot)`: Persistence function (smoothing parameters)
    - :math:`\\epsilon_t`: Error term (various distributions supported)

    **Key Features**:

    1. **Unified Framework**: Seamlessly combines ETS and ARIMA in a single model
    2. **Multiple Seasonality**: Supports multiple seasonal periods
       (e.g., daily + weekly)
    3. **Automatic Selection**: Branch & Bound algorithm for efficient model selection
    4. **Flexible Distributions**: Normal, Laplace, Gamma, Log-Normal, and more
    5. **Intermittent Demand**: Built-in occurrence models for sparse data
    6. **External Regressors**: Include covariates with adaptive or fixed coefficients
    7. **Scikit-learn Compatible**: Familiar `.fit()` and `.predict()` API

    **Model Specification**:

    Models are specified using a string notation:

    - **ETS Models**: "ETS" where E=Error, T=Trend, S=Seasonal

      * E (Error): "A" (Additive), "M" (Multiplicative)
      * T (Trend): "N" (None), "A" (Additive), "Ad" (Additive Damped),
        "M" (Multiplicative), "Md" (Multiplicative Damped)
      * S (Seasonal): "N" (None), "A" (Additive), "M" (Multiplicative)

      Examples: "ANN" (Simple Exponential Smoothing), "AAN" (Holt's Linear),
      "AAA" (Holt-Winters Additive)

    - **Automatic Selection**:

      * "ZZZ": Select best model using Branch & Bound
      * "XXX": Select only additive components
      * "YYY": Select only multiplicative components
      * "ZXZ": Auto-select error and seasonal, additive trend only (**default**, safer)
      * "FFF": Full search across all 30 ETS model types

    - **ARIMA Models**: Specified via `ar_order`, `i_order`, `ma_order` parameters

      * Supports seasonal ARIMA: SARIMA(p,d,q)(P,D,Q)m
      * Multiple seasonality: e.g., hourly data with daily (24) and
        weekly (168) patterns

    **Supported Error Distributions**:

    - **Normal** (``distribution="dnorm"``): Default for additive errors
    - **Gamma** (``distribution="dgamma"``): Default for multiplicative errors
    - **Laplace** (``distribution="dlaplace"``): For heavy-tailed errors (MAE loss)
    - **Log-Normal** (``distribution="dlnorm"``): For positive-only data
    - **Inverse Gaussian** (``distribution="dinvgauss"``): For skewed positive data
    - **S distribution** (``distribution="ds"``): For extremely heavy-tailed data
    - **Generalized Normal** (``distribution="dgnorm"``): Flexible shape parameter

    Distribution is auto-selected based on loss function if ``distribution=None``.

    **Loss Functions**:

    - ``loss="likelihood"``: Maximum likelihood estimation (**default**)
    - ``loss="MSE"``: Mean Squared Error
    - ``loss="MAE"``: Mean Absolute Error
    - ``loss="HAM"``: Half-Absolute Moment
    - ``loss="MSEh"``: Multi-step MSE (h-step ahead)
    - ``loss="LASSO"``: L1 regularization for variable selection
    - ``loss="RIDGE"``: L2 regularization for shrinkage

    **Multistep loss functions**:

    - ``loss="MSEh"``: Mean Squared Error for specific h-steps ahead
    - ``loss="TMSE"``: Trace Mean Squared Error (sum of MSEh from 1 to h)
    - ``loss="GTMSE"``: Geometric Trace Mean Squared Error (sum of logs of MSEh
      from 1 to h)
    - ``loss="MSCE"``: Mean Squared Cumulative Error (sum of MSEh from 1 to h and
      covariances between them)
    - ``loss="GPL"``: Generalised Predictive Likelihood (minimum of the determinant of
      the covariance matrix of multistep errors)

    **Initialization Methods**:

    - ``initial="optimal"``: Optimize all initial states (default)
    - ``initial="backcasting"``: Use backcasting to initialize states
    - ``initial="two-stage"``: Backcast then optimize
    - ``initial="complete"``: Pure backcasting without optimization
    - ``initial={"level": 100, ...}``: Provide custom initial states

    **Workflow Example**:

    .. code-block:: python

        from smooth import ADAM
        import numpy as np

        # Generate sample data
        y = np.array([112, 118, 132, 129, 121, 135, 148, 148, 136, 119, 104, 118] * 3)

        # Automatic model selection
        model = ADAM(model="ZZZ", lags=[12], ic="AICc")
        ADAM_fit = model.fit(y)
        print(ADAM_fit)

        # Generate 12-step ahead forecasts with intervals
        forecasts = model.predict(h=12, level=0.95)
        print(forecasts)

        # Access fitted parameters
        print(f"Model: {model.model_name}")
        print(f"Alpha: {model.persistence_level_:.3f}")
        print(f"AICc: {model.aicc}")

    **Attributes (After Fitting)**:

    The model stores fitted results as attributes with trailing underscores
    (scikit-learn convention):

    - ``persistence_level_``: Level smoothing parameter (α)
    - ``persistence_trend_``: Trend smoothing parameter (β)
    - ``persistence_seasonal_``: Seasonal smoothing parameter(s) (γ)
    - ``phi_``: Damping parameter (φ)
    - ``arma_parameters_``: AR/MA coefficients (if ARIMA)

    Additional fitted attributes:

    - ``model_name``: Full model specification string
    - ``coef``: Estimated parameter vector B
    - ``states``: State matrix over time
    - ``persistence_vector``: Named persistence parameters
    - ``transition``: Transition matrix

    **Performance Considerations**:

    - **Small Data** (T < 100): Use "backcasting" initialization,
      it's faster
    - **Large Data** (T > 1000): "optimal" initialization works well
    - **Multiple Seasonality**: Can be slow; consider simpler models
      first
    - **Model Selection**: "ZZZ" with Branch & Bound is much faster than
      "FFF" exhaustive search

    **Common Use Cases**:

    1. **Automatic Forecasting**: ``ADAM(model="ZXZ", lags=[12])`` -
       Let the model choose
    2. **Intermittent Demand**: ``ADAM(model="ANN", occurrence="auto")`` -
       For sparse data
    3. **External Regressors**: ``ADAM(model="AAN").fit(y, X=regressors)`` -
       Include covariates
    4. **Multiple Seasonality**: ``ADAM(model="AAA", lags=[24, 168])`` -
       Hourly data with daily/weekly patterns
    5. **ARIMA**: ``ADAM(model="NNN", ar_order=1, i_order=1, ma_order=1)`` -
       Pure ARIMA(1,1,1)
    6. **Custom Model**: ``ADAM(model="MAM", persistence={"alpha": 0.3})`` -
       Fix some parameters

    **Comparison to R's smooth::adam**:

    This Python implementation is a direct translation of the R smooth
    package's ``adam()`` function, maintaining mathematical equivalence
    while adapting to scikit-learn conventions:

    - R: ``adam(data, model="ZZZ", h=10)`` →
      Python: ``ADAM(model="ZZZ").fit(y).predict(h=10)``
    - R: ``persistence=list(alpha=0.3)`` → Python: ``persistence={"alpha": 0.3}``
    - R: ``orders=list(ar=c(1,1))`` → Python: ``ar_order=[1, 1]``

    **References**:

    - Svetunkov, I. (2023). Forecasting and Analytics with the Augmented Dynamic
      Adaptive Model. https://openforecast.org/adam/
    - Hyndman, R.J., et al. (2008). "Forecasting with Exponential Smoothing"
    - Svetunkov, I. & Boylan, J.E. (2017). "State-space ARIMA for
      supply-chain forecasting"
    - Svetunkov, I. & Kourentzes, N. & Killick, R. (2023). "Multi-step
      estimators and shrinkage effect in time series models".
      DOI: 10.1007/s00180-023-01377-x

    See Also
    --------
    adam.fit : Fit the ADAM model to data
    adam.predict : Generate point forecasts
    adam.predict_intervals : Generate prediction intervals
    selector : Automatic model selection function
    estimator : Parameter estimation function
    forecaster : Forecasting function
    print : Print the outputs of the ADAM class

    Examples
    --------
    Simple exponential smoothing::

        >>> from smooth import ADAM
        >>> import numpy as np
        >>> y = np.array([112, 118, 132, 129, 121, 135, 148, 148, 136, 119, 104, 118])
        >>> model = ADAM(model="ANN", lags=[1])
        >>> model.fit(y)
        >>> forecasts = model.predict(h=6)
        >>> print(forecasts)

    Automatic model selection with multiple seasonality::

        >>> model = ADAM(model="ZZZ", lags=[12], ic="AICc")
        >>> model.fit(y)
        >>> print(f"Selected model: {model.model_name}")

    SARIMA(1,1,1)(1,1,1)₁₂::

        >>> model = ADAM(
        ...     model="NNN",  # Pure ARIMA
        ...     ar_order=[1, 1],
        ...     i_order=[1, 1],
        ...     ma_order=[1, 1],
        ...     lags=[1, 12]
        ... )
        >>> model.fit(y)
        >>> forecasts = model.predict(h=12)

    With external regressors::

        >>> X = np.random.randn(len(y), 2)  # Two regressors
        >>> X_future = np.random.randn(6, 2)  # Regressors for forecast period
        >>> model = ADAM(model="AAN", regressors="use")
        >>> model.fit(y, X=X)
        >>> forecasts = model.predict(h=6, X=X_future)

    Fix some parameters, estimate others::

        >>> model = ADAM(
        ...     model="AAA",
        ...     lags=[12],
        ...     persistence={"alpha": 0.3},  # Fix alpha, estimate beta and gamma
        ...     initial="backcasting"
        ... )
        >>> model.fit(y)

    Intermittent demand forecasting::

        >>> sparse_data = np.array([0, 0, 15, 0, 0, 23, 0, 0, 0, 18, 0, 0])
        >>> model = ADAM(model="ANN", occurrence="auto")
        >>> model.fit(sparse_data)
        >>> forecasts = model.predict(h=6)  # Accounts for zero-demand probability
    """

    def __init__(
        self,
        model: Union[str, List[str]] = "ZXZ",
        lags: Optional[Union[List[int], NDArray]] = None,
        # ARIMA specific parameters
        ar_order: Union[int, List[int]] = 0,
        i_order: Union[int, List[int]] = 0,
        ma_order: Union[int, List[int]] = 0,
        orders: Optional[Dict[str, Any]] = None,
        arima_select: bool = False,
        # end of ARIMA specific parameters
        constant: Optional[Union[bool, float]] = None,
        regressors: Literal["use", "select", "adapt"] = "use",
        # ``str`` accepted alongside DISTRIBUTION_OPTIONS for wrapper/selector
        # call sites that hold runtime-validated strings.
        distribution: Optional[Union[DISTRIBUTION_OPTIONS, str]] = None,
        loss: LOSS_OPTIONS = "likelihood",
        # outlier detection
        outliers: Literal["ignore", "use", "select"] = "ignore",
        outliers_level: float = 0.99,
        # end of outlier detection
        ic: Literal["AIC", "AICc", "BIC", "BICc"] = "AICc",
        bounds: Literal["usual", "admissible", "none"] = "usual",
        # ``str`` (not just OCCURRENCE_OPTIONS) so OM/wrappers can forward
        # runtime-validated strings and OM may override it as a property.
        occurrence: Union[OCCURRENCE_OPTIONS, str, NDArray] = "none",
        # ---- These are the estimated parameters that we can choose to fix ----
        # Dictionary of terms e.g. {"alpha": 0.5, "beta": 0.5}
        persistence: Optional[Union[Dict[str, float], float]] = None,
        phi: Optional[float] = None,
        initial: INITIAL_OPTIONS = "backcasting",
        # Number of iterations for backcasting (default 2 for backcasting, 1 otherwise)
        n_iterations: Optional[int] = None,
        # Length of the zero-error head produced by backcasting. None means one full
        # lag cycle (head filtering on); 0 switches the filtering off.
        head_length: Optional[int] = None,
        # TODO: enforce the structure of this
        arma: Optional[Dict[str, Any]] = None,
        # ----- End of parameters----
        verbose: int = 0,
        # Parameters moved from fit
        h: Optional[int] = None,
        holdout: bool = False,
        fast: bool = False,
        lambda_param: Optional[float] = None,
        # Profile parameters
        profiles_recent_provided: bool = False,
        profiles_recent_table: Optional[Any] = None,
        # Fisher information matrix: when True, the observed FI is computed at the
        # estimated parameters (mirrors R's adam(..., FI=TRUE)). step_size is the
        # absolute finite-difference step (default .Machine$double.eps^(1/4)).
        fi: bool = False,
        step_size: Optional[float] = None,
        # initial values for optimization parameters:
        nlopt_kwargs: Optional[Dict[str, Any]] = None,
        # specific to losses or distributions
        gnorm_shape: Optional[float] = None,
        smoother: SmootherType = SMOOTHER_DEFAULT,
        ets: Literal["conventional", "adam"] = "conventional",
        **kwargs,
    ) -> None:
        """
        Initialize the ADAM model with specified parameters.

        Parameters
        ----------
        model : Union[str, List[str]], default="ZXZ"
            Model specification string (e.g., "ANN" for ETS) or
            list of model strings.
        lags : Optional[Union[int, List[int]]], default=None
            Seasonal period(s). Can be a single integer or a list of integers.
            E.g., ``lags=12`` is equivalent to ``lags=[12]``.
        ar_order : Union[int, List[int]], default=0
            Autoregressive order(s) for ARIMA components.
        i_order : Union[int, List[int]], default=0
            Integration order(s) for ARIMA components.
        ma_order : Union[int, List[int]], default=0
            Moving average order(s) for ARIMA components.
        orders : Optional[Dict[str, Any]], default=None
            Dict-style alternative to ``ar_order``/``i_order``/``ma_order``.
            A dict with keys ``"ar"``, ``"i"``, ``"ma"`` (each an int or list
            of ints) and optionally ``"select"`` (bool).  Example::

                orders={"ar": [1, 1], "i": [1, 1], "ma": [2, 2]}

            If ``ar_order``, ``i_order``, or ``ma_order`` are non-zero they
            take priority over ``orders``.
        arima_select : bool, default=False
            Whether to perform automatic ARIMA order selection.
        constant : Optional[Union[bool, float]], default=None
            Whether to include a constant (intercept/drift) term.

            - ``None``: no constant in ETS and ARIMA, the intercept in a pure
              regression (no ETS and no ARIMA).
            - ``True``: estimate the constant as a free parameter (the intercept of
              a pure regression).
            - ``False``: no constant, and no intercept in a pure regression.
            - A numeric value: fix the constant at that value (not estimated). A
              pure regression estimates its intercept instead, with a warning.

            The model name reflects the role of the constant:

            - **"with drift"** — when the model is ETS *or* ARIMA with any
              integration order > 0 (e.g. ``ETS(ANN) with drift``,
              ``ARIMA(1,1,1) with drift``).
            - **"with constant"** — when the model is a pure non-integrated
              ARIMA (all ``i_order = 0``), e.g. ``ARIMA(1,0,1) with constant``.

            The fitted value is accessible via ``model.constant_value``.
        regressors : Literal["use", "select", "adapt"], default="use"
            How to handle external regressors: ``"use"`` them with constant
            coefficients, ``"select"`` them as R's ``adam()`` (``stepwise()`` on the
            errors of the model estimated without them, which is then estimated
            with the selected ones), or ``"adapt"`` their coefficients over time.
            With ``"select"``, ``predict()`` takes either the selected columns of X
            or all those given to ``fit()``.
        distribution : Optional[DISTRIBUTION_OPTIONS], default=None
            Error distribution. If None, it is selected automatically based
            on the loss function.
        loss : LOSS_OPTIONS, default="likelihood"
            Loss function for parameter estimation.
        outliers : Literal["ignore", "use", "select"], default="ignore"
            Outlier handling: ``"ignore"`` skips detection; ``"use"`` detects
            outliers and includes their dummies as fixed regressors; ``"select"``
            also expands each dummy with lag/lead columns and lets the regressor
            selection mechanism choose which matter.
        outliers_level : float, default=0.99
            Confidence level for outlier detection.
        ic : Literal["AIC", "AICc", "BIC", "BICc"], default="AICc"
            Information criterion for model selection.
        bounds : Literal["usual", "admissible", "none"], default="usual"
            Parameter bounds specification during optimization, as R's ``bounds``:
            ``"usual"`` restricts the smoothing parameters to (0, 1), ``"admissible"``
            guarantees that the model is forecastable and ``"none"`` sets no
            restrictions. A model is forecastable when the weights of the past
            observations in its forecasts decay and the effect of its initial states
            converges: the MA polynomial of the ARIMA form of the whole model (ETS,
            ARIMA and regressors together) has its roots outside the unit circle once
            the unit roots it shares with the AR polynomial are removed. So smoothing
            parameters equal to zero, a constant and an MA root on the unit circle that
            cancels with a difference (an over-differenced ARIMA) are allowed. The AR
            polynomial of ARIMA is also required to be stationary. Forecastability is
            weaker than stability, which would require the effect of every state to
            decay.
        occurrence : OCCURRENCE_OPTIONS, fitted OM / OMG or array-like, default="none"
            The model of the probability of occurrence, for intermittent data:

            - ``"none"``: no occurrence model; zeros are ordinary values.
            - ``"fixed"``: constant probability.
            - ``"general"``: the general Beta model with two parameters
              (an :class:`OMG`).
            - ``"odds-ratio"``: the odds-ratio model, b=1 in the Beta.
            - ``"inverse-odds-ratio"``: the model with a=1 in the Beta.
            - ``"direct"``: the TSB-like (Teunter et al., 2011) probability
              update, a+b=1.
            - ``"auto"``: the type selected by :class:`AutoOM`.

            The occurrence model takes the ETS form given in ``model``, the
            ARIMA orders, the lags and the regressors of the demand sizes, and
            is fitted first; its fitted probabilities then scale the sizes. An
            already fitted :class:`OM` or :class:`OMG` can be passed instead
            and is used as it stands (R's ``oes`` / ``om`` object); its
            parameters are then not counted in ``nparam``. An unknown string
            switches to ``"none"`` with a warning.

            An array gives the provided occurrence of the in-sample observations,
            followed by that of the horizon (R's numeric ``occurrence``). Zeros
            and ones are used as they are, without uncertainty. Probabilities
            (values between zero and one) make a mixture with known
            probabilities: the sizes are fitted to the non-zero values, the
            likelihood adds that of the occurrence, and the fitted values and
            forecasts are the probabilities times those of the sizes. Without
            the values of the horizon, the last one available is used, with a
            warning.
        persistence : Optional[Dict[str, float]], default=None
            Fixed persistence parameters (e.g., {"alpha": 0.5, "beta": 0.5}).
            If None, parameters are estimated.
        phi : Optional[float], default="backcasting"
            Fixed damping parameter for damped trend models. If None,
            estimated if applicable.
        initial : INITIAL_OPTIONS, default=None
            Method for initializing states or fixed initial states. Can be a string
            (e.g., 'optimal', 'backcasting'), a dictionary of initial state values
            (``level``, ``trend``, ``seasonal``, ``arima``, ``xreg``; a list of arrays
            in ``seasonal`` for several seasonal lags), a list of them in that order
            (``None`` for the ones to estimate), or a vector of the values one after
            another. The components not provided are estimated, as R's ``initial``. With
            ``initial="gradient"`` and ``loss="MAE"``, ``"HAM"`` or the likelihood of
            ``"dlaplace"``, ``"ds"`` or ``"dgnorm"``, the initial states are solved by
            iteratively reweighted least squares, which finds them only approximately:
            the loss is then sensitive to the rounding of the data (a relative change of
            1e-14 in the data can move it by up to 1e-4), which can shift the optimum.
            Backcasting is recommended with these losses.
        arma : Optional[Dict[str, Any]], default=None
            Fixed ARMA parameters specification. If None, estimated if applicable.
        verbose : int, default=0
            Verbosity level (0=silent, higher values indicate more output).
        h : Optional[int], default=None
            Forecast horizon. If None during initialization, can be set in `predict`.
        holdout : bool, default=False
            Whether to use a holdout sample for validation during the fit process.
        fast : bool, default=False
            Whether to use faster, possibly less accurate, estimation methods.
        lambda_param : Optional[float], default=None
            The regularisation parameter of ``loss="LASSO"`` / ``"RIDGE"``, R's
            ``lambda`` (also accepted as ``**{"lambda": ...}``). Zero, with a
            warning, when not provided for these losses, as in R.
        profiles_recent_provided : bool, default=False
            Whether recent profiles (e.g., for exogenous variables) are provided.
        profiles_recent_table : Optional[Any], default=None
            Table containing recent profiles data.
        nlopt_kwargs : Optional[Dict[str, Any]], default=None
            Additional keyword arguments for optimization. Supported keys:

            - ``print_level`` (int): Verbosity level for optimization progress
              (default=0). When >0, prints parameter vector B and cost function
              value on every iteration.
              Output format: ``Iter N: B=[val1, val2, ...] -> CF=value``
            - ``xtol_rel`` (float): Relative tolerance on optimization parameters
              (default=1e-6). Optimization stops when parameter changes are
              smaller than xtol_rel * |params|.
            - ``xtol_abs`` (float): Absolute tolerance on optimization parameters
              (default=1e-8). Optimization stops when parameter changes are
              smaller than xtol_abs.
            - ``ftol_rel`` (float): Relative tolerance on function value
              (default=1e-8). Optimization stops when CF changes are smaller
              than ftol_rel * |CF|.
            - ``ftol_abs`` (float): Absolute tolerance on function value (default=0).
              Optimization stops when CF changes are smaller than ftol_abs.
            - ``maxeval`` (int): Maximum number of evaluations of the cost
              function (default: 40 per parameter, at least 1000 with
              regressors, as R).
            - ``maxtime`` (float): Maximum time of the optimisation in seconds
              (default=-1, no limit).
            - ``algorithm`` (str): NLopt algorithm name
              (default="NLOPT_LN_NELDERMEAD"). Common alternatives:
              "NLOPT_LN_SBPLX" (Subplex), "NLOPT_LN_COBYLA" (COBYLA),
              "NLOPT_LN_BOBYQA" (BOBYQA). Use "LN_" prefix for derivative-free
              algorithms.
            - ``B``, ``lb``, ``ub`` (array-like): starting values and bounds of
              the parameter vector, as R's ``adam(B=, lb=, ub=)``. They apply to
              the estimated model only and are ignored during model selection.

            Example::

                model = ADAM(model="AAN", nlopt_kwargs={
                    "print_level": 1,
                    "xtol_rel": 1e-8,
                    "algorithm": "NLOPT_LN_SBPLX"
                })
        gnorm_shape : Optional[float], default=None
            Shape parameter 's' for the generalized normal distribution.
        smoother : {"default", "ma", "lowess", "supsmu", "global"}, default="default"
            The smoother used by ``msdecompose`` to obtain the initial states -
            the level and the trend, together with the initial seasonal indices
            (and the seasonal profiles for multiple seasonal models).

            - "default": resolves to "ma" when ``initial="optimal"`` and to
              "global" for every other initialisation method. This is the default.
            - "ma": centred moving average for both trend and seasonality.
            - "lowess": LOWESS (Locally Weighted Scatterplot Smoothing).
            - "supsmu": Friedman's super smoother (uses LOWESS in Python).
            - "global": a global model fitted to the data (moving average for the
              seasonal pattern), robust for small seasonal samples.
        """
        # Start time for measuring computation duration
        self._start_time = time.time()

        # Store initialization parameters
        self.model = model
        self.lags = lags
        self.ar_order = ar_order
        self.i_order = i_order
        self.ma_order = ma_order
        self._init_orders = orders
        self.arima_select = arima_select
        self.constant = constant
        self.regressors = regressors
        self.distribution = distribution
        self.loss = loss
        self.outliers = outliers
        self.outliers_level = outliers_level
        self.ic = ic
        self.bounds = bounds
        self.occurrence = occurrence
        self.persistence = persistence
        self.phi = phi
        self.initial = initial
        self.n_iterations = n_iterations
        self.head_length = head_length
        self.arma = arma
        self.verbose = verbose
        self.nlopt_kwargs = nlopt_kwargs
        self.gnorm_shape = gnorm_shape
        if smoother not in ("default", "ma", "lowess", "supsmu", "global"):
            raise ValueError(
                f"Invalid smoother: {smoother!r}. Must be one of "
                "'default', 'ma', 'lowess', 'supsmu', 'global'."
            )
        self.smoother = smoother
        if ets not in ("conventional", "adam"):
            raise ValueError(f"Invalid ets: {ets!r}. Must be 'conventional' or 'adam'.")
        self.ets = ets

        # Store parameters that were moved from fit
        self.h = h
        self.holdout = holdout
        self.fast = fast
        # Handle 'lambda' from kwargs (since 'lambda' is a reserved word in Python)
        # Users can pass either lambda_param=0.5 or **{'lambda': 0.5}. Any other
        # keyword is an error, as for a function without **kwargs
        unknown = sorted(set(kwargs) - {"lambda", "print_level"})
        if unknown:
            raise TypeError(
                f"{type(self).__name__}() got unexpected keyword argument(s): "
                f"{', '.join(map(repr, unknown))}"
            )
        if "lambda" in kwargs:
            self.lambda_param = kwargs["lambda"]
        else:
            self.lambda_param = lambda_param

        # Handle 'print_level' from kwargs for convenience
        # Users can pass print_level=1 directly or via nlopt_kwargs={'print_level': 1}
        if "print_level" in kwargs:
            if self.nlopt_kwargs is None:
                self.nlopt_kwargs = {}
            self.nlopt_kwargs["print_level"] = kwargs["print_level"]

        # Store profile parameters
        self.profiles_recent_provided = profiles_recent_provided
        self.profiles_recent_table = profiles_recent_table

        # Fisher Information settings
        self.fi = fi
        self.step_size = step_size

    def fit(
        self,
        y: NDArray,
        X: Optional[NDArray] = None,
    ):
        """
        Fit the ADAM model to time series data.

        This method estimates the model parameters, selects the best model
        (if automatic selection is enabled), and prepares the model for
        forecasting. It implements the complete ADAM estimation pipeline:
        parameter checking, model architecture creation, state-space matrix
        construction, parameter optimization, and model preparation.

        **Estimation Process**:

        1. **Parameter Validation**: Check all inputs via ``parameters_checker()``
        2. **Model Selection** (if ``model_do="select"``): Use Branch & Bound algorithm
        3. **Model Architecture**: Define components and lags via ``architector()``
        4. **Matrix Creation**: Build state-space matrices via ``creator()``
        5. **Parameter Estimation**: Optimize using NLopt via ``estimator()``
        6. **Model Preparation**: Compute fitted values and final states
           via ``preparator()``

        After fitting, the model stores all results as attributes:

        - Estimated parameters (``persistence_level_``, ``phi_``, etc.)
        - State-space matrices (``states``, ``transition``, ``measurement``)
        - Fitted values and residuals (``fitted``, ``residuals``)
        - Information criteria (``aic``, ``aicc``, ``bic``, ``bicc``)
        - Model specification (``model_name``, ``model_type``)

        Parameters
        ----------
        y : array-like, shape (T,)
            Time series data to fit. Can be:

            - ``numpy.ndarray``: Shape (T,) for univariate time series
            - ``pandas.Series``: Will use index for time information if DatetimeIndex

            Data requirements:

            - **Minimum length**: Depends on model complexity. Rule of thumb:
              T ≥ 3 × (number of parameters)
            - **Multiplicative models**: Require strictly positive data (y > 0)
            - **Missing values**: NaN values are allowed, as in R's ``adam()``.
              They raise a warning, are filled for the initialisation only and
              are skipped by the fit and the likelihood; ``residuals`` and
              ``actuals`` stay NaN at those observations.
            - **Frequency**: Auto-detected from pandas Series with DatetimeIndex

        X : array-like, shape (T, n_features), optional
            External regressors (explanatory variables). If provided:

            - Must have same length as ``y`` (T observations)
            - Each column is a separate regressor
            - Used only if ``regressors`` parameter was set in ``__init__``
            - Can be adaptive (with persistence) or fixed coefficients

            Example::

                >>> X = np.column_stack([trend, holidays, temperature])
                >>> model.fit(y, X=X)

        Returns
        -------
        self : ADAM
            The fitted model instance with populated attributes:

            **Fitted Parameters** (scikit-learn style with trailing underscores):

            - ``persistence_level_``: α (level smoothing), range [0, 1]
            - ``persistence_trend_``: β (trend smoothing), range [0, α]
            - ``persistence_seasonal_``: γ (seasonal smoothing), list if multiple
            - ``phi_``: Damping parameter, range [0, 1]
            - ``arma_parameters_``: AR/MA coefficients (if ARIMA)

            **Model Components** (via properties):

            - ``model_name``: Full model specification string
            - ``coef`` / ``B``: Estimated parameter vector
            - ``states``: State matrix over time
            - ``transition``: Transition matrix
            - ``measurement``: Measurement matrix
            - ``aic``, ``aicc``, ``bic``, ``bicc``: Information criteria

        Raises
        ------
        ValueError
            If data validation fails:

            - y contains NaN values
            - y has insufficient length for model complexity
            - Multiplicative model specified for non-positive data
            - X and y have mismatched lengths

        RuntimeError
            If optimization fails to converge. Check:

            - Model specification is appropriate for data
            - Initial values are reasonable (try different ``initial`` method)
            - Bounds are not too restrictive

        Notes
        -----
        **Optimization Algorithm**:

        Uses NLopt's Nelder-Mead simplex algorithm by default (derivative-free, robust).
        For large models or difficult optimization, consider:

        - Changing ``initial`` method
        - Adjusting bounds (``bounds="usual"`` vs ``bounds="admissible"``)
        - Providing custom starting values via ``nlopt_kwargs={"B": ...}``

        **Computational Complexity**:

        Fitting time depends on:

        - Sample size T: O(T) per function evaluation
        - Number of parameters k: ~40k function evaluations
        - Model selection: Estimates ~10-15 models for "ZZZ"

        Typical fitting times:

        - T=100, simple ETS: ~0.1 seconds
        - T=1000, ETS with 2 seasonalities: ~1-2 seconds
        - T=1000, automatic selection: ~10-20 seconds

        **Model Selection Details**:

        When ``model_do="select"``:

        1. Branch & Bound explores model space efficiently
        2. Each candidate model is fully estimated
        3. Best model selected based on ``ic`` criterion
        4. Selected model is re-estimated with full optimization

        To see which models were tested::

            >>> model.fit(y)
            >>> print(model.ICs)  # Dict of model names -> IC values

        **Holdout Validation**:

        If ``holdout=True`` in ``__init__``:

        - Last ``h`` observations are withheld for validation
        - Model estimated on first T-h observations
        - Can use holdout for out-of-sample accuracy assessment

        **Two-Stage Initialization**:

        When ``initial="two-stage"``:

        1. **Stage 1**: Quick backcasting estimation for initial states
        2. **Stage 2**: Refined optimization starting from stage 1 results

        Often provides better results than pure ``initial="optimal"`` for
        complex models.

        **Memory Usage**:

        - State matrix: O(n_components × (T + max_lag)) floats
        - Modest for typical models (~1-10 MB)
        - Multiple seasonality can increase memory usage

        See Also
        --------
        predict : Generate forecasts from fitted model
        predict_intervals : Generate prediction intervals
        estimator : Underlying estimation function
        parameters_checker : Input validation function

        Examples
        --------
        Basic fitting::

            >>> from smooth import ADAM
            >>> import numpy as np
            >>> y = np.array([
            ...     112, 118, 132, 129, 121, 135, 148, 148, 136, 119, 104, 118
            ... ])
            >>> model = ADAM(model="ANN", lags=[1])
            >>> model.fit(y)
            >>> print(f"Alpha: {model.persistence_level_:.3f}")

        With external regressors::

            >>> X = np.random.randn(len(y), 2)
            >>> model = ADAM(model="AAN", regressors="use")
            >>> model.fit(y, X=X)
            >>> print(f"Coefficients: {model.coef}")

        Automatic model selection::

            >>> model = ADAM(model="ZZZ", lags=[12], ic="AICc")
            >>> model.fit(y)
            >>> print(f"Selected: {model.model_name}")
            >>> print(f"AICc: {model.aicc}")

        Access fitted values and residuals::

            >>> model.fit(y)
            >>> fitted = model.fitted
            >>> residuals = model.residuals
            >>> print(f"RMSE: {np.sqrt(np.mean(residuals**2)):.3f}")

        Using pandas Series with datetime index::

            >>> import pandas as pd
            >>> dates = pd.date_range(
            ...     '2020-01-01', periods=len(y), freq='M'
            ... )
            >>> y_series = pd.Series(y, index=dates)
            >>> model.fit(y_series)
            >>> # Frequency auto-detected from index
        """
        # Store fit parameters - these are now set in __init__
        # No need to call _setup_parameters as those parameters are now
        # instance attributes

        # The model as specified: the refit with the dummies of the outliers selects
        # it again, as R's auto.adam() re-evaluates its call
        model_spec = self.model

        # Orders with select=True are selected by AutoADAM, as R's adam() hands
        # the call to auto.adam() with its distribution
        from smooth.adam_general.core.checker.arima_checks import resolve_arima_orders

        orders, select = resolve_arima_orders(
            self._init_orders,
            self.ar_order,
            self.i_order,
            self.ma_order,
            arima_select=self.arima_select,
            silent=True,
        )
        if select:
            from smooth.adam_general.core.auto_adam import AutoADAM

            remapped = {"ar_order", "i_order", "ma_order", "orders", "arima_select"}
            remapped |= {"self", "kwargs", "distribution", "outliers_level"}
            kw = {
                p: getattr(self, p)
                for p in inspect.signature(ADAM.__init__).parameters
                if p not in remapped
            }
            auto = AutoADAM(
                orders=orders,
                distribution=self.distribution or "default",
                level=self.outliers_level,
                **kw,
            ).fit(y, X)
            self.__dict__.update(auto.__dict__)
            return self

        # The missing values of the regressors: the first observed value of each, as R
        if X is not None and np.isnan(np.asarray(X, dtype=float)).any():
            warnings.warn(
                "Some variables contained NAs. This might cause issues in the "
                "estimation. I will substitute those values with the first non-NA "
                "values",
                stacklevel=2,
            )
            values = np.asarray(X, dtype=float).reshape(len(X), -1)
            missing = np.isnan(values)
            first = values[np.argmax(~missing, axis=0), np.arange(values.shape[1])]
            values = np.where(missing, first, values)
            X = (
                pd.DataFrame(values, index=X.index, columns=X.columns)
                if isinstance(X, pd.DataFrame)
                else values
            )

        # The regressors with the names of the dummies of the outliers are renamed
        if self.outliers != "ignore" and isinstance(X, pd.DataFrame):
            clashes = [str(c) for c in X.columns if OUTLIER_NAMES.match(str(c))]
            if clashes:
                warnings.warn(
                    f"The names of the regressors {', '.join(clashes)} are those of "
                    "the dummies of the outliers. Renaming them to "
                    f"{', '.join('x.' + c for c in clashes)}.",
                    stacklevel=2,
                )
                X = X.rename(columns={c: f"x.{c}" for c in clashes})

        # Check parameters and prepare data
        self._check_parameters(y, X)

        # Pure-regression early exit: when model="NNN" with regressors but
        # no ETS/ARIMA, the parameter checker has wrapped a greybox.ALM fit
        # as ``_alm_model`` — populate from it and return.
        if getattr(self, "_alm_model", None) is not None:
            self._populate_from_alm(y, X)
            return self

        # Fit the occurrence model first if requested. The fitted occurrence
        # probability p_fitted is held constant while the demand-sizes model
        # is estimated.
        self._om_model = None
        if self._occurrence.get("occurrence_model"):
            ot_logical = self._observations["ot_logical"]
            # The observed zeros: a missing observation is neither
            missing = self._observations.get("y_na_values")
            zero = ~ot_logical if missing is None else ~ot_logical & ~missing
            self._observations["obs_zero"] = int(np.sum(zero))
            occurrence = self._occurrence["occurrence"]
            # The provided probabilities are known: there is no occurrence model
            if not (isinstance(occurrence, str) and occurrence == "provided"):
                # Already fitted: take it as it is, the way R reuses
                # object$occurrence rather than estimating a second one.
                self._om_model = (
                    occurrence
                    if not isinstance(occurrence, str)
                    else self._fit_occurrence_model(y, X)
                )
                # At a missing observation the probability is the prediction of the
                # occurrence model: the likelihoods leave the gap out, as R
                self._occurrence["p_fitted"] = np.array(
                    self._om_model.fitted, dtype=float
                )
                self._occurrence["oes_model"] = occurrence

        # Execute model estimation or selection based on model_do
        if self._model_type["model_do"] == "estimate":
            self._execute_estimation()
        elif self._model_type["model_do"] == "select":
            # get the best model
            self._execute_selection()
            # Execute estimation for the selected model
            # Note: estimator() handles two-stage initialization internally,
            # so all models in the pool use consistent initialization
            self._execute_estimation(estimation=True)

        elif self._model_type["model_do"] == "use":
            # Everything is provided (the samples too small to estimate), as R: the
            # estimator only evaluates the model, with nothing left to optimise
            self._execute_estimation(estimation=True)

        elif self._model_type["model_do"] == "combine":
            # Store original model specification for display (e.g., "CCC")
            self._original_model_spec = self._model_type.get("model", self.model)
            # Run model selection first to get all candidate models
            self._execute_selection()
            # Combine models using IC weights
            self._execute_combination()
            # Execute estimation for the best model (for state-space matrices)
            self._execute_estimation(estimation=True)
        else:
            model_do = self._model_type["model_do"]
            warnings.warn(
                f"Unknown model_do value: {model_do}. "
                "Expected one of: 'estimate', 'select', 'combine', 'use'"
            )

        # Prepare final results and format output data
        self._prepare_results()

        # The fitted values times the probability of occurrence, and zero at the zeros
        # of a provided occurrence, as R's (and as predict() does)
        _check_fitted_values(self._prepared, self._occurrence, self._observations)
        if self._occurrence.get("occurrence_model"):
            # The residuals stay as the fitter produced them. R does the same
            # (R/adam.R:2005-2015): it scales `yFitted` by the probability and
            # leaves `errors` alone, because those are the *demand-size*
            # model's errors -- measured against the conditional mean mu_t, and
            # already zero wherever nothing was demanded. Recomputing them as
            # `y - p*mu` measured against the unconditional mean instead, which
            # folds the occurrence probability into the demand-size error and
            # manufactured an error of -fitted at every zero observation.

            # Record the occurrence parameters in their own column, so nparam
            # (and every information criterion) counts them as R's
            # nParamOccurrence does. Adding them to `n_param_estimated` alone
            # had no effect: the property reads the table whenever it exists.
            # A *provided* occurrence model was estimated elsewhere, so its
            # parameters go in the provided row and stay out of nparam --
            # R writes parametersNumber[2,3] for that case (R/adam.R:2235). The
            # provided probabilities have no parameters
            if self._om_model is not None:
                row = (
                    self._n_param.provided
                    if not isinstance(occurrence, str)
                    else self._n_param.estimated
                )
                row["occurrence"] = int(self._om_model.nparam)
                self._n_param.update_totals()
                self._adam_estimated["n_param_estimated"] = self._n_param.estimated[
                    "all"
                ]

        # Store fitted parameters with trailing underscores
        self._set_fitted_attributes()

        # Auto-forecast if h > 0 (before _config consolidation so holdout is accessible)
        self._auto_predict()

        # Compute elapsed time
        self.time_elapsed_ = time.time() - self._start_time

        # Outlier detection and refitting
        # "ignore" → skip; "use" → include dummies as fixed regressors;
        # "select" → expand dummies with lag/lead and let selection prune them.
        _outliers = self.outliers
        if _outliers in ("use", "select"):
            _level = self.outliers_level
            od = self.outlierdummy(level=_level)
            if len(od.id) > 0:
                dummies = od.outliers
                assert dummies is not None  # non-empty od.id guarantees outliers
                names = [f"outlier{i + 1}" for i in range(dummies.shape[1])]
                D = dummies
                if _outliers == "select":
                    D = self._expand_outlier_dummies(dummies)
                    names = [f"{n}{s}" for n in names for s in ("", "Lag1", "Lead1")]
                h_eff = len(y) - self.nobs
                if h_eff > 0:
                    D = np.vstack([D, np.zeros((h_eff, D.shape[1]))])
                # Named as R names them, next to the regressors of X
                X_new = pd.DataFrame(D, columns=names)
                if isinstance(X, pd.DataFrame):
                    X_new = pd.concat([X.reset_index(drop=True), X_new], axis=1)
                elif X is not None:
                    values = np.asarray(X, dtype=float).reshape(len(D), -1)
                    columns = [f"x{i + 1}" for i in range(values.shape[1])]
                    X_old = pd.DataFrame(values, columns=columns)
                    X_new = pd.concat([X_old, X_new], axis=1)
                self.outliers = "ignore"
                self.regressors = "select" if _outliers == "select" else "use"
                self.model = model_spec
                self.fit(y, X_new)
                self._config["outliers"] = _outliers
                return self  # _config already built by the recursive fit()

        # Consolidate init params into _config and remove individual attributes
        self._config: Dict[str, Any] = {
            "lags": self.lags,
            "ar_order": self.ar_order,
            "i_order": self.i_order,
            "ma_order": self.ma_order,
            "orders": self._init_orders,
            "arima_select": self.arima_select,
            "constant": self.constant,
            "regressors": self.regressors,
            "distribution": self.distribution,
            "loss": self.loss,
            "outliers": self.outliers,
            "outliers_level": self.outliers_level,
            "ic": self.ic,
            "bounds": self.bounds,
            "occurrence": self.occurrence,
            "persistence": self.persistence,
            "phi": self.phi,
            "initial": self.initial,
            "n_iterations": self.n_iterations,
            "head_length": self.head_length,
            "arma": self.arma,
            "gnorm_shape": self.gnorm_shape,
            "lambda_param": self.lambda_param,
            "fast": self.fast,
            "holdout": self.holdout,
        }
        for key in self._config:
            try:
                delattr(self, key)
            except AttributeError:
                pass

        return self

    def _gnorm_shape(self) -> Optional[float]:
        """The dgnorm shape, provided or estimated.

        ``fit()`` clears the ``gnorm_shape`` argument from the instance, so a
        fitted model carries the shape on ``other`` instead.
        """
        other = getattr(self, "other", None) or {}
        return other.get("shape", getattr(self, "gnorm_shape", None))

    def _set_fitted_attributes(self):
        """
        Set fitted parameters as attributes with trailing underscores.

        This follows scikit-learn conventions for fitted attributes.
        """
        # Distribution-specific extra parameter — mirrors R's ``m$other``.
        # For ``dgnorm`` / ``dlgnorm`` the estimated shape lives on
        # ``self.gnorm_shape`` (set in ``_execute_estimation`` at the line
        # ``self.gnorm_shape = float(abs(self._adam_estimated["B"][-1]))``).
        # Exposing it under the same key as R lets ``_format_distribution``
        # render ``"Generalised Normal with shape=2.4791"`` in ``print(m)``
        # and ``m.summary()`` instead of ``shape=?``.
        dist = self._general.get("distribution", "dnorm") if self._general else "dnorm"
        gnorm_shape = getattr(self, "gnorm_shape", None)
        if dist in ("dgnorm", "dlgnorm") and gnorm_shape is not None:
            self.other = {"shape": float(gnorm_shape)}
            # The forecaster reads the shape off `_general["other"]`, so keep
            # the two in step: without this the prediction-interval code found
            # no shape and returned NaN for every dgnorm/dlgnorm horizon.
            if self._general is not None:
                self._general["other"] = self.other

        # For combined models, preserve original model specification with ETS prefix;
        # ETSX when any model of the pool has regressors, as R
        if getattr(self, "_is_combined", False):
            has_xreg = any(
                m["explanatory_dict"].get("xreg_model", False)
                for m in getattr(self, "_prepared_models", None) or []
            )
            self.model = f"ETS{'X' if has_xreg else ''}({self._original_model_spec})"
            return

        # Update self.model with the selected/estimated model name
        if self._model_type:
            if hasattr(self, "_best_model") and self._best_model:
                ets_str = self._best_model
            else:
                e = self._model_type.get("error_type", "")
                t = self._model_type.get("trend_type", "")
                s = self._model_type.get("season_type", "")
                damped = self._model_type.get("damped", False)
                if damped and t not in ["N", ""]:
                    t = t + "d"
                ets_str = e + t + s if (e or t or s) else self.model

            model_parts = []
            is_ets = self._model_type.get("ets_model", False)
            has_xreg = self._explanatory.get("xreg_model", False)
            if is_ets:
                ets_prefix = "ETSX" if has_xreg else "ETS"
                model_parts.append(f"{ets_prefix}({ets_str})")

            is_arima = self._model_type.get("arima_model", False)
            if is_arima and self._arima:
                ar_orders = self._arima.get("ar_orders", [0]) or [0]
                i_orders = self._arima.get("i_orders", [0]) or [0]
                ma_orders = self._arima.get("ma_orders", [0]) or [0]
                lags = self._lags_model.get("lags", [1]) or [1]
                has_xreg_arima = (
                    self._explanatory.get("xreg_model", False) and not is_ets
                )
                seasonal_have_orders = any(
                    (ar_orders[j] if j < len(ar_orders) else 0) != 0
                    or (i_orders[j] if j < len(i_orders) else 0) != 0
                    or (ma_orders[j] if j < len(ma_orders) else 0) != 0
                    for j, lag in enumerate(lags)
                    if lag > 1
                )
                if all(lag == 1 for lag in lags) or not seasonal_have_orders:
                    prefix = "ARIMAX" if has_xreg_arima else "ARIMA"
                    model_parts.append(
                        f"{prefix}({ar_orders[0]},{i_orders[0]},{ma_orders[0]})"
                    )
                else:
                    prefix = "SARIMAX" if has_xreg_arima else "SARIMA"
                    arima_str = prefix
                    for j, lag in enumerate(lags):
                        p = ar_orders[j] if j < len(ar_orders) else 0
                        d = i_orders[j] if j < len(i_orders) else 0
                        q = ma_orders[j] if j < len(ma_orders) else 0
                        if p == 0 and d == 0 and q == 0:
                            continue
                        arima_str += f"({p},{d},{q})[{lag}]"
                    model_parts.append(arima_str)

            if model_parts:
                self.model = "+".join(model_parts)

                if self._constant and self._constant.get("constant_required", False):
                    i_orders = (self._arima or {}).get("i_orders") or []
                    has_drift = is_ets or any(d != 0 for d in i_orders)
                    self.model += " with " + ("drift" if has_drift else "constant")
            elif has_xreg:
                regressors = self._explanatory.get("regressors", "use")
                self.model = (
                    "Dynamic regression" if regressors == "adapt" else "Regression"
                )
            else:
                # Neither ETS nor ARIMA survives: what is left is the constant
                # on its own. R names this "Constant level" and appends no
                # suffix (utils-adam.R:1672-1682) -- the constant *is* the model,
                # so calling it "ANN with constant" both invents an ETS component
                # that was never estimated and reads as a different model.
                self.model = "Constant level"

        # Occurrence models carry an "i" prefix and a bracketed letter naming
        # the occurrence type, as R's adam_model_name does
        # (R/utils-adam.R:1688-1697).
        self.model = decorate_occurrence_name(
            self.model, self._occurrence, getattr(self, "_om_model", None)
        )

    # =========================================================================
    # Extraction properties — convenience accessors over the fitted state.
    # =========================================================================

    def _check_is_fitted(self):
        """Check if model has been fitted."""
        if not hasattr(self, "_prepared") or self._prepared is None:
            raise ValueError("Model has not been fitted. Call fit() first.")

    # =========================================================================
    # R-Equivalent Properties
    # =========================================================================

    @property
    def states(self) -> NDArray:
        """
        State matrix containing component values over time (R: $states).

        The state matrix stores the evolution of all model components including
        level, trend (if present), seasonal components (if present), and ARIMA
        states (if present). Each column represents a different state component,
        and each row represents a time point.

        Returns
        -------
        NDArray
            2D array of shape (n_states, obs_in_sample + 1). Columns represent
            level, trend (if model has trend), and seasonal components (if model
            has seasonality, one column per lag).

        Raises
        ------
        ValueError
            If the model has not been fitted yet.

        Examples
        --------
        >>> model = ADAM(model="AAA", lags=12)
        >>> model.fit(y)
        >>> states = model.states
        >>> level = states[0, :]  # Level component over time
        """
        self._check_is_fitted()
        return self._prepared["states"]

    @property
    def persistence_vector(self) -> Dict[str, float]:
        """
        The smoothing parameters, estimated or provided (R: $persistence).

        Returns
        -------
        Dict[str, float]
            The elements of the persistence vector under R's names: ``alpha``,
            ``beta`` for the trend, ``gamma`` (``gamma1``, ...) for the
            seasonal components, ``psi`` (``psi1``, ...) for the ARIMA states and
            ``delta1``, ... for the regressors, with the parts the model has.

        Examples
        --------
        >>> model = ADAM(model="AAA", lags=12)
        >>> model.fit(y)
        >>> alpha = model.persistence_vector["alpha"]
        """
        self._check_is_fitted()
        persistence = self._prepared.get("persistence")
        if isinstance(persistence, dict):
            return {name: float(value) for name, value in persistence.items()}
        values = np.ravel(np.asarray(persistence if persistence is not None else []))
        components = self._components

        def numbered(name: str, n: int) -> List[str]:
            return [name] if n == 1 else [f"{name}{i}" for i in range(1, n + 1)]

        names = ["alpha", "beta"][: components["components_number_ets_non_seasonal"]]
        names += numbered("gamma", components["components_number_ets_seasonal"])
        names += numbered("psi", components.get("components_number_arima", 0))
        names += [f"delta{i}" for i in range(1, len(values) - len(names) + 1)]
        return dict(zip(names, values.astype(float).tolist()))

    @property
    def persistence_level_(self) -> Optional[float]:
        """The smoothing parameter of the level, alpha, or None."""
        return self.persistence_vector.get("alpha")

    @property
    def persistence_trend_(self) -> Optional[float]:
        """The smoothing parameter of the trend, beta, or None."""
        return self.persistence_vector.get("beta")

    @property
    def persistence_seasonal_(self) -> List[float]:
        """The smoothing parameters of the seasonal components, gamma."""
        return [v for k, v in self.persistence_vector.items() if k[:5] == "gamma"]

    @property
    def persistence_xreg_(self) -> Optional[List[float]]:
        """The smoothing parameters of the regressors, delta, or None."""
        deltas = [v for k, v in self.persistence_vector.items() if k[:5] == "delta"]
        return deltas or None

    @property
    def phi_(self) -> Optional[float]:
        """
        Damping parameter for trend component (R: $phi).

        The damping parameter (phi) controls how quickly the trend dampens
        toward zero over the forecast horizon. A value of 1.0 means no damping
        (linear trend), while values less than 1.0 cause the trend to
        gradually flatten.

        Returns
        -------
        Optional[float]
            Damping parameter value between 0 and 1, or None if the model
            does not include a damped trend component.

        Raises
        ------
        ValueError
            If the model has not been fitted yet.

        Notes
        -----
        Uses trailing underscore following scikit-learn convention for fitted
        parameters.

        Examples
        --------
        >>> model = ADAM(model="AAdN")  # Damped trend model
        >>> model.fit(y)
        >>> print(f"Damping: {model.phi_:.3f}")
        """
        self._check_is_fitted()
        if self._model_type.get("damped", False):
            return self._prepared.get("phi", 1.0)
        return None

    @property
    def arma_parameters_(self) -> Optional[Dict[str, Dict[str, float]]]:
        """
        The AR and MA parameters, estimated or provided (R: $arma).

        Returns
        -------
        Optional[Dict[str, Dict[str, float]]]
            ``{"ar": {"phi1[1]": ...}, "ma": {"theta1[1]": ...}}`` with the parts
            the model has, or None without ARIMA.
        """
        self._check_is_fitted()
        arima = self._arima or {}
        if not arima.get("arima_model"):
            return None
        lags = self._lags_model.get("lags", [1]) or [1]
        # The provided ones come lag by lag, the AR of the lag and then its MA
        names = []
        for lag, p, q in zip(lags, arima["ar_orders"], arima["ma_orders"]):
            names += [f"phi{k}[{lag}]" for k in range(1, p + 1)]
            names += [f"theta{k}[{lag}]" for k in range(1, q + 1)]
        estimated = dict(zip(self.coef_names, self.coef))
        provided = iter(arima.get("arma_parameters") or [])
        result: Dict[str, Dict[str, float]] = {}
        for name in names:
            kind = "ar" if name.startswith("phi") else "ma"
            value = estimated[name] if arima[f"{kind}_estimate"] else next(provided)
            result.setdefault(kind, {})[name] = float(value)
        return {kind: result[kind] for kind in ("ar", "ma") if kind in result} or None

    @property
    def transition(self) -> NDArray:
        """
        State transition matrix F (R: $transition).

        The transition matrix governs how states evolve from one time period
        to the next in the state-space formulation: v_t = F @ v_{t-1} + g * e_t

        Returns
        -------
        NDArray
            Square matrix of shape (n_states, n_states) defining state
            transitions. Structure depends on model components (ETS, ARIMA).

        Raises
        ------
        ValueError
            If the model has not been fitted yet.

        See Also
        --------
        measurement : Measurement matrix W
        states : State values over time

        Examples
        --------
        >>> model = ADAM(model="AAN")
        >>> model.fit(y)
        >>> F = model.transition
        """
        self._check_is_fitted()
        return self._prepared["mat_f"]

    @property
    def measurement(self) -> NDArray:
        """
        Measurement matrix W (R: $measurement).

        The measurement matrix maps the state vector to the observation
        equation: y_t = W @ v_t + e_t (for additive errors).

        Returns
        -------
        NDArray
            Matrix of shape (obs_in_sample, n_states) that maps states to
            observations. For time-invariant models, all rows are identical.

        Raises
        ------
        ValueError
            If the model has not been fitted yet.

        See Also
        --------
        transition : State transition matrix F
        states : State values over time

        Examples
        --------
        >>> model = ADAM(model="AAN")
        >>> model.fit(y)
        >>> W = model.measurement
        """
        self._check_is_fitted()
        return self._prepared["mat_wt"]

    @property
    def initial_value(self) -> Dict[str, Any]:
        """
        Initial state values used for model fitting (R: $initial).

        Contains the starting values for each state component at time t=0,
        which serve as the foundation for the state evolution.

        Returns
        -------
        Dict[str, Any]
            Dictionary with keys ``level`` (initial level value), ``trend``
            (initial trend value, only if model has trend), and ``seasonal``
            (initial seasonal values as array, only if model has seasonality).

        Raises
        ------
        ValueError
            If the model has not been fitted yet.

        See Also
        --------
        initial_type : Method used for initialization

        Examples
        --------
        >>> model = ADAM(model="AAA", lags=12)
        >>> model.fit(y)
        >>> init_level = model.initial_value['level']
        """
        self._check_is_fitted()
        return self._prepared.get("initial", self._prepared.get("initial_value", {}))

    def _resolve_smoother(self) -> str:
        """The msdecompose smoother to use, resolving "default".

        "default" becomes "ma" for the optimal initialisation and "global"
        otherwise. Called from the creator/estimator/preparator, i.e. after the
        parameters checker has populated ``_initials`` with the resolved
        ``initial_type``; falls back to ``self.initial`` if it has not.
        """
        initials = getattr(self, "_initials", None)
        if isinstance(initials, dict) and initials.get("initial_type") is not None:
            initial_type = initials["initial_type"]
        elif isinstance(self.initial, str):
            initial_type = self.initial
        else:
            initial_type = "provided"
        return resolve_smoother(self.smoother, initial_type)

    @property
    def initial_type(self) -> str:
        """
        Initialization method used for initial states (R: $initialType).

        Returns
        -------
        str
            One of:
            - ``"optimal"``: Initial states optimized during fitting
            - ``"backcasting"``: Initial states estimated via backcasting
            - ``"two-stage"``: Backcast then optimize
            - ``"complete"``: Pure backcasting without optimization
            - ``"provided"``: User-supplied initial values

        Raises
        ------
        ValueError
            If the model has not been fitted yet.

        See Also
        --------
        initial_value : The actual initial state values

        Examples
        --------
        >>> model = ADAM(model="AAN", initial="backcasting")
        >>> model.fit(y)
        >>> print(model.initial_type)
        'backcasting'
        """
        self._check_is_fitted()
        return self._initials.get("initial_type", "optimal")

    @property
    def loss_value(self) -> float:
        """
        Optimized loss/cost function value (R: $lossValue).

        The final value of the loss function after optimization. Lower values
        indicate better fit (for most loss functions).

        Returns
        -------
        float
            The minimized loss function value from the optimization process.

        Raises
        ------
        ValueError
            If the model has not been fitted yet.

        See Also
        --------
        loss : The loss function type used
        loglik : Log-likelihood value

        Examples
        --------
        >>> model = ADAM(model="AAN", loss="MSE")
        >>> model.fit(y)
        >>> print(f"MSE: {model.loss_value:.4f}")
        """
        self._check_is_fitted()
        return self._adam_estimated["CF_value"]

    @property
    def time_elapsed(self) -> float:
        """
        Time taken to fit the model in seconds.

        Returns
        -------
        float
            Elapsed time in seconds from start to end of the fit() call.

        Raises
        ------
        ValueError
            If the model has not been fitted yet.

        Examples
        --------
        >>> model = ADAM(model="ZXZ", lags=12)
        >>> model.fit(y)
        >>> print(f"Fitting took {model.time_elapsed:.2f} seconds")
        """
        self._check_is_fitted()
        return self.time_elapsed_

    @property
    def data(self) -> NDArray:
        """
        In-sample training data (R: $data).

        Alias for ``actuals`` property. Returns the original time series
        data used for model fitting.

        Returns
        -------
        NDArray
            1D array of in-sample observations.

        Examples
        --------
        >>> model = ADAM(model="AAN")
        >>> model.fit(y)
        >>> training_data = model.data
        """
        return self.actuals

    @property
    def holdout_data(self) -> Optional[NDArray]:
        """
        Holdout validation data (R: $holdout).

        If ``holdout=True`` was specified during fitting, returns the portion
        of data withheld for validation. Otherwise returns None.

        Returns
        -------
        Optional[NDArray]
            1D array of holdout observations, or None if no holdout was used.

        Raises
        ------
        ValueError
            If the model has not been fitted yet.

        Examples
        --------
        >>> model = ADAM(model="AAN", holdout=True, h=12)
        >>> model.fit(y)
        >>> if model.holdout_data is not None:
        ...     print(f"Holdout size: {len(model.holdout_data)}")
        """
        self._check_is_fitted()
        if self._general.get("holdout"):
            return np.array(self._observations.get("y_holdout", []))
        return None

    @property
    def b_value(self) -> NDArray:
        """
        Full parameter vector B (R: $B).

        Alias for ``coef`` property. Contains all estimated parameters in a
        single vector, including persistence parameters, initial states,
        ARIMA coefficients, and other model parameters.

        Returns
        -------
        NDArray
            1D array of all model parameters.

        See Also
        --------
        coef : Primary property for parameter vector

        Examples
        --------
        >>> model = ADAM(model="AAN")
        >>> model.fit(y)
        >>> all_params = model.b_value
        """
        return self.coef

    @property
    def scale(self) -> float:
        """Scale of the error distribution (R: ``adam_obj$scale``).

        The parameter of the distribution as written in the ADAM monograph
        (Tables 11.1-11.2): sigma^2 for ``dnorm``, ``dlnorm``, ``dinvgauss`` and
        ``dgamma``, and s for the others (e.g. ``b`` of the Laplace, ``s`` of the
        Generalised Normal). It is the maximum likelihood estimate, divided by
        the sample size; :attr:`sigma` is the de-biased standard deviation of
        the residuals.

        Use :attr:`sigma` for reporting the "error standard deviation"; use
        ``scale`` for re-evaluating the likelihood or other quantities defined
        in terms of the density.
        """
        self._check_is_fitted()
        return float(self._prepared.get("scale", float("nan")))

    @property
    def profile(self) -> Optional[Any]:
        """
        Profile information for seasonal patterns (R: $profile).

        Contains profile data used for forecasting with multiple seasonality.
        The profile captures the seasonal pattern structure.

        Returns
        -------
        Optional[Any]
            Profile table for recent observations, or None if not applicable.

        Raises
        ------
        ValueError
            If the model has not been fitted yet.

        Examples
        --------
        >>> model = ADAM(model="AAA", lags=[24, 168])
        >>> model.fit(y)
        >>> seasonal_profile = model.profile
        """
        self._check_is_fitted()
        return self._prepared.get("profiles_recent_table")

    @property
    def profile_observed(self) -> Optional[Any]:
        """
        The profile of the states at the last observed value (R: $profileObserved).

        The origin of the forecasts after the periods without an observed value at
        the end of the sample; with the corrections of the filter after the missing
        values inside the sample, which the states do not record. It equals
        :attr:`profile` when the sample ends with an observed value.

        Raises
        ------
        ValueError
            If the model has not been fitted yet.
        """
        self._check_is_fitted()
        return self._prepared.get("profile_observed")

    @property
    def n_param(self) -> Any:
        """
        Parameter count information (R: $nParam).

        Provides information about the number of parameters in the model,
        distinguishing between estimated and provided parameters.

        Returns
        -------
        Any
            Parameter count information (structure may vary).

        Raises
        ------
        ValueError
            If the model has not been fitted yet.

        Examples
        --------
        >>> model = ADAM(model="AAA", lags=12)
        >>> model.fit(y)
        >>> print(model.n_param)
        """
        self._check_is_fitted()
        return self._general.get("n_param")

    @property
    def constant_value(self) -> Optional[float]:
        """
        Constant/intercept term value (R: $constant).

        The estimated constant term in the model, if one was included.

        Returns
        -------
        Optional[float]
            Constant term value, or None if no constant was estimated.

        Raises
        ------
        ValueError
            If the model has not been fitted yet.

        Examples
        --------
        >>> model = ADAM(model="AAN", constant=True)
        >>> model.fit(y)
        >>> if model.constant_value is not None:
        ...     print(f"Constant: {model.constant_value:.4f}")
        """
        self._check_is_fitted()
        return self._prepared.get("constant")

    @property
    def distribution_(self) -> str:
        """
        Error distribution used for fitting (R: $distribution).

        The probability distribution assumed for the error term in the model.
        Uses trailing underscore to distinguish from the input parameter and
        follow scikit-learn convention for fitted attributes.

        Returns
        -------
        str
            Distribution name, one of:
            - ``"dnorm"``: Normal distribution (default for additive errors)
            - ``"dgamma"``: Gamma distribution (default for multiplicative)
            - ``"dlaplace"``: Laplace distribution
            - ``"dlnorm"``: Log-Normal distribution
            - ``"dinvgauss"``: Inverse Gaussian distribution
            - ``"ds"``: S distribution
            - ``"dgnorm"``: Generalized Normal distribution

        Raises
        ------
        ValueError
            If the model has not been fitted yet.

        See Also
        --------
        loss_ : Loss function used for estimation

        Examples
        --------
        >>> model = ADAM(model="AAN", distribution="dlaplace")
        >>> model.fit(y)
        >>> print(model.distribution_)
        'dlaplace'
        """
        self._check_is_fitted()
        # A combination spans members with different error types (and hence
        # different default distributions), so it has no single one. R leaves
        # it unresolved -- "default" unless the user named one explicitly.
        if getattr(self, "_is_combined", False):
            # The constructor arguments are moved into _config during fit(), so
            # that is where the unresolved request lives.
            requested = getattr(self, "_config", {}).get("distribution")
            return requested if requested is not None else "default"
        return self._general.get("distribution_new", self._general.get("distribution"))

    @property
    def loss_(self) -> str:
        """
        Loss function used for parameter estimation (R: $loss).

        The objective function minimized during model fitting. Uses trailing
        underscore to distinguish from the input parameter and follow
        scikit-learn convention for fitted attributes.

        Returns
        -------
        str
            Loss function name, one of:
            - ``"likelihood"``: Maximum likelihood (default)
            - ``"MSE"``: Mean Squared Error
            - ``"MAE"``: Mean Absolute Error
            - ``"HAM"``: Half Absolute Moment
            - ``"LASSO"``: L1 regularization
            - ``"RIDGE"``: L2 regularization
            - ``"GTMSE"``: Geometric Trace MSE
            - ``"GPL"``: Generalized Predictive Likelihood

        Raises
        ------
        ValueError
            If the model has not been fitted yet.

        See Also
        --------
        loss_value : The optimized loss function value
        distribution_ : Error distribution used

        Examples
        --------
        >>> model = ADAM(model="AAN", loss="MAE")
        >>> model.fit(y)
        >>> print(model.loss_)
        'MAE'
        """
        self._check_is_fitted()
        return self._general.get("loss")

    # =========================================================================
    # Combined Model Properties
    # =========================================================================

    @property
    def is_combined(self) -> bool:
        """
        Return True if model is a combination of multiple models.

        Combined models are created using "C" in the model string
        (e.g., "CCC", "CCN", "ACA"). The combination uses IC weights to
        combine fitted values and forecasts from all models in the pool.

        Returns
        -------
        bool
            True if the model is a weighted combination of multiple models,
            False otherwise.

        Examples
        --------
        >>> model = ADAM(model="CCC", lags=[1])
        >>> model.fit(y)
        >>> model.is_combined  # True
        """
        return getattr(self, "_is_combined", False)

    @property
    def ic_weights(self) -> Dict[str, float]:
        """
        Return IC weights for combined models (R: $ICw).

        Akaike weights represent the relative likelihood of each model being
        the best model given the data. They are used to combine forecasts from
        multiple models.

        Returns
        -------
        Dict[str, float]
            Dictionary mapping model names to their IC weights. Weights sum to 1.0.

        Raises
        ------
        ValueError
            If the model has not been fitted or was not fitted with combination.

        Examples
        --------
        >>> model = ADAM(model="CCC", lags=[1])
        >>> model.fit(y)
        >>> weights = model.ic_weights
        >>> print(f"ANN weight: {weights.get('ANN', 0):.3f}")
        """
        self._check_is_fitted()
        if not getattr(self, "_is_combined", False):
            raise ValueError("Model was not fitted with combination. Use model='CCC'.")
        return self._ic_weights

    @property
    def models(self) -> List[Dict]:
        """
        Return list of individual models in the combination (R: $models).

        Each entry contains the model name, its IC weight, and the prepared
        model data for forecasting.

        Returns
        -------
        List[Dict]
            List of dictionaries containing:
            - "name": Model name string (e.g., "ANN")
            - "weight": IC weight for this model
            - "prepared": Prepared model data for forecasting

        Raises
        ------
        ValueError
            If the model has not been fitted or was not fitted with combination.

        Examples
        --------
        >>> model = ADAM(model="CCC", lags=[1])
        >>> model.fit(y)
        >>> for m in model.models:
        ...     print(f"{m['name']}: {m['weight']:.3f}")
        """
        self._check_is_fitted()
        if not getattr(self, "_is_combined", False):
            raise ValueError("Model was not fitted with combination. Use model='CCC'.")
        return self._prepared_models

    # =========================================================================
    # Existing Properties
    # =========================================================================

    @property
    def _log_model(self) -> bool:
        """Whether the model works in logarithms, with its values exponentiated: a
        scale model fitted in logs by sm() (R's ``adam_logModel``)."""
        return getattr(self, "model_name_sm_", "").endswith(" in logs")

    @property
    def fitted(self) -> NDArray:
        """
        Return in-sample fitted values.

        For combined models (e.g., model="CCC"), returns IC-weighted combination
        of fitted values from all models in the combination.

        Returns
        -------
        NDArray
            Array of fitted values for the in-sample period.

        Raises
        ------
        ValueError
            If the model has not been fitted yet.

        Examples
        --------
        >>> model = ADAM(model="AAN")
        >>> model.fit(y)
        >>> fitted_values = model.fitted
        """
        self._check_is_fitted()
        if getattr(self, "_is_combined", False):
            return self._combined_fitted
        # A scale model fitted in logs (sm()) has the scale as its fitted values, as R
        if self._log_model:
            return np.exp(self._prepared["y_fitted"])
        return self._prepared["y_fitted"]

    @property
    def actuals(self) -> NDArray:
        """
        Return original in-sample data.

        Returns
        -------
        NDArray
            Array of original observations used for fitting.

        Raises
        ------
        ValueError
            If the model has not been fitted yet.

        Examples
        --------
        >>> model = ADAM(model="AAN")
        >>> model.fit(y)
        >>> original_data = model.actuals
        """
        self._check_is_fitted()
        y = np.array(self._observations["y_in_sample"], dtype=float)
        # The missing observations stay missing, as R's data
        missing = self._observations.get("y_na_values")
        if missing is not None and np.any(missing):
            y[missing] = np.nan
        # A scale model fitted in logs (sm()) has the scale as its data, as R
        if self._log_model:
            y = np.exp(y)
        return y

    @property
    def coef(self) -> NDArray:
        """
        Return estimated coefficients (parameter vector B).

        The parameter vector B contains all optimized parameters in order:
        1. ETS persistence parameters (α, β, γ)
        2. Damping parameter (φ)
        3. Initial states
        4. ARIMA parameters (AR, MA coefficients)
        5. Regression coefficients
        6. Constant term
        7. Distribution parameters

        Returns
        -------
        NDArray
            Parameter vector B with all estimated coefficients.

        Raises
        ------
        ValueError
            If the model has not been fitted yet.

        Examples
        --------
        >>> model = ADAM(model="AAN")
        >>> model.fit(y)
        >>> coefficients = model.coef
        """
        self._check_is_fitted()
        return self._adam_estimated["B"]

    @property
    def coef_names(self) -> list:
        """Parameter names aligned with :attr:`coef` (the B vector).

        Mirrors ``names(coef(object))`` in R — e.g. ``alpha``, ``beta``,
        ``gamma``/``gamma1``, ``phi``, ``level``, ``trend``, ``seasonal_2`` …,
        ARIMA ``phi1``/``theta1``, regressor names, ``constant``. Falls back to
        ``b1, b2, …`` if names are unavailable.
        """
        self._check_is_fitted()
        names = self._adam_estimated.get("B_names")
        if names is None or len(names) != len(self.coef):
            return [f"b{i + 1}" for i in range(len(self.coef))]
        return list(names)

    @property
    def fisher_information_(self) -> Optional[NDArray]:
        """Observed Fisher Information matrix at the estimated parameters.

        Computed only when the model was constructed with ``fi=True`` (mirrors
        R's ``adam(..., FI=TRUE)$FI``); otherwise ``None``. The matrix is the
        negative Hessian of the log-likelihood evaluated at the estimated
        coefficient vector :attr:`coef`, with rows/columns in the same order.

        Returns
        -------
        NDArray or None
            ``len(coef) × len(coef)`` symmetric matrix, or ``None`` if
            ``fi=False``.
        """
        self._check_is_fitted()
        return self._adam_estimated.get("FI")

    @property
    def residuals(self) -> NDArray:
        """
        Return model residuals (errors from fitting).

        For additive error models, residuals are y_t - fitted_t.
        For multiplicative error models, residuals are y_t / fitted_t - 1.
        For combined models, returns residuals computed from the IC-weighted
        combined fitted values: y_t - combined_fitted_t.

        The log-domain and multiplicative-domain distributions are the
        exception: ``dlnorm``, ``dllaplace``, ``dls``, ``dlgnorm``, ``dgamma``
        and ``dinvgauss`` return the *ratio* ``y_t / fitted_t`` rather than an
        error, because that is the quantity their densities are written in.
        Mirrors R's ``residuals.adam`` (R/adam.R:5383-5403): ``abs(1 + e/f)``
        for an additive error and ``1 + e`` for a multiplicative one.

        Returns
        -------
        NDArray
            Array of residuals from the fitted model.

        Raises
        ------
        ValueError
            If the model has not been fitted yet.

        Examples
        --------
        >>> model = ADAM(model="AAN")
        >>> model.fit(y)
        >>> errors = model.residuals
        >>> rmse = np.sqrt(np.mean(errors**2))
        """
        self._check_is_fitted()
        if getattr(self, "_is_combined", False):
            # No residual where the observation is missing
            combined = self._combined_residuals
            missing = ~observed_mask(self._observations)
            if not np.any(missing):
                return combined
            combined = combined.copy().astype(float)
            if isinstance(combined, pd.Series):
                combined.iloc[missing] = np.nan
            else:
                combined[missing] = np.nan
            return combined

        e = self._prepared["residuals"]
        if self.distribution_ in _RATIO_RESIDUAL_DISTRIBUTIONS:
            e = np.asarray(e, dtype=np.float64)
            if self.error_type == "A":
                e = np.abs(1.0 + e / np.asarray(self.fitted, dtype=np.float64))
            else:
                e = 1.0 + e
        # No residual where the observation is missing, as R
        missing = self._observations.get("y_na_values")
        if missing is not None and np.any(missing):
            e = np.array(e, dtype=np.float64)
            e[missing] = np.nan
        return e

    def rstandard(self) -> NDArray:
        """
        Return standardised residuals.

        Residuals are divided by the distribution's scale (:meth:`extract_scale`),
        de-biased in the variance space with ``df = nobs - nparam`` (without the
        scale parameters under likelihood), so ``s_df = s (n/df)^(1/p)`` with
        ``p`` the power of the scale in the variance:

        - **dnorm**: ``e / sqrt(s_df)``, as the scale is σ²
        - **dlaplace**: ``e / s_df``
        - **ds**: ``e / s_df²``
        - **dgnorm**: ``e / s_df``
        - **dlnorm**: ``exp((log(e) + s/2) / sqrt(s_df))``
        - **dinvgauss / dgamma**: ``e / ē``

        The errors are taken at the location the model assumes (zero, and -σ²/2
        for the logarithms of dlnorm), not centred by their mean, as in R.

        For a correctly specified model the result should be approximately
        distributed as the standardised version of the fitted distribution.

        Returns
        -------
        NDArray
            Standardised residuals, length ``nobs``.

        Raises
        ------
        ValueError
            If the model has not been fitted yet.

        See Also
        --------
        rstudent : Leave-one-out studentised residuals.
        outlierdummy : Outlier detection based on standardised residuals.

        Examples
        --------
        >>> model = ADAM(model="AAN")
        >>> model.fit(y)
        >>> std_res = model.rstandard()
        >>> # For a well-specified normal model, std_res ≈ N(0, 1)
        >>> abs(std_res.mean()) < 0.1
        True
        """
        self._check_is_fitted()
        dist = self.distribution_
        if dist in ("dinvgauss", "dgamma"):
            errors = np.asarray(self.residuals, dtype=float)
            return errors / np.mean(errors[self._resids_to_go()])
        # R's rstandard.adam standardises by extractScale(), de-biased in the
        # variance space. extract_scale() is a vector when a scale model is
        # attached, so each residual gets its own scale; a scale model itself
        # returns 1, because its residuals are already standardised.
        scale = scale_debias(
            self.extract_scale(), dist, self._nobs_observed(), self._df_scale
        )
        # sigma for dnorm and dlnorm, s^2 for S, s for the rest
        if dist in ("dnorm", "dlnorm"):
            scale = np.sqrt(scale)
        elif dist == "ds":
            scale = scale**2
        errors = self._rstandard_errors() / scale
        return np.exp(errors) if dist == "dlnorm" else errors

    def rstudent(self) -> NDArray:
        """
        Return studentised (leave-one-out) residuals.

        Each residual is scaled by the distribution-specific scale estimate
        recomputed *without that observation* (leave-one-out). Compared to
        ``rstandard()``, the result is more sensitive to individual outliers
        because no single point inflates the global scale estimate it is
        judged against.

        The leave-one-out sums are computed in O(n) using identities such as
        ``Σ e[-i]² = Σ e² − e[i]²``, avoiding an explicit loop.
        Degrees of freedom: ``df = nobs - nparam - 1``.

        Standardisation by distribution:

        - **dnorm**: ``e[i] / √(Σe[-i]² / df)``
        - **dlaplace**: ``e[i] / (Σ|e[-i]| / df)``
        - **ds**: ``e[i] / (Σ√|e[-i]| / (2 df))²``
        - **dgnorm**: ``e[i] / (Σ|e[-i]|^β · β/df)^(1/β)``
        - **dlnorm**: ``exp(log_e[i] / √(Σlog_e[-i]² / df))``,
          where ``log_e = log(e) + σ²/2``
        - **dinvgauss / dgamma**: ``e[i] / mean(e[-i])``

        The sums run over the observed sizes (the non-zero values with an
        occurrence model), whose errors are taken at the location the model
        assumes, as in :meth:`rstandard`; the others keep their residuals, as in R.

        Returns
        -------
        NDArray
            Studentised residuals, length ``nobs``.

        Raises
        ------
        ValueError
            If the model has not been fitted yet.

        See Also
        --------
        rstandard : Simpler standardised residuals (faster).
        outlierdummy : Outlier detection based on studentised residuals.

        Examples
        --------
        >>> model = ADAM(model="AAN")
        >>> model.fit(y)
        >>> stu_res = model.rstudent()
        >>> # Studentised residuals are slightly more spread than rstandard
        >>> stu_res.std() >= model.rstandard().std()
        True
        """
        self._check_is_fitted()
        dist = self.distribution_
        # The missing values are not observations
        df = self._nobs_observed() - self.nparam - 1
        used = self._resids_to_go()
        rstudentised = np.asarray(self.residuals, dtype=float).copy()
        errors = self._rstandard_errors()[used]

        # The scale of each error, estimated without it
        if dist == "dlaplace":
            scale_loo = (np.sum(np.abs(errors)) - np.abs(errors)) / df
        elif dist == "ds":
            root = np.sqrt(np.abs(errors))
            scale_loo = ((np.sum(root) - root) / (2 * df)) ** 2
        elif dist == "dgnorm":
            beta = self._gnorm_shape() or 2.0
            power = np.abs(errors) ** beta
            scale_loo = ((np.sum(power) - power) * beta / df) ** (1.0 / beta)
        elif dist in ("dinvgauss", "dgamma"):
            scale_loo = (np.sum(errors) - errors) / (len(errors) - 1)
        else:  # dnorm, dlnorm
            scale_loo = np.sqrt((np.sum(errors**2) - errors**2) / df)
        rstudentised[used] = errors / scale_loo
        if dist == "dlnorm":
            rstudentised[used] = np.exp(rstudentised[used])
        return rstudentised

    def _resids_to_go(self) -> NDArray:
        """The observations of the residuals of :meth:`rstandard` and
        :meth:`rstudent` (R's ``adam_residsToGo``): the observed values, the non-zero
        ones with an occurrence model."""
        used = np.isfinite(np.asarray(self.residuals, dtype=float))
        if hasattr(self, "_observations"):
            used &= np.asarray(self._observations["ot_logical"], dtype=bool)
        elif hasattr(self, "_ot"):
            used &= np.asarray(self._ot, dtype=bool)
        return used

    def _rstandard_errors(self) -> NDArray:
        """The errors of :meth:`rstandard` and :meth:`rstudent` before their scale
        (R's ``adam_rstandardErrors``): the one-step ones after the periods without
        an observed size, at the location the model assumes, which is zero, and
        -sigma^2/2 for the logarithms of dlnorm, so that the mean of 1+e is one."""
        errors = self._gap_residuals()
        if self.distribution_ == "dlnorm":
            errors = np.log(errors) + self.extract_scale() / 2
        return errors

    def outlierdummy(
        self,
        level: float = 0.999,
        type: str = "rstandard",  # noqa: A002
    ) -> OutlierDummy:
        """
        Detect outliers and return a matrix of indicator dummy variables.

        Computes standardised residuals (via ``rstandard()`` or ``rstudent()``),
        then derives two-sided quantile bounds ``[q_lo, q_hi]`` for the fitted
        distribution at the given confidence ``level``. Observations whose
        standardised residual falls outside these bounds are labelled outliers.

        The quantile bounds are distribution-specific:

        - **dnorm / dlnorm** (log-space): ``scipy.stats.norm.ppf``
        - **dlaplace**: ``scipy.stats.laplace.ppf``
        - **ds**: ``scipy.stats.gennorm.ppf(..., beta=0.5)``
        - **dgnorm**: ``scipy.stats.gennorm.ppf(..., beta=shape)``
        - **dgamma**: ``scipy.stats.gamma.ppf(..., a=1/σ, scale=σ)``
        - **dinvgauss**: ``scipy.stats.invgauss.ppf`` with df-corrected dispersion

        Parameters
        ----------
        level : float, default 0.999
            Two-sided confidence level for outlier detection.
            0.99 flags observations in the outer 1 % of the distribution.
        type : {"rstandard", "rstudent"}, default "rstandard"
            Which standardised residuals to use. ``"rstudent"`` is more
            sensitive to individual outliers in small samples.

        Returns
        -------
        OutlierDummy
            Dataclass with fields:

            ``outliers`` : ndarray of shape (n, m) or None
                Binary dummy matrix, one column per detected outlier.
                ``None`` when no outliers are found.
            ``id`` : ndarray of int
                0-based indices of outlier observations.
            ``statistic`` : ndarray of shape (2,)
                ``[lower, upper]`` quantile bounds used for detection.
            ``level`` : float
                The confidence level used.
            ``type`` : str
                The residual type used (``"rstandard"`` or ``"rstudent"``).

        Raises
        ------
        ValueError
            If ``type`` is not ``"rstandard"`` or ``"rstudent"``.
        ValueError
            If the model has not been fitted yet.

        See Also
        --------
        rstandard : Standardised residuals.
        rstudent : Studentised residuals.

        Examples
        --------
        >>> model = ADAM(model="AAN")
        >>> model.fit(y)
        >>> od = model.outlierdummy(level=0.99)
        >>> od.id          # 0-based indices of detected outliers
        >>> od.statistic   # [lower, upper] bounds, e.g. [-2.576, 2.576]
        >>> if od.outliers is not None:
        ...     # Refit with outlier dummies as exogenous regressors
        ...     model2 = ADAM(model="AAN")
        ...     model2.fit(y, X=od.outliers)
        """
        self._check_is_fitted()
        if type not in ("rstandard", "rstudent"):
            raise ValueError("type must be 'rstandard' or 'rstudent'")

        errors = self.rstandard() if type == "rstandard" else self.rstudent()
        dist = self.distribution_
        p = np.array([(1 - level) / 2, (1 + level) / 2])

        # The quantiles of the standardised distribution, as R's outlierdummy.adam
        scale = float(np.mean(self.extract_scale()))
        if dist in ("dlaplace", "dllaplace"):
            stat = gb.qlaplace(p, 0, 1)
        elif dist == "dlogis":
            stat = gb.qlogis(p, 0, 1)
        elif dist == "dt":
            stat = scipy_stats.t.ppf(p, self._nobs_observed() - self.nparam)
        elif dist in ("dgnorm", "dlgnorm"):
            stat = gb.qgnorm(p, 0, 1, self._gnorm_shape() or 2.0)
        elif dist in ("ds", "dls"):
            stat = gb.qs(p, 0, 1)
        elif dist == "dinvgauss":
            # The scale is de-biased, taking n-k into account
            stat = gb.qinvgauss(
                p, 1, scale_debias(scale, dist, self._nobs_observed(), self._df_scale)
            )
        elif dist == "dgamma":
            stat = gb.qgamma(p, 1.0 / scale, scale)
        else:
            stat = gb.qnorm(p, 0, 1)
        stat = np.asarray(stat, dtype=float)
        if dist in ("dlnorm", "dllaplace", "dls", "dlgnorm"):
            errors = np.log(errors)

        outlier_ids = np.where((errors > stat[1]) | (errors < stat[0]))[0]
        n_out = len(outlier_ids)

        if n_out > 0:
            dummy_mat = np.zeros((self.nobs, n_out), dtype=float)
            dummy_mat[outlier_ids, np.arange(n_out)] = 1.0
        else:
            dummy_mat = None

        return OutlierDummy(
            outliers=dummy_mat,
            id=outlier_ids,
            statistic=stat,
            level=level,
            type=type,
        )

    @staticmethod
    def _expand_outlier_dummies(D: NDArray) -> NDArray:
        """
        Expand each outlier dummy column into three columns: t, lag 1 and lead 1,
        as R's ``xregExpander(-1:1, gaps="zero")``.

        Used by ``outliers="select"`` to allow the regressor selection
        mechanism to choose which temporal offset carries the outlier effect.

        Parameters
        ----------
        D : NDArray of shape (n, m)
            Binary dummy matrix from ``outlierdummy()``.

        Returns
        -------
        NDArray of shape (n, 3*m)
            Expanded matrix with columns ordered as
            ``[t_1, lag_1, lead_1, t_2, lag_2, lead_2, ...]``.
        """
        return np.column_stack(
            [
                gb.xreg_expander(D[:, [j]], [-1, 0, 1], gaps="zero")
                for j in range(D.shape[1])
            ]
        )

    @property
    def nobs(self) -> int:
        """
        Return number of observations used for fitting.

        Returns
        -------
        int
            Number of in-sample observations.

        Raises
        ------
        ValueError
            If the model has not been fitted yet.

        Examples
        --------
        >>> model = ADAM(model="AAN")
        >>> model.fit(y)
        >>> n = model.nobs
        """
        self._check_is_fitted()
        return len(self._observations["y_in_sample"])

    @property
    def nparam(self) -> float:
        """
        Return number of estimated parameters.

        Mirrors R's ``nparam.smooth`` (R/methods.R:350), which returns the
        total of the estimated row of the parameters table — the distribution
        scale included, and the same value R's ``logLik`` reports as its
        degrees of freedom (R/methods.R:322). For a combination this is the
        IC-weighted average, so the value can be fractional.

        Returns
        -------
        float
            Number of parameters estimated during optimization, scale included.

        Raises
        ------
        ValueError
            If the model has not been fitted yet.

        Examples
        --------
        >>> model = ADAM(model="AAN")
        >>> model.fit(y)
        >>> k = model.nparam
        """
        self._check_is_fitted()
        n_param = getattr(self, "_n_param", None)
        base = (
            n_param.estimated["all"]
            if n_param is not None
            # Occurrence models keep no parameters table; they are Bernoulli, so
            # there is no scale to add (R/om.R: parNum[1,4] stays 0).
            else self._adam_estimated["n_param_estimated"]
        )
        scale_model = getattr(self, "_scale_model", None)
        if scale_model is not None:
            # implant() moves the scale model's parameters into the location
            # model's scale column, so the total gains them and drops the
            # single scale parameter they replace.
            return float(base) - 1.0 + float(scale_model.nparam)
        return base

    @property
    def _df_scale(self) -> float:
        """Degrees of freedom for de-biasing the scale (R: ``adam_dfScale``).

        The observed sizes minus the parameters, without the scale ones
        when they were estimated by likelihood -- the scale model's parameters
        when one is attached, as ``implant()`` puts them in the scale column.
        """
        n_param = float(self.nparam)
        # A scale model (sm()) is scored by the likelihood of its location model, as
        # R's, whose loss is "likelihood"
        likelihood = (self._general or {}).get("loss") == "likelihood"
        if likelihood or getattr(self, "is_scale_", False):
            if self.scale_model is not None:
                n_param -= float(self.scale_model.nparam)
            elif getattr(self, "_n_param", None) is not None:
                n_param -= float(self._n_param.estimated["scale"])
            else:
                n_param -= 1.0
        df = self._nobs_observed() - n_param
        return df if df > 0 else float(self._nobs_observed())

    @property
    def _nobs_nonzero(self) -> int:
        """In-sample observations excluding zeroes (R: ``nobs(object, all=FALSE)``).

        ``actuals.adam`` drops the zero observations for ``all=FALSE``
        (R/adam.R:5368-5380), which is what an occurrence model's scale and
        information criteria are measured over. Equals :attr:`nobs` when the
        sample contains no zeroes.
        """
        y = np.asarray(self._observations["y_in_sample"], dtype=np.float64).ravel()
        # The missing values were filled: they are not observations
        return int(np.count_nonzero(y[observed_mask(self._observations)]))

    def _nobs_observed(self) -> int:
        """The observed sizes, which the scale is divided by (R:
        ``adam_nobsObserved``): the missing values are not, and neither are the
        zeros of an occurrence model, whose sizes are not observed."""
        return int(np.sum(self._observations["ot_logical"]))

    def _gap_variance(self, power: int = 2, drift: bool = False, h: int = 0) -> Any:
        """The variance (or with ``power=1`` the multiplier of the mean) of the
        errors at the observed sizes relative to the one-step one, after the periods
        without an observed size (R's ``adam_gapVarianceModel``): ones unless the
        model is pure additive with the normal distribution, or a pure
        multiplicative ETS with the log-normal one (exactly through the filter of
        ``adam_cpp.filter`` for ADAM ETS, through the drift of the states for the
        conventional one). With ``h>0``, the values of the h steps ahead after the
        sample of the first two, and None for the other models or without such
        periods in the sample. With ``drift=True``, the moments of the drift at the
        observed sizes (``gap_drift()``) of a pure multiplicative ETS with the
        Gamma, the Inverse Gaussian or the conventional log-normal (R's attribute
        "drift"), and None for the other models."""
        from smooth.adam_general.core.utils.var_covar import filter_variances, gap_drift

        ot_logical = np.asarray(self._observations["ot_logical"], dtype=bool)
        ones = np.ones(len(ot_logical))
        # A scale model (sm()) has its own residuals, standardised already
        if getattr(self, "is_scale_", False):
            return None if drift or h > 0 else ones
        model_type = self._model_type
        error_type = model_type["error_type"]
        distribution = self.distribution_
        multiplicative = (
            error_type == "M"
            and model_type["trend_type"] != "A"
            and model_type["season_type"] != "A"
            and model_type["ets_model"]
            and not self._arima.get("arima_model", False)
        )
        trend_type = model_type["trend_type"]
        season_type = model_type["season_type"]
        adam_ets = getattr(self, "ets", None) == "adam"
        additive = (
            error_type == "A"
            and trend_type != "M"
            and season_type != "M"
            and distribution in ("dnorm", "dlaplace", "ds", "dgnorm")
        )
        # The drift of the states of the other pure multiplicative ETS, without the
        # adaptive regressors and without a scale model, whose likelihood takes the
        # errors without it
        drifting = (
            multiplicative
            and (
                distribution in ("dgamma", "dinvgauss")
                or (distribution == "dlnorm" and not adam_ets)
            )
            and not (
                self._explanatory.get("xreg_model", False)
                and self._explanatory.get("regressors") == "adapt"
            )
            and getattr(self, "scale_model", None) is None
        )
        gaussian = additive or (
            multiplicative and distribution == "dlnorm" and adam_ets
        )
        # With h>0, the multipliers of the moments of log(1+e) over the horizon, for
        # the models in logs
        if (
            not (gaussian or drifting)
            or (h > 0 and not (gaussian or (drifting and adam_ets)))
            or (drift and not drifting)
            or ot_logical.all()
        ):
            return None if drift or h > 0 else ones
        # The filter, in logs for the multiplicative models. Its variances and the
        # derivatives of its innovations in the scale do not depend on the data or on
        # the initial states, so no backcasting is needed for them; the conventional
        # ETS needs the moments of its errors at the scale
        vec_g = self._prepared.get("vec_g", self._adam_created["vec_g"])
        scale = self.scale
        noise = (
            gap_drift(vec_g, ot_logical, distribution, False, scale)[2]
            if drifting and not adam_ets
            else None
        )
        arguments = (
            self._adam_cpp,
            self._lags_model["lags_model_all"],
            self._observations.get("head_length", 0),
            self._prepared["mat_wt"],
            self._prepared["mat_f"],
            vec_g,
            self._prepared["mat_vt"],
            ot_logical,
            h,
            multiplicative,
        )
        if gaussian or h > 0:
            return filter_variances(*arguments, power)
        filtered = SimpleNamespace(
            variances=filter_variances(*arguments, 2, noise),
            innovationsScale=filter_variances(*arguments, 1, noise) / 2,
        )
        moments = gap_drift(
            vec_g, ot_logical, distribution, adam_ets, scale, filtered, noise
        )
        if drift:
            return moments[:2]
        if distribution == "dlnorm":
            ones[ot_logical] = (
                1 - 2 * moments[0] / scale if power == 1 else 1 + moments[1] / scale
            )
        return ones

    def _gap_residuals(self) -> NDArray:
        """The residuals as the one-step ones after the periods without an
        observed size (R's ``adam_gapResiduals``): ``e/sqrt(k)`` for the normal
        distribution, and for the log-normal the ratio
        ``exp((log(r) + s a/2)/sqrt(k) - s/2)``, logN(-s/2, s) as the one-step
        error."""
        errors = np.asarray(self.residuals, dtype=float)
        gap = self._gap_variance()
        if self.distribution_ == "dlnorm":
            scale = self.extract_scale()
            return np.exp(
                (np.log(errors) + scale * self._gap_variance(1) / 2) / np.sqrt(gap)
                - scale / 2
            )
        return errors / np.sqrt(gap)

    def _ic_occurrence_terms(self):
        """``(n_param_all, n_param_sizes, obs)`` for AICc/BICc.

        Mirrors ``AICc.smooth``/``BICc.smooth`` (R/methods.R:81-115): an
        occurrence model penalises the *total* parameter count but takes the
        small-sample correction over the demand-sizes parameters alone, since
        the correction is about the sizes model's sample. ``obs`` counts the
        non-zero fitted values.
        """
        n_param_all = float(self.nparam)
        observed = observed_mask(self._observations)
        if getattr(self, "_om_model", None) is None:
            return n_param_all, n_param_all, int(np.sum(observed))
        # A regression has no parameters table: those of its occurrence model
        n_param = getattr(self, "_n_param", None)
        n_occurrence = float(
            self._om_model.nparam
            if n_param is None
            else n_param.estimated.get("occurrence", 0)
        )
        fitted = np.asarray(self.fitted, dtype=np.float64).ravel()
        return (
            n_param_all,
            n_param_all - n_occurrence,
            int(np.count_nonzero(fitted[observed])),
        )

    @property
    def scale_model(self):
        """The implanted scale model, or ``None`` (R: ``object$scale``).

        R stores either a number or a scale model in the same ``$scale`` slot
        and disambiguates with ``is.scale()``. Python keeps :attr:`scale` a
        float and puts the model here, so the two never have to be told apart
        by type.
        """
        return getattr(self, "_scale_model", None)

    @scale_model.setter
    def scale_model(self, value) -> None:
        """Attach a scale model -- R's ``implant()`` (greybox).

        R needs a separate verb because it cannot mutate a fitted object in
        place. Assigning here does the same job: the location model's
        likelihood and parameter count switch to the scale model's, so its
        information criteria account for the time-varying scale.
        """
        if value is None:
            self._scale_model = None
            return
        if not getattr(value, "is_scale_", False):
            raise ValueError(
                "Not a scale model. Build one with sm() before attaching it."
            )
        self._scale_model = value

    def extract_scale(self):
        """The distribution's scale (R: ``extractScale``).

        A vector when a scale model is attached -- the fitted scale at each
        observation, mapped out of the space ``sm()`` fitted it in -- and the
        scalar :attr:`scale` otherwise. A scale model asked for its own scale
        returns 1, as R does: it *is* the scale.
        """
        self._check_is_fitted()
        scale_model = self.scale_model
        if scale_model is None:
            return 1.0 if getattr(self, "is_scale_", False) else self.scale

        # The scale model fits the scale itself: sigma^2 for dnorm, s for dlaplace...
        return np.asarray(scale_model.fitted, dtype=np.float64).ravel()

    def extract_sigma(self):
        """Standard deviation implied by the scale (R: ``extractSigma``).

        Each distribution's scale maps to its standard deviation differently;
        without a scale model this is just :attr:`sigma`.
        """
        self._check_is_fitted()
        if self.scale_model is None:
            return self.sigma

        dist = self.distribution_
        if dist == "dt":
            return 1.0 / np.sqrt(1.0 - 2.0 / self.extract_scale())
        return np.sqrt(
            scale_variance(self.extract_scale(), dist, getattr(self, "other", None))
        )

    def _forecast_scale_model(self, h=None):
        """The scale model's point forecast over ``self.h``, or ``None``.

        The scale model was fitted in the scale's own space, so its mean is the
        quantity R feeds into the interval variance. When ``sm()`` had to fit it
        in logarithms the fitted values were already exponentiated back, so no
        further transformation is needed here.
        """
        scale_model = self.scale_model
        if scale_model is None:
            return None
        horizon = int(h if h is not None else (self.h or 0))
        if horizon <= 0:
            return None
        return np.asarray(scale_model.predict(h=horizon).mean, dtype=np.float64).ravel()

    def sm(self, **kwargs):
        """Fit a scale model for this fit (R: ``sm.adam``).

        A scale model is a second ADAM fitted to a transform of this model's
        residuals, so the error's scale varies over time instead of being a
        single number. It is scored by *this* model's log-likelihood, with the
        scale model's fitted values supplying the distribution's scale at each
        observation -- the state-space counterpart of a GARCH or GAMLSS scale
        equation.

        The fitted scale model is returned, not attached. Assign it to
        :attr:`scale_model` to put it to work: that is R's ``implant()``, which
        Python does not need as a separate function.

        Parameters
        ----------
        model : str, optional
            Scale model specification, ``"YYY"`` by default (select among
            multiplicative ETS), exactly as in R.
        lags, orders, constant, regressors, X
            Passed to :class:`ADAM`. ``lags`` defaults to this model's and
            ``constant`` to ``False``.
        **kwargs
            Any other :class:`ADAM` argument (``initial``, ``ic``, ``bounds``).

        Returns
        -------
        ADAM
            The fitted scale model, with ``is_scale_`` set.

        Raises
        ------
        ValueError
            If this model was not estimated with ``loss="likelihood"``, or if
            its distribution is one ``sm()`` cannot score.

        Notes
        -----
        Only arguments passed explicitly are forwarded, mirroring R, where the
        matched call means ``sm()``'s own defaults never reach ``adam()`` and
        ``adam()``'s apply instead -- so the scale model uses
        ``initial="backcasting"`` unless told otherwise.

        Examples
        --------
        >>> model = ADAM(model="MNN", lags=[1, 12], distribution="dnorm")
        >>> model.fit(y)
        >>> scale_model = model.sm()
        >>> model.scale_model = scale_model      # R's implant()
        >>> forecast = model.predict(h=12, interval="prediction")

        See Also
        --------
        scale_model : Attach a scale model to this fit.
        extract_scale : The fitted scale, per observation.
        extract_sigma : The standard deviation that scale implies.
        """
        from smooth.adam_general.core.sm import sm as _sm

        return _sm(self, **kwargs)

    @property
    def sigma(self) -> float:
        """Empirical residual standard deviation (R: ``sigma(adam_obj)``).

        Mirrors R's ``sigma.adam`` (R/adam.R:4625-4658): df-adjusted sum
        of squared residuals (with a distribution-specific transformation
        for log-domain and multiplicative distributions). For likelihood
        loss the scale parameter is subtracted from ``nparam`` to match
        R's convention.

        For the common case (``dnorm`` / ``dlaplace`` / ``ds`` / ``dgnorm``
        / ``dt`` / ``dlogis``) this is
        ``sqrt(sum(residuals²) / (nobs − nparam + 1))`` when loss is
        likelihood, or ``sqrt(sum(residuals²) / (nobs − nparam))``
        otherwise.

        Use :attr:`scale` if you want the model's internal optimisation
        scale (R: ``adam_obj$scale``) — they coincide only for ``dnorm``
        but differ for non-normal distributions where the optimisation
        scale parameterises the density and the empirical residual std
        is a separate scalar.
        """
        self._check_is_fitted()

        residuals = np.asarray(self.residuals, dtype=float)
        # Each error as the one-step one, after the periods without an observed size
        if not getattr(self, "_is_combined", False):
            residuals = self._gap_residuals()
        residuals = residuals[np.isfinite(residuals)]
        # R's ``sigma.adam`` (R/adam.R:4687) divides by the non-zero sample minus
        # the parameters, without the scale ones under likelihood loss.
        df = self._df_scale

        distribution = (
            (
                self._general.get("distribution_new")
                or self._general.get("distribution", "dnorm")
            )
            if self._general
            else "dnorm"
        )

        # ``residuals`` already carries what R's residuals.adam returns -- the
        # ratio y/fitted for the log- and multiplicative-domain distributions --
        # so these mirror sigma.adam (R/adam.R:4642-4662) term for term rather
        # than reconstructing the ratio here. Complex arithmetic keeps
        # log(non-positive) finite, the same pattern as ``adam_scaler``.
        def _complex_log_abs(x):
            return np.abs(np.log(np.asarray(x, dtype=np.complex128)))

        if distribution in ("dlnorm", "dllaplace", "dls"):
            ss = float(np.sum(_complex_log_abs(residuals) ** 2))
        elif distribution == "dlgnorm":
            opt_scale = float(self._prepared.get("scale", 0.0))
            ss = float(np.sum(_complex_log_abs(residuals - opt_scale**2 / 2.0) ** 2))
        elif distribution in ("dinvgauss", "dgamma"):
            ss = float(np.sum((residuals - 1.0) ** 2))
        else:
            # dnorm, dlaplace, ds, dgnorm, dt, dlogis — plain
            # sum of squared residuals.
            ss = float(np.sum(residuals**2))

        return float(np.sqrt(ss / df))

    def _combined_has_no_likelihood(self, what: str) -> bool:
        """Warn and report ``nan`` for a quantity a combination does not have.

        R returns NULL from ``logLik()`` on a combined model (with a hint that
        combinations have no single likelihood), which makes AIC/AICc/BIC/BICc
        come back empty. Reporting one member's value instead would make a
        combination look directly comparable to a single model.
        """
        if not getattr(self, "_is_combined", False):
            return False
        warnings.warn(
            f"The {what} of this model is unavailable. Hint: did you use combinations?",
            UserWarning,
            stacklevel=3,
        )
        return True

    @property
    def loglik(self) -> float:
        """
        Return log-likelihood of the fitted model.

        Returns
        -------
        float
            Log-likelihood value.

        Raises
        ------
        ValueError
            If the model has not been fitted yet.

        Examples
        --------
        >>> model = ADAM(model="AAN")
        >>> model.fit(y)
        >>> ll = model.loglik
        """
        self._check_is_fitted()
        if self._combined_has_no_likelihood("likelihood"):
            return float("nan")
        scale_model = getattr(self, "_scale_model", None)
        if scale_model is not None:
            # R's implant() replaces the location model's likelihood with the
            # scale model's: the scale is no longer a single parameter.
            return float(scale_model.loglik_sm_)
        return self._adam_estimated["log_lik_adam_value"]["value"]

    def point_lik(self, log: bool = True) -> NDArray:
        """Per-observation log-likelihood of the fitted model.

        Mirrors R's ``pointLik.adam`` (R/adam.R:7298): the log-density of each
        in-sample observation under the fitted distribution and scale, so
        ``sum(point_lik())`` equals :attr:`loglik`. For an occurrence
        (intermittent) model the demand-size density is combined with the
        occurrence Bernoulli contribution, and the zero observations, whose
        sizes are not observed, have only the latter, as R. With ``log=False``
        the densities themselves are returned.
        """
        from smooth.adam_general.core.utils.utils import (
            calculate_likelihood,
            gap_log_density,
        )

        self._check_is_fitted()
        # With a scale model, the likelihood is that of the scale model (R's sm())
        if self.scale_model is not None:
            return self.scale_model.point_lik(log=log)
        if getattr(self, "is_scale_", False):
            from smooth.adam_general.core.sm import _log_density

            # The location model's values given the scale, as R's pointLik.sm.adam
            location: Any = getattr(self, "location_")
            y = np.asarray(location.actuals, dtype=float).ravel()
            mu = np.asarray(location.fitted, dtype=float).ravel()
            scale_values = np.asarray(self.fitted, dtype=float).ravel()
            other_dict = getattr(location, "other", None)
            other = (
                other_dict.get("shape", other_dict.get("alpha"))
                if isinstance(other_dict, dict)
                else None
            )
            observed = ~np.isnan(y)
            occurrence = location._occurrence
            demand = observed & ((y != 0) | (not occurrence.get("occurrence_model")))
            zero = observed & ~demand
            if occurrence.get("occurrence_model"):
                # The sizes: the fitted values are multiplied by the probabilities
                mu = mu / np.asarray(occurrence["p_fitted"], dtype=float).ravel()
            values = np.zeros(len(y))
            values[demand] = _log_density(
                self.distribution_,
                location.error_type,
                y[demand],
                mu[demand],
                scale_values[demand],
                other,
            )
            if occurrence.get("occurrence_model"):
                # The zeros have only the likelihood of the occurrence
                p_fitted = np.asarray(occurrence["p_fitted"], dtype=float).ravel()
                values[demand] += np.log(p_fitted[demand])
                values[zero] += np.log(1 - p_fitted[zero])
            return values if log else np.exp(values)
        y = np.asarray(self.actuals, dtype=float).ravel()
        obs = len(y)
        distribution = self._general.get(
            "distribution_new", self._general.get("distribution", "dnorm")
        )
        e_type = self.error_type
        scale = self.scale
        other = None
        if isinstance(getattr(self, "other", None), dict):
            other = self.other.get(
                "shape", self.other.get("nu", self.other.get("alpha"))
            )

        # The missing observations are not in the likelihood: their values stay zero
        observed = ~np.isnan(y)
        # The probabilities of an occurrence model, or the provided occurrence or
        # probabilities, as R
        p_fitted = self._occurrence.get("p_fitted")
        occurrence_model = p_fitted is not None
        if occurrence_model:
            p_fitted = np.asarray(p_fitted, dtype=float).ravel()
            # The probability is zero at the missing observations and at the provided
            # zeros, which stay NaN
            y_fitted = np.full(obs, np.nan)
            with np.errstate(divide="ignore", invalid="ignore"):
                y_fitted[observed] = (
                    np.asarray(self.fitted, dtype=float).ravel()[observed]
                    / p_fitted[observed]
                )
            ot_logical = observed & (y != 0)
        else:
            y_fitted = np.asarray(self.fitted, dtype=float).ravel()
            ot_logical = observed

        lik_values = np.zeros(obs, dtype=float)
        # calculate_likelihood reshapes y to a column, so y_fitted must be a
        # column too (otherwise the density broadcasts to an n x n matrix).
        lik_values[ot_logical] = np.asarray(
            calculate_likelihood(
                distribution,
                e_type,
                y[ot_logical],
                y_fitted[ot_logical].reshape(-1, 1),
                scale,
                other,
                # The mean and the variance after the periods without an observed size
                self._gap_variance(1)[ot_logical].reshape(-1, 1),
                self._gap_variance()[ot_logical].reshape(-1, 1),
            ),
            dtype=float,
        ).ravel()
        # The Gamma and the Inverse Gaussian mixed over the drift after those periods
        drift = self._gap_variance(drift=True)
        if drift is not None and distribution != "dlnorm":
            lik_values[ot_logical] = gap_log_density(
                y[ot_logical], y_fitted[ot_logical], scale, distribution, *drift
            )

        if occurrence_model:
            # The zeros have only the occurrence-model Bernoulli contribution:
            # their sizes are not observed (mirrors R)
            # The fitted occurrence model (the occurrence entry holds its name
            # when ADAM fitted it)
            om_model = getattr(self, "_om_model", None)
            if om_model is None:
                om_model = self._occurrence.get("oes_model") or self._occurrence.get(
                    "occurrence"
                )
            if hasattr(om_model, "point_lik"):
                occurrence_lik = np.asarray(om_model.point_lik(), dtype=float).ravel()
            else:
                with np.errstate(divide="ignore"):
                    occurrence_lik = np.where(
                        ot_logical, _log_r(p_fitted), _log_r(1 - p_fitted)
                    )
            lik_values[observed] = lik_values[observed] + occurrence_lik[observed]

        if not log:
            lik_values = np.exp(lik_values)
        return lik_values

    @property
    def aic(self) -> float:
        """
        Return Akaike Information Criterion.

        Returns
        -------
        float
            AIC value.

        Raises
        ------
        ValueError
            If the model has not been fitted yet.

        Examples
        --------
        >>> model = ADAM(model="AAN")
        >>> model.fit(y)
        >>> aic_val = model.aic
        """
        self._check_is_fitted()
        from smooth.adam_general.core.utils.ic import AIC

        if self._combined_has_no_likelihood("AIC"):
            return float("nan")
        log_lik = self._adam_estimated["log_lik_adam_value"]
        return AIC(log_lik["value"], log_lik["nobs"], self._ic_occurrence_terms()[0])

    @property
    def aicc(self) -> float:
        """
        Return corrected Akaike Information Criterion.

        Returns
        -------
        float
            AICc value.

        Raises
        ------
        ValueError
            If the model has not been fitted yet.

        Examples
        --------
        >>> model = ADAM(model="AAN")
        >>> model.fit(y)
        >>> aicc_val = model.aicc
        """
        self._check_is_fitted()
        from smooth.adam_general.core.utils.ic import AICc

        if self._combined_has_no_likelihood("AICc"):
            return float("nan")
        n_all, n_sizes, obs = self._ic_occurrence_terms()
        if n_all == n_sizes:
            return AICc(self.loglik, obs, n_all)
        return (
            2.0 * n_all
            - 2.0 * self.loglik
            + 2.0 * n_sizes * (n_sizes + 1.0) / (obs - n_sizes - 1.0)
        )

    @property
    def bic(self) -> float:
        """
        Return Bayesian Information Criterion.

        Returns
        -------
        float
            BIC value.

        Raises
        ------
        ValueError
            If the model has not been fitted yet.

        Examples
        --------
        >>> model = ADAM(model="AAN")
        >>> model.fit(y)
        >>> bic_val = model.bic
        """
        self._check_is_fitted()
        from smooth.adam_general.core.utils.ic import BIC

        if self._combined_has_no_likelihood("BIC"):
            return float("nan")
        log_lik = self._adam_estimated["log_lik_adam_value"]
        return BIC(log_lik["value"], log_lik["nobs"], self._ic_occurrence_terms()[0])

    @property
    def bicc(self) -> float:
        """
        Return corrected Bayesian Information Criterion.

        Returns
        -------
        float
            BICc value.

        Raises
        ------
        ValueError
            If the model has not been fitted yet.

        Examples
        --------
        >>> model = ADAM(model="AAN")
        >>> model.fit(y)
        >>> bicc_val = model.bicc
        """
        self._check_is_fitted()
        from smooth.adam_general.core.utils.ic import BICc

        if self._combined_has_no_likelihood("BICc"):
            return float("nan")
        n_all, n_sizes, obs = self._ic_occurrence_terms()
        if n_all == n_sizes:
            return BICc(self.loglik, obs, n_all)
        return -2.0 * self.loglik + (
            n_sizes * np.log(obs) * obs / (obs - n_sizes - 1.0)
        )

    @property
    def error_type(self) -> str:
        """
        Return error type: 'A' (additive) or 'M' (multiplicative).

        Returns
        -------
        str
            'A' for additive errors, 'M' for multiplicative errors.

        Raises
        ------
        ValueError
            If the model has not been fitted yet.

        Examples
        --------
        >>> model = ADAM(model="AAN")
        >>> model.fit(y)
        >>> err_type = model.error_type  # Returns 'A'
        """
        self._check_is_fitted()
        return self._model_type["error_type"]

    @property
    def model_type(self) -> str:
        """
        Return ETS model type code (e.g., 'AAN', 'AAA', 'MAdM').

        Returns just the three/four-letter ETS code, not the full model name.
        For the full model name including ARIMA orders and X indicator,
        use ``model_name``.

        Returns
        -------
        str
            ETS model code where:
            - First letter: Error type (A/M)
            - Second letter: Trend type (N/A/Ad/M/Md)
            - Third letter: Seasonal type (N/A/M)

        Raises
        ------
        ValueError
            If the model has not been fitted yet.

        Examples
        --------
        >>> model = ADAM(model="ZZZ")  # Auto-selection
        >>> model.fit(y)
        >>> selected_type = model.model_type  # e.g., 'AAN'
        """
        self._check_is_fitted()
        # As R's modelType(): the ETS part of the name of the fitted model
        if not self._model_type.get("ets_model", False):
            return "NNN"
        return self.model_name.split("(", 1)[1].split(")", 1)[0]

    @property
    def orders(self) -> Dict[str, List[int]]:
        """
        Return ARIMA orders as dict with 'ar', 'i', 'ma' keys.

        Returns
        -------
        Dict[str, List[int]]
            Dictionary with keys 'ar', 'i', 'ma' containing lists of orders
            for each lag. For pure ETS models, returns [0] for each.

        Raises
        ------
        ValueError
            If the model has not been fitted yet.

        Examples
        --------
        >>> model = ADAM(model="NNN", ar_order=1, i_order=1, ma_order=1)
        >>> model.fit(y)
        >>> arima_orders = model.orders
        >>> print(arima_orders)  # {'ar': [1], 'i': [1], 'ma': [1]}
        """
        self._check_is_fitted()
        ar = self._arima.get("ar_orders")
        i = self._arima.get("i_orders")
        ma = self._arima.get("ma_orders")
        return {
            "ar": ar if ar is not None else [0],
            "i": i if i is not None else [0],
            "ma": ma if ma is not None else [0],
        }

    @property
    def model_name(self) -> str:
        """
        Return full model name string (R: modelName()).

        Returns the complete model specification including ETS type,
        ARIMA orders, and X indicator for regressors.

        Returns
        -------
        str
            Full model name, e.g., 'ETS(AAN)', 'ETS(AAA)+ARIMA(1,1,1)',
            or 'ETSX(MAN)' when regressors are included.

        Raises
        ------
        ValueError
            If the model has not been fitted yet.

        Examples
        --------
        >>> model = ADAM(model="AAN")
        >>> model.fit(y)
        >>> name = model.model_name  # 'ETS(AAN)'
        """
        self._check_is_fitted()
        return self.model if isinstance(self.model, str) else str(self.model)

    @property
    def lags_used(self) -> List[int]:
        """
        Return the vector of lags used in the model.

        Returns
        -------
        List[int]
            List of lag values (seasonal periods) used in the model.
            For example, [1, 12] for monthly data with annual seasonality.

        Raises
        ------
        ValueError
            If the model has not been fitted yet.

        Examples
        --------
        >>> model = ADAM(model="AAA", lags=[1, 12])
        >>> model.fit(y)
        >>> model.lags_used  # [1, 12]
        """
        self._check_is_fitted()
        return list(self._lags_model.get("lags", [1]))

    @property
    def ICs(self) -> Union[float, Dict[Any, float]]:  # noqa: N802
        """The information criteria (R: $ICs): of the models in the pool with a
        selection or a combination, by name, and of the model otherwise. The
        subclasses that select by their own criteria (``OM``, ``SMA``) set them."""
        self._check_is_fitted()
        if getattr(self, "_ICs", None) is not None:
            return self._ICs
        selected = getattr(self, "_adam_selected", None) or {}
        if isinstance(selected.get("ic_selection"), dict):
            return {k: float(v) for k, v in selected["ic_selection"].items()}
        return float(self._ic_selection)

    @ICs.setter
    def ICs(self, value: Union[float, Dict[Any, float]]) -> None:  # noqa: N802
        self._ICs = value

    @property
    def om_model(self):
        """Fitted occurrence model (OM / OMG / AutoOM), or None."""
        self._check_is_fitted()
        return getattr(self, "_om_model", None)

    def rmultistep(self, h: int = 10) -> pd.DataFrame:
        """Return the (T-h+1) × h matrix of rolling in-sample multistep forecast errors.

        For each origin ``t``, computes the ``h``-step-ahead forecast and the
        corresponding errors against the realised observations. Must be called
        after fit().

        Parameters
        ----------
        h : int
            Forecast horizon (number of steps ahead). Default 10.

        Returns
        -------
        pd.DataFrame
            Shape (T-h+1, h) where T is obs_in_sample.
        """
        from smooth.adam_general.core.forecaster._helpers import (
            _compute_multistep_errors,
        )

        self._check_is_fitted()
        gen = {**self._general, "h": h}
        mat_wt = np.asfortranarray(self._prepared["measurement"], dtype=np.float64)
        mat_f = np.asfortranarray(self._prepared["transition"], dtype=np.float64)
        errors = _compute_multistep_errors(
            self._adam_cpp,
            self._prepared,
            self._observations,
            self._lags_model,
            gen,
            mat_wt,
            mat_f,
        )
        return pd.DataFrame(errors, columns=[f"h={i + 1}" for i in range(h)])

    def predict(
        self,
        h: int,
        X: Optional[NDArray] = None,
        interval: Literal[
            "none",
            "prediction",
            "simulated",
            "approximate",
            "semiparametric",
            "nonparametric",
            "empirical",
            "confidence",
            "complete",
        ] = "none",
        level: Optional[Union[float, List[float]]] = 0.95,
        side: Literal["both", "upper", "lower"] = "both",
        cumulative: bool = False,
        nsim: int = 10000,
        occurrence: Optional[NDArray] = None,
        scenarios: bool = False,
        seed: Optional[int] = None,
        point: Literal["skeleton", "mean", "median"] = "skeleton",
    ) -> ForecastResult:
        """
        Generate forecasts using the fitted ADAM model.

        Parameters
        ----------
        h : int
            Forecast horizon (number of steps to forecast).
        X : Optional[NDArray], default=None
            Exogenous variables for the forecast period. With fewer rows than
            ``h``, the last values are repeated, and with more, the last ``h``
            rows are taken, with a warning, as R.
        interval : str, default="none"
            Type of prediction interval to construct:

            - ``"none"``: No intervals, point forecasts only.
            - ``"prediction"``: Automatically selects ``"simulated"`` or
              ``"approximate"`` depending on the model type.
            - ``"simulated"``: Simulation-based intervals (Monte Carlo).
            - ``"approximate"``: Analytical (parametric) intervals.
            - ``"semiparametric"``: From the multiple steps ahead forecast
              errors (see :meth:`rmultistep`) and the assumed distribution of
              the error term.
            - ``"nonparametric"``: Taylor & Bunn (1999), quantile regressions
              of the multiple steps ahead forecast errors.
            - ``"empirical"``: Empirical quantiles of the multiple steps ahead
              forecast errors.
            - ``"confidence"``: Confidence interval of the point forecast, from
              the uncertainty of the parameters (via :meth:`reforecast`).
            - ``"complete"``: Prediction interval with the uncertainty of the
              parameters (via :meth:`reforecast`).
        level : float or list of float, default=0.95
            Confidence level(s) for prediction intervals. Accepts a single
            value (e.g. ``0.95``) or a list for multiple simultaneous levels
            (e.g. ``[0.9, 0.95, 0.99]``). Values above 1 are treated as
            percentages and divided by 100.

            Each level produces a pair of ``lower_X`` / ``upper_X`` columns
            in the output, where X is the corresponding quantile. For example,
            ``level=0.95`` with ``side="both"`` yields columns
            ``"lower_0.025"`` and ``"upper_0.975"``.
        side : str, default="both"
            Which side(s) of the intervals to compute:

            - ``"both"``: Both lower and upper bounds (default).
            - ``"upper"``: Upper bound only. Column named ``"upper_<level>"``.
            - ``"lower"``: Lower bound only. Column named ``"lower_<1-level>"``.
        cumulative : bool, default=False
            If True, return cumulative (summed) forecasts over the horizon.
        nsim : int, default=10000
            Number of simulations for simulation-based intervals.
        occurrence : Optional[NDArray], default=None
            External occurrence probabilities for the forecast period.
            Overrides the fitted model's occurrence for forecasting.
        scenarios : bool, default=False
            If True and ``interval="simulated"``, store the raw simulation
            matrix in ``self._general["_scenarios_matrix"]``.
        seed : int, optional
            Seed of the Monte-Carlo paths: those of :meth:`reforecast` when
            ``interval`` is ``"complete"`` or ``"confidence"``, of the simulated
            intervals and of the simulated mean or median, which are then
            reproducible.
        point : {"skeleton", "mean", "median"}, default="skeleton"
            What the point forecast is (R's ``point``). ``"skeleton"`` is the model
            run forward with all the future errors at their neutral values (zero
            for the additive and one for the multiplicative ones), the "point
            forecast" of Hyndman et al. (2008): the conditional mean of the additive
            models and of those with a multiplicative error and additive
            components, close to it otherwise; with an occurrence model it is
            multiplied by the probability of occurrence. ``"mean"`` is the
            conditional mean: the skeleton where they coincide, the mean of
            ``nsim`` simulated paths otherwise. ``"median"`` is the 50% quantile of
            the method of the interval (of ``"prediction"`` when
            ``interval="none"``), from simulated paths for the occurrence models.
            The fitted values do not change.

        Returns
        -------
        ForecastResult
            Structured result with ``.mean`` (pd.Series), ``.lower`` and
            ``.upper`` (pd.DataFrame or None), ``.level``, ``.side``, and
            ``.interval`` attributes.  Use ``.to_dataframe()`` for a flat
            pd.DataFrame.

        Raises
        ------
        ValueError
            If the model has not been fitted yet or ``h`` is not set.
        """
        # Set forecast horizon
        if h is not None:
            self.h = h
            self._general["h"] = self.h
        else:
            if self._general["h"] is None:
                raise ValueError("Forecast horizon is not set.")

        if point not in ("skeleton", "mean", "median"):
            raise ValueError(
                f'point should be "skeleton", "mean" or "median", not {point!r}.'
            )
        self._general["interval"] = interval
        self._general["nsim"] = nsim
        self._general["cumulative"] = cumulative
        # A scale model fitted in logs (sm()) has its forecasts exponentiated, and
        # sums its paths in the space of the data for the cumulative ones, as R
        log_model = self._log_model
        self._general["_log_model"] = log_model
        self._general["scenarios"] = scenarios
        self._general["point"] = point
        self._general["seed"] = seed

        # A pure regression is a greybox ALM, forecasted by ALM.predict()
        # (R: forecast.alm())
        if getattr(self, "_alm_model", None) is not None:
            return self._predict_regression(X, interval, level, side)

        # ``interval="complete"`` / ``"confidence"`` delegate to
        # :meth:`reforecast` — they need per-parameter-draw refitting of
        # the in-sample data, which the existing forecaster path doesn't
        # do. R's ``forecast.adam`` defaults ``nsim=100`` for both modes;
        # honour that whenever the caller hasn't overridden the
        # ``predict`` default of 10000.
        if interval in ("complete", "confidence"):
            reforecast_nsim = 100 if nsim == 10000 else int(nsim)
            sub_interval: Literal["prediction", "confidence"] = (
                "prediction" if interval == "complete" else "confidence"
            )
            reforecast_result = self.reforecast(
                h=h,
                X=X,
                occurrence=occurrence,
                interval=sub_interval,
                level=level if level is not None else 0.95,
                side=side,
                cumulative=cumulative,
                nsim=reforecast_nsim,
                seed=seed,
                point=point,
            )
            return reforecast_result.to_forecast_result()

        # Store new_xreg for forecast period (used in _generate_point_forecasts)
        new_xreg = None
        if X is not None:
            new_xreg = np.asarray(X)
            if new_xreg.dtype.names is not None:
                new_xreg = np.column_stack(
                    [new_xreg[f].astype(float) for f in new_xreg.dtype.names]
                )
            else:
                new_xreg = new_xreg.astype(float)
            if new_xreg.ndim == 1:
                new_xreg = new_xreg.reshape(-1, 1)
            # Zeros for the dummies of the outliers missing from X, as in R
            names = list(self._explanatory.get("xreg_names") or [])
            # The ones of the intercept of a dynamic regression, as R's model matrix
            if names[:1] == ["X.Intercept."] and new_xreg.shape[1] == len(names) - 1:
                new_xreg = np.column_stack([np.ones(len(new_xreg)), new_xreg])
            others = [i for i, n in enumerate(names) if not OUTLIER_NAMES.match(n)]
            if len(others) < len(names) and new_xreg.shape[1] == len(others):
                full = np.zeros((new_xreg.shape[0], len(names)))
                full[:, others] = new_xreg
                new_xreg = full
        elif self._explanatory.get("xreg_model"):
            # The latest values beyond the holdout, with a warning, as R
            names = list(self._explanatory.get("xreg_names") or [])
            known = (
                len(self._explanatory["xreg_data"])
                - self._observations["obs_in_sample"]
            )
            if known < h and any(not OUTLIER_NAMES.match(n) for n in names):
                warnings.warn(
                    "X is not provided. Using last h in-sample observations instead.",
                    stacklevel=2,
                )
        self._set_new_xreg(new_xreg)

        # Validate prediction inputs and prepare data for forecasting. A scale model
        # (sm()) keeps its standardised residuals, which the preparation replaces
        self._validate_prediction_inputs()
        residuals = (
            self._prepared["residuals"] if getattr(self, "is_scale_", False) else None
        )
        self._prepare_prediction_data()

        # Pre-compute p_forecast so forecaster can use it for both point forecasts
        # and interval adjustment (R: forecast.adam lines 6134-6172, 6204-6210).
        p_forecast_arr = None
        om_model = getattr(self, "_om_model", None)
        # The provided occurrence of the horizon is expected: without it, the last
        # value available, as R
        provided = self._occurrence.get("occurrence")
        if occurrence is None and isinstance(provided, str) and provided == "provided":
            occurrence = self._occurrence.get("p_forecast")
            if occurrence is None or len(occurrence) < h:
                warnings.warn(
                    "The occurrence of the horizon is not provided. "
                    "Using the last value available.",
                    stacklevel=2,
                )
                if occurrence is None:
                    occurrence = self._occurrence["p_fitted"][-1:]
            occurrence = np.r_[occurrence, np.repeat(occurrence[-1], h)][:h]
        if occurrence is not None:
            p_forecast_arr = np.ravel(np.asarray(occurrence, dtype=float))
        elif om_model is not None:
            occ_fc = om_model.predict(h=h, X=X)
            p_forecast_arr = np.asarray(occ_fc.mean.values, dtype=float)
            # Store in occurrence_dict so _process_occurrence_forecast can use it
            self._occurrence["p_forecast"] = p_forecast_arr

        # Execute the prediction (forecaster handles p scaling + interval adjustment).
        # The probabilities provided for the horizon replace those of the occurrence
        # model in this forecast only, as R's occurrence
        occurrence_type = self._occurrence["occurrence"]
        if occurrence is not None:
            self._occurrence["occurrence"] = p_forecast_arr
        try:
            predictions = self._execute_prediction(
                interval=interval,
                level=level,
                side=side,
            )
        finally:
            self._occurrence["occurrence"] = occurrence_type
            if residuals is not None:
                self._prepared["residuals"] = residuals
        # A scale model fitted in logs (sm()) forecasts the scale, as R's forecast.adam;
        # the cumulative values are already in the space of the data
        if log_model and not cumulative:
            predictions.mean = np.exp(predictions.mean)
            if predictions.lower is not None:
                predictions.lower = np.exp(predictions.lower)
            if predictions.upper is not None:
                predictions.upper = np.exp(predictions.upper)

        # Post-interval NaN patch: when an occurrence forecast is present
        # and the upper bound came back as NaN (sparse occurrence at long
        # horizons), substitute mean / p so the band stays usable.
        if p_forecast_arr is not None:
            if predictions.upper is not None:
                upper_vals = predictions.upper.values
                mask = np.isnan(upper_vals)
                if np.any(mask):
                    fill = (predictions.mean.values / p_forecast_arr).reshape(-1, 1)
                    predictions.upper = pd.DataFrame(
                        np.where(mask, fill, upper_vals),
                        index=predictions.upper.index,
                        columns=predictions.upper.columns,
                    )
            if predictions.lower is not None:
                lower_vals = predictions.lower.values
                if np.any(np.isnan(lower_vals)):
                    predictions.lower = pd.DataFrame(
                        np.where(np.isnan(lower_vals), 0.0, lower_vals),
                        index=predictions.lower.index,
                        columns=predictions.lower.columns,
                    )

        # Recompute accuracy measures against holdout if available
        if self._general.get("holdout", False):
            y_holdout = self._observations.get("y_holdout")
            y_in_sample = self._observations.get("y_in_sample")
            if y_holdout is not None and len(y_holdout) > 0:
                from smooth.adam_general.core.utils.printing import (
                    _compute_forecast_errors,
                )

                fc_values = np.asarray(predictions.mean, dtype=float).ravel()
                y_holdout_arr = np.asarray(y_holdout, dtype=float).ravel()
                n = min(len(fc_values), len(y_holdout_arr))
                # ``lags`` can be empty (e.g. non-seasonal SMA); fall back to 1
                period = (
                    max(self._lags_model.get("lags") or [1]) if self._lags_model else 1
                )
                self.accuracy = _compute_forecast_errors(
                    y_holdout_arr[:n],
                    fc_values[:n],
                    np.asarray(y_in_sample, dtype=float),
                    period,
                    self._observations.get("y_na_values"),
                )

        predictions._model = self
        return predictions

    def predict_intervals(
        self,
        h: int,
        X: Optional[NDArray] = None,
        levels: List[float] = [0.8, 0.95],
        side: Literal["both", "upper", "lower"] = "both",
        nsim: int = 10000,
    ):
        """
        Generate prediction intervals using the fitted ADAM model.

        Convenience wrapper around ``predict()`` that defaults to
        ``interval="prediction"`` and accepts multiple confidence levels.

        Parameters
        ----------
        h : int
            Forecast horizon (number of steps to forecast).
        X : Optional[NDArray], default=None
            Exogenous variables for the forecast period.
        levels : List[float], default=[0.8, 0.95]
            Confidence levels for prediction intervals. Each level produces
            a pair of lower/upper columns in the output DataFrame. For
            example, ``levels=[0.8, 0.95]`` with ``side="both"`` yields
            columns ``"lower_0.1"``, ``"lower_0.025"``, ``"upper_0.9"``,
            ``"upper_0.975"``.
        side : Literal["both", "upper", "lower"], default="both"
            Which side(s) of the intervals to return.
        nsim : int, default=10000
            Number of simulations for simulation-based intervals.

        Returns
        -------
        ForecastResult
            Structured result with ``.mean``, ``.lower``, ``.upper`` attributes.
        """
        return self.predict(
            h=h,
            X=X,
            interval="prediction",
            level=levels,
            side=side,
            nsim=nsim,
        )

    def _check_parameters(self, ts, X=None):
        """
        Check parameters using parameters_checker and store results.

        Parameters
        ----------
        ts : NDArray or pd.Series
            Time series data (numpy array or pandas Series).
        X : NDArray or pd.DataFrame, optional
            External regressors, shape (len(ts), n_features).
        """
        # Build orders dict for parameters_checker via the shared precedence
        # resolver in ``checker/arima_checks.py``:
        # ``orders`` dict → wins (scalars ignored, warns if both supplied).
        # ``ar_order``/``i_order``/``ma_order`` (any non-zero) → fixed orders.
        # Otherwise → no ARIMA.
        from smooth.adam_general.core.checker.arima_checks import resolve_arima_orders

        orders, _ = resolve_arima_orders(
            self._init_orders,
            self.ar_order,
            self.i_order,
            self.ma_order,
            arima_select=self.arima_select,
        )

        result = parameters_checker(
            ts,
            model=self.model,
            lags=self.lags,
            orders=orders,
            constant=self.constant,
            outliers=self.outliers,
            level=self.outliers_level,
            persistence=self.persistence,
            phi=self.phi,
            initial=self.initial,
            n_iterations=self.n_iterations,
            head_length=self.head_length,
            distribution=self.distribution,
            loss=self.loss,
            h=self.h,
            holdout=self.holdout,
            occurrence=self.occurrence,
            ic=self.ic,
            bounds=self.bounds,
            silent=(self.verbose == 0),
            fast=self.fast,
            lambda_param=self.lambda_param,
            X=X,
            regressors=self.regressors,
            arma=self.arma,
            gnorm_shape=getattr(self, "gnorm_shape", None),
        )
        if not isinstance(result, tuple):
            self._alm_model = result
            return
        self._alm_model = None
        (
            self._general,
            self._observations,
            self._persistence,
            self._initials,
            self._arima,
            self._constant,
            self._model_type,
            self._components,
            self._lags_model,
            self._occurrence,
            self._phi_internal,
            self._explanatory,
            self._params_info,
        ) = result
        # The ETS form, as R's ets: the cost function and the preparator read it
        self._general["ets"] = self.ets

    def _populate_from_alm(self, y, X):
        """Populate model attributes from the greybox.ALM early-exit object.

        Used when ``model="NNN"`` with regressors but no ETS/ARIMA — in that
        case the parameter checker fits a greybox.ALM and we wrap its
        outputs into the ADAM attribute surface.
        """
        alm = self._alm_model
        # The in-sample rows, the missing values included: ALM has the observed ones
        values = np.asarray(y, dtype=float).ravel()
        n = len(values) - (int(self.h) if (self.holdout and self.h) else 0)
        y_in_sample = values[:n]
        observed = ~np.isnan(y_in_sample)
        # The fitted values at their rows: the prediction of the regression at the
        # missing values, where there is no residual. Fitted to the non-zero values
        # only, it is the regression of the sizes of an occurrence model, as R
        fitted_rows = observed.copy()
        if len(alm.fitted_values_) < np.sum(observed):
            fitted_rows &= y_in_sample != 0
        fitted = np.full(n, np.nan)
        fitted[fitted_rows] = np.asarray(alm.fitted_values_, dtype=float)
        if not np.all(fitted_rows):
            X_gaps = _validate_x(X, n)[1][~fitted_rows]
            if alm._feature_names is not None:
                names_all = _validate_x(X, n)[3] or [
                    f"x{i + 1}" for i in range(X_gaps.shape[1])
                ]
                X_gaps = X_gaps[:, [names_all.index(nm) for nm in alm._feature_names]]
            if alm._intercept_needed:
                X_gaps = np.column_stack([np.ones(len(X_gaps)), X_gaps])
            fitted[~fitted_rows] = np.ravel(alm.predict(X_gaps, interval="none").mean)

        self._observations = {
            "y_in_sample": y_in_sample,
            "ot": (y_in_sample != 0).astype(float),
            "obs_in_sample": n,
            "y_na_values": ~observed,
        }
        self._model_type = {
            "model": "NNN",
            "ets_model": False,
            "arima_model": False,
            "xreg_model": True,
        }
        self._arima = {"ar_orders": [0], "i_orders": [0], "ma_orders": [0]}
        # The names of the regressors, as the parameter checker gives them to ALM
        names = _validate_x(X, n)[3]
        self._explanatory = {
            "xreg_model": True,
            "xreg_names": names or [f"x{i + 1}" for i in range(np.shape(X)[-1])],
        }
        self._general = {
            "loss": "likelihood",
            "h": getattr(self, "h", 0),
            "holdout": getattr(self, "holdout", False),
            "ic": self.ic,
            "bounds": self.bounds,
        }
        residuals = y_in_sample - fitted
        # Without a likelihood (a custom loss), NA, as R's logLik(alm)
        loglik = np.nan if alm.loglik is None else float(alm.loglik)
        n_param = int(alm.nparam)
        # The occurrence model of the sizes, fitted as R's adam() does: the fitted
        # values are the sizes times the probability, the residuals at the zeros are
        # zero, and the likelihood and the parameters include the occurrence's
        self._om_model = None
        if not np.all(fitted_rows == observed):
            # A provided occurrence is known: the probabilities, without a model
            provided = np.ndim(self.occurrence) > 0
            self._occurrence = {
                "occurrence": "provided" if provided else self.occurrence
            }
            self._lags_model = {"lags": [1]}
            self._initials = {"initial_type": "optimal"}
            if provided:
                p_provided = np.ravel(np.asarray(self.occurrence, dtype=float))
                p_fitted = p_provided[:n]
                self._occurrence.update(p_fitted=p_fitted, p_forecast=p_provided[n:])
            else:
                self._om_model = (
                    self.occurrence
                    if not isinstance(self.occurrence, str)
                    else self._fit_occurrence_model(y, X)
                )
                p_fitted = np.ravel(np.asarray(self._om_model.fitted, dtype=float))
                n_param += int(self._om_model.nparam)
            # The probabilities, for the methods of ADAM
            self._occurrence.update(occurrence_model=True, p_fitted=p_fitted)
            if not provided:
                self._occurrence["oes_model"] = self.occurrence
            residuals[observed & ~fitted_rows] = 0.0
            fitted = fitted * p_fitted
            nonzero = y_in_sample[observed] != 0
            p_observed = p_fitted[observed]
            loglik += float(
                np.sum(np.log(np.where(nonzero, p_observed, 1 - p_observed)))
            )
        self._prepared = {
            "y_fitted": fitted,
            "residuals": residuals,
            # ALM stores the scale as ADAM does (sigma^2 for dnorm and dlnorm)
            "scale": float(alm.scale),
            # A zero smoothing parameter for each coefficient, as R
            "persistence": {
                f"delta{i + 1}": 0.0 for i in range(len(np.ravel(alm.coefficients)))
            },
        }
        # The names of the coefficients, as R: of the intercept and the regressors
        _, X_all, _, names_all = _validate_x(X, len(values))
        names_all = names_all or [f"x{i + 1}" for i in range(X_all.shape[1])]
        names_used = list(alm._feature_names or names_all)
        coef_names = ["(Intercept)"] * bool(alm._intercept_needed) + names_used
        self._adam_estimated = {
            "B": np.asarray(alm.coefficients),
            "B_names": coef_names,
            # The value of the loss, as R's lossValue of the regression
            "CF_value": float(alm.loss_value),
            "n_param_estimated": n_param,
            "log_lik_adam_value": {
                "value": loglik,
                "nobs": int(np.sum(observed)),
                "df": n_param,
            },
        }

        self.model = "Regression"
        # The state space form of the regression, for the methods of ADAM, as R: that
        # of the dynamic regression with the coefficients as its initials and zero
        # smoothing parameters, whose fitted values are those of ALM. The regression
        # of the occurrence (OM's, with plogis) has none
        coefficients = dict(zip(coef_names, np.ravel(alm.coefficients)))
        if alm.distribution_ == "plogis":
            self.time_elapsed_ = time.time() - self._start_time
            return
        state_space = ADAM(
            model="NNN",
            lags=[1],
            regressors="adapt",
            constant=bool(alm._intercept_needed),
            distribution=alm.distribution_,
            persistence={"xreg": 0.0},
            initial={"xreg": dict(zip(make_names(coef_names), coefficients.values()))},
            bounds="none",
            h=self.h,
            holdout=self.holdout,
        ).fit(
            values,
            pd.DataFrame(
                X_all[:, [names_all.index(name) for name in names_used]],
                columns=names_used,
            ),
        )
        for name in (
            "_adam_cpp",
            "_adam_created",
            "_components",
            "_constant",
            "_lags_model",
            "_persistence",
            "_phi_internal",
            "_profile",
            "_y_in_sample",
        ):
            setattr(self, name, getattr(state_space, name))
        self._initials = {**state_space._initials, "initial_type": "optimal"}
        if not hasattr(self, "_occurrence"):
            self._occurrence = state_space._occurrence
        self._observations = {
            **state_space._observations,
            **self._observations,
            "ot_logical": fitted_rows,
        }
        self._model_type = {**state_space._model_type, **self._model_type}
        # The parameters are those of the regression
        self._general = {
            **{k: v for k, v in state_space._general.items() if k != "n_param"},
            **self._general,
            "parameters_number": [[n_param]],
        }
        self._explanatory = {**state_space._explanatory, **self._explanatory}
        # Its matrices and states, with the values of the regression
        estimates = {
            "B",
            "FI",
            "log_lik",
            "n_param",
            "loss_value",
            "model",
            "loss",
            "regressors",
            "time_elapsed",
            "initial_type",
            "formula",
        }
        self._prepared = {
            **{k: v for k, v in state_space._prepared.items() if k not in estimates},
            **self._prepared,
            "initial": {"xreg": coefficients},
        }
        self.model = "Regression"
        self.time_elapsed_ = time.time() - self._start_time

    def _predict_regression(self, X, interval, level, side) -> ForecastResult:
        """Forecasts of a pure regression from ALM.predict(), as R's forecast.alm().

        All the prediction intervals of ADAM are the parametric ones there.
        """
        if X is None:
            raise ValueError("X for the forecast horizon is needed for a regression.")
        h = int(self._general["h"])
        _, X_new, _, names = _validate_x(X, h)
        names = names or self._explanatory["xreg_names"]
        alm = self._alm_model
        # A stepwise() model uses only the selected regressors
        if alm._feature_names is not None:
            X_new = X_new[:, [list(names).index(nm) for nm in alm._feature_names]]

        alm_interval = interval if interval in ("none", "confidence") else "prediction"
        level = 0.95 if level is None else level
        bound_low, bound_up = ensure_level_format(level, side)
        levels = bound_up - bound_low
        # The ones of the intercept, unless constant=False dropped it
        X_alm = np.column_stack([np.ones(h), X_new]) if alm._intercept_needed else X_new
        result = alm.predict(
            X_alm, interval=alm_interval, level=list(levels), side=side
        )
        # With an occurrence model, the mean of the sizes times the probability, and
        # the interval of the sizes with the level (level-(1-p))/p, as R
        om_model = getattr(self, "_om_model", None)
        if om_model is not None:
            p = np.asarray(om_model.predict(h=h, X=X).mean, dtype=float)
            result.mean = np.ravel(result.mean) * p
            if interval == "confidence":
                result.lower = np.reshape(result.lower, (h, -1)) * p[:, None]
                result.upper = np.reshape(result.upper, (h, -1)) * p[:, None]
            elif interval != "none":
                # The bound of a one-sided interval that ALM leaves out stays NaN
                mixture_lower = np.full((h, len(levels)), np.nan)
                mixture_upper = np.full((h, len(levels)), np.nan)
                for k, coverage in enumerate(levels):
                    sizes = np.maximum((coverage - (1 - p)) / p, 0)
                    unique = np.unique(sizes)
                    bounds = alm.predict(
                        X_alm, interval="prediction", level=list(unique), side=side
                    )
                    cells = (np.arange(h), np.searchsorted(unique, sizes))
                    if side != "upper":
                        mixture_lower[:, k] = np.reshape(bounds.lower, (h, -1))[cells]
                    if side != "lower":
                        mixture_upper[:, k] = np.reshape(bounds.upper, (h, -1))[cells]
                result.lower, result.upper = mixture_lower, mixture_upper

        n = len(self._observations["y_in_sample"])
        index = pd.RangeIndex(n, n + h)
        lower = upper = None
        if interval != "none":
            if side != "upper":
                lower = pd.DataFrame(
                    np.reshape(result.lower, (h, -1)),
                    index=index,
                    columns=np.round(bound_low, 5),
                )
            if side != "lower":
                upper = pd.DataFrame(
                    np.reshape(result.upper, (h, -1)),
                    index=index,
                    columns=np.round(bound_up, 5),
                )
        return ForecastResult(
            mean=pd.Series(np.ravel(result.mean), index=index, name="mean"),
            lower=lower,
            upper=upper,
            level=level,
            side=side,
            interval=interval,
        )

    def _fit_occurrence_model(self, y, X=None):
        """Fit an occurrence model on ``y`` and return it.

        The occurrence type is taken from ``self._occurrence["occurrence"]``. As
        R's adam(), the model takes the ARIMA orders, the regressors and the ETS
        form of the demand sizes (``"general"`` on both of its sides).
        """
        from smooth.adam_general.core.auto_om import AutoOM
        from smooth.adam_general.core.checker.arima_checks import resolve_arima_orders
        from smooth.adam_general.core.om import OM

        occ = self._occurrence["occurrence"]
        adam_model = self._model_type.get("model", "MNN")
        orders, _ = resolve_arima_orders(
            self._init_orders,
            self.ar_order,
            self.i_order,
            self.ma_order,
            arima_select=self.arima_select,
        )
        common = dict(
            lags=list(self._lags_model.get("lags", [1])),
            h=self._general.get("h", 0),
            holdout=self._general.get("holdout", False),
            ic=self._general.get("ic", "AICc"),
            bounds=self._general.get("bounds", "usual"),
            # The initialisation the user asked for, not the one the sample size
            # imposed on the demand sizes, as R: the occurrence model decides for its
            # own sample, and with the values of the sizes' initials uses its default
            initial=self.initial if isinstance(self.initial, str) else "backcasting",
            ets=self.ets,
        )
        if occ == "general":
            from smooth.adam_general.core.omg import OMG

            m = OMG(
                model_a=adam_model,
                model_b=adam_model,
                orders_a=orders,
                orders_b=orders,
                regressors_a=self.regressors,
                regressors_b=self.regressors,
                **common,
            )
        else:
            common.update(model=adam_model, orders=orders, regressors=self.regressors)
            if occ == "auto":
                # As R's adam(), which gives auto.om() its own orders: without ARIMA
                # there is no orders selection in the occurrence part
                no_arima = {"ar": 0, "i": 0, "ma": 0, "select": False}
                m = AutoOM(**{**common, "orders": orders or no_arima})
            else:
                m = OM(occurrence=occ, **common)
        # AutoOM returns the selected model
        return m.fit(y, X)

    def _nlopt_params(self) -> Dict[str, Any]:
        """The optimiser settings without B, lb and ub, which fit one model only."""
        return {
            key: value
            for key, value in (self.nlopt_kwargs or {}).items()
            if key not in ("B", "lb", "ub")
        }

    def _execute_estimation(self, estimation=True):
        """
        Execute model estimation when model_do is 'estimate'.

        This handles parameter estimation and model creation.
        """
        # Estimate the model
        # Note: estimator() handles two-stage initialization internally
        if estimation:
            # gnorm shape: estimate it from the data when the user did not
            # supply ``gnorm_shape``.
            dist = self._general.get("distribution_new") or self._general.get(
                "distribution", "dnorm"
            )
            other_parameter_estimate = dist == "dgnorm" and self.gnorm_shape is None
            if dist != "dgnorm":
                other_value = None
            elif self.gnorm_shape is None:
                other_value = 2.0
            else:
                other_value = float(self.gnorm_shape)

            nlopt_params = self._nlopt_params()
            for key, name in (("B", "B_initial"), ("lb", "lb"), ("ub", "ub")):
                if (self.nlopt_kwargs or {}).get(key) is not None:
                    nlopt_params[name] = self.nlopt_kwargs[key]
            self._adam_estimated = estimator(
                general_dict=self._general,
                model_type_dict=self._model_type,
                lags_dict=self._lags_model,
                observations_dict=self._observations,
                arima_dict=self._arima,
                constant_dict=self._constant,
                explanatory_dict=self._explanatory,
                profiles_recent_table=self.profiles_recent_table,
                profiles_recent_provided=self.profiles_recent_provided,
                persistence_dict=self._persistence,
                initials_dict=self._initials,
                occurrence_dict=self._occurrence,
                phi_dict=self._phi_internal,
                components_dict=self._components,
                multisteps=self._general.get("multisteps", False),
                smoother=self._resolve_smoother(),
                adam_ets=(self.ets == "adam"),
                other=other_value,
                other_parameter_estimate=other_parameter_estimate,
                fi=self.fi,
                step_size=self.step_size,
                **nlopt_params,
            )
            # Extract adam_cpp from estimation results
            self._adam_cpp = self._adam_estimated["adam_cpp"]
            # regressors="select": the regressors the estimator selected
            if "explanatory_dict" in self._adam_estimated:
                self._apply_selected_regressors(self._adam_estimated)

            # Store back estimated gnorm shape
            if other_parameter_estimate and "B" in self._adam_estimated:
                self.gnorm_shape = float(abs(self._adam_estimated["B"][-1]))

        # Build the model structure - architector() returns 6 values including
        # adam_cpp, but we already have adam_cpp from estimation
        (
            self._model_type,
            self._components,
            self._lags_model,
            self._observations,
            self._profile,
            _,  # adam_cpp - already stored from estimation result
        ) = architector(
            model_type_dict=self._model_type,
            lags_dict=self._lags_model,
            observations_dict=self._observations,
            arima_checked=self._arima,
            constants_checked=self._constant,
            explanatory_checked=self._explanatory,
            profiles_recent_table=self.profiles_recent_table,
            profiles_recent_provided=self.profiles_recent_provided,
            adam_ets=(self.ets == "adam"),
        )
        # print(self._components)
        # Create the model matrices
        self._adam_created = creator(
            model_type_dict=self._model_type,
            lags_dict=self._lags_model,
            profiles_dict=self._profile,
            observations_dict=self._observations,
            persistence_checked=self._persistence,
            initials_checked=self._initials,
            arima_checked=self._arima,
            constants_checked=self._constant,
            phi_dict=self._phi_internal,
            components_dict=self._components,
            explanatory_checked=self._explanatory,
            smoother=self._resolve_smoother(),
        )

        # Calculate information criterion
        if estimation:
            self._ic_selection = ic_function(
                self._general["ic"], self._adam_estimated["log_lik_adam_value"]
            )

        # Update parameters number
        self._update_parameters_number(self._adam_estimated["n_param_estimated"])

    def _set_new_xreg(self, new_xreg):
        """The future values of the regressors for the forecaster, in the dict of the
        model and of each combined one: the columns of its regressors when X holds
        all those given to ``fit()`` (``regressors="select"``)."""
        models = getattr(self, "_prepared_models", None) or []
        for explanatory in [self._explanatory] + [
            m["explanatory_dict"] for m in models
        ]:
            explanatory.pop("new_xreg", None)
            if new_xreg is None or not explanatory.get("xreg_model"):
                continue
            columns = explanatory.get("xreg_columns")
            if columns is not None and new_xreg.shape[1] != explanatory["xreg_number"]:
                explanatory["new_xreg"] = new_xreg[:, columns]
            else:
                explanatory["new_xreg"] = new_xreg

    def _xreg_dicts(self, estimated):
        """The explanatory, persistence and initials dicts of an estimated model:
        with ``regressors="select"``, those of the regressors the estimator
        selected (R's estimator returns them with the model)."""
        explanatory = estimated.get("explanatory_dict")
        if explanatory is None:
            return self._explanatory, self._persistence, self._initials
        return (
            explanatory,
            {**self._persistence, "persistence_xreg_estimate": False},
            {**self._initials, "initial_xreg_estimate": explanatory["xreg_model"]},
        )

    def _apply_selected_regressors(self, estimated):
        """Make the regressors selected by the estimator those of the model, and
        count them in the parameters."""
        self._explanatory, self._persistence, self._initials = self._xreg_dicts(
            estimated
        )
        self._model_type["xreg_model"] = bool(self._explanatory["xreg_model"])
        # A combination keeps the weighted count of its models
        n_param = self._general.get("n_param")
        if n_param is not None and not getattr(self, "_is_combined", False):
            n_estimated, n_provided = count_xreg_params(self._explanatory)
            if self._initials.get("initial_type") == "complete":
                n_estimated, n_provided = 0, n_provided + n_estimated
            n_param.estimated["xreg"] = n_estimated
            n_param.provided["xreg"] = n_provided

    def _update_parameters_number(self, n_param_estimated):
        """
        Update the parameters number in the general dictionary.

        Parameters
        ----------
        n_param_estimated : int
            Number of estimated parameters from optimization
        """
        # Store number of estimated parameters
        self._n_param_estimated = n_param_estimated

        # Skip updating n_param for combined models
        # (already set in _execute_combination)
        if getattr(self, "_is_combined", False):
            # Legacy format for backward compatibility
            if "parameters_number" not in self._general:
                self._general["parameters_number"] = self._params_info.get(
                    "parameters_number", [[0], [0]]
                )
            return

        # Update the n_param table
        if "n_param" in self._general:
            n_param = self._general["n_param"]
            # n_param_estimated = len(B) = internal_in_B + xreg_in_B
            # Subtract xreg (correctly set by build_n_param_table) to get internal
            n_param.estimated["internal"] = (
                n_param_estimated - n_param.estimated["xreg"]
            )

            # Handle likelihood loss case - scale parameter is estimated
            # The distribution scale is always estimated (concentrated likelihood).
            n_param.estimated["scale"] = 1

            # Update totals
            n_param.update_totals()

            # Store reference for easy access
            self._n_param = n_param

        # Legacy format for backward compatibility
        if "parameters_number" not in self._general:
            self._general["parameters_number"] = self._params_info.get(
                "parameters_number", [[0], [0]]
            )
        self._general["parameters_number"][0][0] = n_param_estimated

        # Handle likelihood loss case in legacy format
        if self._general["loss"] == "likelihood":
            if len(self._general["parameters_number"][0]) <= 3:
                self._general["parameters_number"][0].append(1)
            else:
                self._general["parameters_number"][0][3] = 1

        # Calculate row sums in legacy format
        if len(self._general["parameters_number"][0]) <= 4:
            self._general["parameters_number"][0].append(
                sum(self._general["parameters_number"][0][0:4])
            )
            self._general["parameters_number"][1].append(
                sum(self._general["parameters_number"][1][0:4])
            )
        else:
            self._general["parameters_number"][0][4] = sum(
                self._general["parameters_number"][0][0:4]
            )
            self._general["parameters_number"][1][4] = sum(
                self._general["parameters_number"][1][0:4]
            )

    def _execute_selection(self):
        """
        Execute model selection when model_do is 'select'.

        This handles model selection and creation of the selected model.
        """
        # Run model selection
        self._adam_selected = selector(
            model_type_dict=self._model_type,
            phi_dict=self._phi_internal,
            general_dict=self._general,
            lags_dict=self._lags_model,
            observations_dict=self._observations,
            arima_dict=self._arima,
            constant_dict=self._constant,
            explanatory_dict=self._explanatory,
            occurrence_dict=self._occurrence,
            components_dict=self._components,
            profiles_recent_table=self.profiles_recent_table,
            profiles_recent_provided=self.profiles_recent_provided,
            persistence_results=self._persistence,
            initials_results=self._initials,
            criterion=self._general["ic"],
            silent=self.verbose == 0,
            nlopt_kwargs=self._nlopt_params(),
            smoother=self._resolve_smoother(),
        )
        # print(self._adam_selected)
        # print(self._adam_selected["ic_selection"])

        # Updates parametes with the selected model and updates adam_estimated
        self.select_best_model()

    def select_best_model(self):
        """
        Select the best model based on information criteria and update model parameters.
        """
        self._ic_selection = self._adam_selected["ic_selection"]
        results = self._adam_selected["results"]
        # Find best model
        self._best_model = min(self._ic_selection.items(), key=lambda x: x[1])[0]
        best_id = next(
            i for i, result in enumerate(results) if result["model"] == self._best_model
        )
        # Update dictionaries with best model results
        self._model_type = results[best_id]["model_type_dict"]
        self._phi_internal = results[best_id]["phi_dict"]
        self._adam_estimated = results[best_id]["adam_estimated"]
        self._adam_cpp = self._adam_estimated["adam_cpp"]

    def _execute_combination(self):
        """
        Execute model combination using IC weights.

        Combines fitted values from multiple models using Akaike weights derived from
        information criterion values. Each model's contribution is proportional to
        its relative likelihood of being the best model.

        The combined fitted values are IC-weighted averages across all models.
        """
        import copy

        # Get IC weights from selection results
        self._ic_weights = calculate_ic_weights(self._ic_selection)
        results = self._adam_selected["results"]

        # Compute filtered weights (>= 0.01) for fitted values calculation only
        # Full model set is stored; filtering happens at predict-time
        filtered_weights = {k: v for k, v in self._ic_weights.items() if v >= 0.01}
        total_filtered = sum(filtered_weights.values())
        if total_filtered > 0:
            filtered_weights = {
                k: v / total_filtered for k, v in filtered_weights.items()
            }

        # Initialize combined fitted values
        obs_in_sample = self._observations["obs_in_sample"]
        y_fitted_combined = np.zeros(obs_in_sample)
        n_param_weighted = 0.0
        xreg_weighted = 0.0

        # Store ALL models for later forecasting (filtering happens at predict-time)
        self._prepared_models = []

        for result in results:
            model_name = result["model"]
            original_weight = self._ic_weights.get(model_name, 0)
            filtered_weight = filtered_weights.get(model_name, 0)

            # Make copies of dicts that get modified by architector
            lags_dict_copy = copy.deepcopy(self._lags_model)
            observations_dict_copy = copy.deepcopy(self._observations)
            model_type_dict = result["model_type_dict"].copy()
            phi_dict = result["phi_dict"].copy()
            # The regressors of this model (selected per model with "select")
            explanatory, persistence, initials = self._xreg_dicts(
                result["adam_estimated"]
            )
            model_type_dict["xreg_model"] = bool(explanatory["xreg_model"])

            # Call architector to get components for this model
            (
                model_type_dict,
                components_dict,
                lags_dict_copy,
                observations_dict_copy,
                profile_dict,
                _,
            ) = architector(
                model_type_dict=model_type_dict,
                lags_dict=lags_dict_copy,
                observations_dict=observations_dict_copy,
                arima_checked=self._arima,
                constants_checked=self._constant,
                explanatory_checked=explanatory,
                profiles_recent_table=self.profiles_recent_table,
                profiles_recent_provided=self.profiles_recent_provided,
                adam_ets=(self.ets == "adam"),
            )

            # Call creator to build matrices
            adam_created = creator(
                model_type_dict=model_type_dict,
                lags_dict=lags_dict_copy,
                profiles_dict=profile_dict,
                observations_dict=observations_dict_copy,
                persistence_checked=persistence,
                initials_checked=initials,
                arima_checked=self._arima,
                constants_checked=self._constant,
                phi_dict=phi_dict,
                components_dict=components_dict,
                explanatory_checked=explanatory,
                smoother=self._resolve_smoother(),
            )

            # Make copy of general_dict for preparator
            general_dict_copy = copy.deepcopy(self._general)

            # Ensure distribution_new is set (needed by preparator/scaler)
            if "distribution_new" not in general_dict_copy:
                if general_dict_copy.get("distribution") == "default":
                    if general_dict_copy.get("loss") == "likelihood":
                        if model_type_dict.get("error_type") == "M":
                            general_dict_copy["distribution_new"] = "dgamma"
                        else:
                            general_dict_copy["distribution_new"] = "dnorm"
                    else:
                        general_dict_copy["distribution_new"] = "dnorm"
                else:
                    general_dict_copy["distribution_new"] = general_dict_copy.get(
                        "distribution", "dnorm"
                    )

            # Call preparator to get fitted values
            prepared = preparator(
                model_type_dict=model_type_dict,
                components_dict=components_dict,
                lags_dict=lags_dict_copy,
                matrices_dict=adam_created,
                persistence_checked=persistence,
                initials_checked=initials,
                arima_checked=self._arima,
                explanatory_checked=explanatory,
                phi_dict=phi_dict,
                constants_checked=self._constant,
                observations_dict=observations_dict_copy,
                occurrence_dict=self._occurrence,
                general_dict=general_dict_copy,
                profiles_dict=profile_dict,
                adam_estimated=result["adam_estimated"],
                adam_cpp=result["adam_estimated"]["adam_cpp"],
            )

            # Get fitted values and handle NaN
            fitted_values = np.asarray(prepared["y_fitted"]).flatten()
            fitted_values = np.nan_to_num(fitted_values, nan=0.0)

            # Add IC-weighted contribution (using filtered weight for fitted values)
            y_fitted_combined += fitted_values * filtered_weight
            # ... but the parameter count uses the FULL weights: dropping the
            # sub-1% members would truncate the (heavily parameterised) tail and
            # understate the average complexity. Mirrors R (R/adam.R:3134).
            n_param_weighted += (
                result["adam_estimated"]["n_param_estimated"] * original_weight
            )
            if initials.get("initial_type") != "complete":
                xreg_weighted += count_xreg_params(explanatory)[0] * original_weight

            # Store for later forecasting
            # (using ORIGINAL weight - filtering at predict-time)
            self._prepared_models.append(
                {
                    "name": model_name,
                    "weight": original_weight,
                    "result": result,
                    "model_type_dict": model_type_dict,
                    "components_dict": components_dict,
                    "lags_dict": lags_dict_copy,
                    "observations_dict": observations_dict_copy,
                    "profile_dict": profile_dict,
                    "phi_dict": phi_dict,
                    "adam_created": adam_created,
                    "prepared": prepared,
                    "explanatory_dict": explanatory,
                    "constants_dict": self._constant,
                    "n_param_estimated": result["adam_estimated"]["n_param_estimated"],
                }
            )

        # Store combined results
        self._combined_fitted = y_fitted_combined
        self._combined_residuals = (
            np.array(self._observations["y_in_sample"]) - y_fitted_combined
        )

        # Create NParam with weighted average internal and xreg params + scale
        n_param = NParam()
        n_param.estimated["internal"] = n_param_weighted - xreg_weighted
        n_param.estimated["xreg"] = xreg_weighted
        # The distribution scale is always estimated (concentrated likelihood).
        n_param.estimated["scale"] = 1
        n_param.update_totals()
        self._n_param = n_param
        self._general["n_param"] = n_param
        self._n_param_combined = n_param.estimated["all"]  # Backward compat

        # Mark as combined model
        self._is_combined = True

        # Use the best model as the primary model for state-space matrices
        self.select_best_model()

    def _prepare_results(self):
        """
        Prepare final results and format output data.

        This transforms data into appropriate formats and handles distribution
        selection.
        """
        # Transform data into appropriate classes
        self._format_time_series_data()

        # Handle distribution selection
        self._select_distribution()

        # Compute fitted values and residuals by calling preparator
        self._compute_fitted_values()

    def _format_time_series_data(self):
        """
        Format time series data into pandas Series with appropriate indexes.
        """
        if isinstance(self._observations["y_in_sample"], np.ndarray):
            # Check if frequency is a valid pandas frequency (not just "1" string)
            freq = self._observations.get("frequency", "1")
            try:
                # Try to use date_range if frequency looks valid
                if freq != "1" and isinstance(
                    self._observations.get("y_start"), (pd.Timestamp, str)
                ):
                    self._y_in_sample = pd.Series(
                        self._observations["y_in_sample"],
                        index=pd.date_range(
                            start=self._observations["y_start"],
                            periods=len(self._observations["y_in_sample"]),
                            freq=freq,
                        ),
                    )
                else:
                    # Use simple range index for non-datetime data
                    self._y_in_sample = pd.Series(self._observations["y_in_sample"])
            except (ValueError, TypeError):
                # Fallback to simple range index if date_range fails
                self._y_in_sample = pd.Series(self._observations["y_in_sample"])

            if self._general["holdout"]:
                try:
                    if freq != "1" and isinstance(
                        self._observations.get("y_forecast_start"),
                        (pd.Timestamp, str),
                    ):
                        self._y_holdout = pd.Series(
                            self._observations["y_holdout"],
                            index=pd.date_range(
                                start=self._observations["y_forecast_start"],
                                periods=len(self._observations["y_holdout"]),
                                freq=freq,
                            ),
                        )
                    else:
                        self._y_holdout = pd.Series(self._observations["y_holdout"])
                except (ValueError, TypeError):
                    self._y_holdout = pd.Series(self._observations["y_holdout"])
        else:
            self._y_in_sample = self._observations["y_in_sample"].copy()
            if self._general["holdout"]:
                self._y_holdout = pd.Series(
                    self._observations["y_holdout"],
                    index=self._observations["y_forecast_index"],
                )

    def _select_distribution(self):
        """
        Select appropriate distribution based on model and loss function.

        Distribution mapping:
        - likelihood: dnorm (additive) or dgamma (multiplicative)
        - MAE-based losses: dlaplace
        - HAM-based losses: ds
        - MSE-based and other losses: dnorm
        """
        if self._general["distribution"] == "default":
            loss = self._general["loss"]
            if loss == "likelihood":
                if self._model_type["error_type"] == "A":
                    self._general["distribution_new"] = "dnorm"
                elif self._model_type["error_type"] == "M":
                    self._general["distribution_new"] = "dgamma"
            elif loss in [
                "MAE",
                "MAEh",
                "TMAE",
                "GTMAE",
                "MACE",
                "aTMAE",
                "aGTMAE",
                "aMACE",
            ]:
                self._general["distribution_new"] = "dlaplace"
            elif loss in [
                "HAM",
                "HAMh",
                "THAM",
                "GTHAM",
                "CHAM",
                "aTHAM",
                "aGTHAM",
                "aCHAM",
            ]:
                self._general["distribution_new"] = "ds"
            elif loss in [
                "MSE",
                "MSEh",
                "TMSE",
                "GTMSE",
                "MSCE",
                "GPL",
                "aMSEh",
                "aTMSE",
                "aGTMSE",
                "aMSCE",
                "aGPL",
                "LASSO",
                "RIDGE",
                "custom",
            ]:
                self._general["distribution_new"] = "dnorm"
            else:
                # Fallback to dnorm for any unrecognized loss
                self._general["distribution_new"] = "dnorm"
        else:
            self._general["distribution_new"] = self._general["distribution"]

    def _compute_fitted_values(self):
        """
        Compute fitted values and residuals after model estimation.

        This calls preparator() to run the fitter with final parameters
        and extract fitted values, residuals, and scale.
        """
        # Set a default h if not provided (needed for preparator)
        if self.h is None:
            if self._lags_model and len(self._lags_model["lags"]) > 0:
                self._general["h"] = max(self._lags_model["lags"])
            else:
                self._general["h"] = 10

        # Call preparator to compute fitted values and residuals
        self._prepared = preparator(
            model_type_dict=self._model_type,
            components_dict=self._components,
            lags_dict=self._lags_model,
            matrices_dict=self._adam_created,
            persistence_checked=self._persistence,
            initials_checked=self._initials,
            arima_checked=self._arima,
            explanatory_checked=self._explanatory,
            phi_dict=self._phi_internal,
            constants_checked=self._constant,
            observations_dict=self._observations,
            occurrence_dict=self._occurrence,
            general_dict=self._general,
            profiles_dict=self._profile,
            adam_estimated=self._adam_estimated,
            adam_cpp=self._adam_cpp,
            bounds="usual",
            # The current dgnorm shape, so the gradient initial-state solve in
            # preparator() profiles the same loss the estimation used
            other=self._gnorm_shape(),
        )

    def _auto_predict(self):
        """Run point forecasts automatically if h > 0; compute accuracy if holdout."""
        h = getattr(self, "h", None)
        if not h or h <= 0:
            return

        self._general["h"] = h
        self._prepare_prediction_data()

        if getattr(self, "_om_model", None) is not None:
            occ_fc = self._om_model.predict(h=h)
            self._occurrence["p_forecast"] = np.asarray(occ_fc.mean.values, dtype=float)

        auto_fc = forecaster(
            model_prepared=self._prepared,
            observations_dict=self._observations,
            general_dict=self._general,
            occurrence_dict=self._occurrence,
            lags_dict=self._lags_model,
            model_type_dict=self._model_type,
            explanatory_checked=self._explanatory,
            components_dict=self._components,
            constants_checked=self._constant,
            params_info=self._params_info,
            adam_cpp=self._adam_cpp,
            interval="none",
            level=0.95,
            side="both",
        )
        self._auto_forecast = auto_fc

        if not getattr(self, "holdout", False):
            return
        y_holdout = self._observations.get("y_holdout")
        y_in_sample = self._observations.get("y_in_sample")
        if y_holdout is None or len(y_holdout) == 0:
            return

        from smooth.adam_general.core.utils.printing import _compute_forecast_errors

        fc_values = np.asarray(auto_fc.mean, dtype=float).ravel()
        y_holdout_arr = np.asarray(y_holdout, dtype=float).ravel()
        n = min(len(fc_values), len(y_holdout_arr))
        # ``lags`` can be an empty list (e.g. non-seasonal SMA), so fall back to 1
        period = max(self._lags_model.get("lags") or [1]) if self._lags_model else 1
        self.accuracy = _compute_forecast_errors(
            y_holdout_arr[:n],
            fc_values[:n],
            np.asarray(y_in_sample, dtype=float),
            period,
            self._observations.get("y_na_values"),
        )

    def _validate_prediction_inputs(self):
        """
        Validate that the model is properly fitted before prediction.

        Raises
        ------
        ValueError
            If the model has not been fitted yet or is missing required components.
        """
        # Verify that the model has been fitted
        if not hasattr(self, "_model_type"):
            raise ValueError("Model must be fitted before prediction.")

        # Check if we have the necessary components based on the model type
        if self._model_type["model_do"] == "estimate" and not hasattr(
            self, "_adam_estimated"
        ):
            raise ValueError("Model estimation results not found.")
        elif self._model_type["model_do"] == "select" and not hasattr(
            self, "_adam_selected"
        ):
            raise ValueError("Model selection results not found.")

    def _prepare_prediction_data(self):
        """
        Prepare data for prediction by setting up necessary matrices and parameters.
        """
        # If h wasn't provided, use default h
        if self.h is None:
            if self._lags_model and len(self._lags_model["lags"]) > 0:
                self.h = max(self._lags_model["lags"])

            else:
                self.h = 10
                self._general["h"] = self.h

        # Prepare necessary data for forecasting
        self._prepared = preparator(
            # Model info
            model_type_dict=self._model_type,
            # Components info
            components_dict=self._components,
            # Lags info
            lags_dict=self._lags_model,
            # Matrices from creator
            matrices_dict=self._adam_created,
            # Parameter dictionaries
            persistence_checked=self._persistence,
            initials_checked=self._initials,
            arima_checked=self._arima,
            explanatory_checked=self._explanatory,
            phi_dict=self._phi_internal,
            constants_checked=self._constant,
            # Other parameters
            observations_dict=self._observations,
            occurrence_dict=self._occurrence,
            general_dict=self._general,
            profiles_dict=self._profile,
            # The parameter vector
            adam_estimated=self._adam_estimated,
            # adamCore C++ object
            adam_cpp=self._adam_cpp,
            # Optional parameters
            bounds="usual",
            # The current dgnorm shape, so the gradient initial-state solve in
            # preparator() profiles the same loss the estimation used
            other=self._gnorm_shape(),
        )

    def _execute_prediction(
        self,
        interval="prediction",
        level=0.95,
        side="both",
    ):
        """
        Execute the forecasting process based on the prepared data.

        For combined models, runs forecaster for each model with non-zero
        IC weight and combines the results.

        Returns
        -------
        ForecastResult
            Forecast results including point forecasts and prediction intervals.
        """
        # Handle combined models
        if getattr(self, "_is_combined", False):
            return self._execute_prediction_combined(
                interval=interval,
                level=level,
                side=side,
            )

        # An implanted scale model makes the variance time-varying: forecast it
        # over the same horizon and hand it to the interval code, which is what
        # R does with forecast(object$scale, h)$mean (R/adam.R:6485-6530).
        self._general["scale_forecast"] = self._forecast_scale_model()
        # The scale of the sample (the fitted one of a scale model), whose de-biased
        # variances the analytical intervals average, as R's adam_varianceDebiased
        self._general["scale_fitted"] = self.extract_scale()
        # The df for de-biasing the scale, after implanting: `params_info` is a
        # snapshot taken at estimation time and holds the pre-implant count.
        self._general["df_scale"] = self._df_scale
        # The variances and the means of the filter at the h steps ahead, after the
        # periods without an observed value in the sample (None without them)
        h = int(self._general.get("h", 0) or 0)
        for key, power in (("_filter_variances", 2), ("_filter_mean", 1)):
            self._general[key] = self._gap_variance(power=power, h=h) if h else None
        # The k last periods of the sample without an observed size, from which the
        # forecasts of the models with the drift of the states or with a scale model
        # (and the simulated and the cumulative ones) start, as R's forecast.adam
        ot_logical = np.asarray(self._observations["ot_logical"], dtype=bool)
        observed = np.flatnonzero(ot_logical)
        trailing = len(ot_logical) - (observed[-1] + 1 if observed.size else 0)
        lags_model_max = int(self._lags_model["lags_model_max"])
        if not 0 < trailing < len(ot_logical) - lags_model_max:
            trailing = 0
        self._general["_gap_trailing"] = trailing
        scale_model = getattr(self, "scale_model", None)
        self._general["_gap_drifting"] = bool(
            trailing
            and (scale_model is not None or self._gap_variance(drift=True) is not None)
        )
        # The scale over those periods: the fitted values of the scale model
        if trailing and scale_model is not None:
            self._general["scale_forecast"] = np.concatenate(
                [
                    np.ravel(scale_model.fitted)[-trailing:],
                    self._general["scale_forecast"],
                ]
            )

        # Standard single-model prediction
        self._forecast_results = forecaster(
            model_prepared=self._prepared,
            observations_dict=self._observations,
            general_dict=self._general,
            occurrence_dict=self._occurrence,
            lags_dict=self._lags_model,
            model_type_dict=self._model_type,
            explanatory_checked=self._explanatory,
            components_dict=self._components,
            constants_checked=self._constant,
            params_info=self._params_info,
            adam_cpp=self._adam_cpp,
            interval=interval,
            level=level,
            side=side,
        )
        return self._forecast_results

    def _execute_prediction_combined(
        self,
        interval="prediction",
        level=0.95,
        side="both",
    ):
        """
        Execute combined forecasting using IC-weighted model averaging.

        As R's ``forecast.adamCombined``: each model with an IC weight of at least
        0.01 (the weights renormalised) is forecast as a single model, and the
        means and the bounds are averaged with the weights.

        Returns
        -------
        ForecastResult
            IC-weighted combined forecast results.
        """
        import copy

        models = [m for m in self._prepared_models if m["weight"] >= 0.01]
        total = sum(m["weight"] for m in models)
        mean, lower, upper = 0.0, 0.0, 0.0
        for model_info in models:
            weight = model_info["weight"] / total
            prepared = model_info["prepared"]
            n_est = model_info["n_param_estimated"]

            general = copy.deepcopy(self._general)
            general["distribution"] = prepared["distribution"]
            general["distribution_new"] = prepared["distribution"]
            # The table of the model as fitted alone: its parameters, with the
            # regressors, the occurrence and the scale of the combination
            n_param = copy.deepcopy(self._n_param)
            n_param.estimated["xreg"] = (
                count_xreg_params(model_info["explanatory_dict"])[0]
                if self._initials.get("initial_type") != "complete"
                else 0
            )
            n_param.estimated["internal"] = n_est - n_param.estimated["xreg"]
            n_param.update_totals()
            general["n_param"] = n_param

            member = copy.copy(self)
            member.__dict__.update(
                _is_combined=False,
                _general=general,
                _n_param=n_param,
                _params_info=[[n_est, 1, n_est + 1], [0]],
                _prepared=prepared,
                _model_type=model_info["model_type_dict"],
                _components=model_info["components_dict"],
                _lags_model=model_info["lags_dict"],
                _observations=model_info["observations_dict"],
                _adam_created=model_info["adam_created"],
                _explanatory=model_info["explanatory_dict"],
                _adam_cpp=model_info["result"]["adam_estimated"]["adam_cpp"],
            )
            forecast = member._execute_prediction(interval, level, side)
            mean = mean + forecast.mean.fillna(0) * weight
            if forecast.lower is not None:
                lower = lower + forecast.lower.fillna(0) * weight
            if forecast.upper is not None:
                upper = upper + forecast.upper.fillna(0) * weight

        self._forecast_results = ForecastResult(
            mean=mean.rename("mean"),
            lower=lower if isinstance(lower, pd.DataFrame) else None,
            upper=upper if isinstance(upper, pd.DataFrame) else None,
            level=level,
            side=side,
            interval=interval,
        )
        return self._forecast_results

    def _format_prediction_results(self):
        """
        Format the prediction results into a more user-friendly structure.

        Note: This method is defined but not explicitly called within the ADAM
        class's current public interface (fit, predict, predict_intervals).

        Returns
        -------
        ForecastResult
            Formatted prediction results including point forecasts and intervals.
        """
        return self._forecast_results

    def __str__(self) -> str:
        """
        Return a formatted string representation of the fitted model.

        Returns a comprehensive summary including model type, parameters,
        information criteria, and forecast errors (if holdout was used).

        Returns
        -------
        str
            Formatted model summary
        """
        from smooth.adam_general.core.utils.printing import model_summary

        # Check if model has been fitted
        if not hasattr(self, "_model_type"):
            return f"ADAM(model={self.model}) - not fitted"

        return model_summary(self)

    def __repr__(self) -> str:
        """
        Return a string representation of the ADAM model.

        Returns
        -------
        str
            Brief model representation
        """
        if hasattr(self, "_model_type") and self._model_type:
            return f"ADAM({self.model_name}, fitted=True)"
        return f"ADAM(model={self.model}, fitted=False)"

    def _adam_created_seeded(self):
        """``_adam_created`` with the pristine creator seed head restored.

        ``preparator()`` mirrors the prepared/solved initial states back into
        ``matrices_dict["mat_vt"]`` so the initial-value extraction reports
        them, which leaves the fitted head — not the creator seed — in the
        shared matrices. Any later re-fit from that dict would start the
        backcasting/gradient pass from the wrong seed and profile a different
        likelihood surface. R never sees this: ``vcov.adam`` re-runs ``adam()``
        from scratch, and R's copy-on-modify keeps the caller's ``matVt``
        pristine. Returns a shallow copy so the model's own state is untouched.
        """
        created = dict(self._adam_created)
        seed_head = created.get("mat_vt_seed_head")
        if seed_head is None:
            return created
        mat_vt = np.array(created["mat_vt"], copy=True)
        mat_vt[:, : np.shape(seed_head)[1]] = seed_head
        created["mat_vt"] = np.asfortranarray(mat_vt)
        return created

    def _fisher_information_matrix(self, step_size=None):
        """Observed FI at the estimated coefficients (computed if not cached)."""
        from smooth.adam_general.core.utils.var_covar import fisher_information

        if step_size is None and self.fisher_information_ is not None:
            return self.fisher_information_
        return fisher_information(
            self.coef,
            self._model_type,
            self._components,
            self._lags_model,
            self._adam_created_seeded(),
            self._persistence,
            self._initials,
            self._arima,
            self._explanatory,
            self._phi_internal,
            self._constant,
            self._observations,
            self._occurrence,
            self._general,
            self._profile,
            self._adam_cpp,
            step_size=step_size,
            other_parameter_estimate=self._adam_estimated.get(
                "other_parameter_estimate", False
            ),
        )

    def _opg_covariance(self, step_size=None):
        """OPG / BHHH covariance of the ADAM coefficients, or None.

        The per-observation score is that of the concentrated log-likelihood:
        ``CF(b, return_fitted=True)`` refits at a perturbed ``b`` and returns the
        fitted values and errors, from which the concentrated scale and the
        per-observation density are recomputed (via ``scaler`` /
        ``calculate_likelihood``). Mirrors R's ``covarOPG``. Returns None (so
        vcov falls back to the Hessian) for non-likelihood losses or occurrence
        (intermittent) models, which R also routes to the Hessian.
        """
        from smooth.adam_general.core.utils.cost_functions import CF
        from smooth.adam_general.core.utils.utils import (
            calculate_likelihood,
            gap_log_density,
            scaler,
        )
        from smooth.adam_general.core.utils.var_covar import covar_opg

        if self._general.get("loss") != "likelihood":
            return None
        if self._occurrence.get("occurrence_model", False):
            return None

        obs_dict = self._observations
        ot_logical = np.asarray(obs_dict["ot_logical"]).ravel()
        obs = int(obs_dict["obs_in_sample"])
        y = np.asarray(obs_dict["y_in_sample"]).ravel()
        distribution = self._general.get(
            "distribution_new", self._general.get("distribution", "dnorm")
        )
        e_type = self._model_type["error_type"]
        other = None
        if isinstance(getattr(self, "other", None), dict):
            other = self.other.get(
                "shape", self.other.get("nu", self.other.get("alpha"))
            )
        other_est = self._adam_estimated.get("other_parameter_estimate", False)
        created = self._adam_created_seeded()

        def point_lik_at(b):
            result = CF(
                np.asarray(b, dtype=float),
                self._model_type,
                self._components,
                self._lags_model,
                created,
                self._persistence,
                self._initials,
                self._arima,
                self._explanatory,
                self._phi_internal,
                self._constant,
                self._observations,
                self._profile,
                self._general,
                self._adam_cpp,
                bounds="none",
                other=other,
                otherParameterEstimate=other_est,
                return_fitted=True,
            )
            if not isinstance(result, tuple):
                return None
            fitted, errors, gap, gap_mean, drift_at = result
            fitted = np.asarray(fitted, dtype=float).ravel()
            errors = np.asarray(errors, dtype=float).ravel()
            if not np.all(np.isfinite(fitted)):
                return None
            # An estimated shape is perturbed with the rest of b, as CF reads it
            other_b = abs(float(b[-1])) if other_est else other
            scale = scaler(
                distribution,
                e_type,
                errors[ot_logical],
                fitted[ot_logical],
                int(np.sum(ot_logical)),
                other_b,
                gap_mean[ot_logical],
                gap[ot_logical],
                drift_at,
            )
            # The drift after the periods without an observed size, as in CF
            drift = None if drift_at is None else drift_at(scale)
            if drift is not None and distribution == "dlnorm":
                gap_mean[ot_logical] = 1 - 2 * drift[0] / scale
                gap[ot_logical] = 1 + drift[1] / scale
            lik = np.asarray(
                calculate_likelihood(
                    distribution,
                    e_type,
                    y[ot_logical],
                    fitted[ot_logical].reshape(-1, 1),
                    scale,
                    other_b,
                    gap_mean[ot_logical].reshape(-1, 1),
                    gap[ot_logical].reshape(-1, 1),
                ),
                dtype=float,
            ).ravel()
            if drift is not None and distribution != "dlnorm":
                lik = gap_log_density(
                    y[ot_logical], fitted[ot_logical], scale, distribution, *drift[:2]
                )
            vec = np.zeros(obs, dtype=float)
            vec[ot_logical] = lik
            if not np.all(np.isfinite(vec)):
                return None
            return vec

        return covar_opg(
            np.asarray(self.coef, dtype=float),
            point_lik_at,
            obs,
            float(self.loglik),
            step_size,
        )

    def vcov(
        self,
        type=None,
        bootstrap=False,
        heuristics=None,
        step_size=None,
        **boot_kwargs,  # noqa: A002
    ):
        """Variance-covariance matrix of the estimated parameters.

        Mirrors R's ``vcov.adam``. ``type`` selects the estimator: ``"opg"`` (the
        default, the OPG/BHHH covariance built from the per-observation scores,
        PSD by construction and finite at boundary estimates), ``"hessian"`` (the
        observed Fisher Information) or ``"bootstrap"``.

        Parameters
        ----------
        type : {"opg", "hessian", "bootstrap"}, optional
            Covariance estimator; defaults to ``"opg"``.
        bootstrap : bool, default=False
            Deprecated alias for ``type="bootstrap"`` (warns).
        heuristics : float, optional
            If given, returns ``diag(abs(coef) * heuristics)``.
        step_size : float, optional
            Finite-difference step.
        **boot_kwargs
            Forwarded to :meth:`coefbootstrap` for the bootstrap type.

        Returns
        -------
        pandas.DataFrame
            Covariance matrix indexed/columned by :attr:`coef_names`.
        """
        from smooth.adam_general.core.utils.var_covar import (
            covariance_frame,
            resolve_covar_type,
        )

        self._check_is_fitted()
        return covariance_frame(
            self,
            resolve_covar_type(type, bootstrap),
            heuristics,
            step_size,
            **boot_kwargs,
        )

    def _persistence_index(self, name):
        """vec_g row for a named persistence parameter (alpha/beta/gamma*/delta*)."""
        n_ets = self._components["components_number_ets"]
        n_nonseas = self._components["components_number_ets_non_seasonal"]
        n_arima = self._components.get("components_number_arima", 0)
        if name == "alpha":
            return 0
        if name == "beta":
            return 1
        if name.startswith("gamma"):
            digits = "".join(ch for ch in name if ch.isdigit())
            i = int(digits) - 1 if digits else 0
            return n_nonseas + i
        if name.startswith("delta"):
            digits = "".join(ch for ch in name if ch.isdigit())
            i = int(digits) - 1 if digits else 0
            return n_ets + n_arima + i
        raise ValueError(f"Unknown persistence parameter: {name}")

    def confint(
        self,
        parm=None,
        level=0.95,
        type=None,  # noqa: A002
        bootstrap=False,
        step_size=None,
        **boot_kwargs,
    ):
        """Confidence intervals for the estimated parameters.

        Mirrors R's ``confint.adam``: standard errors from :meth:`vcov`,
        t-interval half-widths (with R's asymmetric degrees of freedom), then
        clamping to the admissible region for ETS smoothing parameters
        (``bounds="usual"`` or ``"admissible"``), multiplicative initial states,
        and ARIMA AR/MA parameters. With ``bootstrap=True`` the intervals are
        the empirical quantiles of the replicate matrix returned by
        :meth:`coefbootstrap` (no clamping / no t-quantile).

        Parameters
        ----------
        parm : str or sequence of str, optional
            Subset of names to return.
        level : float, default=0.95
            Confidence level.
        bootstrap : bool, default=False
            Switch to empirical-quantile intervals via :meth:`coefbootstrap`.
        step_size : float, optional
            Finite-difference step forwarded to :meth:`vcov` for the
            Fisher-based path. Ignored when ``bootstrap=True``.
        **boot_kwargs
            Forwarded to :meth:`coefbootstrap` (``nsim``, ``size``, …).

        Returns
        -------
        pandas.DataFrame
            Columns ``["S.E.", "<lo>%", "<hi>%"]`` indexed by :attr:`coef_names`.
        """
        from smooth.adam_general.core.utils.var_covar import (
            confint_frame,
            resolve_covar_type,
        )

        self._check_is_fitted()
        return confint_frame(
            self,
            parm,
            level,
            resolve_covar_type(type, bootstrap),
            step_size,
            **boot_kwargs,
        )

    def _eigen_static_args(self):
        """Static arguments forwarded to ``eigen_bounds``/``eigen_values``."""
        regressors = self._explanatory.get("regressors") or self._general.get(
            "regressors", "use"
        )
        xreg_model = self._explanatory.get("xreg_model", False)
        transition = self._prepared.get("transition", self._adam_created["mat_f"])
        measurement = self._prepared.get("measurement", self._adam_created["mat_wt"])
        return dict(
            transition=np.asarray(transition, dtype=float),
            measurement=np.asarray(measurement, dtype=float),
            lags_model_all=self._lags_model["lags_model_all"],
            xreg_model=xreg_model,
            obs_in_sample=self._observations["obs_in_sample"],
            has_delta=bool(xreg_model and regressors == "adapt"),
            xreg_number=self._explanatory.get("xreg_number", 0),
            constant_required=self._constant.get("constant_required", False),
        )

    def _clamp_confint_offsets(self, names, params, lo, hi):
        """Clamp confint half-width offsets to the admissible region in place.

        Mutates the ``lo`` / ``hi`` arrays so that ``param + lo`` and
        ``param + hi`` stay inside the feasible ETS/ARIMA region (mirrors the
        clamping block of R's ``confint.adam``). Extracted out of
        :meth:`confint` so :class:`~smooth.adam_general.core.omg.OMG` can apply
        the same per-sub-model clamping to slices of a joint CI half-width.
        """
        from smooth.adam_general.core.utils.bounds import (
            arima_parameter_bounds,
            eigen_bounds,
        )

        idx = {name: i for i, name in enumerate(names)}
        bounds_type = self._general.get("bounds", "usual")
        ets_model = self._model_type.get("ets_model", False)
        arima_model = self._arima.get("arima_model", False)
        model_code = self.model_type

        if ets_model:
            vec_g = np.asarray(self._adam_created["vec_g"], dtype=float).ravel()
            static_args = self._eigen_static_args()

            def _eig(name):
                return eigen_bounds(vec_g, self._persistence_index(name), **static_args)

            if bounds_type == "usual":
                if "alpha" in idx:
                    a = idx["alpha"]
                    lo[a] = max(-params[a], lo[a])
                    hi[a] = min(1 - params[a], hi[a])
                if "beta" in idx:
                    b = idx["beta"]
                    lo[b] = max(-params[b], lo[b])
                    alpha_val = params[idx["alpha"]] if "alpha" in idx else vec_g[0]
                    hi[b] = min(alpha_val - params[b], hi[b])
                for name in [g for g in names if g.startswith("gamma")]:
                    gi = idx[name]
                    lo[gi] = max(-params[gi], lo[gi])
                    alpha_val = params[idx["alpha"]] if "alpha" in idx else vec_g[0]
                    hi[gi] = min((1 - alpha_val) - params[gi], hi[gi])
                for name in [d for d in names if d.startswith("delta")]:
                    di = idx[name]
                    lo[di] = max(-params[di], lo[di])
                    hi[di] = min(1 - params[di], hi[di])
                if "phi" in idx:
                    p = idx["phi"]
                    lo[p] = max(-params[p], lo[p])
                    hi[p] = min(1 - params[p], hi[p])
            elif bounds_type == "admissible":
                for name in names:
                    if (
                        name == "alpha"
                        or name == "beta"
                        or name.startswith(("gamma", "delta"))
                    ):
                        b1, b2 = _eig(name)
                        k = idx[name]
                        lo[k] = max(b1 - params[k], lo[k])
                        hi[k] = min(b2 - params[k], hi[k])

            # Multiplicative initial-state restrictions (both bounds >= -param).
            trend_mult = len(model_code) >= 2 and model_code[1] == "M"
            season_mult = len(model_code) >= 1 and model_code[-1] == "M"
            if trend_mult and "trend" in idx:
                t = idx["trend"]
                lo[t] = max(-params[t], lo[t])
                hi[t] = max(-params[t], hi[t])
            if season_mult:
                for name in [s for s in names if s.startswith("seasonal")]:
                    s = idx[name]
                    lo[s] = max(-params[s], lo[s])
                    hi[s] = max(-params[s], hi[s])

        if arima_model and bounds_type != "none":
            ar_bounds = arima_parameter_bounds(
                names, params, self._arima, self._lags_model["lags"]
            )
            for name, (lower, upper) in ar_bounds.items():
                k = idx[name]
                lo[k] = max(lower - params[k], lo[k])
                hi[k] = min(upper - params[k], hi[k])

    def summary(self, level: float = 0.95, digits: int = 4, type=None):  # noqa: A002
        """
        Generate a coefficient-table summary of the fitted model.

        Mirrors R's ``summary.adam``: returns an object whose printed form is a
        table of estimates with standard errors, confidence intervals and
        significance marks, plus the error scale, sample size, parameter counts
        and information criteria. This is distinct from ``print(model)`` /
        ``str(model)``, which give the concise ``print.adam``-style report.

        Parameters
        ----------
        level : float, default=0.95
            Confidence level for the coefficient intervals.
        digits : int, default=4
            Number of decimal places for numeric output.
        type : {"opg", "hessian", "bootstrap"}, optional
            Covariance estimator for the standard errors; defaults to ``"opg"``.

        Returns
        -------
        ADAMSummary
            Printable summary object (``print(model.summary())``).

        Examples
        --------
        >>> model = ADAM(model="AAN")
        >>> model.fit(y)
        >>> print(model.summary())
        """
        from smooth.adam_general.core.utils.printing import ADAMSummary

        self._check_is_fitted()
        return ADAMSummary(self, level=level, digits=digits, type=type)

    def coefbootstrap(
        self,
        nsim: int = 1000,
        size: Optional[int] = None,
        replace: bool = False,
        prob: Optional[NDArray] = None,
        parallel: Union[bool, int] = False,
        method: str = "cr",
        seed: Optional[int] = None,
        verbose: bool = False,
    ):
        """Bootstrap the coefficient sampling distribution by refitting subsamples.

        Mirrors R's ``coefbootstrap.adam`` (R/adam.R:4850-5113). Draws ``nsim``
        case-resamples of the in-sample series, refits the same model on each,
        and returns the empirical covariance / replicate matrix. The dispatch
        in :meth:`vcov` and :meth:`confint` forwards ``bootstrap=True`` here.

        Parameters
        ----------
        nsim : int, default=1000
            Number of bootstrap replicates.
        size : int, optional
            Subsample size per replicate. Defaults to ``floor(0.75 * nobs)``,
            matching R.
        replace : bool, default=False
            Resample with replacement.
        prob : array-like, optional
            Sampling probabilities per observation (uniform if ``None``).
        parallel : bool or int, default=False
            ``True`` runs replicates in parallel via ``joblib.Parallel``
            (``cpu_count - 1`` workers). An integer specifies the exact
            worker count. Requires the optional ``joblib`` dependency
            (``pip install joblib`` or ``pip install "smooth[parallel]"``);
            if ``joblib`` is not importable, a one-line warning is emitted
            and the call falls back to a serial loop.
        method : {"cr", "dsr"}, default="cr"
            ``"cr"`` is case resampling (the implemented path). ``"dsr"``
            (data-shape replication, R's ``greybox::dsrboot``) raises
            ``NotImplementedError``.
        seed : int, optional
            Seed for the :class:`numpy.random.Generator` used to draw indices.
            Makes the result reproducible (same indices in serial and
            parallel modes — the optimiser is deterministic given a fixed
            sample).
        verbose : bool, default=False
            Print a one-line progress message every 10% of replicates (in
            parallel mode, forwards ``verbose=10`` to ``joblib.Parallel``).

        Returns
        -------
        smooth.adam_general.core.utils.bootstrap.BootstrapResult
            Container with ``.vcov``, ``.coefficients``, ``.method``,
            ``.nsim``, ``.nsim_effective``, ``.size``, ``.time_elapsed``, …
            Mirrors R's ``"bootstrap"`` S3 class. ``.parallel`` reflects
            whether parallel execution actually ran (``False`` when we
            fell back due to a missing ``joblib``).

        Notes
        -----
        Replicates whose refit fails (non-convergence, mismatched parameter
        count) are dropped silently; ``result.nsim_effective`` reports the
        count that contributed to the variance estimate.

        With external regressors (``X``), each replicate is refitted on its rows of
        ``y`` and of the regressors of the model (those selected with
        ``regressors="select"``, used as they are), as R.

        Examples
        --------
        >>> m = ADAM(model="ANN").fit(y)
        >>> b = m.coefbootstrap(nsim=50, seed=42)
        >>> b.vcov.shape
        (1, 1)
        """
        import time as _time
        from functools import partial

        from smooth.adam_general.core.utils.bootstrap import (
            _build_result,
            case_resample_indices,
            run_replicates,
            time_series_sample_indices,
        )

        self._check_is_fitted()

        if method not in ("cr", "dsr"):
            raise ValueError(f"method must be 'cr' or 'dsr', got {method!r}.")
        if method == "dsr":
            raise NotImplementedError(
                "method='dsr' requires greybox.dsrboot which is not yet "
                "available in Python; use method='cr'."
            )
        nobs = int(self.nobs)
        if size is None:
            size = max(int(np.floor(0.75 * nobs)), 1)
        size = int(size)
        if size < 2:
            raise ValueError(f"size={size} too small; need at least 2 observations.")

        rng = np.random.default_rng(seed)
        initial_type = (
            (self._initials or {}).get("initial_type")
            if hasattr(self, "_initials")
            else None
        )
        original_coef_names = list(self.coef_names)
        k = len(original_coef_names)
        model_spec = self._model_type.get("model") or self.model

        # R's sampler picks variable-length contiguous windows for
        # time-series models. ``size`` is honoured only on the
        # ``regressionPure`` path (none of the supported Python models
        # currently exercise that path — pure-regression ADAM is a future
        # feature). For now, always use the time-series sampler.
        lags = (
            self._lags_model.get("lags_model_all", [1])
            if hasattr(self, "_lags_model")
            else [1]
        )
        max_lag = int(np.max(lags)) if len(lags) else 1
        # Match R: obsMinimum = max(lags, nVariables) + 2.
        obs_minimum = max(max_lag, k) + 2
        if obs_minimum >= nobs:
            raise ValueError(
                f"Not enough observations to do case-resampling bootstrap "
                f"(obs_minimum={obs_minimum}, nobs={nobs}). R warns and "
                "falls back to method='dsr' here, which is not yet ported."
            )
        change_origin = initial_type in ("backcasting", "complete", "gradient")
        if replace or prob is not None:
            # User explicitly asked for iid-style sampling; honour it.
            idx_list = list(case_resample_indices(nobs, size, nsim, replace, prob, rng))
        else:
            idx_list = time_series_sample_indices(
                nobs, nsim, obs_minimum, change_origin, rng
            )

        # OM has its own ``_config`` shape (already includes ``model`` and
        # the occurrence flag) and must round-trip through ``OM.fit`` to
        # rebuild the occurrence machinery — refitting as a plain ADAM
        # would ignore the occurrence model. ADAM (and ES/MSARIMA, which
        # inherit) use the plain ADAM path.
        from smooth.adam_general.core.om import OM

        if self._model_type.get("ces_model", False):
            # CES is refitted with its own arguments, as R's ces() with its call
            refit_cls_name = "CES"
            refit_kwargs = {key: value for key, value in self._config.items()}
            include_model_kwarg = False
        elif isinstance(self, OM):
            refit_cls_name = "OM"
            refit_kwargs = {key: value for key, value in self._config.items()}
            include_model_kwarg = False  # already inside ``_config``
        else:
            refit_cls_name = "ADAM"
            refit_kwargs = {key: value for key, value in self._config.items()}
            include_model_kwarg = True
        refit_kwargs["holdout"] = False
        refit_kwargs.setdefault("verbose", 0)
        # The regressors of the model, used as they are; the outliers are not
        # detected again, as in R
        xreg = None
        if self._explanatory.get("xreg_model", False):
            xreg = np.asarray(self._explanatory["xreg_data"], dtype=float)[:nobs]
            if refit_kwargs.get("regressors") == "select":
                refit_kwargs["regressors"] = "use"
        if "outliers" in refit_kwargs:
            refit_kwargs["outliers"] = "ignore"
        # As R, each refit starts from the estimates and is not bounded
        start = np.asarray(self.coef, dtype=float)
        refit_kwargs["nlopt_kwargs"] = {
            **(getattr(self, "nlopt_kwargs", None) or {}),
            "B": start,
            "lb": np.full(start.shape, -np.inf),
            "ub": np.full(start.shape, np.inf),
        }

        # The provided occurrence or probabilities: each refit takes those of its
        # observations, without a horizon
        occurrence = None
        provided = self._occurrence.get("occurrence")
        if isinstance(provided, str) and provided == "provided":
            occurrence = np.asarray(self._occurrence["p_fitted"], dtype=float)
            refit_kwargs["h"] = 0

        actuals = np.asarray(self.actuals, dtype=float)
        # A scale model fitted in logs (sm()) is refitted to the logarithms
        if self._log_model:
            actuals = np.log(actuals)

        # ``functools.partial`` over the top-level worker is picklable —
        # joblib needs that. Same callable works in serial mode too.
        worker = partial(
            _adam_refit_one_replicate,
            actuals,
            xreg,
            occurrence,
            idx_list,
            refit_cls_name,
            model_spec,
            refit_kwargs,
            k,
            include_model_kwarg,
        )

        t0 = _time.time()
        replicate_coefs, parallel_used = run_replicates(
            worker,
            nsim=nsim,
            parallel=parallel,
            verbose=verbose,
            label="coefbootstrap",
        )
        elapsed = _time.time() - t0

        return _build_result(
            replicate_coefs,
            original_coef_names,
            method=method,
            nsim=nsim,
            size=size,
            replace=replace,
            prob=prob,
            parallel=parallel_used,
            model=str(model_spec),
            time_elapsed=elapsed,
        )

    def reapply(
        self,
        nsim: int = 1000,
        type=None,  # noqa: A002
        bootstrap: bool = False,
        heuristics: Optional[float] = None,
        seed: Optional[int] = None,
        **vcov_kwargs,
    ):
        """Re-run the model on the in-sample data for ``nsim`` parameter draws.

        Python port of R's ``reapply.adam`` (R/reapply.R:87-778). Samples
        ``nsim`` parameter vectors from a multivariate normal centred on
        :attr:`coef` with covariance from :meth:`vcov`, clips each draw to
        the admissible region, then re-runs the shared C++ ADAM kernel
        (``adamCore::reapply``) once per draw. The resulting per-draw
        fitted paths, states, transition / measurement matrices,
        persistence vectors, and final profiles are returned in a
        :class:`~smooth.adam_general.core.utils.reapply.ReapplyResult`
        with array shapes matching R exactly.

        Parameters
        ----------
        nsim : int, default=1000
            Number of parameter draws.
        bootstrap : bool, default=False
            Forwarded to :meth:`vcov`. ``True`` uses the empirical
            covariance from :meth:`coefbootstrap` instead of the analytical
            inverse-Fisher matrix.
        heuristics : float, optional
            Forwarded to :meth:`vcov` — heuristic diagonal proportion
            (``vcov = diag(|coef| * heuristics)``) when set.
        seed : int, optional
            Seed for the MVN sampler. Makes the draw reproducible.
        **vcov_kwargs
            Forwarded to :meth:`vcov` (``step_size``, bootstrap kwargs).

        Returns
        -------
        ReapplyResult
            Container with ``time_elapsed``, ``y``, ``states`` ``(c, n+L,
            nsim)``, ``refitted`` ``(n, nsim)``, ``fitted``, ``model``,
            ``transition`` ``(c, c, nsim)``, ``measurement`` ``(n, c,
            nsim)``, ``persistence`` ``(c, nsim)``, ``profile`` ``(c, L,
            nsim)``, ``random_parameters`` ``(nsim, k)`` and ``nsim``.

        Notes
        -----
        Covers ETS (with ``bounds="usual"``, ``"admissible"`` or
        ``"none"``), pure / mixed ARIMA models and external regressors
        (``X``), whose drawn coefficients start their states.
        """
        import time as _time

        from smooth.adam_general.core.utils.reapply import (
            ReapplyResult,
            sampling_vcov,
        )

        self._check_is_fitted()
        t0 = _time.time()

        # 1. Sampling covariance + PSD repair (R/reapply.R:95-115).
        # R forwards ``nsim=nsim`` to ``vcov`` when ``bootstrap=TRUE`` so
        # the bootstrap covariance uses the same replicate count as the
        # reapply MVN draw (R/reapply.R:95).
        from smooth.adam_general.core.utils.var_covar import resolve_covar_type

        cov_type = resolve_covar_type(type, bootstrap)
        vcov_call_kwargs = dict(vcov_kwargs)
        if cov_type == "bootstrap" and "nsim" not in vcov_call_kwargs:
            vcov_call_kwargs["nsim"] = nsim
        vcov_df = self.vcov(type=cov_type, heuristics=heuristics, **vcov_call_kwargs)
        coef = np.asarray(self.coef, dtype=float)
        coef_names = list(self.coef_names)
        vcov_arr = sampling_vcov(vcov_df)

        # 2. MVN sample (R/reapply.R:251)
        rng = np.random.default_rng(seed)
        random_parameters = rng.multivariate_normal(mean=coef, cov=vcov_arr, size=nsim)

        # 3. ETS smoothing-parameter clipping (R/reapply.R:254-333).
        # ``bounds="usual"`` uses closed-form clamps; ``bounds="admissible"``
        # uses eigenvalue-derived bounds via the same ``eigen_bounds()``
        # helper that ``confint`` already relies on.
        idx = {nm: i for i, nm in enumerate(coef_names)}
        bounds_mode = self._general.get("bounds", "usual")
        ets_model = self._model_type.get("ets_model", True)
        if ets_model and bounds_mode == "usual":
            _clip_ets_usual_smoothing(random_parameters, idx)
        elif ets_model and bounds_mode == "admissible":
            from smooth.adam_general.core.utils.bounds import eigen_bounds

            vec_g_eig = np.asarray(self._adam_created["vec_g"], dtype=float).ravel()
            static_args = self._eigen_static_args()
            for nm in ("alpha", "beta"):
                if nm in idx:
                    lo, hi = eigen_bounds(
                        vec_g_eig, self._persistence_index(nm), **static_args
                    )
                    np.clip(
                        random_parameters[:, idx[nm]],
                        lo,
                        hi,
                        out=random_parameters[:, idx[nm]],
                    )
            for nm in [k for k in idx if k.startswith("gamma")]:
                lo, hi = eigen_bounds(
                    vec_g_eig, self._persistence_index(nm), **static_args
                )
                np.clip(
                    random_parameters[:, idx[nm]],
                    lo,
                    hi,
                    out=random_parameters[:, idx[nm]],
                )
            # phi (damping) stays in [0, 1] regardless of bounds mode.
            if "phi" in idx:
                np.clip(
                    random_parameters[:, idx["phi"]],
                    0.0,
                    1.0,
                    out=random_parameters[:, idx["phi"]],
                )
        # Multiplicative-state positivity check runs unconditionally
        # (R/reapply.R:324-333 — outside the bounds-mode switch).
        if ets_model:
            _clip_ets_multiplicative_states(random_parameters, idx, self._model_type)
        _clip_deltas(random_parameters, idx)

        # 3c. The smoothing parameters of CES (R/reapply.R): the bounds of each
        # with the others at their values, as R's cesBounds()
        ces_model = self._model_type.get("ces_model", False)
        if ces_model:
            from smooth.adam_general.core.utils.bounds import ces_bounds

            vec_g_eig = np.asarray(self._adam_created["vec_g"], dtype=float).ravel()
            for nm in [n for n in coef_names if n.startswith(("alpha_", "beta"))]:
                lo, hi = ces_bounds(
                    coef, coef_names, idx[nm], vec_g_eig, **self._eigen_static_args()
                )
                np.clip(
                    random_parameters[:, idx[nm]],
                    lo,
                    hi,
                    out=random_parameters[:, idx[nm]],
                )

        # 3b. Stationarity and invertibility of the ARMA factors (R/reapply.R)
        arima_model = self._model_type.get("arima_model", False)
        non_zero_ari = np.atleast_2d(np.asarray(self._arima.get("non_zero_ari", [])))
        non_zero_ma = np.atleast_2d(np.asarray(self._arima.get("non_zero_ma", [])))
        if arima_model and bounds_mode != "none":
            from smooth.adam_general.core.utils.bounds import arima_parameter_bounds

            lags = self._lags_model["lags"]
            ar_bounds = arima_parameter_bounds(
                self.coef_names, self.coef, self._arima, lags
            )
            for name, (lower, upper) in ar_bounds.items():
                col = idx[name]
                np.clip(
                    random_parameters[:, col],
                    lower,
                    upper,
                    out=random_parameters[:, col],
                )

        # 4. Build the per-draw cubes (R/reapply.R:447-469)
        n = int(self.nobs)
        states_2d = np.asarray(self.states, dtype=np.float64)
        n_components, n_states_time = states_2d.shape
        L = int(self._lags_model["lags_model_max"])
        # R's $states is [obsInSample + lagsModelMax, nComponents]; Python's
        # ``self.states`` is its transpose, so we already have the cube-
        # friendly (c, n+L) layout.
        if n_states_time != n + L:
            # Older fits may have stored ``n + 1`` instead of ``n + L``;
            # pad / truncate so the C++ kernel sees the full grid.
            arr_vt_seed = np.zeros((n_components, n + L))
            cols = min(n_states_time, n + L)
            arr_vt_seed[:, :cols] = states_2d[:, :cols]
        else:
            arr_vt_seed = states_2d

        # Build cubes via ``np.zeros + slice assignment``. ``np.repeat`` +
        # ``.astype(order="F")`` produces an array whose stride metadata
        # carma's arma::cube view interprets in a way that triggers heap
        # corruption when chained across multiple reapply calls (sequential
        # ADAM models in one process). The zeros-then-fill pattern matches
        # the proven simulator path (``intervals.py:493-507``).
        arr_vt = np.zeros((n_components, n + L, nsim), order="F")
        for i in range(nsim):
            arr_vt[:, :, i] = arr_vt_seed
        transition_seed = np.asarray(self.transition, dtype=np.float64)
        arr_f = np.zeros(transition_seed.shape + (nsim,), order="F")
        for i in range(nsim):
            arr_f[:, :, i] = transition_seed
        measurement_seed = np.asarray(self.measurement, dtype=np.float64)
        arr_wt = np.zeros(measurement_seed.shape + (nsim,), order="F")
        for i in range(nsim):
            arr_wt[:, :, i] = measurement_seed

        vec_g_seed = np.asarray(
            self._prepared.get("vec_g", self._adam_created["vec_g"]),
            dtype=np.float64,
        ).ravel()
        if len(vec_g_seed) != n_components:
            # Pad with zeros (failsafe for xreg-with-no-deltas case, R 132-135)
            vec_g_seed = np.concatenate(
                [vec_g_seed, np.zeros(n_components - len(vec_g_seed))]
            )
        mat_g = np.zeros((n_components, nsim), order="F")
        for i in range(nsim):
            mat_g[:, i] = vec_g_seed

        # 5. Fill cubes from random_parameters (R/reapply.R:471-743).
        #    Phase 1: ETS-only. ``k`` mirrors R's column-stride counter.
        k = 0
        ets_model = self._model_type.get("ets_model", True)
        if ets_model:
            if "alpha" in idx:
                mat_g[0, :] = random_parameters[:, idx["alpha"]]
                k += 1
            if "beta" in idx:
                mat_g[1, :] = random_parameters[:, idx["beta"]]
                k += 1
            gamma_names = [nm for nm in coef_names if nm.startswith("gamma")]
            if gamma_names:
                n_nonseas = self._components["components_number_ets_non_seasonal"]
                for j, nm in enumerate(gamma_names):
                    mat_g[n_nonseas + j, :] = random_parameters[:, idx[nm]]
                k += len(gamma_names)
            if "phi" in idx:
                phi_vals = random_parameters[:, idx["phi"]]
                arr_f[0, 1, :] = phi_vals
                arr_f[1, 1, :] = phi_vals
                arr_wt[:, 1, :] = phi_vals[np.newaxis, :]
                k += 1

        # 5d. The transition and persistence of CES (R/reapply.R): each complex
        # parameter (alpha_0, alpha_1), and (beta_0, beta_1) of the full seasonality,
        # gives a pair of states; the real beta of the partial one is a persistence
        if ces_model:
            pairs = [("alpha_0", "alpha_1"), ("beta_0", "beta_1")]
            row = 0
            for first, second in pairs:
                # The seasonal states follow the level and potential, also with a
                # provided a
                row = 2 if first == "beta_0" else row
                names0 = [n for n in coef_names if n.startswith(first)]
                names1 = [n for n in coef_names if n.startswith(second)]
                for name0, name1 in zip(names0, names1):
                    draws0 = random_parameters[:, idx[name0]]
                    draws1 = random_parameters[:, idx[name1]]
                    arr_f[row, row + 1, :] = draws1 - 1
                    arr_f[row + 1, row + 1, :] = 1 - draws0
                    mat_g[row, :] = draws0 - draws1
                    mat_g[row + 1, :] = draws0 + draws1
                    row += 2
            betas = [n for n in coef_names if n == "beta" or n.startswith("beta[")]
            for i, name in enumerate(betas):
                mat_g[2 + i, :] = random_parameters[:, idx[name]]

        # 5b. ARIMA polynomial fill into arr_f and mat_g (R/reapply.R:554-634).
        # For each parameter draw, call ``polynomialise`` to expand the
        # sampled phi / theta vector into AR / I / ARI / MA polynomials,
        # then write the relevant entries into ``arr_f`` / ``mat_g``.
        ar_orders_padded: list = []
        i_orders_padded: list = []
        ma_orders_padded: list = []
        lags_arima: list = []
        arma_params_arr: NDArray = np.zeros(0, dtype=float)
        ar_estimate = False
        ma_estimate = False
        poly_index = -1
        n_arma = 0
        if arima_model:
            ar_orders_padded = list(self._arima["ar_orders"])
            i_orders_padded = list(self._arima["i_orders"])
            ma_orders_padded = list(self._arima["ma_orders"])
            lags_arima = list(self._lags_model.get("lags") or [1])
            arma_params_arr = np.asarray(
                self._arima.get("arma_parameters") or [], dtype=float
            ).ravel()

            max_order = max(
                len(ar_orders_padded),
                len(i_orders_padded),
                len(ma_orders_padded),
                len(lags_arima),
            )
            ar_orders_padded += [0] * (max_order - len(ar_orders_padded))
            i_orders_padded += [0] * (max_order - len(i_orders_padded))
            ma_orders_padded += [0] * (max_order - len(ma_orders_padded))
            if len(lags_arima) != max_order:
                lags_new = lags_arima + [0] * (max_order - len(lags_arima))
                ar_orders_padded = [
                    a for a, lv in zip(ar_orders_padded, lags_new) if lv != 0
                ]
                i_orders_padded = [
                    a for a, lv in zip(i_orders_padded, lags_new) if lv != 0
                ]
                ma_orders_padded = [
                    a for a, lv in zip(ma_orders_padded, lags_new) if lv != 0
                ]

            ar_estimate = any(nm.startswith("phi") and len(nm) > 3 for nm in coef_names)
            ma_estimate = any(nm.startswith("theta") for nm in coef_names)
            n_arma = sum(o for o in ar_orders_padded) * int(ar_estimate) + sum(
                o for o in ma_orders_padded
            ) * int(ma_estimate)

            if ar_estimate or ma_estimate:
                phi_pos = [
                    i
                    for i, nm in enumerate(coef_names)
                    if nm.startswith("phi") and len(nm) > 3
                ]
                theta_pos = [
                    i for i, nm in enumerate(coef_names) if nm.startswith("theta")
                ]
                candidates = phi_pos + theta_pos
                poly_index = min(candidates) - 1 if candidates else -1

            from smooth.adam_general.core.utils.polynomials import (
                adam_polynomialiser,
            )

            n_ets_arima = self._components["components_number_ets"]
            n_arima_comp = self._components["components_number_arima"]

            for s in range(nsim):
                b_slice = random_parameters[s, poly_index + 1 : poly_index + 1 + n_arma]
                polys = adam_polynomialiser(
                    adam_cpp=self._adam_cpp,
                    B=b_slice,
                    ar_orders=ar_orders_padded,
                    i_orders=i_orders_padded,
                    ma_orders=ma_orders_padded,
                    ar_estimate=bool(ar_estimate),
                    ma_estimate=bool(ma_estimate),
                    arma_parameters=arma_params_arr,
                    lags=lags_arima,
                )
                ari_poly = polys["ari_polynomial"]
                ma_poly = polys["ma_polynomial"]
                # The persistence from zero: it holds the fitted one
                mat_g[n_ets_arima : n_ets_arima + n_arima_comp, s] = 0.0
                if non_zero_ari.size:
                    for row in non_zero_ari:
                        arr_f[
                            n_ets_arima + int(row[1]),
                            n_ets_arima : n_ets_arima + n_arima_comp,
                            s,
                        ] = -ari_poly[int(row[0])]
                        mat_g[n_ets_arima + int(row[1]), s] = -ari_poly[int(row[0])]
                if non_zero_ma.size:
                    for row in non_zero_ma:
                        mat_g[n_ets_arima + int(row[1]), s] += ma_poly[int(row[0])]
            k += n_arma

        # 5c. xreg delta fill (R/reapply.R:548-552).
        # Only relevant when ``regressors="adapt"`` — that's the mode
        # that gives each xreg a persistence parameter. For ``"use"``
        # there are no delta names in ``coef_names`` and this is a
        # no-op.
        xreg_model = self._explanatory.get("xreg_model", False)
        delta_names = [nm for nm in coef_names if nm.startswith("delta")]
        if xreg_model and delta_names:
            n_ets_for_xreg = self._components["components_number_ets"]
            n_arima_for_xreg = self._components["components_number_arima"]
            for i, nm in enumerate(delta_names):
                mat_g[n_ets_for_xreg + n_arima_for_xreg + i, :] = random_parameters[
                    :, idx[nm]
                ]
            k += len(delta_names)

        # 6. Fill the profile array (R/reapply.R:637-674), from the profile the fit
        # started from (R's $profileInitial) where it differs from the states
        profiles_recent_array = _build_profiles_array(arr_vt_seed, L, nsim)
        head = self._simulate_state_head(L)
        if head is not None:
            profiles_recent_array[:, :L, :] = np.asarray(head, dtype=float)[:, :L, None]
        j = 0
        if ets_model:
            j += 1
            if "level" in idx:
                profiles_recent_array[j - 1, 0, :] = random_parameters[:, idx["level"]]
                k += 1
            if "trend" in idx:
                profiles_recent_array[j, 0, :] = random_parameters[:, idx["trend"]]
                j += 1
                k += 1
            seasonal_names = [nm for nm in coef_names if nm.startswith("seasonal")]
            if seasonal_names:
                # Two layouts mirror R's: ``seasonal_i`` (single seasonality)
                # and ``seasonalX_i`` (multiple). Group by the prefix.
                groups: dict[str, list[str]] = {}
                for nm in seasonal_names:
                    prefix = nm.rsplit("_", 1)[0]
                    groups.setdefault(prefix, []).append(nm)
                lags_seasonal = self._lags_model.get("lags_model_seasonal", [])
                stype = self._model_type.get("season_type", "N")
                for s_idx, (_prefix, members) in enumerate(groups.items()):
                    lag_s = int(lags_seasonal[s_idx])
                    # First ``lag_s - 1`` seasonal slots are free parameters;
                    # the lag-th is closed by sum-to-zero (A) or product-to-1 (M).
                    cols = [random_parameters[:, idx[nm]] for nm in members]
                    arr = np.column_stack(cols)  # (nsim, lag_s - 1)
                    profiles_recent_array[j, : lag_s - 1, :] = arr.T
                    if stype == "A":
                        profiles_recent_array[j, lag_s - 1, :] = -arr.sum(axis=1)
                    elif stype == "M":
                        profiles_recent_array[j, lag_s - 1, :] = 1.0 / np.prod(
                            arr, axis=1
                        )
                    j += 1
                k += sum(len(v) for v in groups.values())
        # The rows after ETS, whichever of its initials were estimated; those after
        # the states of CES, whose initials R does not draw
        j = self._components["components_number_ets"] if ets_model else 0
        if ces_model:
            j = self._components["components_number_arima"]

        # 6b. ARIMA profile fill (R/reapply.R). The estimated initials (none for
        # backcasting / complete) are held by the last ARIMA state.
        if arima_model:
            arima_initial_index = [
                i for i, nm in enumerate(coef_names) if nm.startswith("ARIMAState")
            ]
            initial_arima_number = len(arima_initial_index)
            n_ets_arima = self._components["components_number_ets"]
            n_arima_comp = self._components["components_number_arima"]
            if initial_arima_number > 0:
                profiles_recent_array[
                    n_ets_arima + n_arima_comp - 1, :initial_arima_number, :
                ] = random_parameters[:, arima_initial_index].T
            j = n_ets_arima + n_arima_comp
            k += initial_arima_number

        # 6b. xreg profile fill (R/reapply.R:730-740).
        # Each xreg parameter, named after its variable, carries its
        # initial coefficient on the profile row that follows the ETS +
        # ARIMA blocks. For numeric xreg ``estimated`` is all-ones and
        # ``missing`` is all-zeros; factor levels with one missing
        # category get the negative-sum normalisation per R lines
        # 735-737. ``xreg_parameters_missing`` / ``_included`` are
        # populated by the checker for factor inputs; numeric-only
        # fits leave them ``None`` and we default to "all included".
        if xreg_model:
            estimated_raw = self._explanatory.get("xreg_parameters_estimated")
            if estimated_raw is None:
                xreg_number = int(self._explanatory.get("xreg_number", 0))
                estimated = np.ones(xreg_number, dtype=int)
            else:
                estimated = np.asarray(estimated_raw, dtype=int)
            missing_raw = self._explanatory.get("xreg_parameters_missing")
            if missing_raw is None:
                missing = np.zeros(len(estimated), dtype=int)
            else:
                missing = np.asarray(missing_raw, dtype=int)
            n_to_estimate = int(estimated.sum())
            estimated_idx = np.where(estimated == 1)[0]
            # Named as their initials: with the intercept of a regression, as R
            xreg_names = list(
                self._prepared["initial"].get("xreg")
                or self._explanatory.get("xreg_names")
                or []
            )
            for comp_offset in estimated_idx:
                name = xreg_names[comp_offset]
                if name in idx:
                    profiles_recent_array[j + int(comp_offset), 0, :] = (
                        random_parameters[:, idx[name]]
                    )
            absent_indices = np.where(missing != 0)[0]
            if absent_indices.size > 0:
                est_sum = profiles_recent_array[
                    [j + int(c) for c in estimated_idx], 0, :
                ].sum(axis=0)
                for absent in absent_indices:
                    profiles_recent_array[j + int(absent), 0, :] = -est_sum
            j += n_to_estimate
            k += n_to_estimate

        # 7. yt and ot (R/reapply.R:745-754)
        y_in_sample = np.asarray(self.actuals, dtype=np.float64).reshape(-1, 1)
        # A scale model fitted in logs (sm()) is refitted to the logarithms, as R
        if self._log_model:
            y_in_sample = np.log(y_in_sample)
        occurrence_dict = getattr(self, "_occurrence", {}) or {}
        occurrence_model = occurrence_dict.get("occurrence_model", False)
        if occurrence_model:
            occ = occurrence_dict.get("occurrence_object")
            if occ is not None:
                ot = np.asarray(occ.actuals, dtype=np.float64).reshape(-1, 1)
                pt = np.asarray(occ.fitted, dtype=np.float64).reshape(-1)
            else:
                ot = np.ones((n, 1), dtype=np.float64)
                pt = np.ones(n, dtype=np.float64)
        else:
            ot = np.ones((n, 1), dtype=np.float64)
            pt = np.ones(n, dtype=np.float64)
        # The missing values are skipped, as in the fit
        missing = np.isnan(y_in_sample[:, 0])
        ot[missing | np.isnan(ot[:, 0])] = 0.0
        y_in_sample[missing] = 0.0

        # 8. Build the index lookup table and call C++ (R/reapply.R:239, 757-761)
        from smooth.adam_general.core.creator import adam_profile_creator

        # The head of the lookup table may be longer than lagsModelMax; take it
        # from the fitted object, not from the C++ pointer (R/reapply.R).
        profiles = adam_profile_creator(
            lags_model_all=self._lags_model["lags_model_all"],
            lags_model_max=L,
            obs_all=n,
            lags=self._lags_model.get("lags"),
            head_length=self._observations.get("head_length", L),
        )
        index_lookup_table = np.asfortranarray(
            profiles["index_lookup_table"], dtype=np.uint64
        )
        profiles_recent_array_f = np.asfortranarray(
            profiles_recent_array, dtype=np.float64
        )

        initial_type = self.initial_type
        backcast = initial_type in ("backcasting", "complete")

        result = self._adam_cpp.reapply(
            matrixYt=np.asfortranarray(y_in_sample),
            matrixOt=np.asfortranarray(ot),
            arrayVt=np.asfortranarray(arr_vt),
            arrayWt=np.asfortranarray(arr_wt),
            arrayF=np.asfortranarray(arr_f),
            matrixG=np.asfortranarray(mat_g),
            indexLookupTable=index_lookup_table,
            arrayProfilesRecent=profiles_recent_array_f,
            backcast=backcast,
        )

        # 9. Unpack + scale fitted by occurrence probabilities (R/reapply.R:763-770).
        # Take full ``copy()`` ownership of all data leaving the C++ kernel.
        # pybind11/carma returns buffers whose lifetime is tied to the
        # ``result`` struct on the C++ stack; pandas DataFrames built from
        # those views can outlive the buffer and segfault at GC time.
        new_states = np.array(result.states, copy=True, order="C")
        new_fitted = np.array(result.fitted, copy=True, order="C") * pt.reshape(-1, 1)
        new_fitted = np.ascontiguousarray(new_fitted).copy()
        # A scale model fitted in logs (sm()) has the scale as its values, as R
        if self._log_model:
            new_fitted = np.exp(new_fitted)
        new_profile = np.array(result.profile, copy=True, order="C")

        # 10. Build the result object
        fitted_series = self.fitted
        if not isinstance(fitted_series, pd.Series):
            fitted_series = pd.Series(np.asarray(fitted_series).ravel())
        index = fitted_series.index
        y_series = pd.Series(
            np.asarray(self.actuals).ravel().copy(),
            index=index,
        )

        col_names = [f"nsim{i + 1}" for i in range(nsim)]
        # Pandas 3.x is always copy-on-write — building a DataFrame from a
        # numpy buffer takes a view, not a copy. The view is patched at the
        # first write but never if the DataFrame is read-only. Stashing the
        # data through a per-column ``dict`` forces pandas to own the
        # memory immediately and avoids a shutdown-time dealloc crash when
        # the original numpy buffer's refcount underflows.
        refitted_df = pd.DataFrame(
            {col: new_fitted[:, i].copy() for i, col in enumerate(col_names)},
            index=index,
        )
        random_params_df = pd.DataFrame(
            {nm: random_parameters[:, i].copy() for i, nm in enumerate(coef_names)},
            index=pd.RangeIndex(start=1, stop=nsim + 1, name="nsim"),
        )
        component_names = self._component_names_for_states()
        mat_g_owned = np.ascontiguousarray(mat_g).copy()
        persistence_df = pd.DataFrame(
            {col: mat_g_owned[:, i].copy() for i, col in enumerate(col_names)},
            index=component_names,
        )

        # Convert the cubes to C-order copies before returning — keeps
        # downstream numpy operations predictable and severs ownership ties
        # to F-ordered scratch buffers built inside this method.
        arr_f_out = np.array(arr_f, copy=True, order="C")
        arr_wt_out = np.array(arr_wt, copy=True, order="C")

        return ReapplyResult(
            time_elapsed=_time.time() - t0,
            y=y_series,
            states=new_states,
            refitted=refitted_df,
            fitted=fitted_series,
            model=str(self._prepared.get("model") or self.model),
            transition=arr_f_out,
            measurement=arr_wt_out,
            persistence=persistence_df,
            profile=new_profile,
            random_parameters=random_params_df,
            nsim=nsim,
        )

    def reforecast(
        self,
        h: int = 10,
        X: Optional[NDArray] = None,
        occurrence: Optional[NDArray] = None,
        interval: Literal["prediction", "confidence", "none"] = "prediction",
        level: Union[float, list] = 0.95,
        side: Literal["both", "upper", "lower"] = "both",
        cumulative: bool = False,
        nsim: int = 100,
        type=None,  # noqa: A002
        bootstrap: bool = False,
        heuristics: Optional[float] = None,
        seed: Optional[int] = None,
        trim: float = 0.01,
        point: Literal["skeleton", "mean", "median"] = "skeleton",
        **vcov_kwargs,
    ):
        """Produce ``h``-step-ahead forecasts via Monte-Carlo reforecasting.

        Python port of R's ``reforecast.adam`` (R/reapply.R:941-1402).
        Internally calls :meth:`reapply` to obtain per-draw refitted
        states, samples per-distribution errors and occurrence draws,
        then runs the shared C++ ``adamCore::reforecast`` kernel to
        produce an ``(h, nsim, nsim)`` cube of trajectories. The cube
        is reduced to a point forecast (trimmed mean across all paths)
        and one of two interval flavours:

        * ``interval="prediction"`` — quantile across all
          ``nsim*nsim`` paths per horizon step (parameter + prediction
          uncertainty mixed).
        * ``interval="confidence"`` — for each error sample, average
          across parameter sets first, then quantile across error
          samples (parameter uncertainty only, conditional on a
          marginalised error path).

        Parameters
        ----------
        h : int, default=10
            Forecast horizon. ``h<=0`` returns fitted-period CIs from
            :meth:`reapply`.
        X : array-like, optional
            Future exogenous regressors (xreg), with their rows taken as in
            :meth:`predict`.
        occurrence : array-like, optional
            Future occurrence probabilities. Phase 2 raises
            ``NotImplementedError`` if the fitted model has an
            occurrence model.
        interval : {"prediction", "confidence", "none"}
            Interval type. ``"none"`` returns only the point forecast.
        level : float or list of float, default=0.95
            Confidence level(s). Values above 1 are interpreted as
            percentages (e.g. ``95`` -> ``0.95``).
        side : {"both", "upper", "lower"}, default="both"
            Which side(s) of the interval to compute.
        cumulative : bool, default=False
            If True, sum trajectories over the horizon and return a
            length-1 point + interval.
        nsim : int, default=100
            Number of parameter draws (the cube is ``(h, nsim, nsim)``).
        bootstrap, heuristics, **vcov_kwargs
            Forwarded to :meth:`reapply` (which forwards them to
            :meth:`vcov`).
        seed : int, optional
            Forwarded to :meth:`reapply` for reproducible draws.
        trim : float, default=0.01
            Trim proportion for the point-forecast mean (R uses 1% by
            default).
        point : {"skeleton", "mean", "median"}, default="skeleton"
            The point forecast: the skeleton of the model (see :meth:`predict`),
            or the trimmed mean or the median of the paths, which include the
            uncertainty of the parameters.

        Returns
        -------
        ReforecastResult
            Container with ``mean``, ``lower``, ``upper``, ``level``,
            ``interval``, ``side``, ``cumulative``, ``h``, ``paths`` and
            ``model``.
        """
        from smooth.adam_general.core.creator import adam_profile_creator
        from smooth.adam_general.core.utils.reforecast import (
            ReforecastResult,
            sample_reforecast_errors,
        )

        self._check_is_fitted()

        if interval not in ("prediction", "confidence", "none"):
            interval = "prediction"
        # R accepts numeric arrays mistakenly used with percent units.
        if np.isscalar(level):
            level_iter: list = [float(level)]  # type: ignore[arg-type]
        else:
            level_iter = [float(lvl) for lvl in level]  # type: ignore[union-attr]
        levels: list[float] = [lvl / 100.0 if lvl > 1.0 else lvl for lvl in level_iter]
        n_levels = len(levels)

        # 1. Reapply to get per-draw states / profile / measurement / etc.
        refitted = self.reapply(
            nsim=nsim,
            type=type,
            bootstrap=bootstrap,
            heuristics=heuristics,
            seed=seed,
            **vcov_kwargs,
        )

        n_obs = int(self.nobs)
        n_components = int(self.transition.shape[0])
        L = int(self._lags_model["lags_model_max"])
        e_type = self._model_type.get("error_type", "A")
        model_name = str(refitted.model)

        # 2. h <= 0 — short-circuit on the refitted matrix (R lines 1101-1125).
        if h <= 0:
            h_final = n_obs
            mean_arr = np.asarray(refitted.refitted, dtype=float).mean(axis=1)
            mean_series = pd.Series(mean_arr, index=refitted.refitted.index)
            if interval == "confidence":
                level_low, level_up = _level_bounds(levels, side, h_final)
                lower_cols, upper_cols = _column_names_for_levels(levels, side)
                lower_df = pd.DataFrame(
                    np.zeros((h_final, n_levels)),
                    index=refitted.refitted.index,
                    columns=lower_cols,
                )
                upper_df = pd.DataFrame(
                    np.zeros((h_final, n_levels)),
                    index=refitted.refitted.index,
                    columns=upper_cols,
                )
                paths_in = np.asarray(refitted.refitted, dtype=float)
                for i in range(h_final):
                    lower_df.iloc[i, :] = np.quantile(paths_in[i, :], level_low[i, :])
                    upper_df.iloc[i, :] = np.quantile(paths_in[i, :], level_up[i, :])
                return ReforecastResult(
                    mean=mean_series,
                    lower=lower_df,
                    upper=upper_df,
                    level=levels,
                    interval=interval,
                    side=side,
                    cumulative=cumulative,
                    h=h,
                    paths=None,
                    model=model_name,
                )
            return ReforecastResult(
                mean=mean_series,
                lower=None,
                upper=None,
                level=levels,
                interval="none",
                side=side,
                cumulative=cumulative,
                h=h,
                paths=None,
                model=model_name,
            )

        # 3. Build the horizon arrays (R lines 1127-1132 + 1287-1291).
        meas_cube = np.asarray(refitted.measurement, dtype=np.float64)
        arr_wt = np.zeros((h, n_components, nsim), order="F")
        if meas_cube.shape[0] >= h:
            arr_wt[:, :, :] = meas_cube[-h:, :, :]
        else:
            # Pad by repeating the last in-sample measurement.
            for hi in range(h):
                src = meas_cube[min(hi, meas_cube.shape[0] - 1), :, :]
                arr_wt[hi, :, :] = src

        # 3b. xreg newdata expansion (R/reapply.R:1135-1226).
        # The in-sample ``meas_cube`` carries the historic xreg columns;
        # for ``h``-step forecasting they must be overwritten with future
        # values from ``X`` (or the last in-sample slice as the R-style
        # fallback). Only numeric xreg is wired up here — formula-based
        # factor expansion is a follow-up.
        if self._explanatory.get("xreg_model", False):
            xreg_number = int(self._explanatory.get("xreg_number", 0))
            n_ets_fc = self._components["components_number_ets"]
            n_arima_fc = self._components["components_number_arima"]
            xreg_col_lo = n_ets_fc + n_arima_fc
            xreg_col_hi = xreg_col_lo + xreg_number
            # The dummies of the outliers are zero in the future, as in R
            names = list(self._explanatory.get("xreg_names") or [])
            dummies = [i for i, n in enumerate(names) if OUTLIER_NAMES.match(n)]
            others = [i for i in range(len(names)) if i not in dummies]
            if X is None:
                # Those of the holdout, then the last in-sample ones, as R's
                # adam_xregNewdata()
                xreg_in = np.asarray(self._explanatory["xreg_data"], dtype=float)
                n_in = int(self._observations["obs_in_sample"])
                holdout = xreg_in[n_in : n_in + h]
                if xreg_in.shape[0] >= h:
                    last = xreg_in[n_in - (h - len(holdout)) : n_in]
                    new_xreg = np.vstack([holdout, last])
                else:
                    new_xreg = np.tile(xreg_in[-1:], (h, 1))
                new_xreg[:, dummies] = 0
                if others and len(holdout) < h:
                    warnings.warn(
                        "X is not provided. Using last h in-sample observations "
                        "instead.",
                        stacklevel=2,
                    )
            else:
                new_xreg = np.asarray(X, dtype=float)
                if new_xreg.dtype.kind not in ("f", "i", "u"):
                    raise NotImplementedError(
                        "ADAM.reforecast for xreg models with non-numeric "
                        "newdata (factor expansion) is not yet implemented."
                    )
                if new_xreg.ndim == 1:
                    new_xreg = new_xreg.reshape(-1, 1)
                # The ones of the intercept of a dynamic regression, as in predict()
                if (
                    names[:1] == ["X.Intercept."]
                    and new_xreg.shape[1] == len(names) - 1
                ):
                    new_xreg = np.column_stack([np.ones(len(new_xreg)), new_xreg])
                if dummies and new_xreg.shape[1] == len(others):
                    full = np.zeros((new_xreg.shape[0], len(names)))
                    full[:, others] = new_xreg
                    new_xreg = full
                columns = self._explanatory.get("xreg_columns")
                if columns is not None and new_xreg.shape[1] != xreg_number:
                    new_xreg = new_xreg[:, columns]
                # The last values repeated, or the last h of them, with a warning,
                # as R's adam_xregNewdata()
                if new_xreg.shape[0] < h:
                    warnings.warn(
                        f"X has {new_xreg.shape[0]} observations, while {h} are "
                        "needed. Using the last available values as future ones.",
                        stacklevel=2,
                    )
                    pad = np.tile(new_xreg[-1:], (h - new_xreg.shape[0], 1))
                    new_xreg = np.vstack([new_xreg, pad])
                elif new_xreg.shape[0] > h:
                    warnings.warn(
                        f"X has {new_xreg.shape[0]} observations, while only {h} "
                        f"are needed. Using the last {h} of them.",
                        stacklevel=2,
                    )
                    new_xreg = new_xreg[-h:, :]
            arr_wt[:, xreg_col_lo:xreg_col_hi, :] = new_xreg[:, :, np.newaxis]

        # Forecast-step index lookup (R: ``adamProfileCreator(..., obsInSample+h)``)
        profiles = adam_profile_creator(
            lags_model_all=self._lags_model["lags_model_all"],
            lags_model_max=L,
            obs_all=n_obs + h,
            lags=self._lags_model.get("lags"),
        )
        ilt_full = profiles["index_lookup_table"]
        index_lookup_table = np.asfortranarray(
            ilt_full[:, n_obs + L :], dtype=np.uint64
        )

        # 4. Error sampling per R's switch (reapply.R:1254-1273)
        distribution = (
            (self._general.get("distribution_new") if self._general else None)
            or (self._general.get("distribution") if self._general else "dnorm")
            or "dnorm"
        )
        other_dict = (self._prepared or {}).get("other") or {}
        rng = np.random.default_rng(seed if seed is None else seed + 1)
        arr_errors = sample_reforecast_errors(
            distribution=distribution,
            h=h,
            nsim=nsim,
            # The scale, or the scale model's forecasts, de-biased in the
            # variance space, as in the simulated intervals (R/reapply.R).
            scale=scale_debias(
                (
                    self._forecast_scale_model(h)
                    if self.scale_model is not None
                    else float(self.scale)
                ),
                distribution,
                self.nobs,
                self._df_scale,
            ),
            n_obs=n_obs,
            n_param=int(self.nparam),
            shape=other_dict.get("shape", self._gnorm_shape()),
            rng=rng,
        )

        # R normalises the errors when nsim <= 500 to remove MC bias.
        if nsim <= 500:
            if e_type == "A":
                arr_errors -= arr_errors.mean(axis=(1, 2), keepdims=True)
            else:
                shifted = 1.0 + arr_errors
                arr_errors = shifted / shifted.mean(axis=(1, 2), keepdims=True) - 1.0
            arr_errors = np.asfortranarray(arr_errors, dtype=np.float64)

        # 5. Occurrence draws (no occurrence model → all-ones).
        occurrence_dict = getattr(self, "_occurrence", {}) or {}
        occurrence_model = occurrence_dict.get("occurrence_model", False)
        if occurrence is not None:
            p_forecast = np.asarray(occurrence, dtype=float).ravel()
            if p_forecast.size < h:
                p_forecast = np.concatenate(
                    [p_forecast, np.full(h - p_forecast.size, p_forecast[-1])]
                )
            elif p_forecast.size > h:
                p_forecast = p_forecast[:h]
        elif occurrence_model:
            raise NotImplementedError(
                "ADAM.reforecast for occurrence models (mixture demand) "
                "requires forecasting the occurrence probabilities and "
                "is not yet implemented."
            )
        else:
            p_forecast = np.ones(h, dtype=float)

        rng_occ = np.random.default_rng(seed if seed is None else seed + 2)
        # ``(h, nsim, nsim)`` Bernoulli draws with R's per-horizon p_forecast.
        arr_ot = rng_occ.binomial(
            1, p_forecast.reshape(-1, 1, 1), size=(h, nsim, nsim)
        ).astype(np.float64)
        arr_ot = np.asfortranarray(arr_ot)

        # 6. C++ call (R: ``adamCpp$reforecast``).
        # ``e_type_modified`` mirrors R lines 1248-1252: additive errors
        # combined with a positive-support distribution route through the
        # multiplicative branch of the kernel.
        e_type_modified = e_type
        if e_type == "A" and distribution in {
            "dlnorm",
            "dinvgauss",
            "dgamma",
            "dls",
            "dllaplace",
            "dlgnorm",
        }:
            e_type_modified = "M"

        # Make per-call fresh F-ordered copies (mirrors the reapply hardening).
        arr_f_call = np.array(
            refitted.transition, copy=True, order="F", dtype=np.float64
        )
        mat_g_call = np.array(
            refitted.persistence.to_numpy(), copy=True, order="F", dtype=np.float64
        )
        profile_call = np.array(
            refitted.profile, copy=True, order="F", dtype=np.float64
        )

        result = self._adam_cpp.reforecast(
            arrayErrors=arr_errors,
            arrayOt=arr_ot,
            arrayWt=arr_wt,
            arrayF=arr_f_call,
            matrixG=mat_g_call,
            indexLookupTable=index_lookup_table,
            arrayProfileRecent=profile_call,
            E=e_type_modified,
        )
        paths = np.array(result.data, copy=True, order="C")  # (h, nsim, nsim)

        # 7. Reduce to mean + intervals (R lines 1294-1316), in the space of the data
        # for a scale model fitted in logs (sm()), as R
        log_model = self._log_model
        values = np.exp(paths) if log_model else paths
        mean_index = _forecast_index(self.fitted, h)
        if cumulative:
            cumsums = np.nansum(values, axis=0)  # (nsim, nsim)
            mean_scalar = float(_trim_mean(cumsums.ravel(), trim))
            mean_series = pd.Series([mean_scalar], index=mean_index[:1])
        else:
            # Trimmed mean per horizon step over all (k, j) pairs.
            mean_arr = np.array(
                [_trim_mean(values[i, :, :].ravel(), trim) for i in range(h)],
                dtype=float,
            )
            mean_series = pd.Series(mean_arr, index=mean_index)

        # The point forecast: the skeleton of the model, or the trimmed mean (above)
        # or the median of the paths, which include the uncertainty of the parameters
        if point == "skeleton":
            skeleton = self.predict(
                h=h, X=X, occurrence=occurrence, cumulative=cumulative
            ).mean
            mean_series = pd.Series(
                np.asarray(skeleton, dtype=float), index=mean_series.index
            )
        elif point == "median":
            totals = np.nansum(values, axis=0)[None] if cumulative else values
            mean_series = pd.Series(
                np.nanmedian(totals.reshape(totals.shape[0], -1), axis=1),
                index=mean_series.index,
            )

        if interval == "none":
            return ReforecastResult(
                mean=mean_series,
                lower=None,
                upper=None,
                level=levels,
                interval="none",
                side=side,
                cumulative=cumulative,
                h=h,
                paths=paths,
                model=model_name,
            )

        level_low, level_up = _level_bounds(levels, side, 1 if cumulative else h)
        lower_cols, upper_cols = _column_names_for_levels(levels, side)
        idx = mean_index[:1] if cumulative else mean_index
        lower_df = pd.DataFrame(
            np.zeros(level_low.shape), index=idx, columns=lower_cols
        )
        upper_df = pd.DataFrame(np.zeros(level_up.shape), index=idx, columns=upper_cols)

        if cumulative:
            cumsums = np.nansum(values, axis=0).ravel()
            lower_df.iloc[0, :] = np.nanquantile(cumsums, level_low[0, :])
            upper_df.iloc[0, :] = np.nanquantile(cumsums, level_up[0, :])
        elif interval == "prediction":
            for i in range(h):
                flat = values[i, :, :].ravel()
                lower_df.iloc[i, :] = np.nanquantile(flat, level_low[i, :])
                upper_df.iloc[i, :] = np.nanquantile(flat, level_up[i, :])
        else:  # confidence
            for i in range(h):
                # Average across parameter sets (axis 0 of the (nsim, nsim)
                # slice) first, then quantile across error samples.
                col_means = np.array(
                    [_trim_mean(values[i, :, j], trim) for j in range(nsim)],
                    dtype=float,
                )
                lower_df.iloc[i, :] = np.nanquantile(col_means, level_low[i, :])
                upper_df.iloc[i, :] = np.nanquantile(col_means, level_up[i, :])

        # Inf / NaN substitution (R lines 1320-1364).
        if not cumulative:
            inf_low_val = -np.inf if e_type == "A" and not log_model else 0.0
            lower_df = lower_df.where(level_low != 0.0, inf_low_val)
            upper_df = upper_df.where(level_up != 1.0, np.inf)
        else:
            if e_type == "A" and np.any(level_low == 0.0):
                lower_df[:] = -np.inf
            elif e_type == "M" and np.any(level_low == 0.0):
                lower_df[:] = 0.0
            if np.any(level_up == 1.0):
                upper_df[:] = np.inf

        fill_val = 0.0 if e_type == "A" else 1.0
        lower_df = lower_df.fillna(fill_val)
        upper_df = upper_df.fillna(fill_val)

        return ReforecastResult(
            mean=mean_series,
            lower=lower_df,
            upper=upper_df,
            level=levels,
            interval=interval,
            side=side,
            cumulative=cumulative,
            h=h,
            paths=paths,
            model=model_name,
        )

    def _simulate_state_head(self, lags_model_max):
        """Initial state head the simulator seeds from (R: ``$profileInitial``).

        ``None`` means "keep the head already copied out of ``states``", which
        is right for ADAM: there the first ``lags_model_max`` columns of the
        fitted states *are* the head the recursion ran from. Subclasses whose
        ``states`` carry a head on a different scale override this.
        """
        return None

    def simulate(
        self,
        nsim: int = 1,
        seed: Optional[int] = None,
        obs: Optional[int] = None,
        randomizer: Optional[Any] = None,
        **randomizer_kwargs,
    ):
        """Re-simulate ``obs`` observations from the fitted model.

        Python port of R's ``simulate.adam`` (R/adam.R:7365-7611). Pulls
        the fitted state matrices off ``self`` and feeds them through
        the shared C++ ``adamCore::simulate`` kernel. The default error
        distribution / scale match what the model was fitted under, so
        the simulated series statistically resembles the in-sample fit.

        Parameters
        ----------
        nsim : int, default ``1``
            Number of simulated series.
        seed : int, optional
            Seed for the RNG used by the error sampler. Set this to
            make the result deterministic across runs.
        obs : int, optional
            Number of observations per simulated series. Defaults to
            the in-sample length.
        randomizer : str | callable, optional
            Override the model's fitted distribution. Accepts the same
            R-style names / callables as :func:`sim_es`. When ``None``
            (the default), R's ``simulate.adam`` distribution dispatch
            is used: ``self.distribution`` selects the per-distribution
            sampler from ``sample_reforecast_errors`` (same dispatch as
            ``reforecast``), scaled by ``self.scale``.
        **randomizer_kwargs
            Forwarded to the randomizer when overridden.

        Returns
        -------
        SimulateResult
            Container with ``data``, ``states``, ``residuals``,
            ``persistence``, ``measurement``, ``transition``,
            ``initial``, ``probability``, ``occurrence`` — matches R's
            ``"adam.sim"`` S3 list field-for-field. The ``model``
            string is suffixed with ``" estimated via adam()"`` so
            ``print()`` reproduces R's ``print.adam.sim`` output.
        """
        from smooth.adam_general.core.creator import adam_profile_creator
        from smooth.adam_general.core.simulate.randomizer import resolve_randomizer
        from smooth.adam_general.core.simulate.result import SimulateResult
        from smooth.adam_general.core.utils.distributions import generate_errors

        self._check_is_fitted()

        obs_in_sample = int(self._observations["obs_in_sample"])
        if obs is None:
            obs = obs_in_sample
        obs = int(obs)
        nsim = int(nsim)

        e_type = self._model_type.get("error_type", "A")
        t_type = self._model_type.get("trend_type", "N")
        s_type = self._model_type.get("season_type", "N")
        lags_model_all = list(self._lags_model["lags_model_all"])
        lags_model_max = int(
            self._lags_model.get("lags_model_max", max(lags_model_all))
        )
        n_ets = int(self._components.get("components_number_ets", 0))
        n_ets_seas = int(self._components.get("components_number_ets_seasonal", 0))
        n_ets_nonseas = int(
            self._components.get("components_number_ets_non_seasonal", n_ets)
        )
        n_arima = int(self._components.get("components_number_arima", 0))
        xreg_number = int(self._explanatory.get("xreg_number", 0))
        constant_required = bool(self._constant.get("constant_required", False))

        # Pull fitted matrices: prefer ``_prepared`` (post-fit) over
        # ``_adam_created`` (pre-optimisation defaults).
        transition = np.asarray(
            self._prepared.get("transition", self._adam_created["mat_f"]),
            dtype=np.float64,
        )
        measurement = np.asarray(
            self._prepared.get("measurement", self._adam_created["mat_wt"]),
            dtype=np.float64,
        )
        # ``self._prepared["persistence"]`` is sometimes a flat array
        # and sometimes a structured dict (e.g. OM stores it as
        # ``{"alpha": 0.37}``); fall back to ``vec_g`` from
        # ``_adam_created`` in the dict case since that's always the
        # raw column-vector the C++ kernel wants.
        persistence_raw = self._prepared.get("persistence")
        if persistence_raw is None or isinstance(persistence_raw, dict):
            persistence_raw = self._adam_created["vec_g"]
        persistence = np.asarray(persistence_raw, dtype=np.float64).reshape(-1)
        states_fit = np.asarray(self._prepared["states"], dtype=np.float64)

        # ``states_fit`` has shape ``(n_components, obs_in_sample + lag_max)``.
        # Build the simulation state cube as a per-sim copy of those states,
        # extended (or truncated) to the requested ``obs``.
        n_components_states = states_fit.shape[0]
        n_state_cols = obs + lags_model_max
        arr_vt = np.full(
            (n_components_states, n_state_cols, nsim), np.nan, dtype=np.float64
        )
        cols_to_copy = min(states_fit.shape[1], n_state_cols)
        for s in range(nsim):
            arr_vt[:, :cols_to_copy, s] = states_fit[:, :cols_to_copy]
            if cols_to_copy < n_state_cols:
                # Pad with last in-sample column (matches R's repeated tail).
                arr_vt[:, cols_to_copy:, s] = states_fit[:, -1:].repeat(
                    n_state_cols - cols_to_copy, axis=1
                )

        # R's simulateADAMCore does not trust the head of ``$states``; it
        # overwrites it with the object's initial profile before handing the
        # cube to the kernel. Mirror that, so the recursion starts from the
        # state the fit ran from.
        head = self._simulate_state_head(lags_model_max)
        if head is not None:
            arr_vt[:, :lags_model_max, :] = np.asarray(head, dtype=np.float64)[
                :, :lags_model_max, None
            ]

        # Build the per-step measurement matrix (R/adam.R:7515-7519).
        if measurement.shape[0] < obs:
            pad_rows = obs - measurement.shape[0]
            measurement = np.vstack(
                [measurement, np.tile(measurement[-1:], (pad_rows, 1))]
            )
        elif measurement.shape[0] > obs:
            measurement = measurement[:obs, :]

        arr_f = np.repeat(transition[:, :, None], nsim, axis=2)
        mat_g = np.repeat(persistence[:, None], nsim, axis=1)

        # ---------- error sampling ----------------------------------------
        rng = np.random.default_rng(seed)
        n_errors = obs * nsim
        if randomizer is None:
            # R's distribution-aware default: the scale, or the scale model's
            # fitted values, de-biased in the variance space.
            distribution = self._general.get("distribution", "dnorm") or "dnorm"
            n_param = int(self.nparam)
            scale_base: Any
            if self.scale_model is not None:
                scale_fitted = np.asarray(self.extract_scale(), dtype=np.float64)
                scale_base = np.tile(np.resize(scale_fitted, obs), nsim)
            else:
                scale_base = float(self.scale)
            scale_val = scale_debias(
                scale_base, distribution, obs_in_sample, self._df_scale
            )
            shape = (self.other or {}).get("shape") if hasattr(self, "other") else None
            errors_flat = generate_errors(
                distribution=distribution,
                n=n_errors,
                scale=scale_val,
                obs_in_sample=obs_in_sample,
                n_param=n_param,
                shape=shape,
                random_state=rng,
            )
        else:
            errors_flat = resolve_randomizer(randomizer, rng, **randomizer_kwargs)(
                n_errors
            )
        mat_errors = np.asarray(errors_flat, dtype=np.float64).reshape(
            (obs, nsim), order="F"
        )

        # ---------- occurrence mask --------------------------------------
        # The probabilities of the occurrence model, or the provided occurrence or
        # probabilities, as R's fitted(object$occurrence)
        fitted_occ = self._occurrence.get("p_fitted")
        if fitted_occ is None:
            pt = np.ones(obs, dtype=np.float64)
            mat_ot = np.ones((obs, nsim), dtype=np.float64)
        else:
            pt = np.asarray(fitted_occ, dtype=np.float64).ravel()
            if pt.size < obs:
                pt = np.concatenate(
                    [pt, np.full(obs - pt.size, pt[-1] if pt.size else 1.0)]
                )
            else:
                pt = pt[:obs]
            mat_ot = rng.binomial(1, pt[:, None], size=(obs, nsim)).astype(np.float64)

        # ---------- profile lookup ----------------------------------------
        profiles = adam_profile_creator(
            lags_model_all=lags_model_all,
            lags_model_max=lags_model_max,
            obs_all=obs,
        )
        index_lookup_table = profiles["index_lookup_table"]
        profiles_recent_array = np.ascontiguousarray(
            arr_vt[:, :lags_model_max, :], dtype=np.float64
        )

        # ---------- error-type modifier (R/adam.R:7573-7576) --------------
        e_type_modified = e_type
        if e_type == "A" and (
            self._general.get("distribution")
            in {"dlnorm", "dinvgauss", "dgamma", "dls", "dllaplace"}
        ):
            e_type_modified = "M"

        # A multiplicative error enters the model as (1 + e), so its support is
        # e > -1: none of the distributions ADAM samples from can produce
        # anything below that. A supplied randomizer can, and the state
        # recursion then takes a log of a negative number and returns NaN from
        # that point on, which is easy to mistake for a defect in the kernel.
        if randomizer is not None and e_type_modified == "M":
            n_bad = int(np.sum(mat_errors <= -1))
            if n_bad:
                warnings.warn(
                    f"The supplied randomizer returned {n_bad} error(s) of -1 or "
                    "lower. A multiplicative error enters the model as (1 + e), "
                    "so it must stay above -1. The simulated states will contain "
                    "NaN. Rescale the errors, or use a model with an additive "
                    "error.",
                    stacklevel=2,
                )

        # ---------- drive the C++ kernel ----------------------------------
        result = adam_simulator(
            matrixErrors=mat_errors,
            matrixOt=mat_ot,
            arrayVt=arr_vt,
            matrixWt=measurement,
            arrayF=arr_f,
            matrixG=mat_g,
            lags=np.asarray(lags_model_all, dtype=np.uint64),
            indexLookupTable=index_lookup_table,
            profilesRecent=profiles_recent_array,
            E=e_type_modified,
            T=t_type,
            S=s_type,
            nNonSeasonal=n_ets_nonseas,
            nSeasonal=n_ets_seas,
            nArima=n_arima,
            nXreg=xreg_number,
            constant=constant_required,
        )
        mat_yt = np.asarray(result["matrixYt"], dtype=np.float64)
        arr_vt_out = np.asarray(result["arrayVt"], dtype=np.float64).reshape(
            arr_vt.shape, order="F"
        )

        # ---------- wrap output ------------------------------------------
        if nsim == 1:
            data_out: Union[pd.Series, pd.DataFrame] = pd.Series(mat_yt[:, 0])
            residuals_out: Union[pd.Series, pd.DataFrame] = pd.Series(mat_errors[:, 0])
        else:
            data_out = pd.DataFrame(mat_yt)
            residuals_out = pd.DataFrame(mat_errors)

        model_label = (
            f"{self._model_type.get('model', '')} estimated via adam()"
        ).strip()

        initial_arr = np.asarray(states_fit[:, :lags_model_max], dtype=np.float64)

        return SimulateResult(
            model=model_label,
            data=data_out,
            states=arr_vt_out,
            residuals=residuals_out,
            persistence=np.asarray(persistence, dtype=np.float64).reshape(-1, 1),
            measurement=np.asarray(measurement, dtype=np.float64),
            transition=np.asarray(transition, dtype=np.float64),
            initial=initial_arr,
            probability=pt,
            occurrence=mat_ot if not np.all(mat_ot == 1.0) else None,
            profile=profiles_recent_array,
            other=dict(randomizer_kwargs),
        )

    def _component_names_for_states(self) -> list:
        """Component-axis labels for state-space matrices.

        Mirrors the column names of R's ``object$states`` / row names of
        ``object$persistence``: ``level``, ``trend``, ``seasonal``/
        ``seasonal1``..., ARIMA states, regressors, ``constant``. Falls
        back to ``c1, c2, …`` if a definitive layout cannot be derived.
        """
        comp = self._components
        n_total = int(self.transition.shape[0])
        names: list[str] = []
        ets = self._model_type.get("ets_model", False)
        if ets:
            ttype = self._model_type.get("trend_type", "N")
            if ttype != "N":
                names.append("level")
                names.append("trend")
            else:
                names.append("level")
            n_seas = int(comp.get("components_number_ets_seasonal", 0))
            for i in range(n_seas):
                names.append(f"seasonal{i + 1}" if n_seas > 1 else "seasonal")
        n_arima = int(comp.get("components_number_arima", 0))
        for i in range(n_arima):
            names.append(f"ARIMAState{i + 1}")
        # Named as their initials: with the intercept of a regression, as R
        xreg_names = (
            (self._prepared.get("initial") or {}).get("xreg")
            or self._explanatory.get("xreg_names")
            or []
        )
        for nm in xreg_names:
            names.append(str(nm))
        if (
            self._constant
            and self._constant.get("constant_required", False)
            and len(names) < n_total
        ):
            names.append(self._constant.get("constant_name") or "constant")
        # Pad with generic component names if anything is left over.
        while len(names) < n_total:
            names.append(f"c{len(names) + 1}")
        return names[:n_total]

    def multicov(
        self,
        type: str = "analytical",
        h: int = 10,
        nsim: int = 1000,
    ) -> "pd.DataFrame":
        """Covariance matrix of multi-step-ahead forecast errors.

        Mirrors R's ``multicov.adam`` (R/adam.R:7051-7236). For an ``h``-step
        horizon, returns a symmetric ``(h, h)`` matrix where the ``(i, j)``
        entry is the covariance between the ``i``-step and ``j``-step
        forecast errors. Useful for cumulative-forecast variance, joint
        prediction-interval construction, and multi-step diagnostics.

        Parameters
        ----------
        type : {"analytical", "empirical", "simulated"}, default="analytical"
            * ``"analytical"`` — closed-form from the state-space matrices
              ``(F, W, g, σ²)``. Uses the existing
              :func:`~smooth.adam_general.core.utils.var_covar.covar_anal`
              for additive errors; falls back to a diagonal built from
              :func:`~smooth.adam_general.core.utils.var_covar.var_anal`
              for multiplicative-error models on log/positive
              distributions (matches the dispatch in
              :mod:`~smooth.adam_general.core.forecaster.intervals`).
            * ``"simulated"`` — averages the empirical covariance across
              ``nsim`` simulator paths. Reuses the existing
              ``predict(interval="simulated", scenarios=True)`` machinery
              so distribution-specific error generation, scale de-biasing,
              and occurrence handling are consistent with the
              prediction-interval path.
            * ``"empirical"`` — rolling-origin cross-product:
              ``(errorsᵀ errors) / (nobs - h)`` where ``errors`` is
              :meth:`rmultistep`'s ``(T-h, h)`` output. Mirrors R's
              ``multicov.adam`` empirical branch (R/adam.R:7090-7092);
              both languages call the same C++ ``adamCore::ferrors``
              backend so the per-cell residuals are bit-equivalent.
        h : int, default=10
            Forecast horizon. The returned matrix is ``(h, h)``.
        nsim : int, default=1000
            Number of simulator paths when ``type="simulated"``. Ignored
            otherwise.

        Returns
        -------
        pandas.DataFrame
            Symmetric ``(h, h)`` covariance, indexed and columned by
            ``["h1", "h2", ..., "hh"]``.

        Notes
        -----
        Standalone :class:`OM` inherits this method and **produces a
        link-scale covariance** with ``type="analytical"``. The OM's
        ``sigma`` is ``sqrt(mean(residuals²))`` (mirroring R's
        ``sigma.om`` in R/om.R), so the returned matrix is the covariance
        of multi-step forecast errors on the link-transformed (logit /
        log-odds) scale, not on the probability axis.
        ``type="simulated"`` is not yet supported
        on OM because the occurrence-aware predict route does not
        populate the scenarios matrix the simulated branch relies on.

        :class:`~smooth.adam_general.core.omg.OMG` overrides this method to
        raise — the joint occurrence model's multi-step distribution does
        not have a closed-form covariance in terms of the per-sub-model
        state-space matrices; call ``model.model_a.multicov()`` and
        ``model.model_b.multicov()`` instead.
        """
        import pandas as pd

        from smooth.adam_general.core.utils.var_covar import covar_anal, var_anal

        self._check_is_fitted()

        if type not in ("analytical", "empirical", "simulated"):
            raise ValueError(
                "type must be one of 'analytical', 'empirical', 'simulated'; "
                f"got {type!r}."
            )
        if int(h) < 1:
            raise ValueError(f"h must be >= 1, got {h!r}.")
        if int(nsim) < 1:
            raise ValueError(f"nsim must be >= 1, got {nsim!r}.")
        h = int(h)
        nsim = int(nsim)

        h_labels = [f"h{i + 1}" for i in range(h)]

        if type == "empirical":
            cov = self._multicov_empirical(h)
        elif type == "analytical":
            cov = self._multicov_analytical(h, covar_anal, var_anal)
        else:
            cov = self._multicov_simulated(h, nsim)

        return pd.DataFrame(cov, index=h_labels, columns=h_labels)

    def _multicov_empirical(self, h: int) -> NDArray:
        """Rolling-origin empirical covariance — mirrors R/adam.R:7090-7092.

        Calls :meth:`rmultistep` to get the ``(T-h, h)`` matrix of
        rolling-origin multi-step forecast errors, then forms
        ``(errorsᵀ errors) / (nobs - h)`` (R's ``multicov.adam`` empirical
        formula). ``rmultistep`` itself routes through the same C++
        ``adamCore::ferrors`` backend R uses, so the per-cell errors are
        bit-equivalent between languages.
        """
        errors = self.rmultistep(h=h).to_numpy()
        # The windows with all their targets observed
        errors = errors[~np.any(np.isnan(errors), axis=1)]
        # Guard the denominator against pathological tiny samples
        # (matches the spirit of R/methods.R:215 — ``df[df<=0] <-
        # obs[df<=0]``).
        df = max(len(errors), 1)
        return (errors.T @ errors) / df

    def _variance_debiased(self) -> float:
        """The variance implied by the scale, de-biased (R: adam_varianceDebiased)."""
        variance = scale_variance(
            self.extract_scale(), self.distribution_, getattr(self, "other", None)
        )
        return float(np.mean(variance) * self._nobs_observed() / self._df_scale)

    def _multicov_analytical(self, h: int, covar_anal_fn, var_anal_fn) -> NDArray:
        """Closed-form covariance — mirrors R/adam.R:7087-7088."""
        # Pull the matrices the same way intervals.generate_prediction_interval
        # does (intervals.py:67-103): pad/truncate measurement to h rows,
        # transition + persistence as-is, σ² from the fitted scale.
        mat_f = np.asarray(self._prepared["transition"], dtype=float)
        # OM stores persistence as a dict {param_name: value}; ADAM stores it
        # as an ndarray. Coerce both forms to a flat array.
        persistence_raw = self._prepared["persistence"]
        if isinstance(persistence_raw, dict):
            vec_g = np.asarray(list(persistence_raw.values()), dtype=float).flatten()
        else:
            vec_g = np.asarray(persistence_raw, dtype=float).flatten()
        meas_raw = np.asarray(self._prepared["measurement"], dtype=float)
        if meas_raw.shape[0] < h:
            mat_wt = np.tile(meas_raw[-1], (h, 1))
        else:
            mat_wt = meas_raw[-h:]
        lags_all = np.asarray(self._lags_model["lags_model_all"]).flatten()
        s2 = self._variance_debiased()

        # Dispatch on error_type / distribution to mirror the
        # intervals.py branch (line 81-104). Multiplicative-error models on
        # log/positive distributions don't have a meaningful off-diagonal
        # closed form — return a diagonal of per-horizon variances.
        e_type = self._model_type.get("error_type", "A")
        distribution = self._general.get("distribution", "dnorm")
        log_or_pos = distribution in (
            "dinvgauss",
            "dgamma",
            "dlnorm",
            "dllaplace",
            "dls",
            "dlgnorm",
        )
        if self._model_type.get("ets_model") and e_type == "M" and log_or_pos:
            diag = var_anal_fn(lags_all, h, mat_wt[0], mat_f, vec_g, s2)
            diag = np.asarray(diag, dtype=float).flatten()
            if distribution in ("dlnorm", "dls", "dllaplace", "dlgnorm"):
                diag = np.log(1.0 + diag)
            return np.diag(diag)

        cov = covar_anal_fn(lags_all, h, mat_wt, mat_f, vec_g, s2)
        return np.asarray(cov, dtype=float)

    def _multicov_simulated(self, h: int, nsim: int) -> NDArray:
        """Simulator-based covariance — mirrors R/adam.R:7203-7231.

        Drives the existing ``predict(interval='simulated', scenarios=True)``
        path so distribution sampling, scale de-biasing, and occurrence
        handling all match the prediction-interval code. After the
        simulator returns the ``(h, nsim)`` matrix of path values, we
        subtract the per-horizon mean (and divide by the mean for
        multiplicative errors) and form the empirical covariance.
        """
        prev_h = self._general.get("h")
        prev_interval = self._general.get("interval")
        prev_nsim = self._general.get("nsim")
        prev_scenarios = self._general.get("scenarios")
        prev_level = self._general.get("level")
        try:
            self.predict(
                h=h,
                interval="simulated",
                nsim=nsim,
                scenarios=True,
                level=0.5,
            )
        finally:
            self._general["h"] = prev_h
            self._general["interval"] = prev_interval
            self._general["nsim"] = prev_nsim
            self._general["scenarios"] = prev_scenarios
            if prev_level is not None:
                self._general["level"] = prev_level

        sim = self._general.get("_scenarios_matrix")
        if sim is None:
            raise RuntimeError(
                "Simulated path did not return scenarios matrix — internal "
                "forecaster did not populate `_scenarios_matrix`."
            )
        y_sim = np.asarray(sim, dtype=float)  # (h, nsim)

        y_forecast = y_sim.mean(axis=1, keepdims=True)
        y_centred = y_sim - y_forecast
        if self._model_type.get("error_type", "A") == "M":
            # Convert level-residuals to relative residuals: ε_t = (y - ŷ)/ŷ
            # (R/adam.R:7227). Guard against zero forecast values.
            safe = np.where(np.abs(y_forecast) < 1e-15, np.nan, y_forecast)
            y_centred = y_centred / safe
        return (y_centred @ y_centred.T) / nsim

    def plot(  # noqa: B006
        self,
        which=[1, 2, 4, 6],
        level: float = 0.95,
        legend: bool = False,
        lowess: bool = True,
        **kwargs,
    ):
        """
        Diagnostic plots for the fitted ADAM model (R: ``plot.adam``).

        Parameters
        ----------
        which : int or list of int, optional
            Plot type(s) to produce. Default ``[1, 2, 4, 6]``.

            1  — Actuals vs Fitted

            2  — Standardised Residuals vs Fitted

            3  — Studentised Residuals vs Fitted

            4  — ``|Residuals|`` vs Fitted

            5  — Residuals² vs Fitted

            6  — Q-Q plot (distribution-specific)

            7  — Actuals and Fitted over time

            8  — Standardised Residuals vs Time

            9  — Studentised Residuals vs Time

            10 — ACF of Residuals

            11 — PACF of Residuals

            12 — Model states over time

            13 — ``|Standardised Residuals|`` vs Fitted

            14 — Standardised Residuals² vs Fitted

            15 — ACF of Squared Residuals

            16 — PACF of Squared Residuals

        level : float, optional
            Confidence level for bounds and bands. Default 0.95.
        legend : bool, optional
            Show legend on applicable plots (2, 3, 7, 8, 9). Default False.
        lowess : bool, optional
            Add LOWESS smoothing line to scatter plots. Default True.
        **kwargs
            Passed to matplotlib. ``figsize`` (width, height in inches) and
            ``dpi`` control the figure size; when omitted, matplotlib's
            ``rcParams`` are used.

        Returns
        -------
        matplotlib.figure.Figure or list[matplotlib.figure.Figure]
            Single figure when ``which`` has one element, list otherwise.

        Examples
        --------
        >>> model = ADAM(model="AAA", lags=[1, 12])
        >>> model.fit(y)
        >>> figs = model.plot()                   # default: which=[1,2,4,6]
        >>> fig  = model.plot(which=7)            # single time-series plot
        >>> figs = model.plot(which=[10, 11])     # ACF and PACF
        >>> fig  = model.plot(which=7, figsize=(12.8, 4.8))   # 1280x480 px
        """
        from smooth.adam_general.core.plotting import plot_adam

        return plot_adam(
            self, which=which, level=level, legend=legend, lowess=lowess, **kwargs
        )
