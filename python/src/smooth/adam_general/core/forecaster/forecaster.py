import warnings

import numpy as np
import pandas as pd

# Note: adam_cpp instance is passed to functions that need C++ integration
# The adamCore object is created in architector() and passed through the pipeline
from smooth.adam_general.core.utils.utils import OUTLIER_NAMES, observed_mask

from ._helpers import (
    _prepare_lookup_table,
    _prepare_matrices_for_forecast,
    _safe_create_index,
)
from .intervals import (
    _interval_bounds,
    ensure_level_format,
    generate_multistep_interval,
    generate_prediction_interval,
    generate_simulation_interval,
)
from .result import ForecastResult


def _prepare_forecast_index(observations_dict, general_dict):
    """
    Prepare the index for the forecast Series/DataFrame.

    Parameters
    ----------
    observations_dict : dict
        Dictionary with observation data and related information
    general_dict : dict
        Dictionary with general model parameters

    Returns
    -------
    pandas.Index
        Index for the forecast
    """
    y_forecast_start = observations_dict["y_forecast_start"]
    h = general_dict["h"]
    freq = observations_dict["frequency"]

    # Check if y_forecast_start is a valid timestamp
    try:
        # Try to create a date_range with the start
        if isinstance(y_forecast_start, (pd.Timestamp, np.datetime64)):
            observations_dict["y_forecast_index"] = pd.date_range(
                start=y_forecast_start, periods=h, freq=freq
            )
        elif isinstance(y_forecast_start, pd.Period):
            observations_dict["y_forecast_index"] = pd.period_range(
                start=y_forecast_start, periods=h, freq=y_forecast_start.freq
            )
        elif isinstance(y_forecast_start, (int, np.integer)):
            # Numeric index - use RangeIndex
            observations_dict["y_forecast_index"] = pd.RangeIndex(
                start=y_forecast_start, stop=y_forecast_start + h
            )
        else:
            # Try date_range anyway, may work for some types
            observations_dict["y_forecast_index"] = pd.date_range(
                start=y_forecast_start, periods=h, freq=freq
            )
    except (TypeError, ValueError):
        # Fallback to RangeIndex
        n_obs = len(observations_dict.get("y_in_sample", []))
        observations_dict["y_forecast_index"] = pd.RangeIndex(
            start=n_obs, stop=n_obs + h
        )

    return observations_dict["y_forecast_index"]


def _check_fitted_values(model_prepared, occurrence_dict, observations_dict):
    """
    Check fitted values for NaNs and adjust for occurrence if needed.

    Parameters
    ----------
    model_prepared : dict
        Dictionary with the prepared model including fitted values
    occurrence_dict : dict
        Dictionary with occurrence model parameters

    Returns
    -------
    dict
        Updated model_prepared dictionary
    """
    # Check for NaNs in fitted values
    if np.any(np.isnan(model_prepared["y_fitted"])) or np.any(
        pd.isna(model_prepared["y_fitted"])
    ):
        warnings.warn(
            "Something went wrong in the estimation of the model and NaNs were "
            "produced. "
            "If this is a mixed model, consider using the pure ones instead."
        )

    # Apply occurrence model to fitted values if present
    if occurrence_dict["occurrence_model"]:
        model_prepared["y_fitted"][:] = (
            model_prepared["y_fitted"] * occurrence_dict["p_fitted"]
        )

    # Fix cases when we have zeroes in the provided occurrence (zeros and ones, also
    # when the occurrence of the horizon replaces it). At the missing values the fitted
    # is the prediction of the model
    if (
        occurrence_dict.get("p_fitted") is not None
        and not (occurrence_dict["occurrence_model"])
    ):
        zero = ~observations_dict["ot_logical"] & observed_mask(observations_dict)
        model_prepared["y_fitted"][zero] = (
            model_prepared["y_fitted"][zero] * occurrence_dict["p_fitted"][zero]
        )

    return model_prepared


def _initialize_forecast_series(observations_dict, general_dict):
    """
    Initialize a pandas Series for forecasts with appropriate index.

    Parameters
    ----------
    observations_dict : dict
        Dictionary with observation data and related information
    general_dict : dict
        Dictionary with general model parameters

    Returns
    -------
    pandas.Series
        Initialized forecast series with NaN values
    """
    if general_dict["h"] <= 0:
        return None

    if not isinstance(observations_dict.get("y_in_sample"), pd.Series):
        # Use safe index creation for non-Series input
        index = _safe_create_index(
            start=observations_dict["y_forecast_start"],
            periods=general_dict["h"],
            freq=observations_dict["frequency"],
        )
        forecast_series = pd.Series(np.full(general_dict["h"], np.nan), index=index)
    else:
        forecast_series = pd.Series(
            np.full(general_dict["h"], np.nan),
            index=observations_dict["y_forecast_index"],
        )

    return forecast_series


def _determine_forecast_interval(
    general_dict, model_type_dict, explanatory_checked, lags_dict
):
    """
    Determine the appropriate interval type for forecasting.

    Parameters
    ----------
    general_dict : dict
        Dictionary with general model parameters
    model_type_dict : dict
        Dictionary with model type information
    explanatory_checked : dict
        Dictionary with external regressors information
    lags_dict : dict
        Dictionary with lag-related information

    Returns
    -------
    dict
        Updated general_dict with interval type
    """
    # If this is "prediction", do simulations for multiplicative components
    if general_dict["interval"] == "prediction":
        # Simulate stuff for the ETS only, and for ADAM ETS with a multiplicative error,
        # whose states move by (1+e)^g and drift below the skeleton (but the pure
        # multiplicative one with the log-normal distribution, exact in logs)
        trend_type = model_type_dict["trend_type"]
        season_type = model_type_dict["season_type"]
        distribution = (
            general_dict.get("distribution_new") or general_dict["distribution"]
        )
        log_normal_exact = (
            distribution == "dlnorm"
            and not model_type_dict.get("arima_model", False)
            and trend_type != "A"
            and season_type != "A"
        )
        if (
            model_type_dict["ets_model"] or explanatory_checked["xreg_number"] > 0
        ) and (
            trend_type == "M"
            or (season_type == "M" and general_dict["h"] > lags_dict["lags_model_min"])
            or (
                model_type_dict["ets_model"]
                and general_dict.get("ets") == "adam"
                and model_type_dict["error_type"] == "M"
                and not log_normal_exact
            )
        ):
            general_dict["interval"] = "simulated"
        else:
            general_dict["interval"] = "approximate"

    return general_dict


def _generate_point_forecasts(
    observations_dict,
    lags_dict,
    model_prepared,
    lookup,
    model_type_dict,
    components_dict,
    explanatory_checked,
    constants_checked,
    general_dict,
    adam_cpp,
):
    """
    Generate point forecasts using adam_cpp.forecast().

    Parameters
    ----------
    observations_dict : dict
        Dictionary with observation data and related information
    lags_dict : dict
        Dictionary with lag-related information
    model_prepared : dict
        Dictionary with the prepared model
    lookup : numpy.ndarray
        Lookup table for forecasting
    model_type_dict : dict
        Dictionary with model type information
    components_dict : dict
        Dictionary with components information
    explanatory_checked : dict
        Dictionary with external regressors information
    constants_checked : dict
        Dictionary with information about constants
    general_dict : dict
        Dictionary with general model parameters

    Returns
    -------
    numpy.ndarray
        Array of point forecasts
    """
    # Get all the necessary matrices for forecasting
    mat_vt, mat_wt, vec_g, mat_f = _prepare_matrices_for_forecast(
        model_prepared, observations_dict, lags_dict, general_dict
    )

    # Prepare data for adam_forecaster
    # Must copy: adam_cpp.forecast() modifies profilesRecent in-place via carma memory
    # sharing, advancing the profile from T to T+h. Copy prevents corruption.
    profiles_recent_table = np.asfortranarray(
        model_prepared["profiles_recent_table"].copy(), dtype=np.float64
    )
    index_lookup_table = np.asfortranarray(lookup, dtype=np.uint64)

    # Fix a bug I cant trace
    components_dict["components_number_ets_non_seasonal"] = (
        components_dict["components_number_ets"]
        - components_dict["components_number_ets_seasonal"]
    )

    # Call adam_cpp.forecast() with the prepared inputs
    # Note: E, T, S, nNonSeasonal, nSeasonal, nArima, nXreg, constant are set
    # during adamCore construction
    forecast_result = adam_cpp.forecast(
        matrixWt=np.asfortranarray(mat_wt, dtype=np.float64),
        matrixF=np.asfortranarray(mat_f, dtype=np.float64),
        indexLookupTable=index_lookup_table,
        profilesRecent=profiles_recent_table,
        horizon=general_dict["h"],
    )
    y_forecast = forecast_result.forecast.flatten()

    return y_forecast


def _forecast_measurement(
    model_prepared, explanatory_checked, components_dict, h, obs_in_sample
):
    """The measurement matrix of the horizon, with the values of the regressors in
    their columns, shared by the point forecasts and the intervals: the new values,
    else those of the holdout followed by the last in-sample ones, as R's
    adam_xregNewdata()."""
    new_xreg = explanatory_checked.get("new_xreg") if explanatory_checked else None
    if not explanatory_checked or not explanatory_checked.get("xreg_model"):
        return model_prepared
    xreg_start = (
        components_dict["components_number_ets"]
        + components_dict["components_number_arima"]
    )
    # Without new values, the dummies of the outliers are zero in the future, as in R
    names = explanatory_checked.get("xreg_names") or []
    dummies = [xreg_start + i for i, n in enumerate(names) if OUTLIER_NAMES.match(n)]
    measurement = model_prepared["measurement"]
    if measurement.shape[0] < h:
        mat_wt = np.tile(measurement[-1], (h, 1))
    else:
        holdout = measurement[obs_in_sample : obs_in_sample + h]
        last = measurement[obs_in_sample - (h - len(holdout)) : obs_in_sample]
        mat_wt = np.vstack([holdout, last])
    if new_xreg is None:
        mat_wt[:, dummies] = 0
    else:
        # The last values repeated, or the last h of them, as R's adam_xregNewdata()
        if new_xreg.shape[0] < h:
            warnings.warn(
                f"X has {new_xreg.shape[0]} observations, while {h} are needed. "
                "Using the last available values as future ones.",
                stacklevel=5,
            )
            pad = np.repeat(new_xreg[-1:], h - new_xreg.shape[0], axis=0)
            new_xreg = np.vstack([new_xreg, pad])
        elif new_xreg.shape[0] > h:
            warnings.warn(
                f"X has {new_xreg.shape[0]} observations, while only {h} are "
                f"needed. Using the last {h} of them.",
                stacklevel=5,
            )
            new_xreg = new_xreg[-h:]
        xreg_end = xreg_start + explanatory_checked["xreg_number"]
        mat_wt[:, xreg_start:xreg_end] = new_xreg
    return {**model_prepared, "measurement_forecast": mat_wt}


def _handle_forecast_safety_checks(
    y_forecast, model_type_dict, model_prepared, general_dict
):
    """
    Perform safety checks on forecasts and issue warnings if needed.

    Parameters
    ----------
    y_forecast : numpy.ndarray
        Array of point forecasts
    model_type_dict : dict
        Dictionary with model type information
    model_prepared : dict
        Dictionary with the prepared model
    general_dict : dict
        Dictionary with general model parameters

    Returns
    -------
    numpy.ndarray
        Corrected forecast array
    """
    # Replace NaN values with zeros
    if np.any(np.isnan(y_forecast)):
        y_forecast[np.isnan(y_forecast)] = 0

    # Issue warning about potentially explosive multiplicative trend
    # Make safety checks
    # If there are NaN values
    if np.any(np.isnan(y_forecast)):
        y_forecast[np.isnan(y_forecast)] = 0

    # Make a warning about the potential explosive trend
    if (
        model_type_dict["trend_type"] == "M"
        and not model_type_dict["damped"]
        and model_prepared["profiles_recent_table"][1, 0] > 1
        and general_dict["h"] > 10
    ):
        warnings.warn(
            "Your model has a potentially explosive multiplicative trend. "
            "I cannot do anything about it, so please just be careful."
        )

    return y_forecast


def _process_occurrence_forecast(occurrence_dict, general_dict):
    """
    Process occurrence forecasts for forecast horizon.

    Parameters
    ----------
    occurrence_dict : dict
        Dictionary with occurrence model parameters
    general_dict : dict
        Dictionary with general model parameters

    Returns
    -------
    numpy.ndarray
        Array of occurrence probabilities for forecast horizon
    """
    # Initialize occurrence model flag
    occurrence_model = False
    # If the occurrence values are provided for the holdout (in place of the type
    # or of a fitted occurrence model)
    provided = occurrence_dict.get("occurrence")
    if not (
        provided is None or isinstance(provided, str) or hasattr(provided, "predict")
    ):
        p_forecast = np.ravel(np.asarray(provided, dtype=float))
    else:
        # If this is a mixture model, produce forecasts for the occurrence
        if occurrence_dict.get("occurrence_model"):
            occurrence_model = True
            # Use pre-computed p_forecast if available (set by ADAM.predict before
            # calling forecaster so intervals can use the actual OM probabilities).
            if occurrence_dict.get("p_forecast") is not None:
                p_forecast = np.asarray(occurrence_dict["p_forecast"], dtype=float)
            else:
                p_forecast = np.ones(general_dict["h"])
        else:
            occurrence_model = False
            # If this was provided occurrence, then use provided values
            if (
                occurrence_dict.get("occurrence") is not None
                and occurrence_dict.get("occurrence") == "provided"
                and occurrence_dict.get("p_forecast") is not None
            ):
                p_forecast = occurrence_dict["p_forecast"]
            else:
                p_forecast = np.ones(general_dict["h"])

    # Make sure that the values are of the correct length
    if general_dict["h"] < len(p_forecast):
        p_forecast = p_forecast[: general_dict["h"]]
    elif general_dict["h"] > len(p_forecast):
        p_forecast = np.concatenate(
            [p_forecast, np.repeat(p_forecast[-1], general_dict["h"] - len(p_forecast))]
        )
    # Provided probabilities, rather than the values of the occurrence, make a mixture
    if not occurrence_model and np.any((p_forecast > 0) & (p_forecast < 1)):
        occurrence_model = True

    return p_forecast, occurrence_model


def forecaster(
    model_prepared,
    observations_dict,
    general_dict,
    occurrence_dict,
    lags_dict,
    model_type_dict,
    explanatory_checked,
    components_dict,
    constants_checked,
    params_info,
    adam_cpp,
    interval="prediction",
    level=0.95,
    side="both",
):
    """
    Generate point forecasts and prediction intervals from an estimated ADAM model.

    This function takes a prepared (fitted) ADAM model and produces forecasts for a
    specified horizon h. It can generate point forecasts, prediction intervals, or both.
    The forecasting process uses the **recursive multi-step ahead** approach where each
    forecast step updates the state vector for the next step.

    **Forecasting Process**:

    1. **Preparation**: Set up forecast index, check fitted values, validate horizon
    2. **Lookup Table**: Create index mapping for accessing lagged states
    3. **Point Forecasts**: Call C++ forecaster to generate h-step ahead predictions
       using the state-space recursion:

       .. math::

           \\hat{y}_{T+h} = w_{T+h}' v_{T+h|T}

           v_{T+h|T} = F v_{T+h-1|T}

    4. **Safety Checks**: Ensure forecasts are valid (no NaN, appropriate bounds)
    5. **Occurrence Adjustment**: Apply occurrence probabilities for intermittent data
    6. **Cumulative Forecasts**: Sum forecasts if cumulative=True (for demand totals)
    7. **Prediction Intervals**: Generate confidence bounds using parametric,
       simulation, or bootstrap methods

    **Prediction Interval Methods**:

    - **Parametric** (default): Analytical intervals based on assumed error distribution
      and state-space variance formulas. Fast and accurate for well-specified models.

    - **Simulation**: Monte Carlo simulation of future paths using estimated model and
      error distribution. More flexible but slower. Recommended for:

      * Multiplicative error models
      * Intermittent demand
      * Non-normal distributions

    - **Bootstrap**: Resampling residuals to generate intervals (not fully
      implemented yet)

    Parameters
    ----------
    model_prepared : dict
        Prepared model from ``preparator()`` containing:

        - **'states'**: State vector matrix (n_components × T), last columns are
          used as starting point for forecasting
        - **'y_fitted'**: Fitted values for in-sample period
        - **'residuals'**: Model residuals
        - **'mat_wt'**: Measurement matrix
        - **'mat_f'**: Transition matrix
        - **'vec_g'**: Persistence vector
        - **'persistence_level'**: Estimated α (level smoothing)
        - **'persistence_trend'**: Estimated β (if trendy)
        - **'persistence_seasonal'**: Estimated γ (if seasonal)
        - **'phi'**: Damping parameter (if damped trend)
        - **'scale'**: Estimated error scale parameter
        - **'initial_level'**, **'initial_trend'**, **'initial_seasonal'**: Initial
          states
        - **'arima_polynomials'**: AR/MA polynomials (if ARIMA)

    observations_dict : dict
        Observation information containing:

        - 'y_in_sample': In-sample observed values
        - 'obs_in_sample': Number of in-sample observations
        - 'y_forecast_start': Starting time for forecasts
        - 'y_forecast_index': Pandas index for forecast period
        - 'frequency': Time series frequency (for date indexing)

    general_dict : dict
        General configuration containing:

        - **'h'**: Forecast horizon (number of steps ahead)
        - 'distribution': Error distribution ('dnorm', 'dgamma', etc.)
        - 'cumulative': Whether to produce cumulative forecasts
        - 'nsim': Number of simulations (for simulation method, default 10000)
        - 'interval': Interval type ('none', 'prediction', 'simulated', 'approximate')

    occurrence_dict : dict
        Intermittent demand configuration containing:

        - 'occurrence_model': Whether occurrence model is active
        - 'p_fitted': Fitted occurrence probabilities (if occurrence model)
        - 'ot_logical': Boolean mask for non-zero observations

    lags_dict : dict
        Lag structure containing:

        - 'lags': Primary lag vector
        - 'lags_model': Lags for each state component
        - 'lags_model_all': Complete lag specification
        - 'lags_model_max': Maximum lag (lookback period)

    model_type_dict : dict
        Model type specification containing:

        - 'error_type': 'A' (additive) or 'M' (multiplicative)
        - 'trend_type': 'N', 'A', 'Ad', 'M', 'Md'
        - 'season_type': 'N', 'A', 'M'
        - 'ets_model': Whether ETS components exist
        - 'arima_model': Whether ARIMA components exist
        - 'model_is_trendy': Trend presence flag
        - 'model_is_seasonal': Seasonality presence flag

    explanatory_checked : dict
        External regressors specification containing:

        - 'xreg_model': Whether regressors are present
        - 'xreg_number': Number of regressors
        - 'xreg_data': Regressor values for forecast period (if available)

    components_dict : dict
        Component counts containing:

        - 'components_number_all': Total state dimension
        - 'components_number_ets': ETS component count
        - 'components_number_arima': ARIMA component count

    constants_checked : dict
        Constant term specification containing:

        - 'constant_required': Whether constant is included

    params_info : list or array
        Parameter count information:

        - params_info[0][0]: Number of states
        - params_info[1][0]: Number of parameters estimated

    interval : str, default="prediction"
        Interval type, matching R's ``forecast.adam()``::

        - **"none"**: No intervals, point forecasts only.
        - **"prediction"**: Automatically selects "simulated" or "approximate".
        - **"simulated"**: Simulation-based intervals (Monte Carlo).
        - **"approximate"**: Analytical (parametric) intervals.

    level : float or list of float
        Confidence level(s) for prediction intervals.

        - Single value: e.g., 0.95 for 95% intervals
        - List: e.g., [0.80, 0.95] for 80% and 95% intervals (currently only first used)

        Standard values: 0.80 (80%), 0.90 (90%), 0.95 (95%), 0.99 (99%)

    side : str
        Which prediction interval bounds to compute:

        - **"both"**: Lower and upper bounds (default)
        - **"lower"**: Lower bound only
        - **"upper"**: Upper bound only

    Returns
    -------
    ForecastResult
        Structured result with attributes:

        - **mean**: ``pd.Series`` of point forecasts (always present).
        - **lower**: ``pd.DataFrame`` of lower bounds, columns are quantile
          values (e.g. ``0.025``).  ``None`` when ``interval="none"``
          or ``side="upper"``.
        - **upper**: ``pd.DataFrame`` of upper bounds, columns are quantile
          values (e.g. ``0.975``).  ``None`` when ``interval="none"``
          or ``side="lower"``.
        - **level**, **side**, **interval**: echo of the requested parameters.

        Also supports DataFrame-style access (``result["mean"]``,
        ``result.shape``, ``result.columns``) for backward compatibility.
        Use ``result.to_dataframe()`` for a flat ``pd.DataFrame``.

    Notes
    -----
    **Recursive Forecasting**:

    The forecaster uses a recursive approach where:

    1. At h=1: Use final state vector from fitting
    2. At h=2: Update states using h=1 forecast
    3. Continue recursively through horizon h

    This naturally propagates uncertainty as h increases.

    **State Vector Evolution**:

    For each forecast step, the state vector evolves as:

    .. math::

        v_{T+h|T} = F v_{T+h-1|T} + g \\cdot 0

    The error term is zero for point forecasts (expected value).

    **Interval Width Growth**:

    Prediction intervals widen with forecast horizon due to:

    - Accumulation of forecast errors (one-step → multi-step)
    - Uncertainty in parameter estimates
    - Uncertainty in state values

    For multiplicative error models, intervals grow faster than additive models.

    **Occurrence Probabilities**:

    For intermittent demand, forecasts are adjusted by occurrence probability:

    .. math::

        E[y_{T+h}] = E[y_{T+h} | \\text{demand}] \\times P(\\text{demand})

    Intervals account for both demand size and demand probability uncertainties.

    **Cumulative Forecasts**:

    When cumulative=True, useful for inventory management:

    - Point forecast: Sum of individual forecasts
    - Intervals: Account for correlation between forecast errors
    - Occurrence: Uses simulation method automatically (complex distribution)

    **Performance**:

    - Point forecasts only: Very fast (~1ms for h=100)
    - Parametric intervals: Fast (~5-10ms)
    - Simulation intervals: Slower (100-500ms depending on nsim)

    **Zero and Negative Forecasts**:

    - Multiplicative models: Forecasts bounded below by small positive value
    - Intermittent data: Zero forecasts occur when occurrence probability < threshold
    - Negative forecasts: Possible with additive error if data trends strongly down

    See Also
    --------
    preparator : Prepares model for forecasting (called before forecaster)
    generate_prediction_interval : Parametric interval calculation
    generate_simulation_interval : Simulation-based interval calculation
    adam_forecaster : C++ backend for fast recursive forecasting

    Examples
    --------
    Generate point forecasts only::

        >>> result = forecaster(..., interval='none')
        >>> print(result.mean)           # pd.Series of point forecasts
        >>> print(result.lower)          # None

    Generate 95% prediction intervals (auto-selects method)::

        >>> result = forecaster(..., interval='prediction', level=0.95)
        >>> print(result.lower.columns)  # Float64Index([0.025])
        >>> print(result.upper.columns)  # Float64Index([0.975])

    Generate simulation-based intervals::

        >>> result = forecaster(..., interval='simulated', level=0.90)

    Cumulative forecast for inventory planning::

        >>> result = forecaster(
        ...     general_dict={'h': 12, 'cumulative': True, ...},
        ...     interval='prediction', level=0.95, ...
        ... )
    """
    # The mean or the median rather than the skeleton
    if general_dict.get("point", "skeleton") != "skeleton":
        return _forecast_point(
            dict(
                model_prepared=model_prepared,
                observations_dict=observations_dict,
                general_dict=general_dict,
                occurrence_dict=occurrence_dict,
                lags_dict=lags_dict,
                model_type_dict=model_type_dict,
                explanatory_checked=explanatory_checked,
                components_dict=components_dict,
                constants_checked=constants_checked,
                params_info=params_info,
                adam_cpp=adam_cpp,
                interval=interval,
                level=level,
                side=side,
            )
        )

    # 1. Prepare forecast index
    _prepare_forecast_index(observations_dict, general_dict)
    # 2. Check fitted values for issues and adjust for occurrence
    model_prepared = _check_fitted_values(
        model_prepared, occurrence_dict, observations_dict
    )

    # 3. Return empty result if horizon is zero
    if general_dict["h"] <= 0:
        return None

    # 4. Initialize forecast series structure (but we'll use numpy arrays for
    # calculations). We don't need to store this value since we're only using
    # numpy arrays internally
    _initialize_forecast_series(observations_dict, general_dict)

    # 5. Prepare lookup table for forecasting
    lookup = _prepare_lookup_table(lags_dict, observations_dict, general_dict)
    if not general_dict.get("_gap_shift"):
        model_prepared = _forecast_measurement(
            model_prepared,
            explanatory_checked,
            components_dict,
            general_dict["h"],
            observations_dict["obs_in_sample"],
        )

    # 6. Set interval from caller and resolve "prediction" → "simulated"/"approximate"
    general_dict["interval"] = interval
    general_dict = _determine_forecast_interval(
        general_dict, model_type_dict, explanatory_checked, lags_dict
    )

    # 6b. The forecast from the last observed size, with the k last periods of the
    # sample without one
    result = _forecast_trailing(
        model_prepared,
        observations_dict,
        general_dict,
        occurrence_dict,
        lags_dict,
        model_type_dict,
        explanatory_checked,
        components_dict,
        constants_checked,
        params_info,
        adam_cpp,
        level,
        side,
    )
    if result is not None:
        return result

    # 7. Generate point forecasts using adam_cpp.forecast()
    y_forecast_values = _generate_point_forecasts(
        observations_dict,
        lags_dict,
        model_prepared,
        lookup,
        model_type_dict,
        components_dict,
        explanatory_checked,
        constants_checked,
        general_dict,
        adam_cpp,
    )

    # 8. Perform safety checks on forecasts
    y_forecast_values = _handle_forecast_safety_checks(
        y_forecast_values, model_type_dict, model_prepared, general_dict
    )

    # Point forecasts always come from adam_cpp.forecast(), not from the
    # simulation mean — the deterministic forecast is more accurate and
    # avoids Monte-Carlo noise.
    resolved_interval = general_dict["interval"]

    # 9. Process occurrence forecasts
    p_forecast, occurrence_model = _process_occurrence_forecast(
        occurrence_dict, general_dict
    )

    # 10. Apply occurrence probabilities and handle cumulative. The intervals of an
    # occurrence model are of the sizes, around their forecasts
    y_sizes = y_forecast_values
    y_forecast_values = y_forecast_values * p_forecast
    if general_dict.get("cumulative"):
        # The h steps after the sample, with the origin k periods before its end; a
        # model in logs sums its forecasts in the space of the data
        if general_dict.get("_log_model"):
            y_forecast_values = np.exp(y_sizes) * p_forecast
        y_forecast_values = np.sum(
            y_forecast_values[int(general_dict.get("_gap_shift", 0) or 0) :]
        )
        y_sizes = y_forecast_values
    # For cumulative+occurrence the Bernoulli sum is non-trivial; force simulated
    # (not for the occurrence of the missing values only, whose probability is one).
    # So do the multiplicative models: the variance of the sum of their errors needs
    # the covariances of the horizons, which their analytical variances do not have.
    # A model in logs sums its paths in the space of the data
    occurrence_model = occurrence_model and np.any(np.asarray(p_forecast) < 1)
    multiplicative = "M" in (
        model_type_dict["error_type"],
        model_type_dict["trend_type"],
        model_type_dict["season_type"],
    ) or (general_dict.get("distribution_new") or general_dict["distribution"]) in (
        "dlnorm",
        "dinvgauss",
        "dgamma",
        "dls",
        "dllaplace",
        "dlgnorm",
    )
    if general_dict.get("cumulative", False) and (
        occurrence_model
        or (multiplicative and resolved_interval == "approximate")
        or (general_dict.get("_log_model") and resolved_interval != "none")
    ):
        general_dict["interval"] = "simulated"
        resolved_interval = "simulated"

    # 12. Determine index: single row for cumulative, full horizon otherwise
    is_cumulative = general_dict.get("cumulative", False)
    forecast_index = (
        observations_dict["y_forecast_index"][:1]
        if is_cumulative
        else observations_dict["y_forecast_index"]
    )

    if resolved_interval == "none":
        return ForecastResult(
            mean=pd.Series(y_forecast_values, index=forecast_index, name="mean"),
            lower=None,
            upper=None,
            level=level,
            side=side,
            interval=resolved_interval,
        )
    else:
        if level is None:
            warnings.warn("No confidence level specified. Using default level of 0.95")
            level = 0.95

        level_low, level_up = ensure_level_format(level, side)

        # The quantiles relative to the forecast: of the paths, around the forecast
        # with the occurrence, and of the distribution, around the sizes
        centre = y_forecast_values if resolved_interval == "simulated" else y_sizes
        if resolved_interval == "simulated":
            nsim = general_dict.get("nsim", 10000)
            y_lower, y_upper, y_simulated, y_mean = generate_simulation_interval(
                y_forecast_values,
                model_prepared,
                general_dict,
                observations_dict,
                model_type_dict,
                lags_dict,
                components_dict,
                explanatory_checked,
                constants_checked,
                params_info,
                adam_cpp,
                level_low,
                level_up,
                nsim=nsim,
                p_forecast=p_forecast if occurrence_model else None,
            )
            # The cumulative forecast is the mean of the simulated sums, as in R
            if general_dict.get("cumulative", False):
                y_forecast_values = y_mean
            if general_dict.get("scenarios", False):
                general_dict["_scenarios_matrix"] = y_simulated
        elif resolved_interval == "approximate":
            y_lower, y_upper = generate_prediction_interval(
                y_sizes,
                model_prepared,
                general_dict,
                observations_dict,
                model_type_dict,
                lags_dict,
                params_info,
                level_low,
                level_up,
                p_forecast=p_forecast if occurrence_model else None,
            )
            if general_dict.get("scenarios", False):
                warnings.warn('scenarios=True requires interval="simulated". Ignored.')
        elif resolved_interval in ("semiparametric", "empirical", "nonparametric"):
            y_lower, y_upper = generate_multistep_interval(
                y_sizes,
                model_prepared,
                general_dict,
                observations_dict,
                model_type_dict,
                lags_dict,
                params_info,
                adam_cpp,
                level_low,
                level_up,
                resolved_interval,
            )
            if general_dict.get("scenarios", False):
                warnings.warn('scenarios=True requires interval="simulated". Ignored.')
        else:
            raise NotImplementedError(
                f'interval="{resolved_interval}" is not yet implemented. '
                '"confidence" and "complete" require reforecast() '
                "which is not yet ported."
            )

        # The bounds around the forecasts (R's adam_intervalBounds)
        y_lower, y_upper = _interval_bounds(
            y_lower,
            y_upper,
            centre,
            level_low,
            level_up,
            model_type_dict["error_type"],
            general_dict.get("cumulative", False),
        )
        n_levels = len(level_low)
        lower_df = None
        upper_df = None
        if side != "upper":
            lower_df = pd.DataFrame(
                {round(level_low[j], 5): y_lower[:, j] for j in range(n_levels)},
                index=forecast_index,
            )
        if side != "lower":
            upper_df = pd.DataFrame(
                {round(level_up[j], 5): y_upper[:, j] for j in range(n_levels)},
                index=forecast_index,
            )

    return ForecastResult(
        mean=pd.Series(y_forecast_values, index=forecast_index, name="mean"),
        lower=lower_df,
        upper=upper_df,
        level=level,
        side=side,
        interval=resolved_interval,
    )


SYMMETRIC_DISTRIBUTIONS = ("dnorm", "dlaplace", "ds", "dgnorm", "dlogis", "dt")


def _forecast_trailing(
    model_prepared,
    observations_dict,
    general_dict,
    occurrence_dict,
    lags_dict,
    model_type_dict,
    explanatory_checked,
    components_dict,
    constants_checked,
    params_info,
    adam_cpp,
    level,
    side,
):
    """With the k last periods of the sample without an observed size, the forecast
    of the pure multiplicative ETS with the drift of the states over them (and of the
    models with a scale model), and the simulated and the cumulative ones of any
    model, start from the last observed size, as h+k steps ahead, as R's
    forecast.adam: the uncertainty of the states over those periods is then that of
    the k first steps (R's adam_forecastTrailing). None when it does not apply."""
    trailing = int(general_dict.get("_gap_trailing", 0) or 0)
    cumulative = general_dict.get("cumulative", False)
    if (
        trailing
        and model_prepared.get("profile_observed") is not None
        and (
            cumulative
            or general_dict.get("_gap_drifting", False)
            or general_dict["interval"] == "simulated"
        )
    ):
        h = general_dict["h"]
        obs = observations_dict["obs_in_sample"]
        # The profile at the origin, with the corrections of the filter that the
        # states do not record
        profile = np.array(model_prepared["profile_observed"], dtype=float)
        _, mat_wt, _, _ = _prepare_matrices_for_forecast(
            model_prepared, observations_dict, lags_dict, general_dict
        )
        measurement = np.vstack(
            [np.asarray(model_prepared["measurement"])[obs - trailing : obs], mat_wt]
        )
        p_forecast, _ = _process_occurrence_forecast(occurrence_dict, general_dict)
        # The variances and the means of the filter (of the steps after the sample)
        # at the last h steps
        general_shifted = {
            **general_dict,
            "h": h + trailing,
            "_gap_trailing": 0,
            "_gap_shift": trailing,
            **{
                key: np.concatenate([np.ones(trailing), np.ravel(general_dict[key])])
                for key in ("_filter_variances", "_filter_mean")
                if general_dict.get(key) is not None
            },
        }
        result = forecaster(
            {
                **model_prepared,
                "profiles_recent_table": profile,
                "measurement_forecast": measurement,
            },
            observations_dict,
            general_shifted,
            # The probabilities of the horizon (provided in place of the type, or of
            # the occurrence model) after ones over those periods
            {
                **occurrence_dict,
                **{
                    key: np.concatenate([np.ones(trailing), p_forecast])
                    for key in ("p_forecast", "occurrence")
                    if key == "p_forecast"
                    or not isinstance(occurrence_dict.get(key), (str, type(None)))
                },
            },
            lags_dict,
            model_type_dict,
            explanatory_checked,
            components_dict,
            constants_checked,
            params_info,
            adam_cpp,
            interval=general_dict["interval"],
            level=level,
            side=side,
        )
        # The forecast of the h steps after the sample (the cumulative one sums them)
        _prepare_forecast_index(observations_dict, general_dict)
        index = observations_dict["y_forecast_index"]
        if cumulative:
            index, trailing = index[:1], 0
        if general_shifted.get("_scenarios_matrix") is not None:
            general_dict["_scenarios_matrix"] = np.asarray(
                general_shifted["_scenarios_matrix"]
            )[trailing:]
        return ForecastResult(
            mean=pd.Series(
                np.asarray(result.mean)[trailing:], index=index, name="mean"
            ),
            lower=(
                None
                if result.lower is None
                else result.lower.iloc[trailing:].set_axis(index, axis=0)
            ),
            upper=(
                None
                if result.upper is None
                else result.upper.iloc[trailing:].set_axis(index, axis=0)
            ),
            level=result.level,
            side=result.side,
            interval=result.interval,
        )
    return None


def _skeleton_steps(
    point,
    model_type_dict,
    components_dict,
    lags_dict,
    distribution,
    adam_ets=False,
    gapped=False,
):
    """The number of the first steps where the skeleton is the mean (median) of the
    forecast distribution (R's ``adam_skeletonSteps``). The mean: wherever the model
    is linear in the errors or they multiply additive components and the mean of the
    error is its neutral value; with a multiplicative trend only at the first step,
    and with a multiplicative seasonality until its first lag. ADAM ETS moves its
    multiplicative components by (1+e)^g, whose mean is below one: with a
    multiplicative error the skeleton is the mean at the first step only, and with
    any multiplicative component not after the periods without an observed size at
    the end of the sample (``gapped``). The median: an additive model with a
    symmetric distribution."""
    e_type = model_type_dict["error_type"]
    t_type = model_type_dict.get("trend_type", "N")
    s_type = model_type_dict.get("season_type", "N")
    if point == "median":
        additive = e_type == "A" and t_type != "M" and s_type != "M"
        return np.inf if additive and distribution in SYMMETRIC_DISTRIBUTIONS else 0
    if e_type == "M" and components_dict.get("components_number_arima", 0) > 0:
        return 0
    if adam_ets and "M" in (e_type, t_type, s_type):
        if gapped:
            return 0
        if e_type == "M":
            return 1
    if t_type == "M":
        return 1
    if s_type == "M":
        return lags_dict["lags_model_min"]
    return np.inf


def _forecast_point(arguments):
    """The mean (of the simulated paths, with the occurrence drawn in them) or the
    median (the 50% quantile of the method of the interval, simulated with an
    occurrence) beyond the first steps where the skeleton is it (R's
    ``adam_pointForecast``)."""
    general_dict = arguments["general_dict"]
    point = general_dict["point"]

    def run(**changes):
        general = {**general_dict, "point": "skeleton", **changes.pop("general", {})}
        return forecaster(**{**arguments, "general_dict": general, **changes}), general

    result, _ = run()
    if result is None:
        return None
    h = general_dict["h"]
    cumulative = general_dict.get("cumulative", False)
    p_forecast, occurrence_model = _process_occurrence_forecast(
        arguments["occurrence_dict"], {**general_dict}
    )
    intermittent = occurrence_model and np.any(np.asarray(p_forecast) < 1)
    distribution = general_dict.get("distribution_new") or general_dict["distribution"]
    steps = _skeleton_steps(
        point,
        arguments["model_type_dict"],
        arguments["components_dict"],
        arguments["lags_dict"],
        distribution,
        general_dict.get("ets") == "adam",
        not np.ravel(arguments["observations_dict"]["ot_logical"])[-1],
    )
    # Nor of a model in logs (R's adam_skeletonSteps)
    if (point == "median" and intermittent) or general_dict.get("_log_model"):
        steps = 0
    if steps >= h:
        return result

    skeleton = np.asarray(result.mean, dtype=float)
    if point == "mean":
        _, general = run(
            interval="simulated", general={"scenarios": True, "cumulative": False}
        )
        paths = np.asarray(general["_scenarios_matrix"], dtype=float)
        # A model in logs averages its paths in the space of the data, whose mean
        # predict() takes the exponent of when it is not cumulative
        log_model = general_dict.get("_log_model", False)
        if log_model:
            paths = np.exp(paths)
        values = np.atleast_1d(
            np.mean(np.sum(paths, axis=0)) if cumulative else np.mean(paths, axis=1)
        )
        if log_model and not cumulative:
            values = np.log(values)
    else:
        interval = arguments["interval"]
        if intermittent:
            interval = "simulated"
        elif interval == "none":
            interval = "prediction"
        median, _ = run(interval=interval, level=0.5, side="upper")
        values = np.ravel(np.asarray(median.upper, dtype=float))
    if not cumulative and steps > 0:
        values[: int(steps)] = skeleton[: int(steps)]
    result.mean = pd.Series(values, index=result.mean.index, name="mean")
    return result
