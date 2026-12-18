"""Tests of TBATS, mirroring tests/testthat/test_tbats.R."""

import pathlib
import warnings

import numpy as np
import pandas as pd
import pytest

from smooth import TBATS
from smooth.adam_general.core.tbats import fitter as ft
from smooth.adam_general.core.tbats import structure as st

ORDERS0 = {"ar": 0, "ma": 0, "select": False}
ARMA11 = {"ar": 1, "ma": 1, "select": False}


@pytest.fixture(scope="module")
def air():
    path = pathlib.Path(__file__).parent / "data" / "ces_airpassengers.csv"
    return pd.read_csv(path, float_precision="round_trip")["y"].to_numpy(dtype=float)


def _rotation_form(
    eps, frequency, gammas, level, trend, alpha, beta, s, s_star, ar, ma, arma
):
    """De Livera's rotation form with ADAM's ARMA(1,1), from the states at t=0."""
    y = np.zeros(len(eps))
    for t, e in enumerate(eps):
        y[t] = level + trend + s.sum() + arma + e
        s_new = np.cos(frequency) * s + np.sin(frequency) * s_star + gammas[:, 0] * e
        s_star = -np.sin(frequency) * s + np.cos(frequency) * s_star + gammas[:, 1] * e
        s = s_new
        level = level + trend + alpha * e
        trend = trend + beta * e
        arma = ar * arma + (ar + ma) * e
    return y


def test_errors_are_those_of_the_rotation_form():
    rng = np.random.default_rng(11)
    tt = np.arange(1, 301)
    y = (
        200
        + 0.2 * tt
        + 5 * np.sin(2 * np.pi * tt / 7)
        + 3 * np.cos(2 * np.pi * tt / 30.4375)
        + np.cumsum(rng.normal(0, 0.5, 300))
        + rng.normal(size=300)
    )
    fit = TBATS(
        lags=[1, 7, 30.4375],
        harmonics=[2, 1],
        trend="additive",
        lambda_bc=1,
        orders=ARMA11,
        initial="optimal",
    ).fit(y)
    B = dict(zip(fit.coef_names, fit.coef))
    initial = fit.initial_value
    seasonal = initial["seasonal"]
    frequency = 2 * np.pi * seasonal["j"].to_numpy() / seasonal["period"].to_numpy()
    labels = [st._period_label(p) for p in seasonal["period"]]
    gammas = np.column_stack(
        [[B[f"gamma1[{x}]"] for x in labels], [B[f"gamma2[{x}]"] for x in labels]]
    )
    a, b = seasonal["sin"].to_numpy(), seasonal["cos"].to_numpy()
    s1 = a * np.sin(frequency) + b * np.cos(frequency)
    s_star1 = a * np.cos(frequency) - b * np.sin(frequency)
    rotation = _rotation_form(
        fit.residuals,
        frequency,
        gammas,
        initial["level"],
        initial["trend"],
        B["alpha"],
        B["beta"],
        s1,
        s_star1,
        B["phi1[1]"],
        B["theta1[1]"],
        initial["arma"][0],
    )
    # lambda=1 is the identity
    assert np.max(np.abs(rotation - y)) < 1e-8


def test_backcasting_reproduces_a_noise_free_fractional_period():
    tt = np.arange(1, 201)
    y = (
        100
        + 0.5 * tt
        + 10 * np.sin(2 * np.pi * tt / 7.3)
        + 4 * np.cos(2 * np.pi * tt / 7.3)
        + 2 * np.sin(4 * np.pi * tt / 7.3)
    )
    fit = TBATS(
        lags=[1, 7.3],
        harmonics=[2],
        trend="additive",
        lambda_bc=1,
        orders=ORDERS0,
        distribution="dnorm",
        nlopt_kwargs={"B": np.array([0.1, 0.01, 0.01, 0.01]), "maxeval": 1},
    ).fit(y)
    assert np.max(np.abs(fit.residuals)) < 1e-8


def test_lambda_zero_is_the_model_of_the_logarithms(air):
    fit_log = TBATS(
        lags=[1, 12],
        harmonics=[5],
        trend="additive",
        lambda_bc=0,
        orders=ORDERS0,
        distribution="dnorm",
    ).fit(air)
    fit_level = TBATS(
        lags=[1, 12],
        harmonics=[5],
        trend="additive",
        lambda_bc=1,
        orders=ORDERS0,
        distribution="dnorm",
        nlopt_kwargs={"B": fit_log.coef, "maxeval": 1},
    ).fit(np.log(air))
    assert fit_log.loglik == pytest.approx(
        fit_level.loglik - np.log(air).sum(), rel=1e-10
    )


def test_lambda_is_estimated_in_the_unit_interval_or_falls_back(air):
    fit = TBATS(lags=[1, 12], harmonics=[5], trend="additive", orders=ORDERS0).fit(air)
    assert 0 <= fit.lambda_ <= 1
    assert "lambda" in fit.coef_names
    with pytest.warns(UserWarning, match="non-negative data"):
        negative = TBATS(
            lags=[1, 12], harmonics=[5], trend="additive", orders=ORDERS0
        ).fit(air - 200)
    assert negative.lambda_ == 1
    with pytest.warns(UserWarning, match="likelihood"):
        mse = TBATS(
            lags=[1, 12], harmonics=[5], trend="additive", orders=ORDERS0, loss="MSE"
        ).fit(air)
    assert mse.lambda_ == 1


# Issue #447: lambda=1 is the identity, so the fit, the forecasts and the likelihood
# follow negative data; with zeros, lambda<1 needs a loss other than the likelihood
# and lambda>0
def test_negative_data_are_modelled_and_zeros_need_lambda_one_with_likelihood(air):
    arguments = dict(lags=[1, 12], harmonics=[5], trend="additive", orders=ORDERS0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = TBATS(**arguments).fit(300 - air)
    assert np.min(fit.fitted) < 0
    assert np.min(fit.predict(h=12).mean) < 0
    assert np.isfinite(fit.loglik)
    assert np.sum(fit.point_lik()) == pytest.approx(fit.loglik, rel=1e-10)

    zero = np.asarray(air, dtype=float).copy()
    zero[[9, 49]] = 0
    with pytest.warns(UserWarning, match="occurrence"):
        likelihood = TBATS(lambda_bc=0.5, **arguments).fit(zero)
    assert likelihood.lambda_ == 1
    with pytest.warns(UserWarning, match="lambda=0 needs positive data"):
        log = TBATS(lambda_bc=0.0, loss="MAE", **arguments).fit(zero)
    assert log.lambda_ == 1
    # No likelihood: the Jacobian is infinite at the zeros
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mse = TBATS(lambda_bc=0.5, loss="MSE", **arguments).fit(zero)
    assert mse.lambda_ == 0.5
    assert np.isnan(mse.loglik)
    assert all(np.isnan(value) for value in mse.ICs.values())
    assert list(np.where(np.isnan(mse.point_lik()))[0]) == [9, 49]
    forecast = mse.predict(h=12, interval="prediction")
    assert np.all(np.isfinite(forecast.upper.to_numpy()))


@pytest.mark.parametrize("distribution", ["auto", "dnorm", "dlaplace", "ds", "dgnorm"])
def test_the_distributions_are_fitted(air, distribution):
    arguments = dict(lags=[1, 12], harmonics=[5], trend="additive", orders=ORDERS0)
    fit = TBATS(distribution=distribution, **arguments).fit(air)
    assert np.isfinite(fit.loglik)
    assert ("shape" in fit.coef_names) == (distribution == "dgnorm")
    if distribution == "auto":
        # The named distribution closest to the shape, at least as good as its start
        gnorm = TBATS(distribution="dgnorm", **arguments).fit(air)
        shape = gnorm.coef[gnorm.coef_names.index("shape")]
        shapes = {"ds": 0.5, "dlaplace": 1.0, "dnorm": 2.0}
        closest = min(shapes, key=lambda d: abs(np.log(shape / shapes[d])))
        assert fit.distribution_ == closest
        named = TBATS(distribution=closest, **arguments).fit(air)
        assert fit.loglik >= named.loglik - 1e-8
        assert fit.ICs[closest] == pytest.approx(fit.aicc)


def test_a_provided_shape_is_not_estimated(air):
    fit = TBATS(
        lags=[1, 12],
        harmonics=[5],
        trend="additive",
        orders=ORDERS0,
        distribution="dgnorm",
        gnorm_shape=1.5,
    ).fit(air)
    assert "shape" not in fit.coef_names
    arguments = dict(lags=[1, 12], harmonics=[5], trend="additive", orders=ORDERS0)
    assert TBATS(gnorm_shape=0.9, **arguments).fit(air).distribution_ == "dlaplace"
    assert TBATS(loss="MAE", **arguments).fit(air).distribution_ == "dlaplace"


def test_usual_bounds_keep_the_response_in_the_unit_interval(air):
    fit = TBATS(
        lags=[1, 12], harmonics=[5], trend="additive", orders=ORDERS0, bounds="usual"
    ).fit(air)
    B = dict(zip(fit.coef_names, fit.coef))
    seasonal = fit.initial_value["seasonal"]
    frequency = 2 * np.pi * seasonal["j"].to_numpy() / seasonal["period"].to_numpy()
    horizons = np.arange(12)
    response = (
        B["alpha"]
        + np.cos(np.outer(horizons, frequency)) @ np.full(5, B["gamma1[12]"])
        + np.sin(np.outer(horizons, frequency)) @ np.full(5, B["gamma2[12]"])
    )
    assert np.all((response >= 0) & (response <= 1))
    assert B["beta"] <= B["alpha"]


def test_coinciding_harmonics_are_dropped_and_arma_lags_merged():
    table = st.harmonics_table([24, 168], [2, 8])
    assert len(table["frequency"]) == 2 + 7
    assert not np.any((table["period"] == 168) & (table["j"] == 7))
    spec = st.arma_spec({"ar": [1, 1, 2], "ma": 0}, [1, 7, 7.02])
    assert spec["lags"].tolist() == [1, 7]
    assert spec["ar_orders"].tolist() == [1, 2]


@pytest.mark.parametrize("initial", ["backcasting", "optimal", "two-stage"])
def test_admissible_bounds_keep_the_discount_matrix_stable(air, initial):
    fit = TBATS(
        lags=[1, 12], harmonics=[5], trend="damped", orders=ARMA11, initial=initial
    ).fit(air)
    best = fit._best
    values = ft.eigens(
        best["elements"]["mat_f"],
        best["elements"]["vec_g"],
        best["elements"]["w"],
        best["struct"],
    )
    assert values.max() <= 1 + 1e-10


def test_two_stage_cannot_end_below_the_backcasted_fit(air):
    complete = TBATS(
        lags=[1, 12], trend="damped", orders=ARMA11, initial="complete"
    ).fit(air)
    two_stage = TBATS(
        lags=[1, 12], trend="damped", orders=ARMA11, initial="two-stage"
    ).fit(air)
    assert two_stage.loglik >= complete.loglik - 1e-8


def test_the_arma_falls_back_to_none_when_it_does_not_help(air):
    fit = TBATS(
        lags=[1, 12], harmonics=[5], trend="additive", distribution="dnorm"
    ).fit(air)
    assert sum(fit.orders["ar"]) + sum(fit.orders["ma"]) == 0
    assert any("+ARMA" in name for name in fit.ICs)
    assert min(fit.ICs.values()) == pytest.approx(fit.aicc)


def test_the_forecasts_are_the_transformed_forecasts_of_adam(air):
    fit = TBATS(
        lags=[1, 12],
        harmonics=[5],
        trend="damped",
        orders={"ar": 1, "ma": 0},
        h=12,
        holdout=True,
    ).fit(air)
    forecast = fit.predict(h=12, interval="prediction")
    np.testing.assert_allclose(np.asarray(forecast.mean), fit._forecast, rtol=1e-10)
    lower = np.asarray(forecast.lower).ravel()
    upper = np.asarray(forecast.upper).ravel()
    mean = np.asarray(forecast.mean)
    assert np.all((lower < mean) & (mean < upper))
    # The cumulative forecasts come from the paths in the space of the data
    np.testing.assert_allclose(
        fit.predict(h=12, cumulative=True).mean, fit._forecast.sum(), rtol=1e-10
    )
    cumulative = fit.predict(
        h=12, cumulative=True, interval="prediction", point="mean", seed=41
    )
    mean = float(cumulative.mean.iloc[0])
    assert cumulative.lower.iloc[0, 0] < mean < cumulative.upper.iloc[0, 0]
    assert mean == pytest.approx(fit.predict(h=12, point="mean").mean.sum(), rel=1e-2)


def test_point_likelihoods_sum_to_the_log_likelihood(air):
    fit = TBATS(lags=[1, 12], harmonics=[5], trend="additive", orders=ORDERS0).fit(air)
    assert fit.point_lik().sum() == pytest.approx(fit.loglik, rel=1e-12)


def test_the_covariance_is_finite(air):
    fit = TBATS(lags=[1, 12], harmonics=[5], trend="additive", orders=ORDERS0).fit(air)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        covariance = fit.vcov()
    assert np.all(np.isfinite(covariance.to_numpy()))
    assert list(covariance.index) == fit.coef_names


def test_bad_arguments_raise():
    with pytest.raises(ValueError, match="trend"):
        TBATS(trend="multiplicative")
    with pytest.raises(ValueError, match="lambda"):
        TBATS(lambda_bc=2).fit(np.arange(1.0, 30.0))


@pytest.fixture(scope="module")
def damped_arma(air):
    return TBATS(lags=[1, 12], harmonics=[5], trend="damped", orders=ARMA11).fit(air)


def test_reapply_reproduces_the_fit_with_a_tiny_covariance(air):
    fit = TBATS(
        lags=[1, 12], harmonics=[4], trend="additive", lambda_bc=1, orders=ORDERS0
    ).fit(air)
    refitted = fit.reapply(nsim=5, heuristics=1e-12, seed=41)
    assert np.max(np.abs(refitted.refitted.to_numpy() - fit.fitted[:, None])) < 1e-3
    assert refitted.states.shape[2] == 5
    assert np.all(refitted.lambdas == 1)


def test_the_intervals_with_the_uncertainty_of_the_parameters(damped_arma):
    point = np.asarray(damped_arma.predict(h=12).mean)
    for interval in ("confidence", "complete"):
        forecast = damped_arma.predict(h=12, interval=interval, nsim=20, seed=41)
        np.testing.assert_allclose(np.asarray(forecast.mean), point)
        lower = np.ravel(forecast.lower)
        upper = np.ravel(forecast.upper)
        assert np.all(lower <= upper)
    assert np.all(lower < point) and np.all(point < upper)


def test_the_arma_parameters_as_r(damped_arma):
    # R: tbats(y, lags=c(1,12), harmonics=5, trend="damped",
    #          orders=list(ar=1, ma=1, select=FALSE))$arma
    arma = damped_arma.arma_parameters_
    assert list(arma) == ["ar", "ma"]
    assert arma["ar"] == pytest.approx({"phi1[1]": 0.7918228427}, abs=1e-8)
    assert arma["ma"] == pytest.approx({"theta1[1]": -0.1624946249}, abs=1e-8)


@pytest.mark.parametrize("initial", ["backcasting", "optimal"])
def test_the_simulations_start_from_the_initials_of_the_model(air, initial):
    fit = TBATS(
        lags=[1, 12],
        harmonics=[3],
        trend="damped",
        orders={"ar": 1, "ma": 0},
        initial=initial,
    ).fit(air)
    simulated = fit.simulate(nsim=2, seed=41)
    assert simulated.data.shape == (len(air), 2)
    first = (
        st.box_cox(simulated.data.iloc[0].to_numpy(), fit.lambda_)
        - simulated.residuals.iloc[0]
    )
    np.testing.assert_allclose(
        first, st.box_cox(fit.fitted[0], fit.lambda_), rtol=1e-10
    )


def test_confint_stays_inside_the_bounds_of_the_model(damped_arma):
    intervals = damped_arma.confint()
    assert intervals.loc["lambda"].iloc[1] >= 0 and intervals.loc["lambda"].iloc[2] <= 1
    coef = damped_arma.coef
    assert np.all((intervals.iloc[:, 1] <= coef) & (coef <= intervals.iloc[:, 2]))


def test_the_bootstrap_refits_the_model(damped_arma):
    bootstrap = damped_arma.coefbootstrap(nsim=5, seed=41)
    assert bootstrap.coefficients.shape == (
        bootstrap.nsim_effective,
        len(damped_arma.coef),
    )
    assert bootstrap.nsim_effective > 0
    covariance = damped_arma.vcov(type="bootstrap", nsim=5, seed=41)
    assert list(covariance.index) == damped_arma.coef_names


# A series with two regressors, of which the second is noise, and their future values
@pytest.fixture(scope="module")
def xreg_data():
    rng = np.random.default_rng(41)
    times = np.arange(1, 133)
    X = np.column_stack([rng.normal(10, 2, 132), rng.normal(size=132)])
    noise = np.cumsum(rng.normal(size=132)) + rng.normal(size=132)
    y = 200 + 20 * np.sin(2 * np.pi * times / 12) + 5 * X[:, 0] + noise
    return y, pd.DataFrame(X, columns=["x1", "x2"])


@pytest.fixture(scope="module")
def xreg_fit(xreg_data):
    y, X = xreg_data
    return TBATS(
        lags=[1, 12],
        harmonics=[1],
        trend="none",
        orders=ORDERS0,
        lambda_bc=1,
        h=12,
        holdout=True,
    ).fit(y, X)


def test_lambda_zero_with_a_regressor_is_the_model_of_the_logarithms(xreg_data):
    y, X = xreg_data
    arguments = dict(
        lags=[1, 12], harmonics=[1], trend="none", orders=ORDERS0, distribution="dnorm"
    )
    fit_log = TBATS(lambda_bc=0, **arguments).fit(y[:120], X[:120])
    fit_level = TBATS(
        lambda_bc=1, nlopt_kwargs={"B": fit_log.coef, "maxeval": 1}, **arguments
    ).fit(
        np.log(y[:120]), X[:120]
    )
    assert fit_log.loglik == pytest.approx(
        fit_level.loglik - np.sum(np.log(y[:120])), rel=1e-8
    )


def test_the_regressors_are_estimated_and_used_in_the_forecasts(xreg_fit, xreg_data):
    _, X = xreg_data
    assert xreg_fit.model_name.startswith("TBATSX")
    assert list(xreg_fit.initial_value["xreg"]) == ["x1", "x2"]
    assert xreg_fit.initial_value["xreg"]["x1"] == pytest.approx(5, abs=0.5)
    forecast = xreg_fit._forecast
    np.testing.assert_allclose(np.asarray(xreg_fit.predict(h=12).mean), forecast)
    future = X.to_numpy()[120:]
    np.testing.assert_allclose(
        np.asarray(xreg_fit.predict(h=12, X=future).mean), forecast, rtol=1e-12
    )
    # Without X, the latest values available: the holdout, then the last in-sample
    with pytest.warns(UserWarning, match="X is not provided"):
        latest = xreg_fit.predict(h=24)
    np.testing.assert_allclose(
        np.asarray(latest.mean),
        np.asarray(
            xreg_fit.predict(
                h=24, X=X.to_numpy()[[*range(120, 132), *range(108, 120)]]
            ).mean
        ),
        rtol=1e-12,
    )
    assert np.sum(xreg_fit.point_lik()) == pytest.approx(xreg_fit.loglik, rel=1e-8)
    assert np.all(np.isfinite(xreg_fit.vcov().to_numpy()))
    bootstrap = xreg_fit.coefbootstrap(nsim=3, seed=41)
    assert bootstrap.coefficients.shape[1] == len(xreg_fit.coef)
    assert xreg_fit.simulate(nsim=2, seed=41).data.shape == (120, 2)


def test_the_intervals_follow_the_future_regressors(xreg_fit, xreg_data):
    # The simulated paths take the new values of the regressors, as the point
    # forecasts do: the bounds move with them
    _, X = xreg_data
    future = X.to_numpy()[120:] + np.array([10.0, 0.0])
    for interval in ("approximate", "simulated", "complete"):
        forecast = xreg_fit.predict(h=12, X=future, interval=interval, nsim=200)
        mean = np.asarray(forecast.mean)
        assert np.all(mean > xreg_fit._forecast + 40)
        lower, upper = np.ravel(forecast.lower), np.ravel(forecast.upper)
        assert np.all((lower < mean) & (mean < upper))


def test_all_backcast_regressors_are_counted_in_the_parameters(xreg_fit, xreg_data):
    y, X = xreg_data
    fit = TBATS(
        lags=[1, 12],
        harmonics=[1],
        trend="none",
        orders=ORDERS0,
        lambda_bc=1,
        initial="complete",
        h=12,
        holdout=True,
    ).fit(y, X)
    assert not {"x1", "x2"} & set(fit.coef_names)
    assert fit.nparam == xreg_fit.nparam


@pytest.mark.parametrize("bounds", ["usual", "admissible"])
def test_adaptive_regressors_stay_within_the_bounds(bounds):
    rng = np.random.default_rng(41)
    X = np.column_stack([rng.normal(10, 2, 150), rng.normal(size=150)])
    beta = 5 + np.cumsum(rng.normal(0, 0.05, 150))
    noise = np.cumsum(rng.normal(size=150)) + rng.normal(size=150)
    y = 200 + beta * X[:, 0] - 2 * X[:, 1] + noise
    fit = TBATS(regressors="adapt", trend="none", orders=ORDERS0, bounds=bounds).fit(
        y, X
    )
    assert fit.model_name.endswith("{D}")
    deltas = fit.coef[[fit.coef_names.index(n) for n in ("delta1", "delta2")]]
    assert np.all((deltas >= 0) & (deltas <= 1))
    # The averaged condition of ADAM rejects a coefficient that explodes
    exploding = fit.coef.copy()
    exploding[fit.coef_names.index("delta1")] = 3
    assert not fit._best["in_bounds"](exploding)


def test_the_selection_keeps_the_relevant_regressor(xreg_data):
    y, X = xreg_data
    X = X.assign(noise=np.random.default_rng(7).normal(size=len(y)))
    fit = TBATS(lags=[1, 12], regressors="select", h=12, holdout=True).fit(y, X)
    assert fit._xreg_names == ["x1"]
    assert any("+X(x1)" in name for name in fit.ICs)
    np.testing.assert_allclose(np.asarray(fit.predict(h=12).mean), fit._forecast)


def test_the_point_forecasts(air):
    fit = TBATS(lags=[1, 12], harmonics=[3], trend="additive", orders=ORDERS0).fit(air)
    skeleton = fit.predict(h=24).mean.to_numpy()
    np.testing.assert_allclose(fit.predict(h=24, point="median").mean, skeleton)
    mean = fit.predict(h=24, point="mean").mean.to_numpy()
    assert np.all(mean > skeleton)
    # lambda=0 and the S distribution: the mean does not exist
    fit = TBATS(
        lags=[1, 12],
        harmonics=[3],
        trend="additive",
        orders=ORDERS0,
        lambda_bc=0,
        distribution="ds",
    ).fit(air)
    with pytest.warns(UserWarning, match="does not exist"):
        fit.predict(h=3, point="mean", seed=41)
    with pytest.raises(ValueError, match="point"):
        fit.predict(h=3, point="mode")


@pytest.fixture(scope="module")
def intermittent():
    """Log-normal sizes with a weekly pattern, on 45% of the days."""
    rng = np.random.default_rng(41)
    t = np.arange(1, 366)
    sizes = np.exp(2 + 0.4 * np.sin(2 * np.pi * t / 7) + rng.normal(0, 0.3, 365))
    return sizes * rng.binomial(1, 0.45, 365)


def test_the_occurrence_mixture(intermittent):
    # The zeros are fitted as values, and the Box-Cox transform falls back to 1
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        TBATS(lags=[1, 7], orders=ORDERS0).fit(intermittent)
    messages = " ".join(str(w.message) for w in caught)
    assert "occurrence" in messages and "lambda=1" in messages
    fit = TBATS(
        lags=[1, 7], occurrence="odds-ratio", orders=ORDERS0, h=14, holdout=True
    ).fit(intermittent)
    occurrence = fit._occurrence["model"]
    assert fit.nparam == fit._best["n_param_estimated"] + occurrence.nparam
    np.testing.assert_allclose(fit.point_lik().sum(), fit.loglik, rtol=1e-10)
    # The sizes are log-normal
    assert abs(fit.lambda_) < 0.05
    p_forecast = np.asarray(occurrence.predict(h=14).mean)
    forecasted = fit.predict(h=14, interval="prediction")
    sizes = st.box_cox_inverse(fit._best["forecast_bc"], fit.lambda_)
    np.testing.assert_allclose(forecasted.mean, sizes * p_forecast)
    np.testing.assert_allclose(forecasted.mean, fit._forecast)
    # The probability of no demand is above 0.5: the median and the lower bound are 0
    assert np.all(fit.predict(h=14, point="median").mean == 0)
    assert np.all(forecasted.lower.to_numpy() == 0)
    assert np.all(forecasted.upper.to_numpy().ravel() > forecasted.mean.to_numpy())
    assert np.mean(np.asarray(fit.simulate(nsim=2, seed=41).data) == 0) > 0.3
    assert np.mean(fit.reforecast(h=14, nsim=20, seed=41).paths == 0) > 0.3
    reapplied = fit.reapply(nsim=5, seed=41)
    assert np.all(reapplied.errors[fit.actuals == 0] == 0)


def test_the_cumulative_forecasts_of_the_mixture(intermittent):
    # The sum of the skeletons times the probabilities, and the quantiles of the sums
    # of the paths
    fit = TBATS(lags=[1, 7], occurrence="odds-ratio", orders=ORDERS0).fit(intermittent)
    forecasted = fit.predict(h=14)
    cumulative = fit.predict(h=14, cumulative=True, interval="prediction", seed=41)
    mean = float(cumulative.mean.iloc[0])
    assert mean == pytest.approx(forecasted.mean.sum(), rel=1e-10)
    assert cumulative.lower.iloc[0, 0] < mean < cumulative.upper.iloc[0, 0]
    reforecasted = fit.reforecast(
        h=14, cumulative=True, interval="prediction", nsim=20, seed=41
    )
    assert reforecasted.lower.iloc[0, 0] < reforecasted.upper.iloc[0, 0]


def test_the_observations_with_missing_regressors_are_dropped(xreg_data):
    y, X = xreg_data
    arguments = dict(lags=[1, 12], harmonics=[1], trend="none", orders=ORDERS0)
    X_na = X.copy()
    X_na.iloc[[14, 59], 0] = np.nan
    with pytest.warns(UserWarning, match="missing values"):
        fit = TBATS(**arguments).fit(y, X_na)
    y_na = y.copy()
    y_na[[14, 59]] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit_na = TBATS(**arguments).fit(y_na, X)
    assert fit.loglik == pytest.approx(fit_na.loglik, rel=1e-12)
    np.testing.assert_allclose(fit.coef, fit_na.coef, rtol=1e-10)
    assert np.all(np.isnan(fit.fitted[[14, 59]]))
    with pytest.raises(ValueError, match="horizon"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        X_future_na = X.to_numpy().copy()
        X_future_na[-2:] = np.nan
        TBATS(h=12, **arguments).fit(y[:120], X_future_na)


def test_the_occurrence_errors(intermittent):
    with pytest.raises(ValueError, match="contradicts"):
        TBATS(lags=[1, 7], occurrence=np.where(intermittent > 0, 0.0, 0.5)).fit(
            intermittent
        )
    with pytest.raises(ValueError, match="multistep"):
        TBATS(lags=[1, 7], occurrence="odds-ratio", loss="MSEh", h=3).fit(intermittent)
    with pytest.raises(ValueError, match="occurrence"):
        TBATS(occurrence="sometimes")


@pytest.mark.filterwarnings("ignore:Data contains NAs")
def test_tbats_takes_the_missing_values_for_gaps():
    rng = np.random.default_rng(1)
    t = np.arange(144)
    y = np.exp(
        5 + 0.01 * t + 0.2 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 0.05, 144)
    )
    y[[9, 49, 50, 89]] = np.nan
    model = TBATS(lags=[1, 12]).fit(y)
    assert np.sum(model.point_lik()) == pytest.approx(model.loglik, abs=1e-8)
    assert np.all(np.isnan(model.residuals[np.isnan(y)]))
    assert np.all(np.isfinite(model.fitted))
    assert np.all(np.isfinite(model.predict(h=12, interval="prediction").upper))


def test_initial_gradient_solves_for_the_initials(air):
    """The initials are counted as with backcasting, and at the same parameters the
    solved initials fit at least as well as the backcast ones."""
    arguments = dict(
        lags=[1, 12],
        harmonics=[5],
        trend="additive",
        orders=ORDERS0,
        distribution="dnorm",
    )
    backcast = TBATS(**arguments).fit(air)
    gradient = TBATS(initial="gradient", **arguments).fit(air)
    assert gradient.nparam == backcast.nparam
    assert gradient.point_lik().sum() == pytest.approx(gradient.loglik, rel=1e-12)
    at_backcast = TBATS(
        initial="gradient",
        nlopt_kwargs={"B": backcast.coef, "maxeval": 1},
        **arguments,
    ).fit(air)
    assert at_backcast.loss_value <= backcast.loss_value


def test_a_custom_loss(air):
    """A function of actual, fitted and B, on the values in the transformed space."""
    arguments = dict(lags=[1, 12], harmonics=[5], trend="additive", orders=ORDERS0)

    def loss_mse(actual, fitted, B):
        return float(np.mean((actual - fitted) ** 2))

    custom = TBATS(loss=loss_mse, **arguments).fit(air)
    mse = TBATS(loss="MSE", **arguments).fit(air)
    assert custom.loss == "custom"
    assert custom.loss_value == pytest.approx(mse.loss_value, rel=1e-12)
    np.testing.assert_allclose(custom.coef, mse.coef, rtol=1e-10)
    assert custom.coefbootstrap(nsim=3, seed=1).nsim_effective == 3


def test_the_diagnostics_and_plots_of_adam_work(air):
    """TBATS shares ADAM's diagnostics, on the residuals of the transformed data,
    and its plots, with the states named as the components."""
    import matplotlib

    matplotlib.use("Agg")
    fit = TBATS(lags=[1, 12], harmonics=[3], trend="none", h=12, holdout=True).fit(air)
    n = fit.nobs
    assert fit.rstandard().shape == (n,) and fit.rstudent().shape == (n,)
    assert np.isclose(fit.sigma, np.sqrt(np.nansum(fit.residuals**2) / fit._df_scale))
    errors = fit.rmultistep(h=3).to_numpy()
    # The errors of the transformed data, not of the data
    assert errors.shape == (n - 2, 3) and np.nanmax(np.abs(errors)) < 1
    np.testing.assert_allclose(errors[:, 0], fit.residuals[: n - 2], atol=1e-10)
    covariance = fit.multicov(h=3).to_numpy()
    assert covariance.shape == (3, 3) and np.all(np.diag(covariance) > 0)
    for which in range(1, 17):
        fit.plot(which=which)
    states = fit.plot(which=12)
    labels = [ax.get_ylabel() for fig in states for ax in fig.axes]
    assert labels[:3] == ["Actuals", "level", "s1[12]"]


def test_the_eigenvalue_moduli_agree_with_lapack():
    # The shared LAPACK-free routine of the admissible bounds
    from smooth.adam_general._eigenCalc import eigen_moduli

    rng = np.random.default_rng(5)
    for n in (1, 2, 5, 13, 25):
        A = rng.normal(size=(n, n))
        ours = np.sort(np.ravel(eigen_moduli(np.asfortranarray(A))))
        lapack = np.sort(np.abs(np.linalg.eigvals(A)))
        np.testing.assert_allclose(ours, lapack, rtol=1e-12, atol=1e-12)


def test_the_eigenvalue_moduli_converge_near_pure_rotations():
    # Clustered eigenvalues near the unit circle, as with small smoothing parameters
    from smooth.adam_general._eigenCalc import eigen_moduli

    rng = np.random.default_rng(3)
    for k in (2, 6, 11):
        A = np.eye(2 * k + 1)
        for j in range(k):
            theta = rng.uniform(0, np.pi)
            c, s = np.cos(theta), np.sin(theta)
            A[2 * j + 1 : 2 * j + 3, 2 * j + 1 : 2 * j + 3] = [[c, s], [-s, c]]
        g = np.concatenate([[rng.uniform()], rng.uniform(-1e-5, 1e-5, 2 * k)])
        w = np.concatenate([[1.0], np.tile([1.0, 0.0], k)])
        A = A - np.outer(g, w)
        moduli = np.ravel(eigen_moduli(np.asfortranarray(A)))
        assert np.all(np.isfinite(moduli))
        np.testing.assert_allclose(
            np.sort(moduli),
            np.sort(np.abs(np.linalg.eigvals(A))),
            rtol=1e-12,
            atol=1e-12,
        )


def test_a_start_a_hair_inside_a_bound_is_estimated_as_one_on_the_bound(air):
    # NLopt's simplex collapses within ~1e-14 of a bound; the start is moved onto it
    kw = dict(
        lags=[1, 12], harmonics=[2], trend="none", orders=ORDERS0, distribution="dnorm"
    )
    model = TBATS(**kw).fit(air)
    B = model.coef.copy()
    B[model.coef_names.index("alpha")] *= 0.9
    on_bound = B.copy()
    on_bound[model.coef_names.index("lambda")] = 1.0
    B[model.coef_names.index("lambda")] = 1 - 2.65e-14
    np.testing.assert_array_equal(
        TBATS(nlopt_kwargs={"B": B}, **kw).fit(air).coef,
        TBATS(nlopt_kwargs={"B": on_bound}, **kw).fit(air).coef,
    )


def test_the_values_taken_from_a_fit_and_provided_reproduce_its_loss(air):
    arguments = dict(
        lags=[1, 6, 12],
        harmonics=[1, 2],
        trend="damped",
        orders=ARMA11,
        lambda_bc=0,
        distribution="dnorm",
        h=12,
        holdout=True,
    )
    model = TBATS(initial="optimal", **arguments).fit(air)
    B = dict(zip(model.coef_names, model.coef))
    seasonal = model.initial_value["seasonal"]
    provided = TBATS(
        persistence={
            "level": B["alpha"],
            "trend": B["beta"],
            "seasonal": [[B[f"gamma1[{p}]"], B[f"gamma2[{p}]"]] for p in (6, 12)],
        },
        phi=B["phi"],
        arma={"ar": B["phi1[1]"], "ma": B["theta1[1]"]},
        initial={
            "level": model.initial_value["level"],
            "trend": model.initial_value["trend"],
            "seasonal": [
                np.r_[rows["sin"], rows["cos"]]
                for _, rows in seasonal.groupby("period")
            ],
            "arma": model.initial_value["arma"],
        },
        **arguments,
    ).fit(air)
    assert provided.loss_value == pytest.approx(model.loss_value, rel=1e-10)
    assert provided.coef_names == []
    assert provided.nparam == 1
    assert provided.initial_type == "provided"


def test_the_provided_values_are_fixed_and_the_rest_estimated(air):
    model = TBATS(
        lags=[1, 12],
        harmonics=[2],
        trend="damped",
        orders=ORDERS0,
        lambda_bc=0,
        distribution="dnorm",
        persistence={"level": 0.3, "seasonal": [[0.001, 0]]},
        phi=0.98,
        initial={"level": 4.7},
    ).fit(air)
    assert model.phi_ == 0.98
    assert model.initial_value["level"] == 4.7
    for name in ("alpha", "phi", "gamma1[12]", "gamma2[12]", "level"):
        assert name not in model.coef_names
    for name in ("beta", "trend", "sin1[12]"):
        assert name in model.coef_names
    # The refits keep them
    assert model.reapply(nsim=3).refitted.shape == (len(air), 3)


def test_the_provided_values_that_need_a_selected_structure_warn(air):
    arguments = dict(lags=[1, 12], orders=ORDERS0, distribution="dnorm")
    for extra, message in (
        (dict(phi=0.9), "Predefined phi"),
        (dict(persistence=[0.1, 0.1]), "Predefined persistence"),
        (dict(initial=[4.7, 0]), "Predefined initials"),
    ):
        with pytest.warns(UserWarning, match=message):
            TBATS(**arguments, **extra).fit(air)
    with pytest.warns(UserWarning, match="ARMA parameters"):
        model = TBATS(
            lags=[1, 12],
            harmonics=[2],
            trend="none",
            orders=ARMA11,
            arma=[0.5],
            distribution="dnorm",
        ).fit(air)
    assert {"phi1[1]", "theta1[1]"} <= set(model.coef_names)


def test_the_outliers_of_the_global_model_become_regressors(air):
    """outliers="use" finds the shocks on the residuals of the global model and adds
    their dummies, zero over the horizon; the refits keep them as regressors."""
    y = air.copy()
    y[[29, 79]] *= 1.4
    fit = TBATS(lags=[1, 12], outliers="use", h=6).fit(y)
    assert fit._xreg_names == ["outlier1", "outlier2"]
    xreg = fit._best["struct"]["xreg"]
    assert np.flatnonzero(xreg["data"][:, 0]).tolist() == [29]
    assert np.flatnonzero(xreg["data"][:, 1]).tolist() == [79]
    np.testing.assert_array_equal(xreg["future"], 0)
    assert fit.aicc < TBATS(lags=[1, 12], h=6).fit(y).aicc
    assert np.all(np.isfinite(fit.reforecast(h=6, nsim=10, seed=1).mean))
    assert fit.coefbootstrap(nsim=2, seed=1).vcov.shape == (len(fit.coef),) * 2


# R: set.seed(11); y <- round(20 + 0.2*(1:48) + 3*sin(2*pi*(1:48)/12) + rnorm(48), 2)
OUTLIERS_Y = np.array(
    [
        21.11,
        23.02,
        22.08,
        22.04,
        23.68,
        20.27,
        21.22,
        19.63,
        18.75,
        18.4,
        19.87,
        22.05,
        22.56,
        25.14,
        24.85,
        25.81,
        24.68,
        24.49,
        21.71,
        20.75,
        20.52,
        21.79,
        22.66,
        25.15,
        26.57,
        27.81,
        28.21,
        27.43,
        27.08,
        25.02,
        23.6,
        22.86,
        24.28,
        22.62,
        24.63,
        27.68,
        28.71,
        31.74,
        30.19,
        30.25,
        28.06,
        28.42,
        27.99,
        25.33,
        26.89,
        26.26,
        25.71,
        30.48,
    ]
)


def _outlier_dummies(y, distribution, level, outliers, h=3):
    """st.outlier_dummies() as R's tbats_outliers(y, rep(TRUE, n), TRUE,
    tbats_harmonics(12, 1), list(estimate=FALSE, value=1), NULL, distribution,
    level, outliers, "AICc", h)."""
    dummies = st.outlier_dummies(
        y,
        np.ones(len(y), dtype=bool),
        True,
        st.harmonics_table([12], [1]),
        {"estimate": False, "value": 1.0},
        None,
        distribution,
        level,
        outliers,
        "AICc",
        h,
    )
    if dummies is None:
        return None
    rows = [np.flatnonzero(column).tolist() for column in dummies["data"].T]
    return dummies["names"], rows, dummies["data"].shape[0]


# (shocks at observations 10 and 30, distribution, outliers, R's dummies: the
# names, the observations of their ones (zero-based) and the rows, None for NULL)
OUTLIERS_R = [
    ((9, -8), "dnorm", "use", (["outlier1", "outlier2"], [[9], [29]], 51)),
    ((9, -8), "dnorm", "select", (["outlier2", "outlier1"], [[29], [9]], 51)),
    ((9, -8), "dlaplace", "use", (["outlier1", "outlier2"], [[9], [29]], 51)),
    (
        (9, -8),
        "dlaplace",
        "select",
        (["outlier2", "outlier1", "outlier1Lag1"], [[29], [9], [10]], 51),
    ),
    ((9, -8), "dgnorm", "use", (["outlier1", "outlier2"], [[9], [29]], 51)),
    (
        (9, -8),
        "dgnorm",
        "select",
        (["outlier2", "outlier1", "outlier1Lag1"], [[29], [9], [10]], 51),
    ),
    # The S distribution has the heavier tails: these shocks are no outliers
    ((9, -8), "ds", "use", None),
    ((30, -25), "ds", "use", (["outlier1", "outlier2"], [[9], [29]], 51)),
    (
        (30, -25),
        "ds",
        "select",
        (
            ["outlier1", "outlier2", "outlier1Lag1", "outlier1Lead1", "outlier2Lead1"],
            [[9], [29], [10], [8], [28]],
            51,
        ),
    ),
]


@pytest.mark.parametrize("shocks, distribution, outliers, expected", OUTLIERS_R)
def test_the_outlier_dummies_are_those_of_r(shocks, distribution, outliers, expected):
    y = OUTLIERS_Y.copy()
    y[[9, 29]] += shocks
    assert _outlier_dummies(y, distribution, 0.99, outliers) == expected


@pytest.mark.parametrize("distribution", ["dnorm", "dlaplace", "ds", "dgnorm"])
def test_no_outlier_dummies_on_the_clean_series(distribution):
    # R: tbats_outliers(y, ...) at level 0.999 is NULL
    assert _outlier_dummies(OUTLIERS_Y, distribution, 0.999, "use") is None


def test_no_outlier_dummies_when_none_is_selected():
    """The one outlier at level 0.9 is dropped by the selection, as in R:
    set.seed(10); y <- round(20 + 3*sin(2*pi*(1:24)/12) + rnorm(24), 2)."""
    y = np.array(
        [
            21.52,
            22.41,
            21.63,
            22,
            21.79,
            20.39,
            17.29,
            17.04,
            15.37,
            17.15,
            19.6,
            20.76,
            21.26,
            23.59,
            23.74,
            22.69,
            20.55,
            19.8,
            19.43,
            17.88,
            16.4,
            15.22,
            17.83,
            17.88,
        ]
    )
    assert _outlier_dummies(y, "dnorm", 0.9, "use", h=0) == (["outlier1"], [[23]], 24)
    assert _outlier_dummies(y, "dnorm", 0.9, "select", h=0) is None


def test_the_scale_model_of_tbats():
    """sm() models the scale by TBATS; attached, it raises the likelihood, its terms
    sum to it, and the intervals follow the scale, with an occurrence model too."""
    rng = np.random.default_rng(3)
    times = np.arange(1, 24 * 7 * 4 + 1)
    sigma = np.exp(0.6 * np.sin(2 * np.pi * times / 24))
    y = np.exp(5 + 0.3 * np.sin(2 * np.pi * times / 24) + rng.normal(0, 0.05 * sigma))
    fit = TBATS(lags=[1, 24], distribution="dnorm", orders=ORDERS0).fit(y)
    loglik = fit.loglik
    scale = fit.sm()
    assert scale.is_scale_ and isinstance(scale, TBATS)
    fit.scale_model = scale
    assert fit.loglik > loglik
    assert np.sum(fit.point_lik()) == pytest.approx(fit.loglik)
    widths = np.ravel(fit.predict(h=24, interval="prediction").upper) - np.ravel(
        fit.predict(h=24, interval="prediction").lower
    )
    assert widths.max() / widths.min() > 2
    # With an occurrence model: the scale model shares it, the zeros take the entropy
    sizes = np.exp(
        2 + 0.4 * np.sin(2 * np.pi * times / 24) + rng.normal(0, 0.05 * sigma)
    )
    intermittent = sizes * rng.binomial(1, 0.7, len(times))
    fit = TBATS(lags=[1, 24], occurrence="odds-ratio", orders=ORDERS0).fit(intermittent)
    loglik = fit.loglik
    fit.scale_model = fit.sm()
    assert fit.loglik > loglik
    assert np.sum(fit.point_lik()) == pytest.approx(fit.loglik)


def test_coefbootstrap_with_provided_occurrence(monkeypatch):
    """The refits take the provided probabilities of their observations, as R."""
    from smooth.adam_general.core import tbats_model

    rng = np.random.default_rng(7)
    y = np.exp(2 + rng.normal(0, 0.3, 150)) * rng.binomial(1, 0.7, 150)
    probabilities = np.tile([0.6, 0.8], 75)
    fit = TBATS(
        lags=[1, 7],
        occurrence=probabilities,
        orders={"ar": 0, "ma": 0, "select": False},
    ).fit(y)
    bootstrap = fit.coefbootstrap(nsim=5, seed=1)
    assert bootstrap.nsim_effective == 5
    assert np.all(np.isfinite(bootstrap.coefficients.to_numpy()))
    # Each refit takes the probabilities of its observations
    seen = []
    original = tbats_model.TBATS.__init__

    def spy(self, *args, **kwargs):
        seen.append(kwargs.get("occurrence"))
        original(self, *args, **kwargs)

    monkeypatch.setattr(tbats_model.TBATS, "__init__", spy)
    tbats_model._refit_one_replicate(
        fit.actuals, None, probabilities, [np.arange(10, 60)], fit._refit_kwargs(), 2, 0
    )
    np.testing.assert_array_equal(seen[0], probabilities[10:60])
