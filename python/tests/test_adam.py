"""
Unit tests for the ADAM class.

Tests cover:
- Initialization and configuration
- Model fitting
- Prediction
- Different model types (ETS combinations)
"""

import re
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from smooth import ADAM, ES, MSARIMA, OM, SMA, AutoADAM


class TestADAMInitialization:
    """Tests for ADAM initialization."""

    def test_import(self):
        """Test that ADAM can be imported from smooth."""
        from smooth import ADAM

        assert ADAM is not None

    def test_basic_init(self):
        """Test basic initialization."""
        model = ADAM(model="ANN")
        assert model is not None

    def test_init_with_lags(self):
        """Test initialization with lags."""
        model = ADAM(model="ANA", lags=[12])
        assert model is not None
        assert 12 in model.lags


class TestADAMFit:
    """Tests for ADAM fitting."""

    def test_fit_basic(self, simple_series):
        """Test basic model fitting."""
        model = ADAM(model="ANN")
        model.fit(simple_series)

        # Model should have been fitted
        assert model.coef is not None
        assert len(model.coef) > 0

    def test_fit_seasonal(self, seasonal_series):
        """Test fitting seasonal model."""
        model = ADAM(model="ANA", lags=[12])
        model.fit(seasonal_series)

        assert model.coef is not None

    def test_fit_returns_self(self, simple_series):
        """Test that fit returns self for chaining."""
        model = ADAM(model="ANN")
        result = model.fit(simple_series)

        assert result is model

    def test_fit_stores_data(self, simple_series):
        """Test that fit stores the training data."""
        model = ADAM(model="ANN")
        model.fit(simple_series)

        # data property should contain the training data
        assert model.data is not None
        assert len(model.data) == len(simple_series)


class TestADAMPredict:
    """Tests for ADAM prediction."""

    def test_predict_basic(self, simple_series):
        """Test basic prediction."""
        model = ADAM(model="ANN")
        model.fit(simple_series)

        forecast = model.predict(h=10)

        # Should return DataFrame with 'mean' column
        assert hasattr(forecast, "shape")
        assert forecast.shape[0] == 10
        assert "mean" in forecast.columns

    def test_predict_seasonal(self, seasonal_series):
        """Test seasonal prediction."""
        model = ADAM(model="ANA", lags=[12])
        model.fit(seasonal_series)

        forecast = model.predict(h=24)

        assert forecast.shape[0] == 24
        assert not forecast["mean"].isna().any()

    def test_predict_before_fit_raises(self):
        """Test that predict before fit raises error."""
        model = ADAM(model="ANN")

        with pytest.raises((AttributeError, ValueError, RuntimeError, KeyError)):
            model.predict(h=10)

    def test_predict_includes_intervals(self, simple_series):
        """Test that predict includes prediction intervals when requested."""
        model = ADAM(model="ANN")
        model.fit(simple_series)

        forecast = model.predict(h=10, interval="prediction")

        # Should have lower and upper bounds
        cols = forecast.columns.tolist()
        assert any("lower" in c for c in cols)
        assert any("upper" in c for c in cols)


class TestADAMModelTypes:
    """Tests for different model types."""

    @pytest.mark.parametrize(
        "model_code",
        [
            "ANN",  # Simple exponential smoothing
            "AAN",  # Holt's linear trend
            "AAdN",  # Damped trend
        ],
    )
    def test_ets_models_nonseasonal(self, simple_series, model_code):
        """Test non-seasonal ETS models."""
        model = ADAM(model=model_code)
        model.fit(simple_series)
        forecast = model.predict(h=5)

        assert forecast.shape[0] == 5
        assert not forecast["mean"].isna().any()

    @pytest.mark.parametrize(
        "model_code",
        [
            "ANA",  # Additive seasonality
            "AAA",  # Trend + seasonality
        ],
    )
    def test_ets_models_seasonal(self, seasonal_series, model_code):
        """Test seasonal ETS models."""
        model = ADAM(model=model_code, lags=[12])
        model.fit(seasonal_series)
        forecast = model.predict(h=12)

        assert forecast.shape[0] == 12
        assert not forecast["mean"].isna().any()

    def test_multiplicative_error(self, multiplicative_series):
        """Test multiplicative error model."""
        model = ADAM(model="MNN")
        model.fit(multiplicative_series)
        forecast = model.predict(h=5)

        assert forecast.shape[0] == 5
        assert not forecast["mean"].isna().any()
        # Multiplicative error model forecasts should stay positive for positive data
        assert (forecast["mean"] > 0).all()


class TestADAMModelSelection:
    """Tests for automatic model selection."""

    def test_model_zzz(self, seasonal_series):
        """Test automatic model selection with ZZZ."""
        model = ADAM(model="ZZZ", lags=[12])
        model.fit(seasonal_series)

        assert model.coef is not None
        forecast = model.predict(h=12)
        assert forecast.shape[0] == 12
        assert not forecast["mean"].isna().any()

    def test_model_zxz(self, seasonal_series):
        """Test automatic selection for error and seasonality (no trend) with ZXZ."""
        model = ADAM(model="ZXZ", lags=[12])
        model.fit(seasonal_series)

        assert model.coef is not None
        forecast = model.predict(h=12)
        assert forecast.shape[0] == 12
        assert not forecast["mean"].isna().any()

    def test_model_fff(self, seasonal_series):
        """Test full model with FFF."""
        model = ADAM(model="FFF", lags=[12])
        model.fit(seasonal_series)

        assert model.coef is not None
        forecast = model.predict(h=12)
        assert forecast.shape[0] == 12
        assert not forecast["mean"].isna().any()

    def test_model_ppp(self, seasonal_series):
        """Test partial automatic selection with PPP."""
        model = ADAM(model="PPP", lags=[12])
        model.fit(seasonal_series)

        assert model.coef is not None
        forecast = model.predict(h=12)
        assert forecast.shape[0] == 12
        assert not forecast["mean"].isna().any()

    def test_model_zzz_nonseasonal(self, simple_series):
        """Test ZZZ model selection without seasonality."""
        model = ADAM(model="ZZZ", lags=[1])
        model.fit(simple_series)

        assert model.coef is not None
        forecast = model.predict(h=5)
        assert forecast.shape[0] == 5

    @pytest.mark.parametrize("pool", ["PPP", "FFF", ["ANN", "MAN", "MAM"], "CCN"])
    def test_model_type_is_the_selected_model(self, seasonal_series, pool):
        """model_type is the ETS part of the model name, as R's modelType()."""
        model = ADAM(model=pool, lags=[12]).fit(seasonal_series)
        assert model.model_type == model.model_name.split("(")[1].split(")")[0]
        assert "P" not in model.model_type and "F" not in model.model_type


class TestADAMEdgeCases:
    """Edge case tests for ADAM."""

    def test_short_series(self, short_series):
        """Test with short series."""
        model = ADAM(model="ANN")
        model.fit(short_series)
        forecast = model.predict(h=3)

        assert forecast.shape[0] == 3

    def test_series_with_zeros(self):
        """Test series containing zeros."""
        np.random.seed(42)
        y = np.abs(np.random.randn(50)) + 0.1
        y[10] = 0.001  # Near zero but not exactly zero
        y[20] = 0.001

        model = ADAM(model="ANN")
        model.fit(y)
        forecast = model.predict(h=5)

        assert not forecast["mean"].isna().any()

    def test_large_horizon(self, simple_series):
        """Test prediction with large horizon."""
        model = ADAM(model="ANN")
        model.fit(simple_series)
        forecast = model.predict(h=100)

        assert forecast.shape[0] == 100
        assert not forecast["mean"].isna().any()


class TestADAMAttributes:
    """Tests for ADAM attributes after fitting."""

    @pytest.mark.parametrize("initial", ["backcasting", "optimal"])
    def test_initial_value_is_the_head_of_the_states(self, seasonal_series, initial):
        """initial_value holds the initial states, as R's $initial."""
        model = ADAM(model="AAA", lags=[12], initial=initial).fit(seasonal_series)
        states = np.asarray(model.states)
        assert list(model.initial_value) == ["level", "trend", "seasonal"]
        assert model.initial_value["level"] == states[0, 0]
        assert model.initial_value["trend"] == states[1, 0]
        np.testing.assert_array_equal(model.initial_value["seasonal"], states[2, :12])

    @pytest.mark.parametrize(
        "initial",
        [{"level": 100.0}, {"seasonal": np.ones(12)}, [100.0, None, np.ones(12)]],
    )
    def test_partial_initials_are_kept_and_the_rest_estimated(
        self, seasonal_series, initial
    ):
        """The provided initials are used and the others estimated, as R."""
        model = ADAM(model="AAA", lags=[12], initial=initial).fit(seasonal_series)
        given = initial if isinstance(initial, dict) else {"level": 100.0}
        assert model.initial_type == "provided"
        for key, value in given.items():
            np.testing.assert_array_equal(model.initial_value[key], value)
        assert np.isfinite(model.loglik)

    def test_vector_of_initials_is_split_into_components(self, seasonal_series):
        """A vector holds the level, trend and seasonal initials in turn, as R."""
        vector = np.r_[100.0, 1.0, np.arange(12.0) - 5.5]
        model = ADAM(model="AAA", lags=[12], initial=vector).fit(seasonal_series)
        assert model.initial_type == "provided"
        assert model.initial_value["level"] == 100.0
        assert model.initial_value["trend"] == 1.0
        np.testing.assert_array_equal(model.initial_value["seasonal"], vector[2:])

    def test_persistence_level_attribute(self, simple_series):
        """Test that persistence level (alpha) is accessible."""
        model = ADAM(model="ANN")
        model.fit(simple_series)

        # Should have persistence_level_ (alpha parameter)
        assert hasattr(model, "persistence_level_")
        # persistence_level_ may be None for some models, check if numeric
        if model.persistence_level_ is not None:
            assert 0 <= model.persistence_level_ <= 1

    def test_persistence_trend_attribute(self, simple_series):
        """Test that persistence trend (beta) is accessible for trend models."""
        model = ADAM(model="AAN")
        model.fit(simple_series)

        assert hasattr(model, "persistence_trend_")

    def test_phi_attribute(self, simple_series):
        """Test that phi (damping) is accessible for damped models."""
        model = ADAM(model="AAdN")
        model.fit(simple_series)

        assert hasattr(model, "phi_")

    def test_phi_of_a_model_without_damping_is_ignored(self, simple_series, capsys):
        """phi of a model without "d" is ignored with a warning, as in R."""
        reference = ADAM(model="AAN").fit(simple_series)
        model = ADAM(model="AAN", phi=0.9, verbose=1).fit(simple_series)
        assert "phi is used only with a damped trend" in capsys.readouterr().out
        assert model.loglik == pytest.approx(reference.loglik, rel=1e-10)
        ADAM(model="AAN", phi=1, verbose=1).fit(simple_series)
        assert "phi is used only" not in capsys.readouterr().out


class TestADAMBounds:
    """Tests for parameter bounds."""

    def test_admissible_bounds_linear_series(self):
        """Test admissible bounds with linear series.

        For a linear series (1 to 20), ETS(ANN) with admissible bounds
        should produce a smoothing parameter (alpha) greater than 1,
        which is outside the usual [0,1] bounds but still admissible.
        """
        y = np.arange(1, 21, dtype=float)
        model = ADAM(model="ANN", bounds="admissible")
        model.fit(y)

        alpha = model.coef[0]
        assert alpha > 1, (
            f"Expected alpha > 1 for linear series with admissible bounds, got {alpha}"
        )

    @pytest.fixture(scope="class")
    def etsx_arima(self):
        """ETS(ANA)+ARMA(1,1) with two adaptive regressors and admissible bounds."""
        rng = np.random.default_rng(3)
        x = rng.normal(size=(40, 2))
        y = 50 + np.tile([3, -2, 4, -5], 10) + 2 * x[:, 0] - x[:, 1]
        y = y + rng.normal(size=40)
        orders = {"ar": [1], "i": [0], "ma": [1]}
        return ADAM(
            model="ANA",
            lags=[4],
            orders=orders,
            regressors="adapt",
            bounds="admissible",
        ).fit(y, x)

    def test_persistence_index_points_at_vec_g(self, etsx_arima):
        """The deltas sit after the ETS and the ARIMA components in vec_g."""
        vec_g = np.asarray(etsx_arima._adam_created["vec_g"]).ravel()
        coef = dict(zip(etsx_arima.coef_names, etsx_arima.coef))
        index = etsx_arima._persistence_index
        assert [index(n) for n in ("alpha", "gamma", "gamma1", "delta1", "delta2")] == [
            0,
            1,
            1,
            3,
            4,
        ]
        assert index("delta") == 3
        for name in ("alpha", "gamma", "delta1", "delta2"):
            assert vec_g[index(name)] == coef[name]
        with pytest.raises(ValueError, match="Unknown persistence parameter: phi"):
            index("phi")

    def test_persistence_index_of_beta(self):
        """beta follows alpha in vec_g."""
        y = 10 + 0.5 * np.arange(20) + np.sin(np.arange(20))
        model = ADAM(model="AAN", bounds="admissible").fit(y)
        vec_g = np.asarray(model._adam_created["vec_g"]).ravel()
        coef = dict(zip(model.coef_names, model.coef))
        assert model._persistence_index("beta") == 1
        assert vec_g[1] == coef["beta"]

    def test_confint_keeps_the_deltas_admissible(self, etsx_arima):
        from smooth.adam_general.core.utils.bounds import eigen_bounds

        vec_g = np.asarray(etsx_arima._adam_created["vec_g"]).ravel()
        static_args = etsx_arima._eigen_static_args()
        ci = etsx_arima.confint()
        for name in ("delta1", "delta2"):
            low, high = eigen_bounds(
                vec_g, etsx_arima._persistence_index(name), **static_args
            )
            lower, upper = ci.loc[name].iloc[1], ci.loc[name].iloc[2]
            # The t-interval reaches below the region: clamped to its bound
            assert lower == pytest.approx(low, abs=1e-15)
            assert lower < upper <= high


class TestADAMConstant:
    """Tests for the constant/drift parameter."""

    @pytest.fixture
    def linear_series(self):
        np.random.seed(42)
        return np.arange(1, 61, dtype=float) + np.random.randn(60) * 0.1

    def test_ets_constant_fits(self, linear_series):
        """ETS(ANN) with constant=True fits without error."""
        model = ADAM("ANN", constant=True)
        model.fit(linear_series)
        assert np.isfinite(model.constant_value)

    def test_ets_constant_improves_fit(self, linear_series):
        """constant=True gives lower AICc than no constant on a linear-trend series."""
        m0 = ADAM("ANN").fit(linear_series)
        m1 = ADAM("ANN", constant=True).fit(linear_series)
        assert m1.loss_value <= m0.loss_value

    def test_arima_constant_fits(self, linear_series):
        """ARIMA(1,1,1) with constant=True fits without error."""
        model = ADAM("NNN", ar_order=1, i_order=1, ma_order=1, constant=True)
        model.fit(linear_series)
        assert np.isfinite(model.constant_value)

    def test_fixed_constant(self, linear_series):
        """constant=0.5 (fixed value) is stored and accessible after fit."""
        model = ADAM("ANN", constant=0.5)
        model.fit(linear_series)
        assert model.constant_value == pytest.approx(0.5)

    def test_fixed_constant_numeric_ets(self, linear_series):
        """constant=1.6 (numeric) is preserved exactly throughout optimisation."""
        model = ADAM("ANN", constant=1.6)
        model.fit(linear_series)
        assert model.constant_value == pytest.approx(1.6)

    def test_fixed_constant_numeric_arima(self, linear_series):
        """Numeric constant is preserved for ARIMA models too."""
        model = ADAM("NNN", ar_order=1, i_order=1, ma_order=1, constant=0.3)
        model.fit(linear_series)
        assert model.constant_value == pytest.approx(0.3)

    def test_constant_shown_in_summary(self, linear_series):
        """Model summary includes the constant value when constant=True."""
        model = ADAM("ANN", constant=True)
        model.fit(linear_series)
        summary = str(model)
        assert "Intercept" in summary or "constant" in summary.lower()


class TestADAMARIMAOrders:
    """Tests for ARIMA orders and lags interaction."""

    @pytest.fixture
    def series60(self):
        np.random.seed(1)
        return np.random.randn(60)

    def test_short_lags_equals_explicit_padded(self, series60):
        """lags=[12] + ar=[1] equals lags=[1,12] + ar=[1,0] (lag=1 auto-prepended)."""
        m1 = ADAM("NNN", lags=[12], ar_order=[1], i_order=[1], ma_order=[1]).fit(
            series60
        )
        m2 = ADAM(
            "NNN", lags=[1, 12], ar_order=[1, 0], i_order=[1, 0], ma_order=[1, 0]
        ).fit(series60)

        assert m1._arima["lags_model_arima"] == m2._arima["lags_model_arima"]
        assert abs(m1.loss_value - m2.loss_value) < 1e-6

    def test_nonseasonal_arima_at_lag1_only(self, series60):
        """ar_order=[1] with lags=[12] gives non-seasonal ARIMA (at lag 1 only)."""
        m = ADAM("NNN", lags=[12], ar_order=[1], i_order=[1], ma_order=[1]).fit(
            series60
        )

        arima = m._arima
        # lag=1 is prepended, which pads the orders to [1, 0]; the seasonal lag
        # then carries no order and the ETS part is non-seasonal, so lag 12 and
        # its zero orders are trimmed away entirely, exactly as R does
        # (adamGeneral.R:487-493, where m$lags is 1 and m$orders$ar is 1).
        assert arima["ar_orders"] == [1]
        assert arima["ma_orders"] == [1]

    def test_seasonal_only_arima(self, series60):
        """ar_order=[0,1] with lags=[1,12] gives seasonal-only ARIMA at lag=12."""
        m = ADAM(
            "NNN", lags=[1, 12], ar_order=[0, 1], i_order=[0, 1], ma_order=[0, 1]
        ).fit(series60)

        arima = m._arima
        assert arima["ar_orders"] == [0, 1]
        assert arima["ma_orders"] == [0, 1]


class TestADAMLags:
    """``_lags_model["lags"]`` stays the user's lags, as R's ``lags``."""

    @pytest.fixture
    def log_air(self):
        """The log of AirPassengers."""
        import pathlib

        import pandas as pd

        path = pathlib.Path(__file__).parent / "data" / "ces_airpassengers.csv"
        return np.log(pd.read_csv(
            path, float_precision="round_trip"
        )["y"].values.astype(float))

    def test_lags_of_pure_arima(self, log_air):
        """A pure SARIMA has no ETS component lags, but its lags are still [1, 12]."""
        orders = {"ar": [1, 1], "i": [1, 1], "ma": [1, 1]}
        model = ADAM(model="NNN", orders=orders, lags=[1, 12]).fit(log_air)
        assert model.lags_used == [1, 12]

    @pytest.mark.r_parity
    def test_lasso_arima_matches_r(self, log_air):
        """The LASSO penalty trims the ARMA parameters by their lags, as in R."""
        from ._r_bridge import r_array

        orders = {"ar": [1, 1], "i": [1, 1], "ma": [1, 1]}
        model = ADAM(
            model="NNN", orders=orders, lags=[1, 12], loss="LASSO", lambda_param=0.1
        ).fit(log_air)
        expected = r_array(
            "{m <- adam(ts(y, frequency=12), 'NNN', lags=c(1,12), loss='LASSO',"
            " lambda=0.1, orders=list(ar=c(1,1), i=c(1,1), ma=c(1,1)));"
            " unname(coef(m))}",
            R_data={"y": log_air},
        )
        np.testing.assert_allclose(model.coef, expected, rtol=1e-6)

    @pytest.mark.r_parity
    @pytest.mark.parametrize("ets", ["ANA", "MNM"])
    @pytest.mark.parametrize("initial", ["optimal", "backcasting"])
    def test_initials_of_two_seasonalities_match_r(self, log_air, ets, initial):
        """Each seasonal component's initials are estimated and counted, as in R."""
        from ._r_bridge import r_dict

        model = ADAM(model=ets, lags=[4, 12], initial=initial).fit(log_air)
        expected = r_dict(
            f"{{m <- adam(y, '{ets}', lags=c(4,12), initial='{initial}');"
            " list(coef=unname(coef(m)), loglik=as.numeric(logLik(m)),"
            " nparam=nparam(m), aicc=AICc(m))}",
            R_data={"y": log_air},
        )
        np.testing.assert_allclose(model.coef, expected["coef"], rtol=1e-6)
        np.testing.assert_allclose(model.loglik, expected["loglik"], rtol=1e-10)
        assert model.nparam == expected["nparam"][0]
        np.testing.assert_allclose(model.aicc, expected["aicc"], rtol=1e-10)


class TestADAMRegularisation:
    """LASSO / RIDGE: ``lambda_param`` is R's ``lambda``, zero when not provided."""

    @pytest.fixture
    def log_air(self):
        """The log of AirPassengers."""
        import pathlib

        import pandas as pd

        path = pathlib.Path(__file__).parent / "data" / "ces_airpassengers.csv"
        return np.log(pd.read_csv(
            path, float_precision="round_trip"
        )["y"].values.astype(float))

    @pytest.mark.r_parity
    @pytest.mark.parametrize(
        "kwargs, r_args",
        [
            ({}, ""),
            (
                {"lambda_param": 1, "initial": "optimal"},
                ", lambda=1, initial='optimal'",
            ),
        ],
    )
    def test_lambda_matches_r(self, log_air, kwargs, r_args):
        """A missing lambda is zero, and lambda=1 estimates the initials only."""
        from ._r_bridge import r_array

        orders = {"ar": [1, 1], "i": [1, 1], "ma": [1, 1]}
        model = ADAM(
            model="NNN", orders=orders, lags=[1, 12], loss="LASSO", **kwargs
        ).fit(log_air)
        expected = r_array(
            "{m <- suppressWarnings(adam(ts(y, frequency=12), 'NNN', lags=c(1,12),"
            f" loss='LASSO', orders=list(ar=c(1,1), i=c(1,1), ma=c(1,1)){r_args}));"
            " unname(m$B)}",
            R_data={"y": log_air},
        )
        np.testing.assert_allclose(model._adam_estimated["B"], expected, rtol=1e-6)

    @pytest.mark.r_parity
    @pytest.mark.parametrize(
        "kwargs, r_args, with_x",
        [
            # Nothing is left to estimate: the loss at the targets, zero
            (
                {"model": "AAN", "loss": "RIDGE", "lambda_param": 1},
                "'AAN', loss='RIDGE', lambda=1",
                False,
            ),
            # The constant after the regressors is not shrunk
            (
                {
                    "model": "NNN",
                    "orders": {"ar": [1], "i": [1], "ma": [1]},
                    "constant": True,
                    "loss": "LASSO",
                    "lambda_param": 0.1,
                },
                "'NNN', orders=list(ar=1,i=1,ma=1), constant=TRUE,"
                " loss='LASSO', lambda=0.1",
                True,
            ),
            # Provided smoothing: the rest is found where it is in B
            (
                {
                    "model": "AAN",
                    "persistence": {"alpha": 0.3},
                    "loss": "LASSO",
                    "lambda_param": 0.1,
                },
                "'AAN', persistence=list(alpha=0.3), loss='LASSO', lambda=0.1",
                False,
            ),
            # Nothing to estimate without LASSO either: the loss, not inf
            (
                {"model": "AAN", "persistence": {"alpha": 0.3, "beta": 0.1}},
                "'AAN', persistence=list(alpha=0.3, beta=0.1)",
                False,
            ),
        ],
    )
    def test_penalty_and_use_match_r(self, log_air, kwargs, r_args, with_x):
        """The penalised parameters and the fixed models give R's B and loss."""
        from ._r_bridge import r_array

        y = np.exp(log_air)
        rng = np.random.default_rng(3)
        X = np.column_stack([rng.normal(size=len(y)), rng.normal(5, 1, len(y))])
        model = ADAM(lags=[1, 12], **kwargs).fit(y, X=X if with_x else None)
        data = "data.frame(y=y, x1=x1, x2=x2)" if with_x else "ts(y, frequency=12)"
        expected = r_array(
            f"{{m <- suppressWarnings(adam({data}, {r_args}, lags=c(1,12)));"
            " c(m$lossValue, unname(m$B))}",
            R_data={"y": y, "x1": X[:, 0], "x2": X[:, 1]},
        )
        estimated = model._adam_estimated
        assert estimated["CF_value"] == pytest.approx(expected[0], rel=1e-8, abs=1e-12)
        np.testing.assert_allclose(estimated["B"], expected[1:], rtol=1e-5, atol=1e-8)


class TestADAMArmaFixed:
    """Tests for fixed ARMA parameters via the arma argument."""

    @pytest.mark.r_parity
    @pytest.mark.parametrize(
        "arma, arma_r",
        [
            (
                {"ar": [0.2, 0.3], "ma": [-0.4, -0.5]},
                "list(ar=c(0.2,0.3), ma=c(-0.4,-0.5))",
            ),
            ({"ma": [-0.4, -0.5]}, "list(ma=c(-0.4,-0.5))"),
            ({"ar": [0.2, 0.3]}, "list(ar=c(0.2,0.3))"),
        ],
    )
    def test_seasonal_arma_matches_r(self, arma, arma_r):
        """Provided ARMA values are read lag by lag, AR then MA, as in R."""
        import pathlib

        import pandas as pd

        from ._r_bridge import r_array

        path = pathlib.Path(__file__).parent / "data" / "ces_airpassengers.csv"
        y = np.log(pd.read_csv(
            path, float_precision="round_trip"
        )["y"].values.astype(float))
        model = ADAM(
            model="NNN",
            orders={"ar": [1, 1], "i": [1, 1], "ma": [1, 1]},
            lags=[1, 12],
            arma=arma,
            initial="optimal",
        ).fit(y)
        expected = r_array(
            "{m <- adam(ts(y, frequency=12), 'NNN', lags=c(1,12), initial='optimal',"
            f" orders=list(ar=c(1,1), i=c(1,1), ma=c(1,1)), arma={arma_r});"
            " m$lossValue}",
            R_data={"y": y},
        )
        assert model._adam_estimated["CF_value"] == pytest.approx(
            float(expected[0]), rel=1e-8
        )

    @pytest.fixture
    def arima_series(self):
        np.random.seed(42)
        return np.cumsum(np.random.randn(60)) + 100.0

    @pytest.fixture
    def long_series(self):
        np.random.seed(7)
        trend = np.arange(120) * 0.5
        seasonal = np.tile(np.sin(np.linspace(0, 2 * np.pi, 12)), 10)
        return trend + seasonal + np.random.randn(120) * 0.3

    def test_arma_ar_fixed_non_seasonal(self, arima_series):
        """Fixed AR coef is stored in arma_parameters, not in B."""
        m = ADAM("NNN", ar_order=1, i_order=0, ma_order=0, arma={"ar": [0.5]})
        m.fit(arima_series)
        assert m._arima["arma_parameters"] == pytest.approx([0.5])
        assert len(m.coef) == 0  # nothing estimated

    def test_arma_ma_fixed_non_seasonal(self, arima_series):
        """Fixed MA coef is stored in arma_parameters."""
        m = ADAM("NNN", ar_order=0, i_order=1, ma_order=1, arma={"ma": [0.3]})
        m.fit(arima_series)
        assert m._arima["arma_parameters"] == pytest.approx([0.3])
        assert len(m.coef) == 0

    def test_arma_both_fixed(self, arima_series):
        """Both AR and MA fixed: arma_parameters contains both in order."""
        m = ADAM(
            "NNN", ar_order=1, i_order=1, ma_order=1, arma={"ar": [0.5], "ma": [0.2]}
        )
        m.fit(arima_series)
        assert m._arima["arma_parameters"] == pytest.approx([0.5, 0.2])
        assert len(m.coef) == 0

    def test_arma_fixed_produces_different_fitted(self, arima_series):
        """Different fixed MA values produce different fitted values."""
        m03 = ADAM("NNN", ar_order=0, i_order=1, ma_order=1, arma={"ma": [0.3]}).fit(
            arima_series
        )
        m08 = ADAM("NNN", ar_order=0, i_order=1, ma_order=1, arma={"ma": [0.8]}).fit(
            arima_series
        )
        assert not np.allclose(m03.fitted, m08.fitted)

    def test_arma_with_constant(self, arima_series):
        """Fixed arma with constant=True fits without error."""
        m = ADAM(
            "NNN",
            ar_order=1,
            i_order=1,
            ma_order=1,
            arma={"ar": [0.5], "ma": [0.2]},
            constant=True,
        )
        m.fit(arima_series)
        assert np.isfinite(m.constant_value)

    def test_arma_sarima(self, long_series):
        """Fixed arma on SARIMA fits without error."""
        m = ADAM(
            "NNN",
            lags=[1, 12],
            ar_order=[1, 0],
            i_order=[1, 1],
            ma_order=[1, 1],
            arma={"ma": [0.3, 0.2]},
        )
        m.fit(long_series)
        assert m._arima["arma_parameters"] is not None
        assert np.all(np.isfinite(m.fitted))

    def test_msarima_arma_fixed(self, arima_series):
        """MSARIMA with fixed arma stores fixed values in arma_parameters."""
        from smooth import MSARIMA

        m = MSARIMA(ar_order=1, i_order=1, ma_order=1, arma={"ar": [0.5], "ma": [0.2]})
        m.fit(arima_series)
        assert m._arima["arma_parameters"] == pytest.approx([0.5, 0.2])
        assert len(m.coef) == 0


class TestADAMReproducibility:
    """Tests for reproducibility."""

    def test_same_seed_same_result(self, simple_series):
        """Test that same random seed gives same result."""
        np.random.seed(42)
        model1 = ADAM(model="ANN")
        model1.fit(simple_series)
        forecast1 = model1.predict(h=5)

        np.random.seed(42)
        model2 = ADAM(model="ANN")
        model2.fit(simple_series)
        forecast2 = model2.predict(h=5)

        np.testing.assert_array_almost_equal(
            forecast1["mean"].values, forecast2["mean"].values
        )


class TestADAMLogLikDistribution:
    """logLik under non-likelihood losses uses the loss-implied distribution."""

    def _series(self):
        rng = np.random.default_rng(41)
        trend = 100 + np.cumsum(rng.normal(0, 2, 72))
        seas = np.tile([5, -3, 2, -4, 6, -6, 3, -1, 2, -2, 4, -6], 6)
        return trend + seas

    def test_loglik_is_implied_distribution_not_minus_loss(self):
        # For MSE/MAE the reported logLik must be the concentrated likelihood
        # under the loss-implied distribution (MSE<->dnorm, MAE<->dlaplace),
        # NOT -lossValue. loss_value stays the raw loss.
        from scipy import stats

        y = self._series()
        m_mse = ADAM(model="AAA", lags=[12], loss="MSE").fit(y)
        r = np.asarray(m_mse.residuals).ravel()
        n = len(r)
        sd = np.sqrt(np.sum(r**2) / n)
        dnorm_ll = float(np.sum(stats.norm.logpdf(r, 0, sd)))
        assert abs(float(m_mse.loglik) - dnorm_ll) < 1e-6
        assert float(m_mse.loss_value) < 100  # the MSE, not the likelihood

        m_mae = ADAM(model="AAA", lags=[12], loss="MAE").fit(y)
        r = np.asarray(m_mae.residuals).ravel()
        b = np.sum(np.abs(r)) / len(r)
        dlap_ll = float(np.sum(stats.laplace.logpdf(r, 0, b)))
        assert abs(float(m_mae.loglik) - dlap_ll) < 1e-6

    def test_explicit_distribution_is_honoured_over_the_loss(self):
        # An explicit distribution is honoured for the reported logLik, even
        # when the fitting loss implies a different one (mirrors R): loss=MSE
        # with distribution="dlaplace" reports the Laplace likelihood, not the
        # MSE-implied Normal. Only distribution="default" follows the loss.
        from scipy import stats

        y = self._series()
        m_default = ADAM(model="AAA", lags=[12], loss="MSE").fit(y)
        m_lap = ADAM(model="AAA", lags=[12], loss="MSE", distribution="dlaplace").fit(y)
        # The two differ: default is Normal, explicit is Laplace.
        assert abs(float(m_default.loglik) - float(m_lap.loglik)) > 1.0
        r = np.asarray(m_lap.residuals).ravel()
        b = np.sum(np.abs(r)) / len(r)
        dlap_ll = float(np.sum(stats.laplace.logpdf(r, 0, b)))
        assert abs(float(m_lap.loglik) - dlap_ll) < 1e-6

    def test_ds_distribution_is_the_s_not_students_t(self):
        # The S distribution log-density is -log(4 s^2) - sqrt(|x-mu|)/s, not a
        # Student's-t. HAM routes through it.
        y = self._series()
        m = ADAM(model="AAA", lags=[12], loss="likelihood", distribution="ds").fit(y)
        r = np.asarray(m.residuals).ravel()
        s = np.sum(np.sqrt(np.abs(r))) / (len(r) * 2)
        s_ll = float(np.sum(-np.log(4 * s**2) - np.sqrt(np.abs(r)) / s))
        assert abs(float(m.loglik) - s_ll) < 1e-6


class TestADAMPointLik:
    """point_lik() mirrors R's pointLik.adam: per-observation log-likelihood
    that sums to loglik. R-parity is covered in the comparison suite; here we
    check the self-consistency invariant across distributions."""

    def _series(self):
        np.random.seed(3)
        return 100.0 + np.cumsum(np.random.randn(120)) + np.arange(120) * 0.2

    @pytest.mark.parametrize(
        "model,dist",
        [
            ("AAN", "dnorm"),
            ("AAN", "dlaplace"),
            ("MNN", "dgamma"),
            ("MNN", "dlnorm"),
        ],
    )
    def test_point_lik_sums_to_loglik(self, model, dist):
        y = np.abs(self._series())
        m = ADAM(model=model, lags=[1], distribution=dist, initial="optimal").fit(y)
        pl = np.asarray(m.point_lik()).ravel()
        assert pl.shape == (m.nobs,)
        assert np.isclose(np.sum(pl), float(m.loglik))
        assert np.allclose(m.point_lik(log=False), np.exp(pl))


class TestADAMvcovType:
    """vcov type= parameter: opg (default) is PSD and distinct from hessian;
    bootstrap= is deprecated."""

    def _series(self):
        np.random.seed(5)
        return 100.0 + np.cumsum(np.random.randn(120)) + np.arange(120) * 0.3

    def test_opg_is_default_and_psd(self):
        m = ADAM(model="AAN", lags=[1], initial="optimal").fit(self._series())
        v_default = m.vcov()
        v_opg = m.vcov(type="opg")
        np.testing.assert_allclose(v_default.values, v_opg.values)
        sym = (v_opg.values + v_opg.values.T) / 2
        assert np.all(np.linalg.eigvalsh(sym) > -1e-6)

    def test_opg_differs_from_hessian(self):
        m = ADAM(model="AAN", lags=[1], initial="optimal").fit(self._series())
        v_opg = m.vcov(type="opg").values
        v_h = m.vcov(type="hessian").values
        assert not np.allclose(v_opg, v_h, atol=1e-6)

    def test_bootstrap_true_deprecated(self):
        import warnings

        m = ADAM(model="ANN", lags=[1], initial="optimal").fit(self._series())
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            m.vcov(bootstrap=True, nsim=20)
            assert any(issubclass(x.category, DeprecationWarning) for x in w)

    def test_invalid_type_raises(self):
        m = ADAM(model="ANN", lags=[1], initial="optimal").fit(self._series())
        with pytest.raises(ValueError, match="type must be one of"):
            m.vcov(type="nonsense")


class TestADAMPersistenceNames:
    """R accepts the Greek names as aliases of the component names."""

    @staticmethod
    def _series():
        rng = np.random.default_rng(5)
        t = np.arange(96)
        return (
            100 + 0.5 * t + 8 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 1.5, t.size)
        )

    def test_greek_names_match_component_names(self):
        y = self._series()
        greek = ADAM(
            model="AAdA",
            lags=[1, 12],
            persistence={"alpha": 0.3, "beta": 0.1, "gamma": 0.2},
            phi=0.9,
            initial="backcasting",
        ).fit(y)
        named = ADAM(
            model="AAdA",
            lags=[1, 12],
            persistence={"level": 0.3, "trend": 0.1, "seasonal": 0.2},
            phi=0.9,
            initial="backcasting",
        ).fit(y)
        assert greek.loglik == named.loglik

    def test_component_name_wins_over_the_alias(self):
        y = self._series()
        both = ADAM(
            model="ANN",
            lags=[1],
            persistence={"level": 0.3, "alpha": 0.9},
            initial="backcasting",
        ).fit(y)
        only = ADAM(
            model="ANN", lags=[1], persistence={"level": 0.3}, initial="backcasting"
        ).fit(y)
        assert both.loglik == only.loglik


class TestADAMARIMAInitialiser:
    """Hannan-Rissanen starting values of the ARMA parameters."""

    @pytest.fixture
    def air(self):
        """The full AirPassengers series."""
        import pathlib

        import pandas as pd

        path = pathlib.Path(__file__).parent / "data" / "ces_airpassengers.csv"
        return pd.read_csv(path, float_precision="round_trip")["y"].values.astype(float)

    @staticmethod
    def _hr(y, ar, ma, lags, ar_est=True, ma_est=True, arma=(), use=None, bounds=True):
        from smooth.adam_general import _ols

        lags = np.asarray(lags, dtype=np.uint64)
        return _ols.arima_hr(
            np.asarray(y, dtype=float),
            np.asarray(ar, dtype=np.uint64),
            np.asarray(ma, dtype=np.uint64),
            lags,
            ar_est,
            ma_est,
            np.asarray(arma, dtype=float),
            np.ones_like(lags) if use is None else np.asarray(use, dtype=np.uint64),
            bounds,
        )

    @staticmethod
    def _arma(n, ar, ma, seed):
        from scipy.signal import lfilter

        e = np.random.default_rng(seed).normal(size=n + 200)
        return lfilter([1, ma], [1, -ar], e)[200:]

    def test_recovers_arma(self):
        """HR lands next to the true ARMA(1,1) parameters."""
        b = self._hr(self._arma(1000, 0.6, 0.3, 41), [1], [1], [1])
        np.testing.assert_allclose(b, [0.6, 0.3], atol=0.1)

    def test_feasible_only_when_rejected(self):
        """Values move inside the boundary only if the cost function rejects them."""
        e = np.random.default_rng(45).normal(size=200)
        y = np.zeros(200)
        for t in range(1, 200):
            y[t] = 1.03 * y[t - 1] + e[t]
        ar_raw = self._hr(y, [1], [0], [1], ma_est=False, bounds=False)
        assert ar_raw[0] > 1
        assert self._hr(y, [1], [0], [1], ma_est=False)[0] == pytest.approx(0.99)

        # A non-invertible HR estimate is reflected to the invertible MA
        w = np.diff(np.random.default_rng(47).normal(size=300), n=2)
        ma = [
            self._hr(w, [0], [1], [1], ar_est=False, bounds=b)[0] for b in (False, True)
        ]
        assert abs(ma[0]) < 1
        assert ma[1] == ma[0]

    def test_defaults_and_provided(self):
        """Too few seasons or a switched-off level keep the defaults."""
        y = self._arma(300, 0.6, 0.3, 41)
        short = self._hr(y[:30], [1, 1], [1, 1], [1, 12])
        np.testing.assert_array_equal(short[2:], [0.1, -0.1])
        off = self._hr(y, [1, 1], [1, 1], [1, 12], use=[1, 0])
        np.testing.assert_array_equal(off[2:], [0.1, -0.1])
        assert len(self._hr(y, [1], [1], [1], ar_est=False, arma=[0.6])) == 1

    def test_screen_matches_single_estimates(self):
        """The screen of one level gives the estimates and innovations of each order."""
        from smooth.adam_general import _ols

        y = self._arma(300, 0.6, 0.3, 41)
        lags = np.array([1, 12], dtype=np.uint64)
        fixed = np.array([0, 1], dtype=np.uint64)
        orders, parameters, innovations = _ols.arima_hr_select(
            y, fixed, np.zeros(2, dtype=np.uint64), lags, 0, 2, 1, True
        )
        assert orders.shape == (6, 2)
        assert innovations.shape == (300, 6)
        for (p, q), row in zip(orders.astype(int), parameters):
            b = self._hr(y, [p, 1], [q, 0], [1, 12])
            np.testing.assert_allclose(row[: len(b)], b, rtol=1e-12)
            assert np.isnan(row[len(b) :]).all()

    def test_regression_residuals(self):
        """HR runs on the residuals of the regression, not on the series."""
        from scipy.signal import lfilter

        rng = np.random.default_rng(48)
        x = rng.normal(10, 5, 200)
        y = 100 + 5 * x + lfilter([1], [1, -0.6], rng.normal(size=400))[200:]
        start = ADAM(
            model="NNN",
            orders={"ar": [1]},
            constant=True,
            nlopt_kwargs={"maxeval": 1},
        ).fit(y, X=x.reshape(-1, 1))
        assert start.coef[0] == pytest.approx(0.6, abs=0.1)

    @pytest.mark.r_parity
    def test_regression_on_differences_matches_r(self):
        """With differences, HR runs on the regression of the differences, as in R."""
        from ._r_bridge import r_array

        rng = np.random.default_rng(49)
        # Short: the bridge passes the data on Rscript's command line
        x = np.cumsum(rng.normal(size=120))
        y = 100 + 3 * x + np.cumsum(self._arma(120, 0.0, 0.5, 49))
        start = ADAM(
            model="NNN",
            orders={"ar": [0], "i": [1], "ma": [1]},
            nlopt_kwargs={"maxeval": 1},
        ).fit(y, X=x.reshape(-1, 1))
        expected = r_array(
            "{m <- adam(data.frame(y=y, x=x), 'NNN', orders=list(i=1, ma=1),"
            " maxeval=1); unname(m$B['theta1[1]'])}",
            R_data={"y": y, "x": x},
        )
        np.testing.assert_allclose(start.coef[:1], expected, rtol=1e-12)

    def test_constant_is_intercept(self):
        """The constant starts consistent with AR and the fit finds the mean."""
        y = 100 + self._arma(200, 0.6, 0.3, 41)
        model = ADAM(
            model="NNN",
            orders={"ar": [1], "i": [0], "ma": [1]},
            lags=[1],
            constant=True,
        ).fit(y)
        phi, constant = model.coef[0], model.coef[-1]
        assert constant / (1 - phi) == pytest.approx(np.mean(y), rel=0.01)

    @pytest.mark.parametrize(
        "kwargs",
        [{"distribution": d} for d in ("dlaplace", "ds", "dgnorm", "dgamma", "dlnorm")]
        + [{"loss": loss} for loss in ("MAE", "HAM", "MSEh", "TMSE", "GTMSE", "GPL")],
    )
    def test_non_normal_and_losses(self, air, kwargs):
        """The fit improves on the starting point under any distribution and loss."""
        args = dict(
            model="NNN",
            orders={"ar": [1, 1], "i": [1, 1], "ma": [1, 1]},
            lags=[1, 12],
            h=12,
            **kwargs,
        )
        start = ADAM(**args, nlopt_kwargs={"maxeval": 1}).fit(air)
        model = ADAM(**args).fit(air)
        assert np.all(np.isfinite(start.coef))
        assert model._adam_estimated["CF_value"] <= start._adam_estimated["CF_value"]

    @pytest.mark.r_parity
    @pytest.mark.parametrize(
        "model, orders, lags, distribution",
        [
            ("NNN", {"ar": [1, 1], "i": [1, 1], "ma": [1, 1]}, [1, 12], "dnorm"),
            ("NNN", {"ar": [1, 1], "i": [1, 1], "ma": [1, 1]}, [1, 12], "dgamma"),
            ("MAM", {"ar": [1, 1], "i": [0, 0], "ma": [1, 1]}, [1, 12], "dgamma"),
            ("AAN", {"ar": [1], "i": [0], "ma": [1]}, [1], "dnorm"),
        ],
    )
    def test_starting_values_match_r(self, air, model, orders, lags, distribution):
        """The ARMA starting values are R's, bit for bit up to the JSON round-trip."""
        from ._r_bridge import r_array, r_to_literal

        start = ADAM(
            model=model,
            orders=orders,
            lags=lags,
            distribution=distribution,
            nlopt_kwargs={"maxeval": 1},
        ).fit(air)
        n_arma = sum(orders["ar"]) + sum(orders["ma"])
        orders_r = ",".join(f"{k}={r_to_literal(v)}" for k, v in orders.items())
        expected = r_array(
            f"{{m <- adam(ts(y, frequency=12), '{model}', orders=list({orders_r}),"
            f" lags={r_to_literal(lags)}, distribution='{distribution}', maxeval=1);"
            " unname(m$B[grepl('phi|theta', names(m$B))])}",
            R_data={"y": air},
        )
        k = len(start.coef) - n_arma
        np.testing.assert_allclose(start.coef[k:], expected, rtol=1e-12)


class TestARIMABounds:
    """Stationary AR and invertible MA, factor by factor (src/headers/arimaBounds.h)."""

    def test_reflection_matches_the_roots(self):
        """The largest reflection coefficient is below one iff all roots are outside."""
        from smooth.adam_general import _adamCore
        from smooth.adam_general.core.utils.polynomials import adam_polynomialiser

        core = _adamCore.adamCore(
            lags=np.ones(1, dtype=np.uint64),
            E="A",
            T="N",
            S="N",
            nNonSeasonal=0,
            nSeasonal=0,
            nETS=0,
            nArima=0,
            nXreg=0,
            nComponents=0,
            constant=False,
            adamETS=False,
        )
        rng = np.random.default_rng(3)
        for _ in range(200):
            theta = rng.uniform(-2, 2, 3)
            polys = adam_polynomialiser(
                core, theta, [0, 0], [0, 0], [1, 2], False, True, [], [1, 12]
            )
            invertible = np.all(np.abs(np.roots([theta[2], theta[1], 1])) > 1) and (
                abs(theta[0]) < 1
            )
            assert (polys["ma_reflection"] < 1) == invertible

    @pytest.mark.r_parity
    def test_bounds_match_r(self):
        """The ARIMA penalty accepts and rejects the same seasonal MA / AR as R."""
        import pathlib

        import pandas as pd

        from smooth.adam_general import _adamCore
        from smooth.adam_general.core.utils.polynomials import (
            adam_polynomialiser,
            arima_bounds_penalty,
        )

        from ._r_bridge import r_dict

        path = pathlib.Path(__file__).parent / "data" / "ces_airpassengers.csv"
        y = np.log(pd.read_csv(
            path, float_precision="round_trip"
        )["y"].values.astype(float))
        core = _adamCore.adamCore(
            lags=np.ones(1, dtype=np.uint64),
            E="A",
            T="N",
            S="N",
            nNonSeasonal=0,
            nSeasonal=0,
            nETS=0,
            nArima=0,
            nXreg=0,
            nComponents=0,
            constant=False,
            adamETS=False,
        )
        cases = [
            ({"ar": [0, 0], "i": [1, 1], "ma": [0, 2]}, [1.058, 0.793]),
            ({"ar": [0, 0], "i": [1, 1], "ma": [0, 2]}, [0.3, -1.2]),
            ({"ar": [0, 2], "i": [1, 0], "ma": [0, 0]}, [1.2, -0.3]),
            ({"ar": [0, 2], "i": [1, 0], "ma": [0, 0]}, [0.3, 0.8]),
        ]
        for orders, values in cases:
            arima = {
                "arima_model": True,
                "ar_estimate": sum(orders["ar"]) > 0,
                "ma_estimate": sum(orders["ma"]) > 0,
            }
            polys = adam_polynomialiser(
                core,
                values,
                orders["ar"],
                orders["i"],
                orders["ma"],
                arima["ar_estimate"],
                arima["ma_estimate"],
                [],
                [1, 12],
            )
            orders_r = ",".join(
                f"{k}=c({','.join(map(str, v))})" for k, v in orders.items()
            )
            expected = r_dict(
                f"{{m <- adam(ts(y, frequency=12), 'NNN', orders=list({orders_r}),"
                f" lags=c(1,12), maxeval=1, B=c({','.join(map(str, values))}));"
                " list(loss=m$lossValue)}",
                R_data={"y": y},
            )
            assert (arima_bounds_penalty(arima, polys) == 0) == (
                expected["loss"][0] < 1e100
            )

    def test_parameter_bounds_match_the_roots(self):
        """The bounds of a parameter within its factor are those of the roots."""
        from smooth.adam_general import _ols

        values = np.array([0.1, 0.2, 0.3])
        grid = np.arange(-3, 3, 0.001)
        stable = [np.all(np.abs(np.roots([-0.3, -v, -0.1, 1])) > 1) for v in grid]
        np.testing.assert_allclose(
            _ols.arima_parameter_bounds(values, 1, -1.0),
            [grid[stable].min(), grid[stable].max()],
            atol=2e-3,
        )
        assert np.all(np.isnan(_ols.arima_parameter_bounds(np.array([1.2]), 0, 1.0)))

    @pytest.mark.r_parity
    def test_confint_matches_r(self):
        """The ARMA confidence intervals are clamped to the same region as in R."""
        import pathlib

        import pandas as pd

        from ._r_bridge import r_array

        path = pathlib.Path(__file__).parent / "data" / "ces_airpassengers.csv"
        y = np.log(pd.read_csv(
            path, float_precision="round_trip"
        )["y"].values.astype(float))
        orders = {"ar": [2, 1], "i": [1, 1], "ma": [1, 1]}
        model = ADAM(model="NNN", orders=orders, lags=[1, 12]).fit(y)
        expected = r_array(
            "{m <- adam(ts(y, frequency=12), 'NNN', lags=c(1,12),"
            " orders=list(ar=c(2,1), i=c(1,1), ma=c(1,1))); unname(confint(m))}",
            R_data={"y": y},
        )
        np.testing.assert_allclose(model.confint().values, expected, rtol=1e-6)


class TestADAMARIMAStates:
    """ARIMA initials: the initial state of the companion form, as in ssarima."""

    @pytest.fixture
    def air(self):
        """The full AirPassengers series."""
        import pathlib

        import pandas as pd

        path = pathlib.Path(__file__).parent / "data" / "ces_airpassengers.csv"
        return pd.read_csv(path, float_precision="round_trip")["y"].values.astype(float)

    def test_initials_sum_the_ari_states_by_time(self):
        """Initial k sums ari_L * x[m-L+k] over the ARI lags L >= k."""
        from smooth.adam_general.core.utils.polynomials import arima_initials

        # (1 - B)(1 - B^12): ARI lags 1, 12 and 13
        ari = np.zeros(14)
        ari[[0, 1, 12, 13]] = [1, -1, -1, 1]
        x = np.arange(1.0, 14.0)
        expected = x.copy()  # lag 13: x[k-1]
        expected[:12] -= x[1:13]  # lag 12: -x[k]
        expected[0] -= x[12]  # lag 1: -x[12]
        np.testing.assert_array_equal(arima_initials(ari, x, "A"), expected)

    def test_head_initials_read_the_fitted_heads_by_time(self):
        """The state with lag L gives the time k its fitted column max-L+k."""
        from smooth.adam_general.core.utils.polynomials import arima_head_initials

        head = np.arange(1.0, 13.0).reshape(3, 4)
        # Lags 1, 2 and 4: time 1 <- [0,3] + [1,2] + [2,0]; time 2 <- [1,3] + [2,1]
        expected = [4 + 7 + 9, 8 + 10, 11, 12]
        np.testing.assert_array_equal(
            arima_head_initials(head, [1, 2, 4], 4, "A"), expected
        )

    def test_every_initial_enters_the_fit(self, air):
        """The MA-only states have initials too, each changing the loss."""
        orders = {"ar": [0, 0], "i": [1, 0], "ma": [0, 1]}
        model = ADAM(model="NNN", orders=orders, lags=[1, 12], initial="optimal").fit(
            np.log(air)
        )
        names = [n for n in model.coef_names if n.startswith("ARIMAState")]
        assert len(names) == 12
        assert np.all(np.asarray(model.states)[:-1, :12] == 0)

    @pytest.mark.r_parity
    @pytest.mark.parametrize(
        "model, orders, lags, extra, log_data",
        [
            ("NNN", {"ar": [1, 1], "i": [1, 1], "ma": [1, 1]}, [1, 12], "", True),
            ("NNN", {"ar": [0, 2], "i": [0, 1], "ma": [0, 0]}, [1, 12], "", True),
            ("NNN", {"ar": [1, 1], "i": [1, 1], "ma": [1, 1]}, [1, 12], "dg", False),
            ("NNN", {"ar": [1, 1], "i": [0, 0], "ma": [0, 0]}, [1, 12], "c", True),
            ("NNN", {"ar": [0, 0], "i": [1, 1], "ma": [1, 1]}, [1, 12], "c", True),
            ("NNN", {"ar": [0, 0], "i": [1, 0], "ma": [0, 1]}, [1, 12], "", True),
            ("MAM", {"ar": [1, 1], "i": [0, 0], "ma": [1, 1]}, [1, 12], "dg", False),
            ("ANA", {"ar": [1, 1], "i": [0, 0], "ma": [1, 1]}, [1, 12], "", False),
        ],
    )
    def test_optimal_arima_matches_r(self, air, model, orders, lags, extra, log_data):
        """Starting B, loss and fitted values of optimal ARIMA agree with R."""
        from ._r_bridge import r_dict, r_to_literal

        y = np.log(air) if log_data else air
        distribution = "dgamma" if extra == "dg" else "dnorm"
        constant = extra == "c"
        args = dict(
            model=model,
            orders=orders,
            lags=lags,
            distribution=distribution,
            constant=constant,
            initial="optimal",
        )
        start = ADAM(**args, nlopt_kwargs={"maxeval": 1}).fit(y)
        fitted = ADAM(**args).fit(y)
        orders_r = ",".join(f"{k}={r_to_literal(v)}" for k, v in orders.items())
        call = (
            f"adam(ts(y, frequency=12), '{model}', orders=list({orders_r}),"
            f" lags={r_to_literal(lags)}, distribution='{distribution}',"
            f" constant={'TRUE' if constant else 'FALSE'}, initial='optimal'"
        )
        expected = r_dict(
            f"{{m0 <- {call}, maxeval=1); m <- {call});"
            " list(B=unname(m0$B), loss=m$lossValue, fitted=as.vector(fitted(m)))}",
            R_data={"y": y},
        )
        np.testing.assert_allclose(start.coef, expected["B"], rtol=1e-8, atol=1e-10)
        assert fitted._adam_estimated["CF_value"] == pytest.approx(
            expected["loss"][0], rel=1e-6
        )
        np.testing.assert_allclose(
            np.asarray(fitted.fitted).ravel(), expected["fitted"], rtol=1e-5
        )

    @pytest.mark.r_parity
    @pytest.mark.parametrize(
        "orders, initial",
        [
            ({"ar": [1, 0], "i": [1, 0], "ma": [1, 2]}, "backcasting"),
            ({"ar": [1, 1], "i": [1, 1], "ma": [1, 1]}, "backcasting"),
            ({"ar": [2, 0], "i": [1, 1], "ma": [0, 1]}, "complete"),
        ],
    )
    def test_backcasted_arima_matches_r(self, air, orders, initial):
        """The seed of the backcasting does not drift between the CF calls."""
        from ._r_bridge import r_dict, r_to_literal

        model = ADAM(model="NNN", orders=orders, lags=[1, 12], initial=initial).fit(
            np.log(air)
        )
        orders_r = ",".join(f"{k}={r_to_literal(v)}" for k, v in orders.items())
        expected = r_dict(
            f"{{m <- adam(ts(y, frequency=12), 'NNN', orders=list({orders_r}),"
            f" lags=c(1,12), initial='{initial}');"
            " list(B=unname(m$B), loss=m$lossValue)}",
            R_data={"y": np.log(air)},
        )
        assert model._adam_estimated["CF_value"] == pytest.approx(
            expected["loss"][0], rel=1e-6
        )
        np.testing.assert_allclose(model.coef, expected["B"], rtol=1e-4, atol=1e-6)

    @pytest.mark.r_parity
    def test_two_stage_arima_matches_r(self, air):
        """Two-stage passes the backcasted initials on as R does."""
        from ._r_bridge import r_dict

        orders = {"ar": [1, 1], "i": [1, 1], "ma": [1, 1]}
        model = ADAM(model="NNN", orders=orders, lags=[1, 12], initial="two-stage").fit(
            np.log(air)
        )
        expected = r_dict(
            "{m <- adam(ts(y, frequency=12), 'NNN', orders=list(ar=c(1,1), i=c(1,1),"
            " ma=c(1,1)), lags=c(1,12), initial='two-stage');"
            " list(loss=m$lossValue, arima=unname(m$initial$arima))}",
            R_data={"y": np.log(air)},
        )
        assert model._adam_estimated["CF_value"] == pytest.approx(
            expected["loss"][0], rel=1e-6
        )
        arima_initials = [
            value
            for name, value in zip(model.coef_names, model.coef)
            if name.startswith("ARIMAState")
        ]
        np.testing.assert_allclose(arima_initials, expected["arima"], rtol=1e-5)


@pytest.mark.filterwarnings("ignore:Data contains NAs")
@pytest.mark.parametrize("distribution", ["dgamma", "dinvgauss", "dnorm"])
def test_adam_keeps_the_missing_values_apart_from_the_zeros(distribution):
    rng = np.random.default_rng(3)
    y = rng.binomial(1, 0.4, 200) * np.exp(rng.normal(2, 0.3, 200))
    y[list(range(9, 20)) + [99]] = np.nan
    model = ADAM(model="MNN", occurrence="odds-ratio", distribution=distribution)
    model.fit(y)
    assert np.sum(model.point_lik()) == pytest.approx(model.loglik, abs=1e-8)
    # A negative entropy of the zeros is set to zero, so the optimiser moves
    assert model.loglik > -1e100


def test_adam_warns_when_more_than_half_of_the_data_is_missing():
    y = np.random.default_rng(5).normal(100, 10, 100)
    y[:60] = np.nan
    with pytest.warns(UserWarning, match="More than half of the in-sample data"):
        ADAM(model="ANN").fit(y)


@pytest.mark.filterwarnings("ignore:Data contains NAs")
def test_adam_uses_the_filled_values_only_for_the_initialisation():
    rng = np.random.default_rng(1)
    t = np.arange(144)
    y = np.exp(5 + 0.01 * t + 0.2 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 0.05, 144))
    y[[9, 49, 50, 89, 139]] = np.nan
    model = ADAM(model="MAM", lags=[12], h=12, holdout=True).fit(y)
    assert np.all(np.isfinite(np.asarray(model.fitted, dtype=float)))
    # The holdout does not enter the fill of the in-sample gaps
    changed = y.copy()
    changed[143] = 1e4
    other = ADAM(model="MAM", lags=[12], h=12, holdout=True).fit(changed)
    np.testing.assert_allclose(other.coef, model.coef)
    # The multistep loss is over the windows with all their targets observed
    assert np.isfinite(ADAM(model="ANN", loss="TMSE", h=6).fit(y).loss_value)
    assert not np.all(np.isnan(model.rstudent()))


@pytest.mark.r_parity
@pytest.mark.parametrize(
    "arma_r, arma",
    [("NULL", None), ("list(ma=c(0.5, 0.2))", {"ma": [0.5, 0.2]})],
)
def test_arma_parameters_are_those_of_r(arma_r, arma):
    """``arma_parameters_`` is R's ``$arma``: the estimated and provided parts."""
    import pathlib

    import pandas as pd

    from ._r_bridge import r_dict

    path = pathlib.Path(__file__).parent / "data" / "ces_airpassengers.csv"
    y = np.log(pd.read_csv(
        path, float_precision="round_trip"
    )["y"].values.astype(float))
    expected = r_dict(
        "{m <- adam(ts(y, frequency=12), 'NNN', orders=list(ar=c(0,1), i=c(1,1),"
        f" ma=c(2,0)), lags=c(1,12), arma={arma_r});"
        " list(names=names(unlist(m$arma)), values=unname(unlist(m$arma)))}",
        R_data={"y": y},
    )
    model = ADAM(
        model="NNN",
        orders={"ar": [0, 1], "i": [1, 1], "ma": [2, 0]},
        lags=[1, 12],
        arma=arma,
    ).fit(y)
    parts = model.arma_parameters_
    names = [f"{kind}.{name}" for kind in parts for name in parts[kind]]
    values = [value for kind in parts for value in parts[kind].values()]
    assert names == expected["names"]
    np.testing.assert_allclose(values, expected["values"], rtol=1e-6)


@pytest.mark.r_parity
@pytest.mark.parametrize("model", ["ZXZ", "CCN", "MNN"])
def test_ics_are_those_of_r(model):
    """``ICs`` is R's ``$ICs``: of the pool with a selection or a combination, of the
    model otherwise."""
    import pathlib

    import pandas as pd

    from ._r_bridge import r_dict

    path = pathlib.Path(__file__).parent / "data" / "ces_airpassengers.csv"
    y = pd.read_csv(path, float_precision="round_trip")["y"].to_numpy(dtype=float)
    r = r_dict(
        f"{{m <- adam(ts(y, frequency=12), '{model}');"
        " list(names=names(m$ICs), values=unname(m$ICs))}",
        R_data={"y": y},
    )
    ics = ADAM(model=model, lags=[12]).fit(y).ICs
    if r["names"]:
        expected = dict(zip(r["names"], r["values"]))
        assert set(ics) == set(expected)
        for name, value in expected.items():
            assert ics[name] == pytest.approx(value, rel=1e-8)
    else:
        assert ics == pytest.approx(r["values"][0], rel=1e-8)


def test_simulated_forecasts_after_the_last_observed_value():
    """With the last values missing, the simulated forecasts start from the last
    observed value, as h+k steps ahead, so they take the uncertainty of the states
    over the missing values as the filter of the analytical intervals, as R."""
    y = np.array(
        [112, 118, 132, 129, 121, 135, 148, 148, 136, 119, 104, 118] * 6, dtype=float
    ) + np.arange(72) * 2.0
    y[-4:] = np.nan
    model = ADAM(model="AAN", distribution="dnorm").fit(y)
    approximate = model.predict(h=3, interval="approximate", level=0.9)
    simulated = model.predict(h=3, interval="simulated", level=0.9, nsim=50000, seed=41)
    np.testing.assert_allclose(
        np.ravel(simulated.upper), np.ravel(approximate.upper), rtol=1e-2
    )


def test_cumulative_and_scale_forecasts_after_the_last_observed_value():
    """The cumulative forecasts and those with a scale model start from the last
    observed value too, as R: the analytical bounds agree with the simulated ones."""
    y = np.array(
        [112, 118, 132, 129, 121, 135, 148, 148, 136, 119, 104, 118] * 6, dtype=float
    ) + np.arange(72) * 2.0
    y[-4:] = np.nan
    model = ADAM(model="AAN", distribution="dnorm").fit(y)
    for scale_model in (False, True):
        if scale_model:
            model.scale_model = model.sm(model="MNN")
        for cumulative in (True, False):
            arguments = {"h": 3, "level": 0.9, "cumulative": cumulative}
            approximate = model.predict(interval="approximate", **arguments)
            simulated = model.predict(
                interval="simulated", nsim=50000, seed=41, **arguments
            )
            np.testing.assert_allclose(
                np.ravel(simulated.upper), np.ravel(approximate.upper), rtol=1e-2
            )


def test_cumulative_intervals_of_multiplicative_models_are_simulated():
    """The variance of a sum of the multiplicative errors needs the covariances of
    the horizons, so their cumulative intervals are simulated, as R, with the mean
    of the simulated sums as the forecast."""
    y = np.array(
        [112, 118, 132, 129, 121, 135, 148, 148, 136, 119, 104, 118] * 6, dtype=float
    ) * (1 + np.arange(72) * 0.02)
    model = ADAM(model="MNM", lags=[12]).fit(y)
    arguments = {"h": 4, "cumulative": True, "nsim": 20000, "seed": 41}
    approximate = model.predict(interval="approximate", **arguments)
    simulated = model.predict(interval="simulated", **arguments)
    assert approximate.interval == "simulated"
    np.testing.assert_allclose(np.ravel(approximate.lower), np.ravel(simulated.lower))
    np.testing.assert_allclose(
        np.ravel(approximate.mean), np.sum(model.predict(h=4).mean), rtol=1e-3
    )
    additive = ADAM(model="ANN").fit(y)
    assert additive.predict(h=4, interval="approximate", cumulative=True).interval == (
        "approximate"
    )


def test_simulated_skeleton_after_missing_values_inside_and_at_the_end():
    """The profile at the last observed value, with the corrections of the filter
    after the missing values inside the sample, gives the forecasts from the end."""
    y = np.array(
        [112, 118, 132, 129, 121, 135, 148, 148, 136, 119, 104, 118] * 6, dtype=float
    ) + np.arange(72) * 2.0
    y[[10, 40, 64]] = np.nan
    y[-3:] = np.nan
    for model in (
        ADAM(model="ANA", lags=[12], distribution="dnorm").fit(y),
        ADAM(
            model="NNN",
            lags=[1, 12],
            orders={"ar": [0, 1], "i": [1, 1], "ma": [1, 1]},
            distribution="dnorm",
        ).fit(y),
    ):
        np.testing.assert_allclose(
            np.ravel(model.predict(h=4, interval="simulated", nsim=10).mean),
            np.ravel(model.predict(h=4).mean),
            rtol=1e-12,
        )


def test_mean_of_adam_ets_with_a_multiplicative_error():
    """ADAM ETS moves the level by (1+e)^alpha, whose mean is below one: the mean
    drifts below the skeleton after the first step, and the prediction interval is
    simulated, as R."""
    from scipy.special import gammaln

    rng = np.random.default_rng(41)
    e = rng.gamma(5, 0.2, 300)
    y = 10 * np.cumprod(np.concatenate([[1], 1 + 0.3 * (e[:-1] - 1)])) * e
    model = ADAM(model="MNN", distribution="dgamma", ets="adam").fit(y)
    scale = model.scale
    alpha = model.persistence_level_
    drift = np.exp(
        gammaln(1 / scale + alpha) + alpha * np.log(scale) - gammaln(1 / scale)
    )
    skeleton = np.ravel(model.predict(h=6).mean)
    mean = np.ravel(model.predict(h=6, point="mean", nsim=100000, seed=41).mean)
    assert mean[0] == pytest.approx(skeleton[0], rel=1e-12)
    np.testing.assert_allclose(mean, skeleton * drift ** np.arange(6), rtol=1e-2)
    assert model.predict(h=6, interval="prediction", nsim=10).interval == "simulated"



def test_provided_occurrence_of_the_horizon():
    """The probabilities provided to predict() multiply the forecasts of the sizes
    in that forecast only: the occurrence of the model is kept."""
    y = np.array(
        [112, 118, 132, 129, 121, 135, 148, 148, 136, 119, 104, 118] * 6, dtype=float
    )
    y[::5] = 0
    model = ADAM(model="MNN", occurrence="fixed").fit(y)
    before = np.ravel(model.predict(h=4).mean)
    sizes = np.ravel(model.predict(h=4, occurrence=np.ones(4)).mean)
    probabilities = np.array([1, 0, 0.5, 1])
    forecast = model.predict(h=4, occurrence=probabilities)
    np.testing.assert_allclose(np.ravel(forecast.mean), sizes * probabilities)
    assert model._occurrence["occurrence"] == "fixed"
    np.testing.assert_allclose(np.ravel(model.predict(h=4).mean), before)


def test_provided_occurrence_zeros_the_fitted_values_at_the_fit():
    """The fitted values at the zeros of a provided occurrence are zero after the fit,
    as in R, and predict() does not change them."""
    y = np.array(
        [112, 118, 132, 129, 121, 135, 148, 148, 136, 119, 104, 118] * 6, dtype=float
    )
    y[::5] = 0
    model = ADAM(model="MNN", occurrence=(y != 0).astype(float)).fit(y)
    fitted = np.asarray(model.fitted, dtype=float).copy()
    assert np.all(fitted[::5] == 0) and np.all(fitted[1::5] > 0)
    model.predict(h=4, occurrence=np.ones(4))
    np.testing.assert_array_equal(np.asarray(model.fitted, dtype=float), fitted)


@pytest.mark.r_parity
@pytest.mark.parametrize("model,distribution", [("MAdM", "dinvgauss"), ("MAM", "dgamma")])
def test_adam_ets_multiplicative_starts_as_r(model, distribution):
    """ADAM ETS starts its smoothing parameters at R's general values, not at the
    small ones of the conventional multiplicative ETS, so the fit is R's."""
    from ._r_bridge import r_dict

    r = r_dict(
        "{ y <- as.numeric(AirPassengers);"
        f" m <- adam(ts(y, frequency=12), '{model}', distribution='{distribution}',"
        " ets='adam'); list(y=y, ll=as.numeric(logLik(m)), B=as.numeric(m$B)) }"
    )
    fit = ADAM(model=model, lags=[12], distribution=distribution, ets="adam").fit(
        np.array(r["y"], float)
    )
    assert fit.loglik == pytest.approx(r["ll"][0], abs=1e-8)
    np.testing.assert_allclose(np.asarray(fit.b_value), r["B"], rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("distribution", ["dgamma", "dinvgauss"])
def test_approximate_intervals_of_adam_ets_take_the_drift(distribution):
    """The approximate intervals of ADAM ETS with the Gamma and the Inverse Gaussian
    take the drift of the states over the horizon and over the missing values at
    the end, close to the simulated ones, as in R."""
    rng = np.random.default_rng(5)
    t = np.arange(120)
    q = rng.gamma(10, 0.1, 120)
    level = 100 * np.exp(np.concatenate([[0], np.cumsum(0.3 * np.log(q))]))[:120]
    y = level * q * (1 + 0.2 * np.sin(2 * np.pi * (t + 1) / 12))
    y[-6:] = np.nan
    model = ADAM(model="MNM", lags=[12], distribution=distribution, ets="adam").fit(y)
    approximate = model.predict(h=12, interval="approximate", level=0.9)
    simulated = model.predict(
        h=12, interval="simulated", level=0.9, nsim=20000, seed=1
    )
    for bound in ("lower", "upper"):
        np.testing.assert_allclose(
            np.ravel(getattr(approximate, bound)),
            np.ravel(getattr(simulated, bound)),
            rtol=0.05,
        )


@pytest.mark.parametrize(
    "cls", ["ADAM", "ES", "MSARIMA", "SMA", "AutoADAM", "AutoMSARIMA", "AutoCES"]
)
def test_unknown_keyword_raises(cls):
    """An unknown keyword is an error, not silently ignored."""
    import smooth

    with pytest.raises(TypeError, match="reg_lambda"):
        getattr(smooth, cls)(reg_lambda=1)


def test_lambda_alias_kept():
    """``**{"lambda": ...}`` and ``print_level`` stay accepted aliases."""
    model = ADAM(model="ANN", loss="LASSO", print_level=0, **{"lambda": 0.5})
    assert model.lambda_param == 0.5
    assert model.nlopt_kwargs == {"print_level": 0}


@pytest.mark.parametrize("distribution", ["dalaplace", "dfoo"])
def test_unknown_distribution_raises(distribution):
    """dalaplace is not implemented: rejected as any unknown distribution, as R's
    match.arg() rejects one."""
    from smooth import AutoADAM

    y = np.random.default_rng(1).normal(10, 1, 50)
    with pytest.raises(ValueError, match="Unknown distribution"):
        ADAM(model="ANN", distribution=distribution).fit(y)
    with pytest.raises(ValueError, match="Unknown distribution"):
        AutoADAM(distribution=["dnorm", distribution])


@pytest.mark.parametrize("cls", [ADAM, AutoADAM, ES, MSARIMA, SMA])
def test_an_unknown_occurrence_raises(cls):
    """As R's match.arg(): an unknown occurrence stops, it did not fall back
    to "none"."""
    y = np.abs(np.random.default_rng(1).normal(10, 2, 60))
    with pytest.raises(ValueError, match="occurrence should be one of"):
        cls(occurrence="foo").fit(y)


# The pool of a small sample keeps the seasonality that the model allows: "Y" the
# multiplicative one, "X" the additive one (MAA has an additive seasonality)
@pytest.mark.parametrize(
    "season_type, allowed",
    [("Y", {"N", "M"}), ("X", {"N", "A"}), ("Z", {"N", "A", "M"})],
)
def test_the_small_sample_pool_keeps_the_allowed_seasonality(season_type, allowed):
    from smooth.adam_general.core.checker.sample_size import (
        _restrict_models_pool_for_sample_size,
    )

    result = _restrict_models_pool_for_sample_size(
        obs_nonzero=30, lags_model_max=12, model_do="select", error_type="Z",
        trend_type="Z", season_type=season_type, models_pool=None, silent=True,
    )
    assert {model[-1] for model in result["models_pool"]} == allowed
    assert ("MAA" in result["models_pool"]) == (season_type != "Y")


@pytest.mark.parametrize(
    "model, pool",
    [
        # R: names(adam(AirPassengers, model)$ICs)
        ("FNN", ["ANN", "MNN"]),
        ("PAN", ["AAN", "AAdN"]),
        ("FXN", ["ANN", "AAN", "AAdN", "MNN", "MAN", "MAdN"]),
        ("PYN", ["ANN", "MNN", "MMN", "MMdN"]),
        ("SZN", ["ANN", "AAN", "AAdN", "MNN", "MAN", "MAdN", "MMN", "MMdN"]),
    ],
)
def test_the_full_pure_and_safe_pools_take_the_other_letters(model, pool):
    from smooth.adam_general.core.checker.model_checks import _check_model_composition

    result = _check_model_composition(model, True, True, 12)
    assert result["models_pool"] == pool and result["model_do"] == "select"


def test_the_model_composition_on_non_positive_data_and_unity_lags(capsys):
    from smooth.adam_general.core.checker.model_checks import _check_model_composition

    # The additive pool, the additive selection, the warning for a specific model
    assert _check_model_composition("SNN", False, False, 1)["models_pool"] == ["ANN"]
    assert "Amending the pool" in capsys.readouterr().out
    result = _check_model_composition("ZZZ", False, False, 12)
    assert (result["error_type"], result["trend_type"], result["models_pool"]) == (
        "A", "X", None,
    )  # fmt: skip
    _check_model_composition("MNN", False, False, 1)
    assert "might break down" in capsys.readouterr().out
    # The damped model whose seasonality the lags drop keeps its damping, as R's
    result = _check_model_composition("MAdZ", True, True, 1)
    assert result["models_pool"] == ["MAdN"]
    _check_model_composition("AAA", True, False, 1)
    assert "unity lags" in capsys.readouterr().out
    assert _check_model_composition("SNZ", True, True, 1)["models_pool"] == [
        "ANN", "MNN",
    ]  # fmt: skip
    # The invalid letters are selected, and "C" combines
    result = _check_model_composition("QAdNC", True, False, 12)
    assert result["model"] == "ZZZ" and "string length" in capsys.readouterr().out
    result = _check_model_composition("AQxC", True, False, 12)
    assert (result["trend_type"], result["model_do"]) == ("Z", "combine")
    assert _check_model_composition(5, True, True, 12)["model"] == "ZZZ"


def test_the_small_sample_pool_follows_the_sample_size():
    from smooth.adam_general.core.checker.sample_size import _build_small_sample_pool

    # Six observations: a trend, but no damping and no seasonality
    assert _build_small_sample_pool(6, 12, "Z", "Z", True, 0) == [
        "ANN", "MNN", "AAN", "MAN", "AMN", "MMN",
    ]  # fmt: skip
    assert _build_small_sample_pool(30, 12, "Z", "Z", False, 0) == [
        "ANN", "AAN", "AAdN", "ANA", "AAA",
    ]  # fmt: skip


def test_a_small_sample_drops_from_the_pool_what_it_cannot_fit():
    from smooth.adam_general.core.checker.sample_size import _filter_small_sample_pool

    # Eight observations with lag 4: the trend with the seasonality needs ten, the
    # damped one eleven
    pool = ["ANN", "AAN", "AAdN", "ANA", "AAA", "AAdA", "ANN"]
    assert _filter_small_sample_pool(pool, 8, 4, 0) == ["ANN", "AAN", "AAdN", "ANA"]


# A lag above the sample size is dropped, as R, which fits these models (the ARIMA
# keeps the orders of lag 1); they failed on the seasonal decomposition or the
# lags of ARIMA
@pytest.mark.parametrize(
    "model, n, expected",
    [
        ("MAM", 5, "ETS(MAN)"),
        ("CCC", 5, "ETS(CCN)"),
        ("ZZZ", 5, "ETS(MAN)"),
        ("XXX", 5, "ETS(AAN)"),
        ("MAM", 8, "ETS(MAN)"),
        ("ZZZ", 8, "ETS(ANN)"),
        (["ANN", "AAN", "MAM", "ANA"], 8, "ETS(ANN)"),
        (["MAM", "ANA"], 8, "ETS(ANN)"),
        ("SARIMA", 3, "ARIMA(0,1,1)"),
        ("SARIMA", 5, "ARIMA(1,1,1)"),
    ],
)
def test_a_lag_above_the_sample_size_is_dropped(model, n, expected):
    y = np.array([112, 118, 132, 129, 121, 135, 148, 148], dtype=float)[:n]
    arima = dict(ar_order=[1, 1], i_order=[1, 0], ma_order=[1, 1], lags=[1, 12])
    kwargs = dict(model="NNN", **arima) if model == "SARIMA" else dict(model=model)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = ADAM(**{"lags": [12], **kwargs}).fit(y)
    assert fitted.model == expected


# The starting values of the smoothing parameters drop the provided ones in every
# branch, as R, which fits these: the multiplicative ones with a trend failed
@pytest.mark.parametrize(
    "model, bounds, loglik",
    [
        ("MAN", "usual", -678.620363749),
        ("MMN", "usual", -679.507068677),
        ("MAN", "admissible", -674.841768458),
        ("MMN", "admissible", -675.902873589),
    ],
)
def test_a_provided_beta_of_the_multiplicative_trend(model, bounds, loglik):
    import pathlib

    path = pathlib.Path(__file__).parent / "data" / "ces_airpassengers.csv"
    y = pd.read_csv(path)["y"].to_numpy(dtype=float)
    fitted = ADAM(
        model=model, persistence={"beta": 0.01}, initial="optimal", bounds=bounds
    ).fit(y)
    assert fitted.loglik == pytest.approx(loglik, rel=1e-9)


# A selection that starts from a damped trend takes phi from B by its name, as R:
# it failed on B, which is an array
@pytest.mark.parametrize(
    "model, expected, loglik",
    [("ZAdZ", "ETS(MAdM)", -530.2552820504), ("XAdX", "ETS(AAdA)", -565.080294298)],
)
def test_the_selection_of_a_damped_trend(model, expected, loglik):
    import pathlib

    path = pathlib.Path(__file__).parent / "data" / "ces_airpassengers.csv"
    fitted = ADAM(model=model, lags=[12]).fit(pd.read_csv(path)["y"].to_numpy(float))
    assert fitted.model == expected
    assert fitted.loglik == pytest.approx(loglik, rel=1e-9)


def test_a_regression_with_a_provided_occurrence():
    """The regression of the sizes is fitted to the non-zero values, its fitted values
    are the prediction times the occurrence, as R: the zeros were fitted as data."""
    import pathlib

    path = pathlib.Path(__file__).parent / "data" / "ces_airpassengers.csv"
    y = pd.read_csv(path)["y"].to_numpy(float)
    x = np.sin(np.arange(1, 145))
    y[[0, 49]] = 0
    occurrence = np.ones(144)
    occurrence[[0, 49]] = 0
    fitted = ADAM(model="NNN", occurrence=occurrence).fit(y, pd.DataFrame({"x": x}))
    # R: adam(data, "NNN", formula=y~x, occurrence=occurrence)
    B = fitted._adam_estimated["B"]
    np.testing.assert_allclose(B, [282.09642463233439, 3.80980840102647])
    assert fitted.loglik == pytest.approx(-880.486313585518, rel=1e-10)
    np.testing.assert_allclose(fitted.fitted, (B[0] + B[1] * x) * occurrence)
    assert np.all(np.asarray(fitted.residuals)[[0, 49]] == 0)


def test_a_small_sample_simplifies_the_model(capsys):
    from smooth.adam_general.core.checker.sample_size import (
        _simplify_small_sample_model,
    )

    # The damping, then the trend, until the sample of eight fits the model
    assert _simplify_small_sample_model("AAdA", 8, 4, 0, False) == "ANA"
    assert capsys.readouterr().out.count("Fitting what I can") == 2
    assert _simplify_small_sample_model("MAdN", 6, 1, 0, True) == "MAN"
    assert _simplify_small_sample_model("MAA", 3, 4, 0, True) == "MNN"
    assert _simplify_small_sample_model("AAdA", 0, 12, 0, True) == "ANN"


@pytest.mark.parametrize(
    "obs, error_type, expected",
    [
        (4, "A", {"model_do": "estimate", "models_pool": None}),
        (4, "Z", {"model_do": "select", "models_pool": ["ANN"], "error_type": "Z"}),
        (3, "M", {"model_do": "estimate", "persistence_level": 0}),
        (3, "Z", {"model_do": "select", "persistence_estimate": False}),
        (2, "Z", {"model_do": "use", "error_type": "A", "initial_type": "provided"}),
        (1, "A", {"model_do": "use", "persistence_level": 0}),
        (0, "M", {"model_do": "use", "error_type": "A", "initial_estimate": False}),
    ],
)
def test_the_tiny_samples_fit_a_level_model(obs, error_type, expected):
    from smooth.adam_general.core.checker.sample_size import (
        _restrict_models_pool_for_sample_size,
    )

    result = _restrict_models_pool_for_sample_size(
        obs_nonzero=obs, lags_model_max=1, model_do="estimate", error_type=error_type,
        trend_type="A", season_type="N", models_pool=None, allow_multiplicative=False,
        n_param_exo=1, silent=True, damped=True,
    )  # fmt: skip
    assert {key: result[key] for key in expected} == expected
    assert result["trend_type"] == "N" and not result["damped"]
    assert not result["phi_estimate"]


def test_the_small_sample_restriction_of_the_model_and_the_pool(capsys):
    from smooth.adam_general.core.checker.sample_size import (
        _restrict_models_pool_for_sample_size,
    )

    arguments = dict(
        obs_nonzero=8, lags_model_max=4, model_do="estimate", error_type="A",
        trend_type="A", season_type="A", models_pool=None, damped=True,
    )  # fmt: skip
    # Enough for all the parameters: nothing changes
    assert _restrict_models_pool_for_sample_size(**arguments, n_param_max=7)[
        "damped"
    ]
    result = _restrict_models_pool_for_sample_size(**arguments, n_param_max=10)
    assert "Updating pool of models" in capsys.readouterr().out
    assert (result["trend_type"], result["season_type"]) == ("N", "A")
    assert not result["damped"] and not result["phi_estimate"]
    # A pool given for the combination keeps it, and what the sample fits of it
    arguments.update(model_do="combine", models_pool=["ANN", "AAdA"], silent=True)
    result = _restrict_models_pool_for_sample_size(**arguments)
    assert (result["model_do"], result["models_pool"]) == ("combine", ["ANN"])
    # Five observations with two parameters of the regressors are too few
    arguments.update(obs_nonzero=6, n_param_exo=3)
    with pytest.raises(ValueError, match="Even for fitting"):
        _restrict_models_pool_for_sample_size(**arguments)


# The samples too small to estimate, and the occurrence of data without zeros, as
# R's adam()
# (R values: adam(x, occurrence="a", h=2))
@pytest.mark.parametrize(
    "y, forecast, loglik",
    [([30.0, 20.0, 10.0], 20.0, None), ([3.0, 5.0], 4.0, -2.837877), ([7.0], 7.0, None)],
)
def test_adam_tiny_samples_as_r(y, forecast, loglik):
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ADAM(occurrence="auto").fit(np.array(y))
    assert model.om_model is None
    assert model.persistence_vector["alpha"] == 0
    assert np.allclose(np.asarray(model.predict(h=2).mean), forecast)
    if loglik is not None:
        assert model.loglik == pytest.approx(loglik, abs=1e-6)


# One sale among zeros and missing values: the level of the sizes is the sale, not the
# mean with the fill of the gaps, and the occurrence model takes the initial the user
# asked for (#456 and #457). R: adam(y, "MNN", occurrence=occurrence) with NA for NaN.
# The likelihood of "general" is flat along a ridge of its two smoothing parameters
# (alphas of 0.069 / 0.144 and 0.128 / 0.085 differ by 1.5e-8 in it, 1.3e-5 in the
# forecast), where the last bits of the platform move the optimum (by 3.5e-5 on
# Windows); the forecast it had with initial="provided" was 0.3637
@pytest.mark.parametrize(
    "occurrence, forecast, loglik, tolerance",
    [
        ("auto", 4 / 11, -3.350997071, 1e-8),
        ("odds-ratio", 4 / 11, -3.350997071, 1e-8),
        ("general", 0.3439360913, -3.769163109, 1e-4),
    ],
)
def test_the_occurrence_of_a_tiny_sample_with_missing_values_as_r(
    occurrence, forecast, loglik, tolerance
):
    import warnings

    y = np.array([np.nan] * 3 + [0] * 5 + [4] + [0] * 5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ADAM(model="MNN", occurrence=occurrence).fit(y)
    assert np.asarray(model.states, float).ravel()[0] == pytest.approx(4)
    assert float(model.predict(h=1).mean.iloc[0]) == pytest.approx(
        forecast, abs=tolerance
    )
    assert model.loglik == pytest.approx(loglik, abs=1e-6)


# The checks before the fit see the in-sample values only, as R takes the holdout from
# the data first: the fit with a holdout is that of the in-sample part. The holdout
# entered the pool of a small sample, the multiplicative models, the occurrence of data
# without zeros and the level of one sale, and a sample of zeros failed
@pytest.mark.parametrize(
    "y, h, model, occurrence",
    [
        (
            [24.338, 23.183, 21.597, 22.871, 24.69, 26.437, 27.093, 27.546],
            5,
            "ZXZ",
            "none",
        ),
        (
            [18.991, 17.491, 19.243, 15.917, 20.224, 20.713, 24.074, -4.92],
            1,
            "ZXZ",
            "none",
        ),
        ([5, 6, 7, 5, 6, 7, 5, 6, 7, 5, 0, 6], 2, "MNN", "auto"),
        ([0] * 8 + [6, 4, 2], 2, "MNN", "fixed"),
        ([0] * 12 + [2, 0, 4, 0, 3, 0], 6, "ZZN", "fixed"),
    ],
)
def test_the_checks_leave_the_holdout_out(y, h, model, occurrence):
    y = np.array(y, dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        held = ADAM(model=model, occurrence=occurrence, holdout=True, h=h).fit(y)
        cut = ADAM(model=model, occurrence=occurrence).fit(y[:-h])
    assert held.model_name == cut.model_name
    assert np.allclose(held.predict(h=h).mean, cut.predict(h=h).mean)


# Without new values the forecast of a holdout model takes the regressors of the
# holdout, then the last in-sample ones, as R's adam_xregNewdata(), with a warning
# beyond the holdout:
# it took them as ones, as the model counted h observations more than the data, and
# from the end of the holdout. R: m <- adam(data.frame(y, x), "ANN", regressors="use",
# h=5, holdout=TRUE), forecast(m, h=k)$mean, with the same x and y
_HOLDOUT_REGRESSORS_R = [
    22.8219991042,
    18.7651352379,
    15.8528564728,
    16.7626984749,
    20.6581567034,
    21.8269260158,
    24.2935861422,
]


@pytest.mark.parametrize("k", [3, 5, 7])
def test_the_forecast_of_the_holdout_takes_the_regressors(k):
    t = np.arange(20)
    X = (10 + 3 * np.sin(t)).reshape(-1, 1)
    y = 5 + 1.5 * X.ravel() + np.cos(1.7 * t)
    model = ADAM(model="ANN", regressors="use", holdout=True, h=5).fit(y, X=X)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        forecast = np.asarray(model.predict(h=k).mean, dtype=float)
    assert forecast == pytest.approx(_HOLDOUT_REGRESSORS_R[:k], rel=1e-6)
    warned = [w for w in caught if "X is not provided" in str(w.message)]
    assert len(warned) == (k > 5)


# The intervals by reforecast() take the same rows: they took the last k rows of X,
# from the end of the holdout
@pytest.mark.parametrize("interval", ["confidence", "complete"])
@pytest.mark.parametrize("k", [3, 7])
def test_the_reforecast_of_the_holdout_takes_the_regressors(interval, k):
    t = np.arange(20)
    X = (10 + 3 * np.sin(t)).reshape(-1, 1)
    y = 5 + 1.5 * X.ravel() + np.cos(1.7 * t)
    held = ADAM(model="ANN", regressors="use", holdout=True, h=5).fit(y, X=X)
    cut = ADAM(model="ANN", regressors="use").fit(y[:15], X=X[:15])
    options = {"interval": interval, "level": 0.9, "nsim": 300, "seed": 7}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = held.predict(h=k, **options)
        b = cut.predict(h=k, X=np.vstack([X[15:], X[13:15]])[:k], **options)
    for bound in ("mean", "lower", "upper"):
        assert np.allclose(getattr(a, bound), getattr(b, bound))


# X of another length than h: the last values repeated, or the last h rows, as R's
# adam_xregNewdata(), with its warning (a ValueError before). R:
# m <- adam(data.frame(y, X), "ANN", regressors="use"),
# forecast(m, h=5, newdata=data.frame(X + 1))$mean, with the same X and y; the h=33
# tail is the last two rows of X then R's flat level of h=40 past the 30 rows
_X_ROWS_R = {
    5: [19.8601396265, 24.3592925299, 25.5838298523, 22.7013574436, 18.4963457409],
    33: [22.7013574436, 18.4963457409, 18.4963457409, 18.4963457409, 18.4963457409],
}


def _x_rows_data():
    t = np.arange(30)
    X = np.column_stack([10 + 3 * np.sin(t), np.cos(t / 3)])
    y = 5 + 1.5 * X[:, 0] - 2 * X[:, 1] + np.cos(1.7 * t)
    return X, y


@pytest.mark.parametrize("h", [5, 33])
def test_x_of_another_length_than_h_takes_the_rows_of_r(h):
    X, y = _x_rows_data()
    model = ADAM(model="ANN", regressors="use").fit(y, X=X)
    with pytest.warns(UserWarning, match="X has 30 observations") as caught:
        forecast = np.asarray(model.predict(h=h, X=X + 1).mean, dtype=float)
    assert forecast[-5:] == pytest.approx(_X_ROWS_R[h], rel=1e-6)
    assert sum(str(w.message).startswith("X has") for w in caught) == 1


@pytest.mark.parametrize(
    "make, occurrence",
    [
        (lambda: ES(regressors="use"), False),
        (lambda: MSARIMA(orders={"ar": [1]}, regressors="use"), False),
        (lambda: OM(model="MNN", occurrence="odds-ratio", regressors="use"), True),
    ],
)
def test_x_of_another_length_than_h_in_the_other_models(make, occurrence):
    X, y = _x_rows_data()
    if occurrence:
        y = (np.sin(np.arange(30)) > 0) * 1.0
    model = make().fit(y, X=X)
    padded = np.vstack([X, np.repeat(X[-1:], 3, axis=0)])
    with pytest.warns(UserWarning, match="X has 30 observations"):
        long = model.predict(h=5, X=X).mean
        short = model.predict(h=33, X=X).mean
    assert np.allclose(long, model.predict(h=5, X=X[-5:]).mean)
    assert np.allclose(short, model.predict(h=33, X=padded).mean)


# reforecast() takes the last h rows too (it took the first h ones, silently), and warns
# as R: twice with the skeleton, whose forecast() warns again, once with the mean
@pytest.mark.parametrize("point, warned", [("skeleton", 2), ("mean", 1)])
def test_the_reforecast_takes_the_last_rows_of_a_long_x(point, warned):
    X, y = _x_rows_data()
    model = ADAM(model="ANN", regressors="use").fit(y, X=X)
    options = {"h": 5, "nsim": 50, "seed": 41, "point": point}
    with pytest.warns(UserWarning, match="X has 30 observations") as caught:
        long = model.reforecast(X=X + 1, **options).mean
    assert sum(str(w.message).startswith("X has") for w in caught) == warned
    assert np.allclose(long, model.reforecast(X=X[-5:] + 1, **options).mean)
    assert not np.allclose(long, model.reforecast(X=X[:5] + 1, **options).mean)


# A shorter X in reforecast(): the last values repeated, with one warning of its own
def test_the_reforecast_repeats_the_last_values_of_a_short_x():
    X, y = _x_rows_data()
    model = ADAM(model="ANN", regressors="use").fit(y, X=X)
    options = {"h": 5, "nsim": 50, "seed": 41, "point": "mean"}
    with pytest.warns(UserWarning, match="X has 3 observations") as caught:
        short = model.reforecast(X=X[:3], **options).mean
    assert sum(str(w.message).startswith("X has") for w in caught) == 1
    assert np.allclose(short, model.reforecast(X=X[[0, 1, 2, 2, 2]], **options).mean)


_AIR_10 = np.array([112, 118, 132, 129, 121, 135, 148, 148, 136, 119], dtype=float)


# ARIMA on too few observations, as R/utils-adam.R:1638-1680. R:
# adam(AirPassengers[1:obs], model, orders=orders, initial="optimal"): its warning,
# m$model, m$initialType, nparam(m), logLik(m) and orders(m)
@pytest.mark.parametrize(
    "obs, model, orders, message, name, initial_type, nparam, loglik, orders_r",
    [
        (
            10,
            "AAN",
            (2, 1, 2),
            "I don't have enough observations to fit ETS with ARIMA terms. "
            "I will construct the simple ETS.",
            "ETS(AAN)",
            "optimal",
            5,
            -37.37900953,
            (0, 0, 0),
        ),
        (
            7,
            "NNN",
            (2, 1, 2),
            "The number of parameter to estimate is 8, while the number of "
            "observations is 7. Switching initial to 'backcasting' to save some "
            "degrees of freedom.",
            "ARIMA(2,1,2)",
            "complete",
            8,
            -17.13347997,
            (2, 1, 2),
        ),
        (
            5,
            "NNN",
            (3, 2, 3),
            "The number of parameter to estimate is 12, while the number of "
            "observations is 5. Switching to ARIMA(0,1,1) model.",
            "ARIMA(0,1,1)",
            "optimal",
            3,
            -16.03769798,
            (0, 1, 1),
        ),
    ],
)
def test_arima_on_a_small_sample_as_r(
    capsys, obs, model, orders, message, name, initial_type, nparam, loglik, orders_r
):
    arima = {"ar": [orders[0]], "i": [orders[1]], "ma": [orders[2]]}
    fit = ADAM(model=model, orders=arima, initial="optimal").fit(_AIR_10[:obs])
    assert f"Warning: {message}" in capsys.readouterr().out.splitlines()
    assert fit.model_name == name
    assert fit.initial_type == initial_type
    assert fit.nparam == nparam
    assert fit.loglik == pytest.approx(loglik, rel=1e-8)
    assert tuple(fit.orders[key][0] for key in ("ar", "i", "ma")) == orders_r
    # The backcasting takes two iterations, as R sets them after this check
    assert fit._initials["n_iterations"] == (2 if initial_type == "complete" else 1)


@pytest.mark.parametrize(
    "initial, expected",
    [
        ("backcasting", 2),
        ("complete", 2),
        ("optimal", 1),
        ("gradient", 2),
    ],
)
@pytest.mark.parametrize("n_iterations", [0, 2.5])
def test_an_invalid_n_iterations_takes_the_default(
    capsys, initial, expected, n_iterations
):
    # The warning is shown with verbose, as the other warnings of the checker
    fit = ADAM(model="ANN", initial=initial, n_iterations=n_iterations, verbose=1).fit(
        _AIR_10
    )
    assert (
        "Warning: n_iterations must be a positive integer. Using default value."
        in capsys.readouterr().out.splitlines()
    )
    assert fit._initials["n_iterations"] == expected
    assert (
        fit._initials["n_iterations"]
        == (ADAM(model="ANN", initial=initial).fit(_AIR_10)._initials["n_iterations"])
    )
    assert fit._initials["n_iterations_provided"] is False


def test_adam_fits_a_list_as_the_array():
    y = list(np.arange(1.0, 21.0) + np.sin(np.arange(20)))
    from_list = ADAM(model="ANN").fit(y)
    from_array = ADAM(model="ANN").fit(np.array(y))
    assert from_list.loglik == from_array.loglik
    assert list(from_list.predict(h=2).mean) == list(from_array.predict(h=2).mean)


def _regressors_data():
    rng = np.random.default_rng(41)
    X = pd.DataFrame({"x1": rng.normal(10, 2, 60), "x2": rng.normal(5, 1, 60)})
    y = 50 + 2 * X["x1"].to_numpy() - 3 * X["x2"].to_numpy() + rng.normal(size=60).cumsum()
    return y, X


def test_adam_fills_a_missing_regressor_with_its_first_value():
    y, X = _regressors_data()
    missing, filled = X.copy(), X.copy()
    missing.loc[4, "x2"] = np.nan
    filled.loc[4, "x2"] = X.loc[0, "x2"]
    with pytest.warns(UserWarning, match="Some variables contained NAs"):
        model = ADAM(model="ANN").fit(y, X=missing)
    assert model.loglik == pytest.approx(ADAM(model="ANN").fit(y, X=filled).loglik)


def test_adam_estimates_the_regressors_without_a_provided_initial():
    y, X = _regressors_data()
    model = ADAM(model="ANN", initial={"xreg": {"x1": 2.0}}).fit(y, X=X)
    assert model.initial_value["xreg"]["x1"] == 2.0
    assert model.initial_value["xreg"]["x2"] != 0
    assert model.n_param.provided["xreg"] == 1
    assert model.nparam == ADAM(model="ANN").fit(y, X=X).nparam - 1
    assert model.initial_type == "backcasting"


def test_a_regression_with_an_occurrence_fits_the_sizes_to_the_non_zero_values():
    y, X = _regressors_data()
    y = y * np.random.default_rng(2).binomial(1, 0.7, 60)
    model = ADAM(model="NNN", occurrence="fixed").fit(y, X=X)
    nonzero = y != 0
    p = nonzero.mean()
    sizes = ADAM(model="NNN").fit(y[nonzero], X=X[nonzero].reset_index(drop=True))
    np.testing.assert_allclose(model.coef, sizes.coef)
    occurrence = nonzero.sum() * np.log(p) + (~nonzero).sum() * np.log(1 - p)
    assert model.loglik == pytest.approx(sizes.loglik + occurrence)
    assert np.all(np.asarray(model.residuals)[~nonzero] == 0)
    forecast = model.predict(h=3, X=X.iloc[:3])
    np.testing.assert_allclose(
        forecast.mean.values, sizes.predict(h=3, X=X.iloc[:3]).mean.values * p
    )


def test_adam_reapply_draws_around_the_fitted_arima():
    """reapply() added the drawn MA to the fitted persistence of a lag without ARI."""
    import warnings

    rng = np.random.default_rng(7)
    e = rng.normal(size=151)
    y = 100 + e[1:] + 0.6 * e[:-1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ADAM(model="NNN", orders={"ma": 1}).fit(y)
        drawn = np.asarray(model.reapply(nsim=20).persistence, dtype=float)
    assert np.all(np.abs(drawn - model.persistence_vector["psi"]) < 0.2)


@pytest.mark.parametrize(
    "model, kwargs, lags, reflection, admissible",
    [
        # Each part is admissible (alpha in (0, 2), |theta| < 1), the whole model is
        # not: 1 + B - 0.1 B^2 has a root inside the unit circle
        (
            "ANN",
            {"persistence": {"alpha": 1.9}, "arma": {"ma": [0.1]}},
            [1, 1],
            0.1,
            False,
        ),
        # The MA root on the unit circle cancels with the difference
        ("NNN", {"orders": {"i": 1, "ma": 1}, "arma": {"ma": [-1.0]}}, [1], 1.0, True),
        # Without a difference to cancel with, a non-invertible MA is not admissible
        ("NNN", {"arma": {"ma": [1.2]}}, [1], 1.2, False),
    ],
)
def test_admissible_bounds_check_the_whole_model(
    model, kwargs, lags, reflection, admissible
):
    """The admissible bounds of ETS+ARIMA check the whole model, as R."""
    import warnings

    from smooth.adam_general.core.utils.cost_functions import adam_bounds_checker

    y = np.random.default_rng(3).normal(100, 1, 60)
    kwargs.setdefault("orders", {"ma": 1})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ADAM(model=model, **kwargs).fit(y)
    elements = {
        "vec_g": np.array(list(fit.persistence_vector.values()), dtype=float),
        "mat_f": np.asarray(fit.transition, dtype=float),
        "mat_wt": np.asarray(fit.measurement, dtype=float),
        "arima_polynomials": {"ar_reflection": 0.0, "ma_reflection": reflection},
    }
    penalty = adam_bounds_checker(
        elements,
        "admissible",
        {"ets_model": model != "NNN"},
        {"components_number_ets": int(model != "NNN"), "components_number_arima": 1},
        {"lags_model_all": lags},
        {"arima_model": True, "ar_estimate": False, "ma_estimate": True},
        {"regressors": "use", "xreg_model": False, "xreg_number": 0},
        {},
        {"constant_required": False},
        len(y),
    )
    assert (penalty == 0) == admissible


def test_regression_with_provided_coefficients():
    """A regression with the coefficients of all its regressors provided takes the
    intercept of the means, E(y) - b E(x), as R; dgnorm needs its shape too."""
    rng = np.random.default_rng(41)
    X = pd.DataFrame({"x1": rng.normal(10, 2, 60), "x2": rng.normal(5, 1, 60)})
    y = 50 + 2 * X["x1"] - 3 * X["x2"] + rng.normal(0, 2, 60)
    model = ADAM("NNN", initial={"xreg": {"x1": 2, "x2": -3}}).fit(y, X)
    intercept = np.mean(y) - 2 * np.mean(X["x1"]) + 3 * np.mean(X["x2"])
    assert np.allclose(model._alm_model.B_, [intercept, 2, -3])
    model = ADAM(
        "NNN", distribution="dgnorm", gnorm_shape=1.5, initial={"xreg": [2, -3]}
    ).fit(y, X)
    assert np.allclose(model._alm_model.B_, [intercept, 2, -3])


def test_repr_names_the_fitted_model():
    """repr() takes the name of the model, as for ETS, also for ARIMA."""
    import pathlib

    import pandas as pd

    path = pathlib.Path(__file__).parent / "data" / "ces_airpassengers.csv"
    air = pd.read_csv(path, float_precision="round_trip")["y"].to_numpy(dtype=float)
    orders = {"ar": [1, 0], "i": [1, 1], "ma": [1, 1]}
    sarima = ADAM(model="NNN", lags=[1, 12], orders=orders).fit(air)
    assert repr(sarima) == "ADAM(SARIMA(1,1,1)[1](0,1,1)[12], fitted=True)"
    assert repr(ADAM(model="ANN").fit(air)) == "ADAM(ETS(ANN), fitted=True)"


class TestADAMPrint:
    """The printed models, with the values of R's print() of the same models."""

    @pytest.fixture(scope="class")
    def air(self):
        import pathlib

        import pandas as pd

        path = pathlib.Path(__file__).parent / "data" / "ces_airpassengers.csv"
        return pd.read_csv(path, float_precision="round_trip")["y"].to_numpy(dtype=float)

    @pytest.fixture(scope="class")
    def sarima(self, air):
        orders = {"ar": [1, 0], "i": [1, 1], "ma": [1, 1]}
        return ADAM(model="NNN", lags=[1, 12], orders=orders).fit(air)

    @pytest.fixture(scope="class")
    def damped(self):
        t = np.arange(1, 41)
        y = 100 + np.cumsum(3 * 0.85**t) + 2 * np.sin(t)
        return ADAM(model="AAdN", h=6, holdout=True).fit(y)

    def test_the_arma_parameters_are_printed_by_lag(self, sarima):
        # R: print(adam(AirPassengers, "NNN", lags=c(1,12),
        #               orders=list(ar=c(1,0), i=c(1,1), ma=c(1,1))))
        lines = str(sarima).splitlines()
        assert lines[1].endswith("SARIMA(1,1,1)[1](0,1,1)[12]")
        start = lines.index("ARMA parameters of the model:")
        ar_header, ar_row, ma_header, ma_row = lines[start + 1 : start + 5]
        assert ar_header.split() == ["Lag", "1"]
        assert ar_row.split()[0] == "AR(1)"
        assert float(ar_row.split()[1]) == pytest.approx(-0.2403, abs=1e-4)
        assert ma_header.split() == ["Lag", "1", "Lag", "12"]
        assert ma_row.split()[0] == "MA(1)"
        np.testing.assert_allclose(
            [float(value) for value in ma_row.split()[1:]], [-0.0625, -0.113], atol=1e-4
        )

    def test_the_arma_parameters_as_r(self, sarima, air):
        # R: $arma of the model above, and of the same model with
        # arma=list(ar=-0.2, ma=c(-0.1,-0.3)), whose nparam() is 15
        arma = sarima.arma_parameters_
        assert list(arma) == ["ar", "ma"]
        assert arma["ar"] == pytest.approx({"phi1[1]": -0.2403212}, abs=1e-6)
        assert arma["ma"] == pytest.approx(
            {"theta1[1]": -0.06245114, "theta1[12]": -0.11304341}, abs=1e-6
        )
        provided = ADAM(
            model="NNN",
            lags=[1, 12],
            orders={"ar": [1, 0], "i": [1, 1], "ma": [1, 1]},
            arma={"ar": [-0.2], "ma": [-0.1, -0.3]},
        ).fit(air)
        assert provided.arma_parameters_ == {
            "ar": {"phi1[1]": -0.2},
            "ma": {"theta1[1]": -0.1, "theta1[12]": -0.3},
        }
        assert provided.nparam == 15

    def test_the_number_of_parameters_is_printed_as_r(self, sarima):
        # R: $nParam of the model above: 17 internal and 1 scale estimated
        header, estimated, provided = str(sarima.n_param).splitlines()
        assert header.split() == ["internal", "xreg", "occurrence", "scale", "all"]
        assert estimated.split()[0] == "estimated"
        assert [float(v) for v in estimated.split()[1:]] == [17, 0, 0, 1, 18]
        assert provided.split()[0] == "provided"
        assert [float(v) for v in provided.split()[1:]] == [0, 0, 0, 0, 0]

    def test_the_damping_and_the_holdout_errors_are_printed(self, damped):
        # R: print(adam(y, "AAdN", h=6, holdout=TRUE)) with
        # y <- 100 + cumsum(3*0.85^(1:40)) + 2*sin(1:40)
        text = str(damped)
        assert "Damping parameter: 0.9732" in text
        assert "Sample size: 34" in text
        printed = text.split("Forecast errors:")[1]
        errors = dict(re.findall(r"(\w+): (-?[\d.]+)", printed))
        expected = {
            "ME": -1.376,
            "MAE": 1.434,
            "RMSE": 1.757,
            "sCE": -7.221,
            "Asymmetry": -91.4,
            "sMAE": 1.255,
            "sMSE": 0.024,
            "MASE": 1.149,
            "RMSSE": 1.218,
            "rMAE": 0.949,
            "rRMSE": 0.978,
        }
        assert {name: float(errors[name]) for name in expected} == pytest.approx(
            expected, abs=1e-3
        )
        assert damped.arma_parameters_ is None

    def test_the_combination_is_printed_as_r(self, air):
        # R: print(adam(AirPassengers, "CCN"))
        lines = str(ADAM(model="CCN").fit(air)).splitlines()
        assert "Model estimated: ETS(CCN)" in lines
        assert "Number of models combined: 10" in lines
        assert "Sample size: 144" in lines
        assert "Average number of estimated parameters: 4.4217" in lines
        assert "Average number of degrees of freedom: 139.5783" in lines

    def test_repr(self, damped):
        assert repr(ADAM(model="ANN")) == "ADAM(model=ANN, fitted=False)"
        assert repr(damped) == "ADAM(ETS(AAdN), fitted=True)"


class TestPrintingHelpers:
    """The pieces of print(model), as R's print.adam(); the stand-ins carry only
    what each helper reads."""

    @pytest.mark.parametrize(
        "distribution, expected",
        [
            ("dnorm", "Normal"),
            ("dlaplace", "Laplace"),
            ("ds", "S"),
            ("dlogis", "Logistic"),
            ("dlnorm", "Log-Normal"),
            ("dllaplace", "Log-Laplace"),
            ("dls", "Log-S"),
            ("dinvgauss", "Inverse Gaussian"),
            ("dgamma", "Gamma"),
            # R: round(shape, 4) / round(nu, 4)
            ("dgnorm", "Generalised Normal with shape=1.2346"),
            ("dt", "Student t with df=5.1235"),
            ("dlgnorm", "Log-Generalised Normal with shape=1.2346"),
        ],
    )
    def test_format_distribution(self, distribution, expected):
        from smooth.adam_general.core.utils.printing import _format_distribution

        other = {"shape": 1.23456789, "nu": 5.123456}
        assert _format_distribution(distribution, other) == expected

    def test_format_distribution_without_a_float_parameter(self):
        from smooth.adam_general.core.utils.printing import _format_distribution

        assert _format_distribution("dgnorm", {"shape": 2}) == (
            "Generalised Normal with shape=2"
        )
        assert _format_distribution("dgnorm") == "Generalised Normal with shape=?"
        assert _format_distribution("dt") == "Student t with df=?"
        assert _format_distribution("dlgnorm", {}) == (
            "Log-Generalised Normal with shape=?"
        )
        assert _format_distribution("dunknown") == "dunknown"

    def test_format_distribution_drops_the_trailing_zeros_as_r(self):
        from smooth.adam_general.core.utils.printing import _format_distribution

        # R: print(adam(y, "ANN", distribution="dgnorm", shape=1.5, ...))
        assert _format_distribution("dgnorm", {"shape": 1.5}) == (
            "Generalised Normal with shape=1.5"
        )

    def test_get_initialization_type(self):
        from smooth.adam_general.core.utils.printing import _get_initialization_type

        assert (
            _get_initialization_type(
                SimpleNamespace(_initials={"initial_type": "backcasting"})
            )
            == "backcasting"
        )
        assert (
            _get_initialization_type(SimpleNamespace(_initials={"x": 1})) == "unknown"
        )
        assert (
            _get_initialization_type(
                SimpleNamespace(_initials={}, _config={"initial": "optimal"})
            )
            == "optimal"
        )
        assert (
            _get_initialization_type(
                SimpleNamespace(_config={"initial": {"level": 1.0}})
            )
            == "provided"
        )
        assert _get_initialization_type(SimpleNamespace()) == "unknown"

    def test_get_distribution(self):
        from smooth.adam_general.core.utils.printing import _get_distribution

        general = {"distribution": "default", "distribution_new": "dgamma"}
        assert _get_distribution(SimpleNamespace(_general=general)) == "dgamma"
        assert (
            _get_distribution(SimpleNamespace(_general={"distribution": "ds"})) == "ds"
        )
        assert _get_distribution(SimpleNamespace(_general={"loss": "MSE"})) == "dnorm"
        assert (
            _get_distribution(
                SimpleNamespace(_general={}, _config={"distribution": "dlaplace"})
            )
            == "dlaplace"
        )
        assert (
            _get_distribution(SimpleNamespace(_config={"distribution": None}))
            == "dnorm"
        )
        assert _get_distribution(SimpleNamespace()) == "dnorm"

    def test_get_n_params(self):
        from smooth.adam_general.core.utils.printing import _get_n_params

        n_param = SimpleNamespace(n_param_estimated=4)
        assert _get_n_params(SimpleNamespace(_general={"n_param": n_param})) == 4
        # The legacy table: its first row and column
        assert (
            _get_n_params(
                SimpleNamespace(_general={"parameters_number": [[3, 1], [0, 0]]})
            )
            == 3
        )
        assert _get_n_params(SimpleNamespace(_general={"parameters_number": [5]})) == 5
        assert _get_n_params(SimpleNamespace(_general={"loss": "MSE"})) == 0
        assert (
            _get_n_params(
                SimpleNamespace(
                    _general={"parameters_number": []}, _n_param_estimated=2
                )
            )
            == 2
        )
        assert _get_n_params(SimpleNamespace(_general={}, _n_param_estimated=6)) == 6
        assert _get_n_params(SimpleNamespace()) == 0

    def test_the_printed_model_takes_them(self):
        """print() of a dgnorm model with provided parameters, as R's print() of
        adam(AirPassengers[1:12], "ANN", distribution="dgnorm", persistence=0.3,
        initial=115, shape=1.23456789)."""
        y = np.array([112, 118, 132, 129, 121, 135, 148, 148, 136, 119, 104, 118.0])
        model = ADAM(
            model="ANN",
            distribution="dgnorm",
            persistence={"level": 0.3},
            initial={"level": 115.0},
            gnorm_shape=1.23456789,
        ).fit(y)
        lines = str(model).splitlines()
        assert "With provided initialisation" in lines
        assert (
            "Distribution assumed in the model: Generalised Normal with shape=1.2346"
            in lines
        )
