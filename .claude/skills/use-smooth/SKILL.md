---
name: use-smooth
description: Forecast a time series with the smooth package (OpenForecast) in R or Python — pick the model function for the data (ADAM/AutoADAM, ES, CES, MSARIMA, TBATS, SMA, the occurrence models OM/OMG/AutoOM and oes()/oesg(), the scale model sm), fit it, and produce forecasts with prediction intervals. Covers multiple seasonality, fractional seasonal periods (TBATS), intermittent demand and data with zeroes, explanatory variables (ETSX/ARIMAX), time-varying variance, automatic model selection, the `lags` argument, `predict()` / `forecast()` and every interval type (prediction, simulated, approximate, semiparametric, nonparametric, empirical, confidence, complete), one-sided and cumulative (lead time) forecasts, holdout accuracy, and the methods of a fitted model (summary, plot, residual diagnostics, outliers, vcov/confint, reforecast, simulate). Use when the user asks to forecast, fit or select a model with smooth, asks which smooth function suits their data, or needs exponential smoothing, ARIMA, TBATS or intermittent demand forecasting in state space form.
---

# Using smooth

**smooth** implements Single Source of Error state space models for forecasting.
It is an R package (`install.packages("smooth")`) and a Python package
(`pip install smooth`, then `from smooth import ADAM`), which give the same
results. This skill is about choosing a function, fitting it and forecasting.
To interpret a fitted model (what the parameters, the criteria and the plots
mean), use the `explain-smooth` skill.

## Which function

| The data or the task | R | Python |
|---|---|---|
| Do not know where to start | `auto.adam()` | `AutoADAM` |
| Level, trend, one seasonality | `adam()`, `es()`, `ces()`, `msarima()` | `ADAM`, `ES`, `CES`, `MSARIMA` |
| Several seasonalities (e.g. hourly data: 24 and 168) | `adam()`, `es()`, `msarima()`, `ces()`, `tbats()` | `ADAM`, `ES`, `MSARIMA`, `CES`, `TBATS` |
| Fractional seasonal periods (e.g. 52.18, 365.25) | `tbats()` | `TBATS` |
| Intermittent demand, data with zeroes: the forecast of the demand | `adam(occurrence=)` | `ADAM(occurrence=)` |
| The probability of occurrence only | `om()`, `omg()`, `auto.om()`, `oes()`, `oesg()` | `OM`, `OMG`, `AutoOM` |
| Explanatory variables (price, promotions, ...) | all the functions but `sma()` | all the classes but `SMA` |
| Variance changing over time | `sm()` on a fitted model | `model.sm()` |
| Pure ARIMA, automatic orders | `auto.msarima()` | `AutoMSARIMA` |
| Simple moving average | `sma()` | `SMA` |
| Decomposition of a series | `msdecompose()` | `msdecompose` |
| Generated data for experiments | `sim.es()`, `sim.ssarima()`, ... | `sim_es`, `sim_ssarima`, ... |

Notes on the choice:

- **ADAM** is the general model: ETS, ARIMA and regression together, several
  seasonalities, seven distributions, an occurrence model and a scale model. The
  other functions are ADAM with some of its parts fixed. When in doubt, use it.
- **ES** is the ETS part alone. The class and the function are called `ES` and
  `es()`, not `ETS`.
- **TBATS** is for several seasonalities and for fractional seasonal periods. It
  selects its harmonics, trend, ARMA orders and distribution itself. The periods
  of all the other models are integers.
- **Intermittent demand** is forecast by ADAM with `occurrence`: the occurrence
  model gives the probability of a non-zero value, the ETS or ARIMA part the
  demand sizes, and the forecast is the two together. `occurrence` is either the
  name of the type (`"fixed"`, `"odds-ratio"`, `"inverse-odds-ratio"`,
  `"direct"`, `"general"`, or `"auto"` to select it), in which case ADAM fits
  the occurrence model itself, or an already fitted occurrence model (`OM` /
  `OMG` in Python, an `om()` / `omg()` / `oes()` object in R), which is used as
  it stands.
- **Occurrence models** on their own take the occurrence variable (non-zero or
  not) and produce its probability, not the forecast of the demand. `OM` / `om()`
  supports ETS, ARIMA and explanatory variables; `OMG` / `omg()` is the general
  model with two parts; `AutoOM` / `auto.om()` selects the type. `oes()` and
  `oesg()` are the ETS-only wrappers of `om()` and `omg()`, and exist in R only:
  in Python use `OM` and `OMG` with an ETS `model`.
- **SM** (scale model) is not a forecasting model on its own: it is fitted to a
  fitted location model, and makes its variance, and so the width of its
  prediction intervals, change over time.
- **GUM** (`gum()`), **SSARIMA** (`ssarima()`) and **SPARMA** (`sparma()`) are in
  R only.

## Fit

`model` is the ETS code of the error, the trend and the seasonality: `N` none,
`A` additive, `M` multiplicative, `Ad` / `Md` damped trend. `Z` selects the
component, `X` selects between none and additive, `Y` between none and
multiplicative, `C` combines the models. The seasonal periods go in `lags`. There
is no `frequency`, `period` or `seasonal_periods` argument: R takes the period
from the `ts` object, Python from `lags`.

```python
from smooth import ADAM, ES, AutoADAM, TBATS, OM

model = ADAM(model="ZXZ", lags=[1, 12]).fit(y)     # ETS selected by AICc
model = ES(model="AAA", lags=[1, 12]).fit(y)       # additive Holt-Winters
model = AutoADAM(lags=[1, 12]).fit(y)              # ETS + ARIMA + distribution
model = ADAM(model="ANA", lags=[24, 168]).fit(y)   # two seasonalities
model = TBATS(lags=[1, 7, 365.25]).fit(y)          # fractional period

# ARIMA: orders per lag. SARIMA(0,1,1)(0,1,1)[12]
model = ADAM(model="NNN", lags=[1, 12],
             orders={"ar": [0, 0], "i": [1, 1], "ma": [1, 1]}).fit(y)

# Explanatory variables: X in fit(), its future values in predict()
model = ADAM(model="AAA", lags=[1, 12], regressors="select").fit(y, X)

# Intermittent demand: the type of the occurrence model by its name
model = ADAM(model="MNN", occurrence="auto").fit(y)

# Intermittent demand: a fitted occurrence model passed to ADAM
occurrence_model = OM(model="MNN", occurrence="odds-ratio").fit(y)
occurrence_model.predict(h=12).mean           # the probabilities
model = ADAM(model="MNN", occurrence=occurrence_model).fit(y)
model.predict(h=12).mean                      # the demand
```

```r
library(smooth)

model <- adam(y, "ZXZ", lags=c(1,12))
model <- es(y, "AAA")
model <- auto.adam(y)
model <- adam(y, "ANA", lags=c(24,168))
model <- tbats(y, lags=c(1,7,365.25))
model <- adam(y, "NNN", lags=c(1,12), orders=list(ar=c(0,0), i=c(1,1), ma=c(1,1)))
model <- adam(data, "AAA", formula=y~price+promo, regressors="select")
model <- adam(y, "MNN", occurrence="auto")
occurrenceModel <- om(y, "MNN", occurrence="odds-ratio")
model <- adam(y, "MNN", occurrence=occurrenceModel)
```

`regressors` is `"use"` (all the variables, fixed coefficients), `"select"`
(selection by the information criterion) or `"adapt"` (time-varying
coefficients). `h` and `holdout=True` (`holdout=TRUE`) leave the last `h`
observations out of the estimation, to measure the accuracy on them.

## Forecast

Python: `model.predict(h, X=None, interval="none", level=0.95, side="both",
cumulative=False)`, which returns an object with `mean`, `lower` and `upper`
(pandas; a column per quantile) and `to_dataframe()`.
R: `forecast(model, h=, newdata=, interval=, level=, side=, cumulative=)`, with
`$mean`, `$lower`, `$upper`, and `plot()` of the result.

```python
fc = model.predict(h=12, interval="prediction", level=[0.8, 0.95])
fc.mean, fc.lower, fc.upper
fc = model.predict(h=12, X=X_future)                # with explanatory variables
```

```r
fc <- forecast(model, h=12, interval="prediction", level=c(0.8,0.95))
plot(fc)
```

The types of `interval`:

| `interval` | What it is | When |
|---|---|---|
| `"none"` | Point forecasts only | The default |
| `"prediction"` | `"approximate"` or `"simulated"`, whichever the model needs | The default choice for prediction intervals |
| `"approximate"` | Analytical, from the variance of the model | Fast; exact for the pure additive models |
| `"simulated"` | Quantiles of the simulated future paths (`nsim`) | Multiplicative and mixed models, cumulative forecasts |
| `"semiparametric"` | Variances of the in-sample multistep errors with the assumed distribution | The model is misspecified, the distribution holds |
| `"nonparametric"` | Quantile regressions of the multistep errors (Taylor & Bunn, 1999) | No trust in the model or the distribution |
| `"empirical"` | Empirical quantiles of the multistep errors | As above, long series |
| `"confidence"` | Interval of the point forecast, from the uncertainty of the parameters | The uncertainty of the line, not of the data |
| `"complete"` | Prediction interval with the uncertainty of the parameters | Short series; the widest one |

The other options:

- `level`: one or several confidence levels.
- `side`: `"both"`, `"upper"` or `"lower"`. A one-sided upper bound at the level
  0.95 is the 95% quantile, e.g. for a safety stock at the 95% cycle service
  level.
- `cumulative=True`: the forecast of the sum over the horizon, e.g. the demand
  over the lead time, with its interval.
- `point`: `"skeleton"` (default), `"mean"` or `"median"` of the forecast
  distribution, which differ for the multiplicative models.
- `nsim`: the number of the simulated paths.
- `occurrence`: the future probabilities of occurrence, for intermittent demand.

## The fitted model

| Task | R | Python |
|---|---|---|
| Printed model, parameters with standard errors | `print()`, `summary()` | `print(model)`, `model.summary()` |
| Diagnostic plots, states (`which=12`) | `plot(model, which=)` | `model.plot(which=)` |
| Fitted values, residuals, actuals | `fitted()`, `residuals()`, `actuals()` | `model.fitted`, `model.residuals`, `model.actuals` |
| States and smoothing parameters | `model$states`, `model$persistence` | `model.states`, `model.persistence_vector` |
| Information criteria, likelihood | `AICc()`, `BIC()`, `logLik()` | `model.aicc`, `model.bic`, `model.loglik` |
| Name of the model, orders, lags | `modelName()`, `orders()`, `lags()` | `model.model_name`, `model.orders`, `model.lags_used` |
| Holdout accuracy (needs `holdout`) | `model$accuracy` | `model.accuracy` |
| Standardised and studentised residuals | `rstandard()`, `rstudent()` | `model.rstandard()`, `model.rstudent()` |
| Outliers as dummy variables | `outlierdummy()` | `model.outlierdummy()` |
| Covariance matrix and intervals of the parameters | `vcov()`, `confint()` | `model.vcov()`, `model.confint()` |
| Bootstrap of the parameters | `coefbootstrap()` | `model.coefbootstrap()` |
| Fitted paths and forecasts under the parameter uncertainty | `reapply()`, `reforecast()` | `model.reapply()`, `model.reforecast()` |
| Multistep in-sample errors and their covariance | `rmultistep()`, `multicov()` | `model.rmultistep()`, `model.multicov()` |
| Data generated from the fitted model | `simulate()` | `model.simulate()` |
| Scale model | `sm()`, `implant()`, `extractScale()` | `model.sm()`, `model.scale_model = ...`, `model.extract_scale()` |
| Likelihood of each observation | `pointLik()` | `model.point_lik()` |

A workflow that covers most cases: fit with `holdout`, look at `summary()` and
`plot()`, check `accuracy`, refit on all the data, then `predict()` with
`interval="prediction"`.

## Common mistakes

- Looking for `ETS`: the function is `es()` and the class is `ES`.
- Passing `frequency=` or `period=`: use `lags`.
- Passing a fractional period to `ADAM` or `ES`: use `TBATS`.
- Adding an intercept column to `X`: the level of the model is the intercept.
- Forgetting the future values of the explanatory variables in `predict()`: the
  model then repeats their last values, with a warning.
- Expecting the same random numbers in R and Python: the generators differ, so
  compare the two on the same data, not on the same seed.

## References

- Documentation: https://openforecast.org/smooth-py/ (Python),
  https://github.com/openforecast-org/smooth/wiki (both languages).
- Svetunkov, I. (2023). *Forecasting and Analytics with the Augmented Dynamic
  Adaptive Model (ADAM).* Chapman and Hall/CRC. https://openforecast.org/adam/
