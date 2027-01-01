ADAM
====

Augmented Dynamic Adaptive Model: ETS, ARIMA and regression in one model.

.. currentmodule:: smooth

.. autoclass:: ADAM
   :members: fit, predict

Overview
--------

``ADAM`` is the main model of the package (Svetunkov, 2023). It is a Single Source
of Error state space model, which unites:

- **ETS**: the exponential smoothing with the error, the trend and the seasonality
  of the additive or multiplicative type;
- **ARIMA**: with several seasonal lags;
- **regression**: the explanatory variables with fixed or time-varying
  coefficients;
- **several seasonalities**, e.g. the daily and the weekly one of hourly data;
- **a set of distributions** of the error term (Normal, Laplace, S, Generalised
  Normal, Log-Normal, Gamma, Inverse Gaussian);
- **an occurrence model** for intermittent demand;
- **a scale model** for a time-varying variance (see :doc:`sm`).

The other classes of the package are ``ADAM`` with some of its parameters fixed:
:class:`ES` is the pure ETS, :class:`MSARIMA` the pure ARIMA, :class:`SMA` the
simple moving average. :class:`AutoADAM` selects the distribution and the ARIMA
orders on top of the ETS model. ``ADAM`` is the Python port of R's ``adam()``,
which gives the same results.

ETS
---

``model`` is the ETS code of three letters, the error, the trend and the
seasonality: ``"N"`` (none), ``"A"`` (additive), ``"M"`` (multiplicative), and
``"Ad"`` or ``"Md"`` for the damped trend. ``lags`` holds the seasonal periods.

.. code-block:: python

   import numpy as np
   from smooth import ADAM

   rng = np.random.default_rng(42)
   t = np.arange(120)
   y = 100 + 0.5 * t + 10 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 3, 120)

   # ETS(A,A,A) on monthly data
   model = ADAM(model="AAA", lags=[1, 12])
   model.fit(y)
   print(model)                # the summary of the model
   print(model.model_name)     # ETS(AAA)

   fc = model.predict(h=12)
   fc.mean

The letters ``"Z"`` (any type), ``"X"`` (none or additive) and ``"Y"`` (none or
multiplicative) select the component by the information criterion ``ic``. The
default is ``model="ZXZ"``:

.. code-block:: python

   model = ADAM(model="ZXZ", lags=[1, 12])
   model.fit(y)
   print(model.model_name)     # the selected model
   print(model.aicc)

ARIMA
-----

The orders are given either by ``ar_order``, ``i_order`` and ``ma_order``, or by
the dict ``orders``, with a value per lag. ``model="NNN"`` switches the ETS off:

.. code-block:: python

   # SARIMA(0,1,1)(0,1,1)[12]
   model = ADAM(
       model="NNN",
       lags=[1, 12],
       orders={"ar": [0, 0], "i": [1, 1], "ma": [1, 1]},
   )
   model.fit(y)

   # ETS(A,N,N) with AR(1) and the seasonal MA(1)
   model = ADAM(model="ANN", lags=[1, 12], ar_order=[1, 0], ma_order=[0, 1])
   model.fit(y)

   # The orders selected up to the given ones
   model = ADAM(
       model="NNN",
       lags=[1, 12],
       orders={"ar": [2, 1], "i": [1, 1], "ma": [2, 1], "select": True},
   )
   model.fit(y)

See :doc:`msarima` for the pure ARIMA and :doc:`autoadam` for the precedence of
the order arguments.

Explanatory variables
---------------------

``X`` of ``fit()`` is a NumPy array or a pandas DataFrame (the names of its
columns become the names of the variables), and ``X`` of ``predict()`` holds
their future values. ``regressors`` defines what to do with them:

- ``"use"``: all the variables, with fixed coefficients;
- ``"select"``: the selection of the variables by the information criterion;
- ``"adapt"``: time-varying coefficients.

.. code-block:: python

   import pandas as pd

   X = pd.DataFrame(
       {"price": rng.normal(10, 1, 120), "promo": rng.integers(0, 2, 120)}
   )
   y_x = y - 3 * X["price"].values + 8 * X["promo"].values
   X_future = pd.DataFrame(
       {"price": rng.normal(10, 1, 12), "promo": rng.integers(0, 2, 12)}
   )

   model = ADAM(model="AAA", lags=[1, 12], regressors="use")
   model.fit(y_x, X)
   fc = model.predict(h=12, X=X_future)

Several seasonalities
---------------------

``lags`` takes several seasonal periods, and the model has a seasonal component
for each of them:

.. code-block:: python

   # Eight weeks of hourly data with the daily and the weekly seasonality
   hours = np.arange(24 * 7 * 8)
   y_hourly = (
       1000
       + 100 * np.sin(2 * np.pi * hours / 24)
       + 50 * np.sin(2 * np.pi * hours / 168)
       + rng.normal(0, 10, len(hours))
   )

   model = ADAM(model="ANA", lags=[24, 168])
   model.fit(y_hourly)
   fc = model.predict(h=48)

The periods of ``ADAM`` are integers. For the fractional ones (e.g. 365.25) and
for the long ones see :doc:`tbats`.

Distributions and losses
------------------------

``distribution`` is one of ``"dnorm"``, ``"dlaplace"``, ``"ds"``, ``"dgnorm"``,
``"dlnorm"``, ``"dgamma"`` and ``"dinvgauss"``. By default it is the Normal for
the additive error and the Gamma for the multiplicative one. ``loss`` is the
likelihood by default, and can be ``"MSE"``, ``"MAE"``, ``"HAM"``, one of the
multistep losses (``"MSEh"``, ``"TMSE"``, ``"GTMSE"``, ``"MSCE"``, ``"GPL"``),
``"LASSO"`` or ``"RIDGE"``.

.. code-block:: python

   model = ADAM(model="MAM", lags=[1, 12], distribution="dgamma")
   model.fit(y)

   model = ADAM(model="AAN", loss="MAE")
   model.fit(y)

Intermittent demand
-------------------

``occurrence`` adds the model of the probability of a non-zero demand, so that the
ETS or ARIMA part describes the demand sizes: ``"fixed"``, ``"odds-ratio"``,
``"inverse-odds-ratio"``, ``"direct"``, ``"general"``, or ``"auto"`` for the
selection among them. See :doc:`om` for the occurrence models on their own.

.. code-block:: python

   y_intermittent = rng.poisson(0.4, 120) * rng.gamma(5, 2, 120)

   model = ADAM(model="MNN", occurrence="auto")
   model.fit(y_intermittent)
   print(model.model_name)     # e.g. iETS(MNN)[F]

Forecasts and intervals
-----------------------

``predict()`` returns a ``ForecastResult`` with the point forecasts in ``mean``
and, if ``interval`` is not ``"none"``, the bounds in ``lower`` and ``upper``,
with a column per quantile:

.. code-block:: python

   model = ADAM(model="AAA", lags=[1, 12]).fit(y)

   fc = model.predict(h=12, interval="prediction", level=[0.8, 0.95])
   fc.mean             # pandas Series
   fc.lower            # columns 0.1 and 0.025
   fc.upper            # columns 0.9 and 0.975
   fc.to_dataframe()   # all of them in one DataFrame

``interval`` can also be ``"simulated"``, ``"approximate"``,
``"semiparametric"``, ``"nonparametric"``, ``"empirical"``, ``"confidence"`` or
``"complete"``. ``side`` gives the one-sided intervals, and ``cumulative=True``
the forecast of the sum over the horizon (e.g. the demand over the lead time).

With ``holdout=True`` the last ``h`` observations are left out of the estimation,
and the error measures of the forecast for them are in ``accuracy``:

.. code-block:: python

   model = ADAM(model="AAA", lags=[1, 12], h=12, holdout=True).fit(y)
   model.holdout_data
   model.accuracy      # dict: ME, MAE, MSE, MASE, RMSSE, ...

The fitted model
----------------

.. code-block:: python

   model.fitted                # the fitted values
   model.residuals             # the residuals
   model.states                # the states: level, trend, seasonal, ...
   model.persistence_vector    # the smoothing parameters
   model.loglik, model.aicc    # the likelihood and the information criteria
   model.sigma                 # the scale of the error term
   model.summary()             # the parameters with their standard errors
   model.plot()                # the diagnostic plots

   model.rstandard()           # the standardised residuals
   model.outlierdummy()        # the dummy variables of the outliers

The full list of the attributes and the methods is in the reference of the class:
:class:`ADAM`.

References
----------

Svetunkov, I. (2023). *Forecasting and Analytics with the Augmented Dynamic
Adaptive Model (ADAM).* Chapman and Hall/CRC. https://openforecast.org/adam/

See Also
--------

- :class:`AutoADAM` — The selection of the distribution and the ARIMA orders
- :class:`ES` — Exponential smoothing
- :class:`MSARIMA` — Multiple seasonal ARIMA
- :doc:`sm` — Scale model
- :doc:`simulate` — Simulation functions
