ES
==

Exponential smoothing (ETS) in the Single Source of Error state space form.

.. currentmodule:: smooth

.. autoclass:: ES
   :members: fit, predict

Overview
--------

``ES`` is the ETS model: :class:`ADAM` without ARIMA, with the Normal
distribution of the error term. It is the Python port of R's ``es()``. The class
is called ``ES``; the model that it fits is ETS.

``model`` is the code of three letters, the error, the trend and the seasonality:

- ``"N"``: none;
- ``"A"``: additive;
- ``"M"``: multiplicative;
- ``"Ad"``, ``"Md"``: the damped trend.

So ``"ANN"`` is the simple exponential smoothing, ``"AAN"`` Holt's method,
``"AAdN"`` the damped trend one and ``"AAA"`` the additive Holt-Winters.

.. code-block:: python

   import numpy as np
   from smooth import ES

   rng = np.random.default_rng(42)
   t = np.arange(120)
   y = 100 + 0.5 * t + 10 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 3, 120)

   # Simple exponential smoothing
   model = ES(model="ANN")
   model.fit(y)

   # Additive Holt-Winters on monthly data
   model = ES(model="AAA", lags=[1, 12])
   model.fit(y)
   print(model)

   fc = model.predict(h=12, interval="prediction", level=0.95)
   fc.mean
   fc.lower, fc.upper

Model selection
---------------

Letters in the code select the components by the information criterion ``ic``:

- ``"Z"``: any type;
- ``"X"``: none or additive;
- ``"Y"``: none or multiplicative;
- ``"C"``: the combination of the forecasts of the models, with the weights from
  the information criteria.

The default is ``model="ZXZ"``. A list of codes is the pool to select from.

.. code-block:: python

   # The best of all the ETS models
   model = ES(model="ZZZ", lags=[1, 12])
   model.fit(y)
   print(model.model_name)     # the selected model
   print(model.ICs)            # the criteria of the models tried

   # The selection from the pool
   model = ES(model=["ANN", "AAN", "AAdN", "AAA"], lags=[1, 12])
   model.fit(y)

   # The combination of the models
   model = ES(model="CCC", lags=[1, 12])
   model.fit(y)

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

   model = ES(model="ANA", lags=[24, 168])
   model.fit(y_hourly)
   fc = model.predict(h=48)

Explanatory variables
---------------------

ETSX takes ``X`` in ``fit()`` and its future values in ``predict()``.
``regressors`` is ``"use"`` (all the variables) or ``"select"`` (the selection by
the information criterion).

.. code-block:: python

   import pandas as pd

   X = pd.DataFrame(
       {"price": rng.normal(10, 1, 120), "promo": rng.integers(0, 2, 120)}
   )
   y_x = y - 3 * X["price"].values + 8 * X["promo"].values
   X_future = pd.DataFrame(
       {"price": rng.normal(10, 1, 12), "promo": rng.integers(0, 2, 12)}
   )

   model = ES(model="AAA", lags=[1, 12], regressors="select")
   model.fit(y_x, X)
   print(model.model_name)     # ETSX(AAA)
   fc = model.predict(h=12, X=X_future)

Fixed parameters
----------------

``persistence`` fixes the smoothing parameters and ``phi`` the damping one; the
ones not given are estimated:

.. code-block:: python

   model = ES(model="AAdN", persistence={"alpha": 0.3, "beta": 0.1}, phi=0.9)
   model.fit(y)

What ES does not have
---------------------

ARIMA and the distributions other than the Normal are in :class:`ADAM`, which
takes the same ``model``, ``lags``, ``persistence`` and ``phi``.

References
----------

Hyndman, R. J., Koehler, A. B., Ord, J. K., & Snyder, R. D. (2008). *Forecasting
with Exponential Smoothing: The State Space Approach.* Springer.

Svetunkov, I. (2023). *Forecasting and Analytics with the Augmented Dynamic
Adaptive Model (ADAM).* Chapman and Hall/CRC. https://openforecast.org/adam/

See Also
--------

- :class:`ADAM` — Base unified framework
- :class:`CES` — Complex Exponential Smoothing
- :class:`AutoADAM` — Automatic selection of ETS, ARIMA and the distribution
