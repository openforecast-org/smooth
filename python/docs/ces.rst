CES and AutoCES
===============

Complex Exponential Smoothing with a fixed or automatically selected seasonality.

.. currentmodule:: smooth

CES
---

.. autoclass:: CES
   :members: fit, predict

``CES`` implements the Complex Exponential Smoothing of Svetunkov, Kourentzes and
Ord (2022) in the Single Source of Error state space form. Its complex-valued
smoothing parameter captures the level of the series and its "potential" (the
rate of change), so the model covers stationary and trended series without a
selection of the trend. It is the Python port of R's ``ces()``.

``seasonality`` sets one of the four types:

- ``"none"``: non-seasonal CES;
- ``"simple"``: the lagged CES, with the level and the potential taken at the
  seasonal lag;
- ``"partial"``: the non-seasonal CES with an additive seasonal component, and a
  real-valued smoothing parameter ``b``;
- ``"full"``: the non-seasonal and the lagged CES together, with a complex-valued
  ``b``.

.. code-block:: python

   import numpy as np
   from smooth import CES

   y = np.array([
       112, 118, 132, 129, 121, 135, 148, 148, 136, 119, 104, 118,
       115, 126, 141, 135, 125, 149, 170, 170, 158, 133, 114, 140,
       145, 150, 178, 163, 172, 178, 199, 199, 184, 162, 146, 166,
   ], dtype=float)

   # Non-seasonal CES
   model = CES()
   model.fit(y)
   print(model)

   # Seasonal CES with the holdout of 6 observations
   model = CES(seasonality="partial", lags=[1, 12], h=6, holdout=True)
   model.fit(y)
   print(model.model_name)      # CES(partial)
   print(model.a_, model.b_)    # the smoothing parameters

   fc = model.predict(h=6, interval="prediction", level=0.95)
   fc.mean
   fc.lower, fc.upper

   # With explanatory variables
   model = CES(seasonality="partial", lags=[1, 12], regressors="select")
   model.fit(y, X)
   fc = model.predict(h=6, X=X_future)

AutoCES
-------

.. autoclass:: AutoCES
   :members: fit

``AutoCES`` fits the CES of each seasonality type of the pool (all four by
default) and selects the one with the lowest information criterion. ``fit()``
returns the selected :class:`CES`, with the criteria of all the candidates in
``ICs``. It is the Python port of R's ``auto.ces()``.

.. code-block:: python

   from smooth import AutoCES

   best = AutoCES(lags=[1, 12], h=6, holdout=True, ic="AICc").fit(y)
   print(best.model_name)
   print(best.ICs)

   # A pool of the seasonality types
   best = AutoCES(seasonality=["none", "partial"], lags=[1, 12]).fit(y)
   fc = best.predict(h=12)

See Also
--------

- :class:`ES` — Exponential smoothing (ETS)
- :class:`ADAM` — Base unified framework
- :doc:`simulate` — ``sim_ces`` generates data from CES
