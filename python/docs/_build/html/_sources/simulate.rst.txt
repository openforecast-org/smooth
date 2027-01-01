Simulation functions
====================

Generators of data from the state space models.

.. currentmodule:: smooth

The ``sim_*`` functions generate one or several series from a model with the given
or randomly drawn parameters, and return a :class:`SimulateResult`. They are the
Python ports of R's ``sim.es()``, ``sim.ssarima()``, ``sim.ces()``, ``sim.gum()``,
``sim.sma()`` and ``sim.oes()``, and take the same arguments. They are the only
functions of the package with the ``frequency`` argument: there are no data to take
the seasonal period from.

.. autosummary::
   :toctree: _autosummary

   sim_es
   sim_ssarima
   sim_ces
   sim_gum
   sim_sma
   sim_oes

.. code-block:: python

   from smooth import sim_es, sim_ssarima, sim_oes

   # ETS(A,A,N) with the given smoothing parameters and initial states
   sim = sim_es(
       "AAN", obs=120, persistence=[0.3, 0.1], initial=[100, 1], seed=41
   )
   y = sim.data             # pandas Series
   sim.states               # the states of the model
   sim.persistence          # the smoothing parameters

   # Seasonal ETS(M,N,M), ten series at once
   sim = sim_es("MNM", obs=120, nsim=10, frequency=12, seed=41)
   sim.data                 # pandas DataFrame, a column per series

   # SARIMA(0,1,1)(0,1,1)[12]
   sim = sim_ssarima(
       orders={"ar": [0, 0], "i": [1, 1], "ma": [1, 1]},
       lags=[1, 12], obs=120, seed=41,
   )

   # Intermittent demand: the probability of occurrence of 0.3
   sim = sim_es("MNN", obs=120, probability=0.3, randomizer="rlnorm", seed=41)

   # Occurrence: the ETS model of the probability
   sim = sim_oes("MNN", obs=120, occurrence="odds-ratio", seed=41)

The random numbers of Python and R differ, so the same seed gives different series
in the two languages.

SimulateResult
--------------

.. autoclass:: SimulateResult

Simulation from a fitted model
------------------------------

The fitted models have the method ``simulate()``, which generates the data from
the estimated model, as R's ``simulate()``:

.. code-block:: python

   from smooth import ADAM

   model = ADAM(model="AAN").fit(y)
   sim = model.simulate(nsim=10, seed=41)
   sim.data

See Also
--------

- :class:`ADAM` — Base unified framework
- :doc:`om` — Occurrence models for intermittent demand
- :doc:`ces` — Complex Exponential Smoothing
