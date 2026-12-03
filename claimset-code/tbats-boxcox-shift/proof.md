# Shift equivariance of linear state-space models, and the shifted Box-Cox transform in TBATS

## Setting

The pure additive single-source-of-error state space model of ADAM (Svetunkov, 2023) for data $z_1, \dots, z_T$:

$$\begin{aligned} z_t &= \mathbf{w}_t'\mathbf{v}_{t-\boldsymbol{l}} + \epsilon_t, \\ \mathbf{v}_t &= \mathbf{F}\mathbf{v}_{t-\boldsymbol{l}} + \mathbf{g}\epsilon_t, \end{aligned}$$

with $\mathbf{v}_t$ the states, $\boldsymbol{l}$ their lags, $\mathbf{v}_{t-\boldsymbol{l}}$ the vector whose $i$-th element is the
$i$-th state at $t - l_i$, $\mathbf{w}_t$ the measurement vector (constant except for explanatory variables),
$\mathbf{F}$ the transition matrix, $\mathbf{g}$ the persistence vector and $\epsilon_t$ the error of scale $\sigma$;
the parameters $\boldsymbol{\theta}$ set $\mathbf{w}_t$, $\mathbf{F}$, $\mathbf{g}$ and $\sigma$, and $\mathbf{v}_0$ are the
initial states. Given them, the filter computes $\hat{z}_t = \mathbf{w}_t'\mathbf{v}_{t-\boldsymbol{l}}$,
$e_t = z_t - \hat{z}_t$ and $\mathbf{v}_t = \mathbf{F}\mathbf{v}_{t-\boldsymbol{l}} + \mathbf{g}e_t$; the point forecasts
follow the same recursion with zero errors.

Conditions:

- (C1) there is a state direction $\mathbf{u}$ with $\mathbf{w}_t'\mathbf{u} = 1$ for every $t$ and $\mathbf{F}\mathbf{u} = \mathbf{u}$, for every $\boldsymbol{\theta}$;
- (C2) the initial states are equivariant: when the data move to $z_t + c$, the initial states the method gives move to $\mathbf{v}_0 + c \mathbf{u}$, for every $\theta$;
- (C3) the loss depends on the data only through the errors $e_t$ and terms that do not depend on $c$.

## Lemma 1 (the filter)

If the data move to $z_t + c$ and the initial states to $\mathbf{v}_0 + c\mathbf{u}$, then for every $t$ the
errors are $e_t$ and the states are $\mathbf{v}_t + c \mathbf{u}$.

Proof, by induction on $t$. At $t = 0$ the states are $\mathbf{v}_0 + c\mathbf{u}$. If the states at $t - 1$ are
$\mathbf{v}_{t-\boldsymbol{l}} + c\mathbf{u}$, the fitted value is $\mathbf{w}_t'\mathbf{v}_{t-\boldsymbol{l}} + c\,\mathbf{w}_t'\mathbf{u} =
\hat{z}_t + c$ by (C1), so the error is $(z_t + c) - (\hat{z}_t + c) = e_t$, and the states are
$\mathbf{F}\mathbf{v}_{t-\boldsymbol{l}} + c\,\mathbf{F}\mathbf{u} + \mathbf{g} e_t = \mathbf{v}_t + c\mathbf{u}$ by (C1).

Consequence: the fitted values move by $c$, and so do the $h$-step point forecasts, which follow the same
recursion with zero errors: $\hat{z}'_{T+h} = \hat{z}_{T+h} + c$.

## Lemma 2 (regression with an intercept)

The least-squares coefficients of a regression of $z_t + c$ on an intercept and regressors $\mathbf{x}_t$ are those
of $z_t$, with the intercept moved by $c$: with $\mathbf{X} = [\mathbf{1}, \mathbf{x}]$ of full column rank,
$(\mathbf{X}'\mathbf{X})^{-1}\mathbf{X}'(\mathbf{z} + c\mathbf{1}) = \hat{\boldsymbol\beta} + c(\mathbf{X}'\mathbf{X})^{-1}\mathbf{X}'\mathbf{X}\mathbf{e}_1 = \hat{\boldsymbol\beta} + c\,\mathbf{e}_1$.
Initial states built as the regression's coefficients (the intercept on the direction $\mathbf{u}$) plus estimated
deviations therefore satisfy (C2).

## Lemma 3 (backcasting)

Backcasting runs the same recursions, with $\mathbf{F}$, over the data in reverse order, from states given by the
forward pass, and returns the states it ends in as initial states; passes may alternate. Between passes smooth turns
the states with zero errors and flips the sign of the trend, a diagonal matrix $\mathbf{S}$ with
$\mathbf{S}\mathbf{u} = \mathbf{u}$ for the level. Each pass is the filter of Lemma 1 on reordered data, and each
turn and flip keeps a move by $c\mathbf{u}$, so if a pass starts from states moved by $c\mathbf{u}$, it ends in
states moved by $c\mathbf{u}$. Starting from initial states that satisfy (C2) (Lemma 2), every pass, and so the
returned initial states, satisfy (C2).

## Theorem (H5)

Under (C1)-(C3), fitting the model to $z_t + c$ gives the same errors, scale, loss, parameter estimates and
selected structure as fitting it to $z_t$, and fitted values and point forecasts moved by exactly $c$. Fitting is
minimising the loss: the estimates are its minimiser (the parameters and any deviations of the initial states; the
initial states themselves move by $c\mathbf{u}$). An optimiser that stops at a point other than the minimiser is
outside the statement.

Proof. For every $\theta$, the initial states move by $c\mathbf{u}$ (C2), so by Lemma 1 the errors are the same.
The scale is a function of the errors, and the loss depends on the data only through the errors and terms free of
$c$ (C3): the loss is the same function of $\theta$. Penalties of the bounds depend on $\theta$ only. The
minimiser, the minimum and every information criterion are therefore the same, and so is any structure selected by
them. With the same estimates, Lemma 1 gives the fitted values and forecasts moved by $c$. Quantiles of the forecast
distribution of $z$ move by $c$ as well, the error distribution being unchanged.

An initialisation that estimates the initial states by minimising the loss over them (smooth's `gradient`, a profile
of the loss over the initial cells) also satisfies the conclusion: the loss of $z_t + c$ at initial states
$\mathbf{v}_0 + c\mathbf{u}$ is the loss of $z_t$ at $\mathbf{v}_0$ (Lemma 1), so its minimiser moves by $c\mathbf{u}$.
In smooth, that minimisation is an iterative solve (iteratively reweighted least squares for the MAE and HAM losses and
the Laplace and S likelihoods) whose result depends on the last bits of the data, so the loss it gives at fixed
parameters agrees between $z_t$ and $z_t + c$ only up to that sensitivity; the Corollary below leaves `gradient` out.
Initial states or parameters provided by the user, and losses written by the user that see the data level, are
outside (C2) and (C3).

## Corollary (H19): the shifted Box-Cox transform in an ADAM model

Let an ADAM single-source-of-error model meet (C1)-(C3) for the data it is fitted to, namely a pure additive ETS model
(additive error, trend and seasonality), alone or with ARMA, an ARIMA with differencing, or a regression with an
intercept (in ADAM or greybox's ALM), with a location-family error distribution or a built-in loss of the errors; let
$y_t > 0$, $z_t$ be their Box-Cox transform and $\tilde{z}_t = z_t + \lambda$ the shifted one. Then for every
$\lambda \in [0, 1]$, fixed or estimated, the loss of the model fitted to $\tilde{z}_t$, at initial states moved by
$\lambda\mathbf{u}$, is the loss of the model fitted to $z_t$ at the same parameters. So at the minimum the other
parameter estimates, $\lambda$ included, and the errors are the same, and the transformed fitted values and point
forecasts move by $\lambda$; in the space of the data they are the same except at $\lambda = 1$, where the inverse
of the Box-Cox transform floors at zero. What the optimiser returns can still differ, its starting values and initial
steps depending on the data.

Proof. The Jacobian of the shifted transform, $\partial \tilde{z}_t / \partial y_t = y_t^{\lambda - 1}$, is that of
the Box-Cox transform, so the likelihoods of $y_t$ differ only through the errors. For each $\lambda$, the data
$\tilde{z}_t$ are $z_t$ moved by $c = \lambda$, so by Lemma 1 the errors of $\tilde{z}_t$ at initial states
$\mathbf{v}_0 + \lambda\mathbf{u}$ are those of $z_t$ at $\mathbf{v}_0$, the other parameters being the same, and by
(C3) so is the loss. The initial states the models above use (backcast, or a regression with an intercept plus
deviations, or optimised without data-dependent bounds) move by $\lambda\mathbf{u}$ (Lemmas 2 and 3), so the loss is
the same function of the other parameters for every $\lambda$, hence of all of them, $\lambda$ included, and their
joint minimiser is the same. At the minimiser the transformed fitted values and forecasts are $\hat{z} + \lambda$, and
$\lambda((\hat{z} + \lambda) - \lambda) + 1 = \lambda\hat{z} + 1$, so for $0 < \lambda < 1$ the two inverses agree,
floor included; at $\lambda = 0$ both are $\exp(\hat{z})$; at $\lambda = 1$ the shifted inverse is $\hat{z} + 1$ and
the Box-Cox inverse $\max(\hat{z} + 1, 0)$, equal where $\hat{z} \ge -1$.

ARMA with a constant is left out: the constant's bound depends on the data, and under backcasting with an MA part the
backward pass starts from the data mean, so the losses agree only up to a term that decays with the sample size.

## Corollary (H18): smooth's TBATS with the shifted Box-Cox transform

In smooth's TBATS, the level enters the measurement vector with weight 1 ($w_1 = 1$), and the level's column of
$\mathbf{F}$ is $\mathbf{e}_1$: the trend (with damping $\phi$), the trigonometric states, the ARMA states and the
regressors load on their own columns only. So (C1) holds with $\mathbf{u} = \mathbf{e}_1$. Its initial states are
found by backcasting (`backcasting`, `complete`), are the coefficients of a global regression with an intercept on the
transformed data (the intercept giving the level) plus estimated deviations (`optimal`, `two-stage`), so (C2)
holds by Lemmas 2 and 3. The `gradient` initialisation is left out, by the remark above. Its loss is the negative
log-likelihood of the errors, a location family with a scale, plus the Jacobian term
$(\lambda - 1)\sum_t \log y_t$, which depends on the data $y_t$ only, or one of its built-in losses of the errors
(MSE, MAE, HAM and the multistep losses), so (C3) holds; so do its selections of the harmonics, the ARMA orders and
the outliers, made on the global regression or on the errors.

The parameters TBATS optimises are the smoothing and damping parameters, the ARMA coefficients, $\lambda$, the shape
of the error distribution and, under `optimal` and `two-stage`, the deviations of the initial states from its global
regression; the initial states themselves are the backcast states or the regression's coefficients plus the
deviations, so the initial level moves by $\lambda$ and the deviations do not.

The shifted Box-Cox transform is $\tilde{z}_t = z_t + \lambda$, with $z_t$ the Box-Cox transform, so for each
$\lambda$ it is the data of the Theorem with $c = \lambda$, the argument holding pointwise in $\lambda$: for every
fixed $\lambda$ the loss is the same function of the other parameters, so the loss is the same function of all the
parameters, $\lambda$ included, and with $\lambda$ estimated the minimiser is the same, and so are the selected
harmonics, ARMA orders and outliers and the errors at the minimum. What an optimiser returns can still differ, through
its sensitivity to the last bits of the data. The fitted values and forecasts of $\tilde{z}$ are those of $z$ plus
$\lambda$, and the inverse of the shifted transform, $y = \max(\lambda(\tilde{z} - \lambda) + 1, 0)^{1/\lambda}$ for
$0 < \lambda < 1$, $y = \tilde{z}$ for $\lambda = 1$ and $\exp(\tilde{z})$ for $\lambda = 0$, maps them to the
Box-Cox inverse of $z$: identically for $0 \le \lambda < 1$, floor included, and for $\lambda = 1$ wherever
$z + 1 \ge 0$, that is, wherever the inverse of the Box-Cox transform, $\max(z + 1, 0)$, does not floor at zero.

## Counterexamples (H7)

Without a direction satisfying (C1), the errors can change.

- Regression without an intercept, $z_t = \beta x_t + \epsilon_t$: least squares on $z_t + c$ gives
  $\hat\beta + c\,\frac{\sum x_t}{\sum x_t^2}$, and the errors move by $c\left(1 - x_t \frac{\sum x_t}{\sum x_t^2}\right)$,
  which is not zero unless every $x_t$ is equal.
- ARMA(1,1) without a constant, $z_t = \phi z_{t-1} + \epsilon_t + \theta \epsilon_{t-1}$: at any $(\phi, \theta)$
  with $\phi \neq 1$, taking the observation before the sample as given and the error before it as zero, the first
  error moves by $c(1 - \phi)$; in the state-space form with free initial states, the change of the errors tends to
  $\frac{c(1 - \phi)}{1 + \theta}$ and no move of the initial states removes it; and on a fixed series the minimised
  conditional sum of squares differs between $z_t$ and $z_t + c$.
