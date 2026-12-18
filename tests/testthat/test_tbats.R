context("Tests for tbats()")

orders0 <- list(ar=0, ma=0, select=FALSE)

# De Livera's rotation form with ADAM's ARMA(1,1), from the states at t=0
rotationForm <- function(eps, frequency, gammas, level, trend, phi, alpha, beta, s, sStar,
                         arPhi=0, maTheta=0, arma=0){
    y <- numeric(length(eps));
    for(t in seq_along(eps)){
        y[t] <- level + phi*trend + sum(s) + arma + eps[t];
        sNew <- cos(frequency)*s + sin(frequency)*sStar + gammas[,1]*eps[t];
        sStar <- -sin(frequency)*s + cos(frequency)*sStar + gammas[,2]*eps[t];
        s <- sNew;
        level <- level + phi*trend + alpha*eps[t];
        trend <- phi*trend + beta*eps[t];
        arma <- arPhi*arma + (arPhi+maTheta)*eps[t];
    }
    return(y);
}

test_that("the errors are those of De Livera's rotation form at the same parameters", {
    set.seed(11);
    tt <- 1:300;
    y <- ts(200 + 0.2*tt + 5*sin(2*pi*tt/7) + 3*cos(2*pi*tt/30.4375) + cumsum(rnorm(300, 0, 0.5)) +
                rnorm(300), frequency=7);
    fit <- tbats(y, lags=c(1, 7, 30.4375), harmonics=c(2, 1), trend="additive", lambda=1,
                 orders=list(ar=1, ma=1, select=FALSE), initial="optimal");
    B <- fit$B;
    seasonal <- fit$initial$seasonal;
    frequency <- 2*pi*seasonal$j/seasonal$period;
    gammas <- cbind(B[paste0("gamma1[", round(seasonal$period, 4), "]")],
                    B[paste0("gamma2[", round(seasonal$period, 4), "]")]);
    # The harmonic contributes s(t) = a sin(lambda t) + b cos(lambda t) to y_t at t=1,
    # so the rotation state before y_1 is s(1) and its pair s*(1)
    s1 <- seasonal$sin*sin(frequency) + seasonal$cos*cos(frequency);
    sStar1 <- seasonal$sin*cos(frequency) - seasonal$cos*sin(frequency);
    e <- as.numeric(residuals(fit));
    yRotation <- rotationForm(e, frequency, gammas, fit$initial$level, fit$initial$trend, 1,
                              B[["alpha"]], B[["beta"]], s1, sStar1,
                              B[["phi1[1]"]], B[["theta1[1]"]], fit$initial$arma);
    # lambda=1 is the identity
    expect_lt(max(abs(yRotation - as.numeric(y))), 1e-8);
});

test_that("backcasting reproduces a noise-free series with a fractional period", {
    tt <- 1:200;
    y <- ts(100 + 0.5*tt + 10*sin(2*pi*tt/7.3) + 4*cos(2*pi*tt/7.3) + 2*sin(4*pi*tt/7.3));
    fit <- tbats(y, lags=c(1, 7.3), harmonics=2, trend="additive", lambda=1, orders=orders0,
                 distribution="dnorm", B=c(alpha=0.1, beta=0.01, `gamma1[7.3]`=0.01, `gamma2[7.3]`=0.01), maxeval=1);
    expect_lt(max(abs(residuals(fit))), 1e-8);
});

test_that("lambda=0 is the model of the logarithms", {
    y <- AirPassengers;
    fitLog <- tbats(y, harmonics=5, trend="additive", lambda=0, orders=orders0, distribution="dnorm");
    fitLevel <- tbats(log(y), harmonics=5, trend="additive", lambda=1, orders=orders0,
                      distribution="dnorm", B=fitLog$B, maxeval=1);
    expect_equal(as.numeric(logLik(fitLog)), as.numeric(logLik(fitLevel)) - sum(log(y)), tolerance=1e-8);
});

test_that("lambda is estimated in [0, 1] and falls back to 1 when it cannot be", {
    fit <- tbats(AirPassengers, harmonics=5, trend="additive", orders=orders0);
    expect_true(fit$lambda>=0 && fit$lambda<=1);
    expect_true(any(names(fit$B)=="lambda"));
    expect_warning(fitNegative <- tbats(AirPassengers-200, harmonics=5, trend="additive", orders=orders0),
                   "non-negative data");
    expect_equal(fitNegative$lambda, 1);
    expect_warning(fitMSE <- tbats(AirPassengers, harmonics=5, trend="additive", orders=orders0, loss="MSE"),
                   "likelihood");
    expect_equal(fitMSE$lambda, 1);
});

# Issue #447: lambda=1 is the identity, so the fit, the forecasts and the likelihood follow
# negative data; with zeros, lambda<1 needs a loss other than the likelihood and lambda>0
test_that("negative data are modelled as they are, and zeros need lambda=1 with the likelihood", {
    y <- 300-AirPassengers;
    fit <- suppressWarnings(tbats(y, harmonics=5, trend="additive", orders=orders0, h=12));
    expect_true(min(fitted(fit))<0);
    expect_true(min(fit$forecast)<0);
    expect_true(is.finite(logLik(fit)));
    expect_equal(sum(pointLik(fit)), as.numeric(logLik(fit)));
    expect_true(is.finite(logLik(sm(fit, harmonics=1, trend="none", orders=orders0))));

    yZero <- AirPassengers;
    yZero[c(10, 50)] <- 0;
    expect_warning(fitLik <- tbats(yZero, harmonics=5, trend="additive", orders=orders0, lambda=0.5),
                   "occurrence");
    expect_equal(fitLik$lambda, 1);
    expect_warning(fitLog <- tbats(yZero, harmonics=5, trend="additive", orders=orders0, lambda=0, loss="MAE"),
                   "lambda=0 needs positive data");
    expect_equal(fitLog$lambda, 1);
    # No likelihood: the Jacobian is infinite at the zeros
    fitMSE <- suppressWarnings(tbats(yZero, harmonics=5, trend="additive", orders=orders0, lambda=0.5,
                                     loss="MSE"));
    expect_equal(fitMSE$lambda, 0.5);
    expect_true(is.na(logLik(fitMSE)));
    expect_true(all(is.na(fitMSE$ICs)));
    expect_equal(which(is.na(pointLik(fitMSE))), c(10, 50));
    expect_true(all(is.finite(forecast(fitMSE, h=12, interval="prediction")$upper)));
});

test_that("all the distributions are fitted and the dgnorm shape is estimated", {
    for(distribution in c("dnorm","dlaplace","ds","dgnorm")){
        fit <- tbats(AirPassengers, harmonics=5, trend="additive", orders=orders0,
                     distribution=distribution);
        expect_true(is.finite(logLik(fit)));
    }
    expect_true(any(names(fit$B)=="shape"));
    fitShape <- tbats(AirPassengers, harmonics=5, trend="additive", orders=orders0,
                      distribution="dgnorm", shape=1.5);
    expect_false(any(names(fitShape$B)=="shape"));
    # "auto" refits the named distribution closest to the shape, at least as well as from its start
    shapes <- c(ds=0.5, dlaplace=1, dnorm=2);
    fitAuto <- tbats(AirPassengers, harmonics=5, trend="additive", orders=orders0, shape=0.9);
    expect_equal(fitAuto$distribution, "dlaplace");
    fitAuto <- tbats(AirPassengers, harmonics=5, trend="additive", orders=orders0);
    expect_equal(fitAuto$distribution, names(shapes)[which.min(abs(log(fit$other$shape/shapes)))]);
    fitNamed <- tbats(AirPassengers, harmonics=5, trend="additive", orders=orders0,
                      distribution=fitAuto$distribution);
    expect_gte(as.numeric(logLik(fitAuto)), as.numeric(logLik(fitNamed)) - 1e-8);
    expect_equal(fitAuto$ICs[[fitAuto$distribution]], as.numeric(AICc(fitAuto)));
    expect_equal(tbats(AirPassengers, harmonics=5, trend="additive", orders=orders0, loss="MAE")$distribution,
                 "dlaplace");
});

test_that("the usual bounds keep the response to an error in [0, 1] over the cycle", {
    fit <- tbats(AirPassengers, harmonics=5, trend="additive", orders=orders0, bounds="usual");
    seasonal <- fit$initial$seasonal;
    frequency <- 2*pi*seasonal$j/seasonal$period;
    horizons <- 0:11;
    response <- fit$B[["alpha"]] + cos(outer(horizons, frequency)) %*% rep(fit$B[["gamma1[12]"]], 5) +
        sin(outer(horizons, frequency)) %*% rep(fit$B[["gamma2[12]"]], 5);
    expect_true(all(response>=0 & response<=1));
    expect_true(fit$B[["beta"]]<=fit$B[["alpha"]]);
});

test_that("coinciding harmonics are dropped and the ARMA lags are truncated and merged", {
    harmonics <- tbats_harmonics(c(24, 168), c(2, 8));
    expect_equal(nrow(harmonics), 2 + 7);
    expect_false(any(harmonics$period==168 & harmonics$j==7));
    armaSpec <- tbats_armaSpec(list(ar=c(1, 1, 2), ma=0), c(1, 7, 7.02));
    expect_equal(armaSpec$lags, c(1, 7));
    expect_equal(armaSpec$arOrders, c(1, 2));
});

test_that("a refit with model= reproduces the fit", {
    fit <- tbats(AirPassengers, harmonics=5, trend="damped", orders=list(ar=1, ma=1, select=FALSE),
                 distribution="dgnorm");
    refit <- tbats(AirPassengers, model=fit);
    expect_equal(as.numeric(logLik(refit)), as.numeric(logLik(fit)), tolerance=1e-10);
    expect_equal(as.numeric(fitted(refit)), as.numeric(fitted(fit)), tolerance=1e-10);
});

test_that("the admissible bounds (the default) keep the discount matrix stable", {
    for(initial in c("backcasting","optimal","two-stage")){
        fit <- tbats(AirPassengers, harmonics=5, trend="damped", orders=list(ar=1, ma=1, select=FALSE),
                     initial=initial);
        struct <- list(nETS=2, nHarmonics=5, harmonicRows=2+2*(1:5)-1);
        eigenValues <- tbats_eigens(fit$transition, matrix(fit$persistence), fit$measurement[1,], struct);
        expect_lte(max(eigenValues), 1+1e-10);
    }
});

test_that("two-stage starts from the backcasted fit and cannot end below it", {
    for(y in list(AirPassengers, BJsales)){
        fitBackcast <- tbats(y, trend="damped", orders=list(ar=1, ma=1, select=FALSE), initial="complete",
                             distribution="dnorm");
        fitTwoStage <- tbats(y, trend="damped", orders=list(ar=1, ma=1, select=FALSE), initial="two-stage",
                             distribution="dnorm");
        expect_gte(as.numeric(logLik(fitTwoStage)), as.numeric(logLik(fitBackcast)) - 1e-8);
    }
});

test_that("the forecasts are those of adam in the Box-Cox space transformed back", {
    fit <- tbats(AirPassengers, harmonics=5, trend="damped", orders=list(ar=1, ma=0, select=FALSE),
                 h=12, holdout=TRUE);
    expect_equal(as.numeric(forecast(fit, h=12)$mean), as.numeric(fit$forecast), tolerance=1e-8);
    for(interval in c("prediction","simulated")){
        set.seed(41);
        forecastBC <- forecast(tbats_boxCoxObject(fit), h=12, interval=interval);
        set.seed(41);
        forecastTBATS <- forecast(fit, h=12, interval=interval);
        expect_equal(as.numeric(forecastTBATS$lower),
                     tbats_boxCoxInverse(forecastBC$lower, fit$lambda), tolerance=1e-8);
        expect_true(all(forecastTBATS$lower<forecastTBATS$mean & forecastTBATS$mean<forecastTBATS$upper));
    }
    # The cumulative forecasts come from the paths in the space of the data
    expect_equal(as.numeric(forecast(fit, h=12, cumulative=TRUE)$mean), sum(fit$forecast),
                 tolerance=1e-8);
    set.seed(41);
    cumulative <- forecast(fit, h=12, cumulative=TRUE, interval="prediction", point="mean");
    expect_true(cumulative$lower<cumulative$mean && cumulative$mean<cumulative$upper);
    expect_equal(as.numeric(cumulative$mean), sum(forecast(fit, h=12, point="mean")$mean),
                 tolerance=1e-2);
    predicted <- predict(fit, interval="prediction");
    expect_true(all(predicted$lower<predicted$upper));
});

test_that("the point likelihoods sum to the log-likelihood with the Jacobian", {
    fit <- tbats(AirPassengers, harmonics=5, trend="additive", orders=orders0);
    expect_equal(sum(pointLik(fit)), as.numeric(logLik(fit)), tolerance=1e-8);
});

test_that("reapply refits the model and reforecast produces the intervals", {
    fit <- tbats(AirPassengers, harmonics=5, trend="damped", orders=list(ar=1, ma=0, select=FALSE));
    # The tiny covariance returns the fitted values
    refitted <- reapply(fit, nsim=5, heuristics=1e-12);
    expect_lt(max(abs(refitted$refitted - as.numeric(fitted(fit)))), 1e-2);
    set.seed(41);
    refitted <- reapply(fit, nsim=20);
    expect_true(all(refitted$lambda>=0 & refitted$lambda<=1));
    for(interval in c("confidence","complete")){
        set.seed(41);
        forecasted <- forecast(fit, h=12, interval=interval, nsim=20);
        expect_true(all(forecasted$lower<=forecasted$upper));
    }
    expect_true(all(is.finite(vcov(fit))));
    expect_equal(nrow(confint(fit)), length(fit$B));
    simulated <- simulate(fit, nsim=3, seed=41);
    expect_equal(dim(simulated$data), c(length(actuals(fit)), 3));
});

test_that("the Hannan-Rissanen screen gives the estimates of each order", {
    set.seed(41);
    y <- as.numeric(arima.sim(list(ar=0.6, ma=0.3), 300));
    screen <- arimaHRSelectCpp(y, c(0, 1), c(0, 0), c(1, 12), 0, 2, 1, TRUE);
    expect_equal(dim(screen$innovations), c(300, 6));
    for(i in 1:nrow(screen$orders)){
        parameters <- arimaHRCpp(y, c(screen$orders[i,1], 1), c(screen$orders[i,2], 0), c(1, 12),
                                 TRUE, TRUE, numeric(0), c(1, 1), TRUE);
        expect_equal(screen$parameters[i, seq_along(parameters)], as.vector(parameters), tolerance=1e-12);
    }
});

test_that("the ARMA selection finds an AR(1) and falls back to no ARMA", {
    set.seed(41);
    tt <- 1:240;
    y <- ts(500 + 20*sin(2*pi*tt/12) + 10*cos(2*pi*tt/12) + arima.sim(list(ar=0.7), 240, sd=5), frequency=12);
    fit <- tbats(y, harmonics=1, trend="none", distribution="dnorm");
    expect_equal(fit$orders$ar, 1);
    expect_equal(fit$orders$ma, 0);
    expect_equal(min(fit$ICs), as.numeric(AICc(fit)));
    refit <- tbats(y, model=fit);
    expect_equal(as.numeric(logLik(refit)), as.numeric(logLik(fit)), tolerance=1e-10);
    fitAir <- tbats(AirPassengers, harmonics=5, trend="additive", distribution="dnorm");
    expect_equal(sum(fitAir$orders$ar+fitAir$orders$ma), 0);
});

test_that("confint stays inside the bounds of the model and the bootstrap refits it", {
    fit <- tbats(AirPassengers, harmonics=5, trend="damped", orders=list(ar=1, ma=1, select=FALSE));
    intervals <- confint(fit);
    expect_true(intervals["lambda",2]>=0 && intervals["lambda",3]<=1);
    expect_true(all(intervals[,2]<=coef(fit) & coef(fit)<=intervals[,3]));
    fitUsual <- tbats(AirPassengers, harmonics=4, trend="additive", orders=orders0, bounds="usual");
    intervalsUsual <- confint(fitUsual);
    expect_true(intervalsUsual["alpha",2]>=0 && intervalsUsual["alpha",3]<=1);
    set.seed(41);
    bootstrap <- coefbootstrap(fit, nsim=5);
    expect_equal(dim(bootstrap$coefficients), c(5, length(coef(fit))));
    expect_true(all(is.finite(bootstrap$vcov)));
});

test_that("the simulations start from the initials of the model", {
    for(initial in c("backcasting","optimal")){
        fit <- tbats(AirPassengers, harmonics=3, trend="damped", orders=list(ar=1, ma=0, select=FALSE),
                     initial=initial);
        simulated <- simulate(fit, nsim=1, seed=41);
        fittedFirst <- tbats_boxCox(simulated$data[1], fit$lambda) - simulated$residuals[1];
        expect_equal(as.numeric(fittedFirst), tbats_boxCox(as.numeric(fitted(fit)[1]), fit$lambda),
                     tolerance=1e-10);
    }
});

# A series with two regressors, of which the second is noise, and their future values
set.seed(41);
xregTest <- cbind(x1=rnorm(132, 10, 2), x2=rnorm(132));
yXreg <- ts(200 + 20*sin(2*pi*(1:132)/12) + 5*xregTest[,"x1"] + cumsum(rnorm(132)) + rnorm(132),
            frequency=12);

test_that("with regressors, TBATS is ADAM's ETSX at the same parameters", {
    y <- as.numeric(yXreg[1:120]);
    xreg <- xregTest[1:120,];
    fitADAM <- adam(cbind(y=y, xreg), "ANN", formula=y~x1+x2, initial="optimal");
    # TBATS keeps the deviations of the level and coefficients from the global model,
    # and lambda=1 is the identity
    beta <- qr.coef(qr(tbats_design(120, FALSE, tbats_harmonics(numeric(0), numeric(0)), xreg)), y);
    B <- c(alpha=coef(fitADAM)[["alpha"]], level=coef(fitADAM)[["level"]]-beta[[1]],
           x1=coef(fitADAM)[["x1"]]-beta[[2]], x2=coef(fitADAM)[["x2"]]-beta[[3]]);
    fit <- tbats(y, lags=1, xreg=xreg, trend="none", lambda=1, orders=orders0, initial="optimal",
                 distribution="dnorm", B=B, maxeval=1);
    expect_equal(as.numeric(logLik(fit)), as.numeric(logLik(fitADAM)), tolerance=1e-10);
    expect_equal(as.numeric(fitted(fit)), as.numeric(fitted(fitADAM)), tolerance=1e-10);
});

test_that("lambda=0 with a regressor is the model of the logarithms with it", {
    fitLog <- tbats(yXreg[1:120], lags=c(1,12), xreg=xregTest[1:120,], harmonics=1, trend="none",
                    lambda=0, orders=orders0, distribution="dnorm");
    fitLevel <- tbats(log(yXreg[1:120]), lags=c(1,12), xreg=xregTest[1:120,], harmonics=1, trend="none",
                      lambda=1, orders=orders0, distribution="dnorm", B=coef(fitLog), maxeval=1);
    expect_equal(as.numeric(logLik(fitLog)), as.numeric(logLik(fitLevel)) - sum(log(yXreg[1:120])),
                 tolerance=1e-8);
});

test_that("the regressors are estimated and their future values used in the forecasts", {
    fit <- tbats(yXreg, xreg=xregTest, harmonics=1, trend="none", orders=orders0, lambda=1,
                 h=12, holdout=TRUE);
    expect_equal(names(fit$initial$xreg), c("x1","x2"));
    expect_equal(fit$initial$xreg[["x1"]], 5, tolerance=0.1);
    expect_match(fit$model, "^TBATSX");
    expect_equal(as.numeric(forecast(fit, h=12)$mean), as.numeric(fit$forecast), tolerance=1e-10);
    expect_equal(as.numeric(forecast(fit, h=12, newdata=unname(xregTest[121:132,]))$mean),
                 as.numeric(fit$forecast), tolerance=1e-10);
    # Without newdata, the latest values available: the holdout, then the last in-sample
    expect_warning(testForecast <- forecast(fit, h=24), "newdata");
    expect_equal(as.numeric(testForecast$mean),
                 as.numeric(forecast(fit, h=24, newdata=unname(xregTest[c(121:132,109:120),]))$mean),
                 tolerance=1e-10);
    expect_equal(sum(pointLik(fit)), as.numeric(logLik(fit)), tolerance=1e-8);
    refit <- tbats(yXreg, model=fit, h=12, holdout=TRUE);
    expect_equal(as.numeric(logLik(refit)), as.numeric(logLik(fit)), tolerance=1e-10);
    expect_true(all(is.finite(vcov(fit))));
    set.seed(41);
    expect_equal(dim(coefbootstrap(fit, nsim=3)$coefficients), c(3, length(coef(fit))));
    set.seed(41);
    forecasted <- forecast(fit, h=12, interval="complete", nsim=20);
    expect_true(all(forecasted$lower<fit$forecast & fit$forecast<forecasted$upper));
    expect_equal(dim(simulate(fit, nsim=2, seed=41)$data), c(120, 2));
    fitComplete <- tbats(yXreg, xreg=xregTest, harmonics=1, trend="none", orders=orders0, lambda=1,
                         initial="complete", h=12, holdout=TRUE);
    expect_false(any(names(coef(fitComplete)) %in% c("x1","x2")));
    expect_equal(nparam(fitComplete), nparam(fit));
});

test_that("adaptive regressors are ADAM's ETSX{D} and stay within the bounds", {
    set.seed(41);
    xreg <- cbind(x1=rnorm(150, 10, 2), x2=rnorm(150));
    y <- 200 + (5+cumsum(rnorm(150, 0, 0.05)))*xreg[,"x1"] - 2*xreg[,"x2"] + cumsum(rnorm(150)) + rnorm(150);
    fitADAM <- adam(cbind(y=y, xreg), "ANN", formula=y~x1+x2, initial="optimal", regressors="adapt");
    beta <- qr.coef(qr(tbats_design(150, FALSE, tbats_harmonics(numeric(0), numeric(0)), xreg)), y);
    parameters <- coef(fitADAM);
    B <- c(parameters[c("alpha","delta1","delta2")], level=parameters[["level"]]-beta[[1]],
           x1=parameters[["x1"]]-beta[[2]], x2=parameters[["x2"]]-beta[[3]]);
    fit <- tbats(y, lags=1, xreg=xreg, regressors="adapt", trend="none", lambda=1, orders=orders0,
                 initial="optimal", distribution="dnorm", B=B, maxeval=1);
    expect_equal(as.numeric(logLik(fit)), as.numeric(logLik(fitADAM)), tolerance=1e-10);
    for(bounds in c("usual","admissible")){
        fit <- tbats(y, lags=1, xreg=xreg, regressors="adapt", trend="none", orders=orders0, bounds=bounds);
        deltas <- coef(fit)[c("delta1","delta2")];
        expect_match(fit$model, "\\{D\\}$");
        expect_true(all(deltas>=0 & deltas<=1));
    }
    refit <- tbats(y, lags=1, model=fit);
    expect_equal(as.numeric(logLik(refit)), as.numeric(logLik(fit)), tolerance=1e-10);
    # The averaged condition of adam() rejects a coefficient that explodes
    expect_false(fit$inBounds(replace(coef(fit), "delta1", 3)));
});

test_that("the selection keeps the relevant regressor and drops the noise", {
    set.seed(7);
    # With dgnorm, the shape of 2.7 of the model without regressors lets the noise in on this sample
    fit <- tbats(yXreg, xreg=cbind(xregTest, noise=rnorm(132)), regressors="select", h=12, holdout=TRUE,
                 distribution="dnorm");
    expect_equal(names(fit$initial$xreg), "x1");
    expect_equal(colnames(fit$data)[-1], "x1");
    expect_true(any(grepl("\\+X\\(x1\\)", names(fit$ICs))));
    expect_equal(as.numeric(forecast(fit, h=12)$mean), as.numeric(fit$forecast), tolerance=1e-10);
});

test_that("the point forecasts: the skeleton is the median, the mean by quadrature", {
    fit <- tbats(AirPassengers, harmonics=3, trend="additive", orders=orders0);
    skeleton <- forecast(fit, h=24)$mean;
    expect_equal(forecast(fit, h=24, point="median")$mean, skeleton);
    forecastedMean <- forecast(fit, h=24, point="mean")$mean;
    expect_true(all(forecastedMean > skeleton));
    # The quadrature is the mean of the simulated paths of the same distribution
    set.seed(41);
    paths <- forecast(tbats_boxCoxObject(fit), h=24, interval="simulated", nsim=100000,
                      scenarios=TRUE)$scenarios;
    expect_equal(as.numeric(forecastedMean), rowMeans(matrix(tbats_boxCoxInverse(paths, fit$lambda), 24)),
                 tolerance=1e-3);
    # lambda=0: the mean of the log-normal
    fit <- tbats(AirPassengers, harmonics=3, trend="additive", orders=orders0, lambda=0);
    bounds <- forecast(tbats_boxCoxObject(fit), h=12, interval="approximate", level=2*pnorm(1)-1);
    expect_equal(as.numeric(forecast(fit, h=12, point="mean")$mean),
                 as.numeric(exp(bounds$mean + (bounds$upper-bounds$mean)^2/2)));
    # With lambda=0 and the S distribution, the mean does not exist
    fit <- tbats(AirPassengers, harmonics=3, trend="additive", orders=orders0, lambda=0,
                 distribution="ds");
    set.seed(41);
    expect_warning(forecast(fit, h=3, point="mean"), "does not exist");
    set.seed(41);
    expect_true(all(forecast(fit, h=6, point="median", interval="complete", nsim=10)$mean>0));
});

# An intermittent demand: log-normal sizes with a weekly pattern, on 45% of the days
set.seed(41);
yIntermittent <- ts(exp(2 + 0.4*sin(2*pi*(1:365)/7) + rnorm(365, 0, 0.3))*rbinom(365, 1, 0.45),
                    frequency=7);

test_that("the occurrence: the sizes on the non-zero observations, the forecasts of the mixture", {
    expect_warning(tbats(yIntermittent, orders=orders0), "occurrence");
    fit <- tbats(yIntermittent, occurrence="odds-ratio", orders=orders0, h=14, holdout=TRUE);
    expect_equal(fit$nParam[1,3], nparam(fit$occurrence));
    expect_equal(sum(pointLik(fit)), as.numeric(logLik(fit)), tolerance=1e-8);
    # The sizes are log-normal
    expect_equal(fit$lambda, 0, tolerance=0.05);
    pForecast <- as.vector(forecast(fit$occurrence, h=14)$mean);
    skeleton <- forecast(tbats_boxCoxObject(fit), h=14)$mean;
    forecasted <- forecast(fit, h=14, interval="prediction");
    expect_equal(as.numeric(forecasted$mean), tbats_boxCoxInverse(skeleton, fit$lambda)*pForecast);
    expect_equal(as.numeric(forecasted$mean), as.numeric(fit$forecast));
    # The scale of the sizes, divided by the observed sizes, is de-biased by them
    objectBC <- tbats_boxCoxObject(fit);
    expect_equal(adam_dfScale(objectBC), adam_dfScale(fit));
    expect_equal(adam_varianceDebiased(objectBC),
                 adam_scaleVariance(fit$scale, fit$distribution, fit$other)*
                     sum(actuals(fit)!=0, na.rm=TRUE)/adam_dfScale(fit));
    # The probability of no demand is above 0.5: the median and the lower bound are zero
    expect_true(all(forecast(fit, h=14, point="median")$mean==0));
    expect_true(all(forecasted$lower==0) && all(forecasted$upper>forecasted$mean));
    expect_true(all(forecast(fit, h=14, point="mean")$mean>forecasted$mean));
    set.seed(41);
    expect_true(mean(simulate(fit, nsim=2)$data==0)>0.3);
    refit <- tbats(yIntermittent, model=fit, h=14, holdout=TRUE);
    expect_equal(as.numeric(logLik(refit)), as.numeric(logLik(fit)));
    # The cumulative forecasts of the mixture: the sum of the skeletons times the
    # probabilities, and the quantiles of the sums of the paths
    cumulative <- forecast(fit, h=14, cumulative=TRUE, interval="prediction");
    expect_equal(as.numeric(cumulative$mean), sum(forecasted$mean), tolerance=1e-8);
    expect_true(cumulative$lower<cumulative$mean && cumulative$mean<cumulative$upper);
    set.seed(41);
    reforecasted <- reforecast(fit, h=14, cumulative=TRUE, interval="prediction", nsim=20);
    expect_true(reforecasted$lower<reforecasted$upper);
});

test_that("the observations with missing regressors are dropped", {
    set.seed(41);
    xreg <- cbind(x1=rnorm(132, 10, 2));
    y <- ts(200 + 20*sin(2*pi*(1:132)/12) + 5*xreg[,1] + cumsum(rnorm(132)), frequency=12);
    xregNA <- xreg;
    xregNA[c(15, 60)] <- NA;
    expect_warning(fit <- tbats(y, xreg=xregNA, harmonics=1, trend="none", orders=orders0),
                   "missing values");
    yNA <- y;
    yNA[c(15, 60)] <- NA;
    fitNA <- suppressWarnings(tbats(yNA, xreg=xreg, harmonics=1, trend="none", orders=orders0));
    expect_equal(as.numeric(logLik(fit)), as.numeric(logLik(fitNA)));
    expect_equal(coef(fit), coef(fitNA));
    expect_true(all(is.na(fitted(fit)[c(15, 60)])));
    expect_error(suppressWarnings(tbats(y[1:120], xreg=xregNA[c(1:130, NA, NA),,drop=FALSE],
                                        h=12)), "horizon");
})

test_that("tbats takes the missing values for gaps", {
    y <- AirPassengers
    y[c(10, 50, 51, 90)] <- NA
    testModel <- suppressWarnings(tbats(y, lags=c(1,12)))
    expect_equal(attr(logLik(testModel), "nobs"), sum(!is.na(y)))
    expect_equal(as.numeric(logLik(testModel)), sum(pointLik(testModel)))
    expect_true(all(is.na(residuals(testModel)[is.na(y)])))
    expect_true(all(is.finite(fitted(testModel))))
    expect_equal(AICc(testModel), AICc(logLik(testModel)))
    expect_true(all(is.finite(sqrt(diag(vcov(testModel))))))
    expect_true(all(is.finite(forecast(testModel, h=12, interval="prediction")$upper)))
    # With an occurrence model, the missing values are neither zeros nor demand
    set.seed(7)
    y <- ts(exp(2 + rnorm(300, 0, 0.3))*rbinom(300, 1, 0.7), frequency=7)
    y[c(20:25, 150)] <- NA
    testModel <- suppressWarnings(tbats(y, occurrence="odds-ratio"))
    expect_equal(attr(logLik(testModel), "nobs"), sum(!is.na(y)))
    expect_equal(as.numeric(logLik(testModel)), sum(pointLik(testModel)))
})

test_that("initial='gradient' solves for the initials of the states", {
    fitBackcast <- tbats(AirPassengers, harmonics=5, trend="additive", orders=orders0, distribution="dnorm");
    fitGradient <- tbats(AirPassengers, harmonics=5, trend="additive", orders=orders0, initial="gradient",
                         distribution="dnorm");
    # The initials are counted as with backcasting, and the likelihood is that of the fit
    expect_equal(nparam(fitGradient), nparam(fitBackcast));
    expect_equal(as.numeric(logLik(fitGradient)), sum(pointLik(fitGradient)));
    # At the same parameters, the solved initials fit at least as well as the backcast ones
    atBackcast <- tbats(AirPassengers, harmonics=5, trend="additive", orders=orders0, initial="gradient",
                        distribution="dnorm", B=fitBackcast$B, maxeval=1);
    expect_lte(atBackcast$lossValue, fitBackcast$lossValue);
    expect_true(all(is.finite(forecast(fitGradient, h=12, interval="prediction")$upper)));
})

test_that("tbats() takes a custom loss", {
    lossMSE <- function(actual, fitted, B){
        return(mean((actual-fitted)^2));
    }
    fitCustom <- tbats(AirPassengers, harmonics=5, trend="additive", orders=orders0, loss=lossMSE);
    fitMSE <- tbats(AirPassengers, harmonics=5, trend="additive", orders=orders0, loss="MSE");
    expect_equal(fitCustom$loss, "custom");
    expect_equal(fitCustom$lossValue, fitMSE$lossValue);
    expect_equal(fitCustom$B, fitMSE$B);
    # The refits take the function back
    expect_equal(tbats(AirPassengers, model=fitCustom)$lossValue, fitCustom$lossValue);
    expect_s3_class(coefbootstrap(fitCustom, nsim=3), "bootstrap");
})

test_that("rmultistep() of tbats() gives the errors of the transformed data", {
    fit <- tbats(AirPassengers, lags=c(1,12), harmonics=3, trend="none",
                 orders=list(ar=0, ma=0, select=FALSE));
    errors <- rmultistep(fit, h=3);
    expect_equal(dim(errors), c(nobs(fit)-2, 3));
    expect_equal(as.numeric(errors[,1]), as.numeric(residuals(fit))[1:(nobs(fit)-2)],
                 tolerance=1e-10);
    # Of the logarithms, not of the passengers
    expect_lt(max(abs(errors)), 1);
    expect_true(all(is.finite(multicov(fit, type="empirical", h=3))));
});

test_that("the class does not take the methods of forecast::tbats()", {
    model <- tbats(AirPassengers, lags=c(1,12), harmonics=2, orders=orders0);
    expect_equal(class(model), c("adamTBATS","adam","smooth"));
    # forecast registers print, plot, fitted, residuals, forecast and simulate for "tbats"
    print.tbats <- forecast.tbats <- function(...){
        stop("the method of forecast::tbats()");
    };
    expect_output(print(model), "TBATS");
    expect_s3_class(forecast(model, h=12), "smooth.forecast");
})

test_that("the eigenvalue moduli of the admissible bounds agree with LAPACK", {
    set.seed(5);
    for(n in c(1, 2, 5, 13, 25)){
        A <- matrix(rnorm(n*n), n);
        expect_equal(sort(eigenModuliCpp(A)), sort(Mod(eigen(A, only.values=TRUE)$values)),
                     tolerance=1e-12);
    }
})

test_that("the eigenvalue moduli converge for harmonics close to pure rotations", {
    # Clustered eigenvalues near the unit circle, as with small smoothing parameters
    set.seed(3);
    for(k in c(2, 6, 11)){
        A <- diag(2*k+1);
        for(j in 1:k){
            theta <- runif(1, 0, pi);
            A[2*j+0:1, 2*j+0:1] <- matrix(c(cos(theta), -sin(theta), sin(theta), cos(theta)), 2);
        }
        A <- A - c(runif(1), runif(2*k, -1e-5, 1e-5)) %o% c(1, rep(c(1, 0), k));
        moduli <- eigenModuliCpp(A);
        expect_true(all(is.finite(moduli)));
        expect_equal(sort(moduli), sort(Mod(eigen(A, only.values=TRUE)$values)), tolerance=1e-12);
    }
})

test_that("a start a hair inside a bound is estimated as one on the bound", {
    # NLopt's simplex collapses within ~1e-14 of a bound; the start is moved onto it
    arguments <- list(AirPassengers, lags=c(1,12), harmonics=2, trend="none", orders=orders0,
                      distribution="dnorm");
    B <- do.call(tbats, arguments)$B;
    B["alpha"] <- B["alpha"]*0.9;
    BBound <- B;
    BBound["lambda"] <- 1;
    B["lambda"] <- 1-2.65e-14;
    expect_equal(do.call(tbats, c(arguments, list(B=B)))$B, do.call(tbats, c(arguments, list(B=BBound)))$B,
                 tolerance=0);
})

test_that("the values taken from a fit and provided reproduce its loss", {
    arguments <- list(AirPassengers, lags=c(1,6,12), harmonics=c(1,2), trend="damped",
                      orders=list(ar=1, ma=1, select=FALSE), lambda=0, distribution="dnorm",
                      initial="optimal", h=12, holdout=TRUE);
    model <- do.call(tbats, arguments);
    seasonal <- model$initial$seasonal;
    persistence <- list(level=model$B[["alpha"]], trend=model$B[["beta"]],
                        seasonal=lapply(c(6,12), function(period){
                            return(unname(model$B[paste0(c("gamma1[","gamma2["), period, "]")]));
                        }));
    initial <- list(level=model$initial$level, trend=model$initial$trend,
                    seasonal=lapply(split(seasonal, seasonal$period), function(rows){
                        return(c(rows$sin, rows$cos));
                    }),
                    arma=model$initial$arma);
    arguments$initial <- initial;
    modelProvided <- do.call(tbats, c(arguments, list(persistence=persistence, phi=model$B[["phi"]],
                                                    arma=list(ar=model$B[["phi1[1]"]], ma=model$B[["theta1[1]"]]))));
    expect_equal(modelProvided$lossValue, model$lossValue, tolerance=1e-10);
    expect_length(modelProvided$B, 0);
    expect_equal(nparam(modelProvided), 1);
    expect_equal(modelProvided$initialType, "provided");
})

test_that("the provided values are fixed and the rest estimated", {
    model <- tbats(AirPassengers, harmonics=2, trend="damped", orders=orders0, lambda=0,
                   distribution="dnorm", persistence=list(level=0.3, seasonal=list(c(0.001, 0))),
                   phi=0.98, initial=list(level=4.7));
    expect_equal(unname(model$persistence[["alpha"]]), 0.3);
    expect_equal(model$phi, 0.98);
    expect_equal(unname(model$initial$level), 4.7);
    expect_false(any(c("alpha","phi","gamma1[12]","gamma2[12]","level") %in% names(model$B)));
    expect_true(all(c("beta","trend","sin1[12]") %in% names(model$B)));
    # The model reused keeps them
    modelReused <- tbats(AirPassengers, model=model);
    expect_equal(as.numeric(logLik(modelReused)), as.numeric(logLik(model)));
    # All of its parameters but the scale are provided, as in adam()
    expect_equal(nparam(modelReused), 1);
    expect_equal(modelReused$nParam[2,5], nparam(model)-1+model$nParam[2,5]);
})

test_that("the provided values that need a selected structure are estimated with a warning", {
    expect_warning(model <- tbats(AirPassengers, phi=0.9, orders=orders0, distribution="dnorm"),
                   "Predefined phi");
    expect_warning(tbats(AirPassengers, persistence=c(0.1, 0.1), orders=orders0, distribution="dnorm"),
                   "Predefined persistence");
    expect_warning(tbats(AirPassengers, initial=c(4.7, 0), orders=orders0, distribution="dnorm"),
                   "Predefined initials");
    expect_warning(model <- tbats(AirPassengers, orders=list(ar=1, ma=1, select=FALSE), arma=0.5,
                                  trend="none", harmonics=2, distribution="dnorm"),
                   "ARMA parameters");
    expect_true(all(c("phi1[1]","theta1[1]") %in% names(model$B)));
})

# The outliers of the global model become regressors: the dummies of the shocks, zero
# over the horizon, with the regressors used or selected as in auto.adam()
test_that("tbats() finds the outliers on the global model", {
    y <- AirPassengers;
    y[c(30, 80)] <- y[c(30, 80)]*1.4;
    testModel <- tbats(y, outliers="use", h=6);
    expect_equal(testModel$xregNames, c("outlier1", "outlier2"));
    expect_equal(which(testModel$data[, "outlier1"]==1), 30);
    expect_equal(which(testModel$data[, "outlier2"]==1), 80);
    expect_lt(AICc(testModel), AICc(tbats(y, h=6)));
    testModel <- tbats(y, outliers="select", xreg=cbind(x=rnorm(144)), regressors="adapt");
    expect_equal(testModel$regressors, "use");
    expect_true(all(c("outlier1", "outlier2") %in% testModel$xregNames));
    expect_null(tbats(y, outliers="ignore")$xregNames);
})

test_that("the unnamed regressors of tbats() are x1, x2, ...", {
    testModel <- tbats(BJsales, lags=1, xreg=cbind(rnorm(150), rnorm(150)), trend="none",
                       orders=list(ar=0, ma=0, select=FALSE));
    expect_equal(testModel$xregNames, c("x1", "x2"));
})

# The dummies of the outliers are zero in the future: not forecast, and added to newdata
test_that("the dummies of the outliers are zero in the forecasts", {
    y <- AirPassengers;
    y[c(30, 140)] <- y[c(30, 140)]*1.4;
    testModel <- tbats(y, outliers="use");
    expect_no_warning(testForecast <- forecast(testModel, h=12));
    zeros <- matrix(0, 12, length(testModel$xregNames), dimnames=list(NULL, testModel$xregNames));
    expect_equal(testForecast$mean, forecast(testModel, h=12, newdata=zeros)$mean);
    x <- rnorm(156);
    testModel <- tbats(y, outliers="use", xreg=cbind(x=x[1:144]));
    expect_length(forecast(testModel, h=12, newdata=data.frame(x=x[145:156]))$mean, 12);
    testModel <- adam(y, "MAM", outliers="use");
    expect_no_warning(testForecast <- forecast(testModel, h=12));
    zeros <- as.data.frame(matrix(0, 12, length(testModel$initial$xreg),
                                  dimnames=list(NULL, names(testModel$initial$xreg))));
    expect_equal(testForecast$mean, forecast(testModel, h=12, newdata=zeros)$mean);
})

# A regressor named as a dummy of the outliers is renamed with a warning, with outliers only
test_that("a regressor named as a dummy of the outliers is renamed", {
    y <- AirPassengers;
    y[c(30, 140)] <- y[c(30, 140)]*1.4;
    x <- rnorm(144);
    expect_warning(testModel <- tbats(y, outliers="use", xreg=cbind(outlier1=x)), "x.outlier1");
    expect_true("x.outlier1" %in% testModel$xregNames);
    d <- data.frame(y=as.numeric(y), outlier1=x);
    expect_warning(testModel <- adam(d, "MAM", lags=12, outliers="use", formula=y~outlier1), "x.outlier1");
    expect_true("x.outlier1" %in% names(coef(testModel)));
    expect_no_warning(testModel <- adam(d, "MAM", lags=12));
    expect_true("outlier1" %in% names(coef(testModel)));
})

# sm(): the scale of the error term modelled by TBATS on the transformed errors, by the
# joint likelihood; implant() puts it in the model, whose forecasts then follow it
test_that("sm() models the scale of tbats() with TBATS", {
    set.seed(3);
    times <- 1:(24*7*4);
    sigma <- exp(0.6*sin(2*pi*times/24));
    y <- ts(exp(5 + 0.3*sin(2*pi*times/24) + rnorm(length(times), 0, 0.05*sigma)), frequency=24);
    testModel <- tbats(y, distribution="dnorm", orders=list(ar=0, ma=0, select=FALSE));
    testScale <- sm(testModel);
    expect_true(is.scale(testScale));
    expect_s3_class(testScale, "adamTBATS");
    testImplanted <- implant(testModel, testScale);
    expect_gt(as.numeric(logLik(testImplanted)), as.numeric(logLik(testModel)));
    expect_equal(sum(pointLik(testImplanted)), as.numeric(logLik(testImplanted)));
    testForecast <- forecast(testImplanted, h=24, interval="prediction");
    widths <- as.vector(testForecast$upper-testForecast$lower);
    expect_gt(max(widths)/min(widths), 2);
    # With an occurrence model: the scale model shares it, the zeros take the entropy
    times <- 1:(7*60);
    sigma <- 0.3*exp(0.5*sin(2*pi*times/7));
    y <- ts(exp(2 + 0.4*sin(2*pi*times/7) + rnorm(length(times), 0, sigma))*
                rbinom(length(times), 1, 0.7), frequency=7);
    testModel <- tbats(y, occurrence="odds-ratio", orders=list(ar=0, ma=0, select=FALSE));
    expect_equal(sum(pointLik(testModel)), as.numeric(logLik(testModel)));
    testImplanted <- implant(testModel, sm(testModel));
    expect_gt(as.numeric(logLik(testImplanted)), as.numeric(logLik(testModel)));
    expect_equal(sum(pointLik(testImplanted)), as.numeric(logLik(testImplanted)));
})

# TBATS with no seasonality, trend and ARMA on the data is ETS(A,N,N): over the zeros
# and the missing values too, with the filter of adam() over them
test_that("tbats() is adam()'s ETS(A,N,N) over the gaps", {
    set.seed(41);
    e <- rnorm(200, 0, 5);
    level <- 100 + cumsum(0.3*e);
    y <- (c(100, level[-200]) + e)*rbinom(200, 1, 0.6);
    y[c(30, 31)] <- NA;
    testADAM <- suppressWarnings(adam(y, "ANN", occurrence="fixed", distribution="dnorm"));
    testTBATS <- suppressWarnings(tbats(y, lags=1, trend="none", lambda=1, distribution="dnorm",
                                        orders=list(ar=0, ma=0, select=FALSE), occurrence="fixed"));
    expect_equal(as.numeric(logLik(testTBATS)), as.numeric(logLik(testADAM)), tolerance=1e-6);
    # Two optimisers from their own starting points: the same optimum of a flat likelihood
    expect_equal(testTBATS$scale, testADAM$scale, tolerance=1e-3);
    expect_equal(sum(pointLik(testTBATS)), as.numeric(logLik(testTBATS)));
})


test_that("coefbootstrap() of tbats() refits with the provided probabilities of occurrence", {
    skip_on_cran();
    set.seed(7);
    y <- ts(exp(2 + rnorm(150, 0, 0.3)) * rbinom(150, 1, 0.7), frequency=7);
    testModel <- tbats(y, occurrence=rep(0.7, 150), orders=list(ar=0, ma=0, select=FALSE));
    expect_true(all(is.finite(coefbootstrap(testModel, nsim=5)$coefficients)));
})
