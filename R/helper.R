#### Helper functions used by adam() and others

# Resolve the covariance `type` for the vcov()/confint()/summary()/reapply()/
# reforecast() methods, honouring the deprecated `bootstrap=TRUE` switch for one
# release cycle. `type` is one of "opg" (OPG / BHHH, the default), "hessian"
# (the observed Fisher Information) or "bootstrap". A logical `bootstrap=TRUE`
# maps to "bootstrap" with a deprecation warning.
covarTypeResolver <- function(type, bootstrap=FALSE){
    if(isTRUE(bootstrap)){
        warning("`bootstrap=TRUE` is deprecated; use `type=\"bootstrap\"` instead.",
                call.=FALSE);
        return("bootstrap");
    }
    return(match.arg(type, c("opg","hessian","bootstrap")));
}

# The covariance matrix of the parameters of adam() and omg(), the body of their vcov():
# the heuristics, the bootstrap, the OPG of the scores from opg(), else the Hessian path of
# hessian(). The ellipsis goes to coefbootstrap(). As Python's covariance_frame()
adam_covariance <- function(object, type, heuristics, opg, hessian, ...){
    # Heuristics is to set variance equal to sqrt(heuristics)% of values
    if(is.numeric(heuristics)){
        return(diag(abs(coef(object))*heuristics));
    }
    if(type=="bootstrap"){
        return(coefbootstrap(object, ...)$vcov);
    }
    if(type=="opg"){
        vcovOPG <- opg();
        if(!is.null(vcovOPG)){
            return(vcovOPG);
        }
        warning("The OPG covariance could not be computed for this model; ",
                "falling back to the observed Fisher Information.", call.=FALSE);
    }
    return(hessian());
}

# The inverse of the observed Fisher Information from fisherInformation(stepSize), retried
# with a coarser step when some variables do not impact the likelihood, which are then left
# out of the inversion with infinite variances. As Python's invert_fisher_information()
adam_invertFI <- function(fisherInformation, stepSize){
    FI <- fisherInformation(stepSize);
    # If any row contains all zeroes, then it means that the variable does not impact the likelihood
    brokenVariables <- apply(FI==0,1,all) | apply(is.nan(FI),1,any);
    # If there are issues, try the same stuff, but with a different step size for hessian
    if(any(brokenVariables)){
        FI <- fisherInformation(.Machine$double.eps^(1/6));
        brokenVariables <- apply(FI==0,1,all);
    }
    # If there are NaNs, then this has not been estimated well
    if(any(is.nan(FI))){
        stop("The Fisher Information cannot be calculated numerically with provided parameters - it contains NaNs.",
             "Try setting stepSize for the hessian to something like stepSize=1e-6 or using the bootstrap.", call.=FALSE);
    }
    if(any(eigen(FI,only.values=TRUE)$values<0)){
        warning("Observed Fisher Information is not positive semi-definite, ",
                "which might mean that the likelihood was not maximised properly. ",
                "There's not much I can do with that. ",
                "Just keep in mind that there might be some issues ",
                "with the covariance matrix of parameters.", call.=FALSE);
    }
    FIMatrix <- FI[!brokenVariables,!brokenVariables,drop=FALSE];

    vcovMatrix <- try(chol2inv(chol(FIMatrix)), silent=TRUE);
    if(inherits(vcovMatrix,"try-error")){
        vcovMatrix <- try(solve(FIMatrix, diag(ncol(FIMatrix)), tol=1e-20), silent=TRUE);
        if(inherits(vcovMatrix,"try-error")){
            warning(paste0("Sorry, but the hessian is singular, so I could not invert it.\n",
                           "I failed to produce the covariance matrix of parameters. Shame on me!"),
                    call.=FALSE);
            vcovMatrix <- diag(1e+100,ncol(FIMatrix));
        }
    }
    # If there were broken variables, reproduce the zero elements.
    # Reuse FI object in order to preserve memory. The names of cols / rows should be fine.
    FI[!brokenVariables,!brokenVariables] <- vcovMatrix;
    FI[brokenVariables,] <- FI[,brokenVariables] <- Inf;

    # Just in case, take absolute values for the diagonal (in order to avoid possible issues with FI)
    diag(FI) <- abs(diag(FI));
    return(FI);
}

# The confidence intervals of the parameters of adam() and omg(), the body of their
# confint(): the quantiles of the bootstrap, or the standard errors of vcov() with the
# t-quantiles, their half-widths clamped by clamp(parameters, bounds). As Python's
# confint_frame()
adam_confint <- function(object, parm, level, type, clamp, ...){
    parameters <- coef(object);
    if(type=="bootstrap"){
        coefValues <- coefbootstrap(object, ...);
        confintReturn <- cbind(sqrt(diag(coefValues$vcov)),
                               apply(coefValues$coefficients,2,quantile,probs=(1-level)/2),
                               apply(coefValues$coefficients,2,quantile,probs=(1+level)/2));
    }
    else{
        parametersSD <- sqrt(abs(diag(vcov(object, type=type, ...))));
        # R uses asymmetric degrees of freedom for the two tails
        bounds <- cbind(qt((1-level)/2, df=nobs(object)-nparam(object))*parametersSD,
                        qt((1+level)/2, df=nobs(object)+nparam(object))*parametersSD);
        confintReturn <- cbind(parametersSD, clamp(parameters, bounds)+parameters);
    }
    dimnames(confintReturn) <- list(names(parameters),
                                    c("S.E.", paste0((1-level)/2*100,"%"), paste0((1+level)/2*100,"%")));
    if(!missing(parm)){
        confintReturn <- confintReturn[parm,,drop=FALSE];
    }
    return(confintReturn);
}

# The half-widths of the confidence intervals of an adam() model, clamped to its region:
# the smoothing parameters to their bounds, the multiplicative initials above zero, TBATS
# to its bounds and the ARMA to stationarity and invertibility. omg() clamps each of its
# models with it. As Python's ADAM._clamp_confint_offsets()
adam_confintClamp <- function(object, parameters, bounds){
    parametersNames <- names(parameters);
    adamCoefBounds <- matrix(bounds, ncol=2, dimnames=list(parametersNames,NULL));
    etsModel <- etsChecker(object);
    arimaModel <- arimaChecker(object);

    persistence <- as.matrix(object$persistence);
    # If there is xreg, but no deltas, increase persistence by including zeroes
    # This can be considered as a failsafe mechanism
    if(NCOL(object$data)>1 && !any(substr(names(object$persistence),1,5)=="delta")){
        persistence <- rbind(persistence,matrix(rep(0,sum(object$nParam[,2])),ncol=1));
    }

    # Correct the bounds for the ETS model
    if(etsModel){
        #### The usual bounds ####
        if(object$bounds=="usual"){
            # Check, if there is alpha
            if(any(parametersNames=="alpha")){
                adamCoefBounds["alpha",1] <- max(-parameters["alpha"],adamCoefBounds["alpha",1]);
                adamCoefBounds["alpha",2] <- min(1-parameters["alpha"],adamCoefBounds["alpha",2]);
            }
            # Check, if there is beta
            if(any(parametersNames=="beta")){
                adamCoefBounds["beta",1] <- max(-parameters["beta"],adamCoefBounds["beta",1]);
                if(any(parametersNames=="alpha")){
                    adamCoefBounds["beta",2] <- min(parameters["alpha"]-parameters["beta"],adamCoefBounds["beta",2]);
                }
                else{
                    adamCoefBounds["beta",2] <- min(object$persistence["alpha"]-parameters["beta"],adamCoefBounds["beta",2]);
                }
            }
            # Check, if there are gammas
            if(any(substr(parametersNames,1,5)=="gamma")){
                gammas <- which(substr(parametersNames,1,5)=="gamma");
                adamCoefBounds[gammas,1] <- apply(cbind(adamCoefBounds[gammas,1],-parameters[gammas]),1,max);
                if(any(parametersNames=="alpha")){
                    adamCoefBounds[gammas,2] <- apply(cbind(adamCoefBounds[gammas,2],
                                                            (1-parameters["alpha"])-parameters[gammas]),1,min);
                }
                else{
                    adamCoefBounds[gammas,2] <- apply(cbind(adamCoefBounds[gammas,2],
                                                            (1-object$persistence["alpha"])-parameters[gammas]),1,min);
                }
            }
            # Check, if there are deltas (for xreg)
            if(any(substr(parametersNames,1,5)=="delta")){
                deltas <- which(substr(parametersNames,1,5)=="delta");
                adamCoefBounds[deltas,1] <- apply(cbind(adamCoefBounds[deltas,1],-parameters[deltas]),1,max);
                adamCoefBounds[deltas,2] <- apply(cbind(adamCoefBounds[deltas,2],1-parameters[deltas]),1,min);
            }
            # These are "usual" bounds for phi. We don't care about other bounds
            if(any(parametersNames=="phi")){
                adamCoefBounds["phi",1] <- max(-parameters["phi"],adamCoefBounds["phi",1]);
                adamCoefBounds["phi",2] <- min(1-parameters["phi"],adamCoefBounds["phi",2]);
            }
        }
        #### Admissible bounds ####
        else if(object$bounds=="admissible"){
            # Check, if there is alpha
            if(any(parametersNames=="alpha")){
                alphaBounds <- eigenBounds(object, persistence,
                                           variableNumber=which(names(object$persistence)=="alpha"));
                adamCoefBounds["alpha",1] <- max(alphaBounds[1]-parameters["alpha"],adamCoefBounds["alpha",1]);
                adamCoefBounds["alpha",2] <- min(alphaBounds[2]-parameters["alpha"],adamCoefBounds["alpha",2]);
            }
            # Check, if there is beta
            if(any(parametersNames=="beta")){
                betaBounds <- eigenBounds(object, persistence,
                                          variableNumber=which(names(object$persistence)=="beta"));
                adamCoefBounds["beta",1] <- max(betaBounds[1]-parameters["beta"],adamCoefBounds["beta",1]);
                adamCoefBounds["beta",2] <- min(betaBounds[2]-parameters["beta"],adamCoefBounds["beta",2]);
            }
            # Check, if there are gammas
            if(any(substr(parametersNames,1,5)=="gamma")){
                gammas <- which(substr(parametersNames,1,5)=="gamma");
                for(i in 1:length(gammas)){
                    gammaBounds <- eigenBounds(object, persistence,
                                               variableNumber=which(substr(names(object$persistence),1,5)=="gamma")[i]);
                    adamCoefBounds[gammas[i],1] <- max(gammaBounds[1]-parameters[gammas[i]],adamCoefBounds[gammas[i],1]);
                    adamCoefBounds[gammas[i],2] <- min(gammaBounds[2]-parameters[gammas[i]],adamCoefBounds[gammas[i],2]);
                }
            }
            # Check, if there are deltas (for xreg)
            if(any(substr(parametersNames,1,5)=="delta")){
                deltas <- which(substr(parametersNames,1,5)=="delta");
                for(i in 1:length(deltas)){
                    deltaBounds <- eigenBounds(object, persistence,
                                               variableNumber=which(substr(names(object$persistence),1,5)=="delta")[i]);
                    adamCoefBounds[deltas[i],1] <- max(deltaBounds[1]-parameters[deltas[i]],adamCoefBounds[deltas[i],1]);
                    adamCoefBounds[deltas[i],2] <- min(deltaBounds[2]-parameters[deltas[i]],adamCoefBounds[deltas[i],2]);
                }
            }
        }

        # Restrictions on the initials for the multiplicative models (greater than zero)
        # Level
        # if(errorType(object)=="M" && any(parametersNames=="level")){
        #     adamCoefBounds["level",1] <- max(-parameters["level"],adamCoefBounds["level",1]);
        #     adamCoefBounds["level",2] <- max(-parameters["level"],adamCoefBounds["level",2]);
        # }
        adamModelType <- modelType(object);
        # Only the lower bound needs the restriction: the upper one is above
        # the lower, so it clears -parameters automatically once the lower does.
        # Trend
        if(substr(adamModelType,2,2)=="M" && any(parametersNames=="trend")){
            adamCoefBounds["trend",1] <- max(-parameters["trend"],adamCoefBounds["trend",1]);
        }
        # Seasonality. pmax(), not max(): these are vectors, one element per
        # seasonal initial, and max() would collapse them to a single number
        # that then gets recycled across every seasonal row.
        if(substr(adamModelType,nchar(adamModelType),nchar(adamModelType))=="M" &&
           any(substr(parametersNames,1,8)=="seasonal")){
            seasonals <- which(substr(parametersNames,1,8)=="seasonal");
            adamCoefBounds[seasonals,1] <- pmax(-parameters[seasonals],adamCoefBounds[seasonals,1]);
        }
    }

    # TBATS: inside the bounds of the model, which its fitter checks
    if(tbatsChecker(object)){
        adamCoefBounds[] <- tbats_confintBounds(object, parameters, adamCoefBounds);
    }

    # Correct the bounds for the ARIMA model: stationarity and invertibility
    if(arimaModel && object$bounds!="none"){
        armaBounds <- arimaParameterBounds(object$arma, parametersNames);
        armaNames <- rownames(armaBounds);
        adamCoefBounds[armaNames,1] <- pmax(armaBounds[,1]-parameters[armaNames], adamCoefBounds[armaNames,1]);
        adamCoefBounds[armaNames,2] <- pmin(armaBounds[,2]-parameters[armaNames], adamCoefBounds[armaNames,2]);
    }

    return(adamCoefBounds);
}

#### Identifiable degrees of freedom of ETS initial states ####
# Greatest common divisor (Euclid) -- base R has none.
dfGCD <- function(a, b){
    while(b != 0){
        t <- b;
        b <- a %% b;
        a <- t;
    }
    return(a);
}

# Identifiable degrees of freedom of the ETS level + seasonal initial states.
# A period-m seasonal component spans the frequencies {0, 1/m, ..., (m-1)/m}, and
# two blocks share the gcd(m_i, m_j) of them; the dimension of the sum of these
# cyclic subspaces is the inclusion-exclusion over gcd of every non-empty subset.
# The level enters as a period-1 block. For a single seasonal m this returns
# m (= level + (m-1)); for coprime periods the naive sum(m_i-1)+level; for
# non-coprime periods it drops by the shared-frequency overlap. seasonalLags are
# the periods whose initials are estimated; levelEstimated adds the level block.
dfInitialsETSLevelSeasonal <- function(seasonalLags, levelEstimated){
    blocks <- numeric(0);
    if(levelEstimated){
        blocks <- c(blocks, 1);
    }
    blocks <- c(blocks, seasonalLags);
    if(length(blocks) == 0){
        return(0);
    }
    total <- 0;
    for(k in 1:length(blocks)){
        # combn() over the indices: combn(12, 1) would take 1:12 for a single block
        gcdsK <- combn(seq_along(blocks), k, function(index){ return(Reduce(dfGCD, blocks[index])); });
        total <- total + (-1)^(k+1) * sum(gcdsK);
    }
    return(total);
}

#### Small technical functions returning types of models and components ####
# Function defines number of components based on the model type
componentsDefiner <- function(object){
    etsModel <- etsChecker(object);
    arimaModel <- arimaChecker(object);
    cesModel <- cesChecker(object);
    gumModel <- gumChecker(object);
    ssarimaModel <- ssarimaChecker(object);
    sparmaModel <- sparmaChecker(object);

    if(tbatsChecker(object)){
        # The level and trend in the ETS slot, the harmonics and the ARMA in the ARIMA one
        componentsNumberETS <- componentsNumberETSNonSeasonal <- 1 + (object$trendType!="none");
        componentsNumberETSSeasonal <- 0;
        componentsNumberARIMA <- ncol(object$states) - componentsNumberETS - length(object$initial$xreg);
    }
    else if(cesModel){
        componentsNumberETS <- componentsNumberETSSeasonal <- componentsNumberETSNonSeasonal <- 0;
        componentsNumberARIMA <- length(object$initial$nonseasonal);
        # If seasonal is formed via a matrix, this must be "simple" or a "full" model
        if(!is.null(object$initial$seasonal)){
            # If this is not a matrix then we have only one seasonal component
            if(is.matrix(object$initial$seasonal)){
                componentsNumberARIMA[] <- componentsNumberARIMA + nrow(object$initial$seasonal);
            }
            else{
                componentsNumberARIMA[] <- componentsNumberARIMA + 1;
            }
        }
    }
    else if(gumModel){
        componentsNumberETS <- componentsNumberETSSeasonal <- componentsNumberETSNonSeasonal <- 0;
        componentsNumberARIMA <- sum(orders(object));
    }
    else if(ssarimaModel){
        arimaOrders <- orders(object);
        lags <- lags(object);
        componentsNumberETS <- componentsNumberETSSeasonal <- componentsNumberETSNonSeasonal <- 0;
        componentsNumberARIMA <- max(arimaOrders$ar %*% lags + arimaOrders$i %*% lags, arimaOrders$ma %*% lags);
    }
    else if(sparmaModel){
        componentsNumberETS <- componentsNumberETSSeasonal <- componentsNumberETSNonSeasonal <- 0;
        componentsNumberARIMA <- length(modelLags(object));
    }
    else{
        if(!is.null(object$initial$seasonal)){
            if(is.list(object$initial$seasonal)){
                componentsNumberETSSeasonal <- length(object$initial$seasonal);
            }
            else{
                componentsNumberETSSeasonal <- 1;
            }
        }
        else{
            componentsNumberETSSeasonal <- 0;
        }
        componentsNumberETSNonSeasonal <- length(object$initial$level) + length(object$initial$trend);
        componentsNumberETS <- componentsNumberETSNonSeasonal + componentsNumberETSSeasonal;
        componentsNumberARIMA <- sum(substr(colnames(object$states),1,10)=="ARIMAState");
    }

    # See if constant is required
    constantRequired <- !is.null(object$constant);

    return(list(componentsNumberETS=componentsNumberETS,
                componentsNumberETSNonSeasonal=componentsNumberETSNonSeasonal,
                componentsNumberETSSeasonal=componentsNumberETSSeasonal,
                componentsNumberARIMA=componentsNumberARIMA,
                constantRequired=constantRequired))
}


etsChecker <- function(object){
    return(any(unlist(gregexpr("ETS",object$model))!=-1));
}

arimaChecker <- function(object){
    return(any(unlist(gregexpr("ARIMA",object$model))!=-1));
}

gumChecker <- function(object){
    return(smoothType(object)=="GUM");
}

ssarimaChecker <- function(object){
    return(smoothType(object)=="SSARIMA");
}

tbatsChecker <- function(object){
    return(smoothType(object)=="TBATS");
}

cesChecker <- function(object){
    return(smoothType(object)=="CES");
}

sparmaChecker <- function(object){
    return(smoothType(object)=="SpARMA");
}


#### The function that returns the eigen values for specified parameters ADAM ####
smoothEigens <- function(persistence, transition, measurement,
                         lagsModelAll, xregModel, obsInSample){
    # The names of the vector, or the row names of the matrix of the cost function
    persistenceNames <- if(is.null(dim(persistence))) names(persistence) else rownames(persistence);
    hasDelta <- any(substr(persistenceNames,1,5)=="delta");
    xregNumber <- sum(substr(persistenceNames,1,5)=="delta");
    constantRequired <- any(persistenceNames %in% c("constant","drift"));

    return(smoothEigensR(persistence, transition, measurement,
                         lagsModelAll, xregModel, obsInSample,
                         hasDelta, xregNumber, constantRequired));

    # lagsUnique <- unique(lagsModelAll);
    # lagsUniqueLength <- length(lagsUnique);
    # eigenValues <- vector("numeric", lagsUniqueLength);
    # # Check eigen values per unique component (unique lag)
    # #### !!!! Eigen values checks do not work for xreg. So, check the average condition
    # if(xregModel && any(substr(names(persistence),1,5)=="delta")){
    #     # We check the condition on average
    #     return(eigen((transition -
    #                       diag(as.vector(persistence)) %*%
    #                       t(measurementInverter(measurement[1:obsInSample,,drop=FALSE])) %*%
    #                       measurement[1:obsInSample,,drop=FALSE] / obsInSample),
    #                  symmetric=FALSE, only.values=TRUE)$values);
    # }
    # else{
    #     for(i in 1:lagsUniqueLength){
    #         eigenValues[which(lagsModelAll==lagsUnique[i])] <-
    #             eigen(transition[lagsModelAll==lagsUnique[i], lagsModelAll==lagsUnique[i], drop=FALSE] -
    #                       persistence[lagsModelAll==lagsUnique[i],,drop=FALSE] %*%
    #                       measurement[obsInSample,lagsModelAll==lagsUnique[i],drop=FALSE],
    #                   symmetric=FALSE, only.values=TRUE)$values
    #     }
    # }
    # return(eigenValues);
}


# Internal: OPG / BHHH covariance of the parameters. The observed Fisher
# Information (numerical Hessian of the log-likelihood) can be indefinite when a
# parameter sits at an active bound (e.g. a smoothing parameter estimated at 0),
# so its inverse is not a valid covariance. The OPG estimator J = sum_t s_t s_t'
# of the per-observation scores s_t = d(logLik_t)/d(theta) is PSD by
# construction and gives finite standard errors for boundary-but-identified
# parameters. Scores are obtained by central-differencing pointLik() (the
# per-observation log-density, which already dispatches over every distribution
# and model type) at parameter values perturbed via the model's own call, so the
# selected ETS/ARIMA structure and lags are preserved. Returns the covariance
# matrix, or NULL to signal the caller to fall back to the Hessian.
# Shared OPG assembly. Central-differences the per-observation log-likelihood
# over the estimated parameters, forms J = sum_t s_t s_t' (PSD by construction)
# and inverts it, dropping directions with (near-)zero information (the
# brokenVariables logic of the Hessian path). `perturbedPointLik(j, delta)` is an
# engine-specific closure that returns the per-observation log-likelihood vector
# for the model rebuilt with the j-th parameter perturbed by delta -- with
# j=NULL, delta=0 giving the base fit -- or NULL on failure. Indexing by position
# (not name) supports engines whose coefficients share names (seasonal CES).
# `parameterValues` is the named coefficient vector (for the step sizes and the
# result dimnames). A reproduction guard requires the base fit to reproduce the
# object's likelihood, so a refit that cannot rebuild the model falls back.
covarOPGCore <- function(object, parameterValues, perturbedPointLik,
                         stepSize=.Machine$double.eps^(1/4)){
    parametersNames <- names(parameterValues);
    nParam <- length(parameterValues);
    if(nParam==0 || object$loss!="likelihood"){
        return(NULL);
    }
    obsInSample <- nobs(object);

    baseLik <- perturbedPointLik(NULL, 0);
    if(is.null(baseLik) || length(baseLik)!=obsInSample ||
       !isTRUE(all.equal(sum(baseLik), as.numeric(logLik(object)), tolerance=1e-4))){
        return(NULL);
    }

    sideOK <- function(lik){
        return(!is.null(lik) && length(lik)==obsInSample && all(is.finite(lik)));
    }
    scores <- matrix(NA_real_, obsInSample, nParam);
    for(j in seq_len(nParam)){
        hStep <- stepSize*max(1, abs(parameterValues[j]));
        likUp <- perturbedPointLik(j, hStep);
        likDown <- perturbedPointLik(j, -hStep);
        upOK <- sideOK(likUp);
        downOK <- sideOK(likDown);
        # Central difference when both sides are valid; at an active bound one
        # side steps out of the feasible region (e.g. a negative persistence in
        # an occurrence link) and returns NaN, so fall back to the one-sided
        # difference against the reproduced base likelihood there.
        if(upOK && downOK){
            scores[,j] <- (likUp-likDown)/(2*hStep);
        }
        else if(upOK){
            scores[,j] <- (likUp-baseLik)/hStep;
        }
        else if(downOK){
            scores[,j] <- (baseLik-likDown)/hStep;
        }
        else{
            return(NULL);
        }
    }
    if(any(!is.finite(scores))){
        return(NULL);
    }

    J <- crossprod(scores);
    diagJ <- diag(J);
    # Drop parameters whose per-observation scores carry (near-)zero information
    # relative to the best-identified one: at a boundary MLE such a parameter is
    # only weakly identified (its OPG score is tiny at the optimum even though it
    # still enters the likelihood), so its OPG variance is enormous. Reporting an
    # infinite variance flags it as effectively unidentified -- a clearer signal
    # than a huge finite number, and it makes reapply()/reforecast() hold the
    # parameter at its estimate rather than inject nonsense-wide draws. Use
    # type="hessian" for a finite (still large) standard error there.
    keep <- diagJ > max(diagJ)*1e-10 & is.finite(diagJ);
    vcovMatrix <- matrix(Inf, nParam, nParam, dimnames=list(parametersNames, parametersNames));
    if(any(keep)){
        # The Moore-Penrose pseudo-inverse via the symmetric eigen-decomposition,
        # dropping the (near-)zero-eigenvalue directions: the inverse when J is
        # well conditioned, and for collinear parameters (e.g. both sides of omg at
        # a boundary) a pooled variance rather than a huge one. Still PSD. solve()
        # decides on singularity at the machine epsilon, where the last bits of the
        # LU decide, so it is not used
        eigenJ <- eigen(J[keep,keep,drop=FALSE], symmetric=TRUE);
        positive <- eigenJ$values > max(eigenJ$values)*1e-10;
        if(!any(positive)){
            return(NULL);
        }
        vectorsKeep <- eigenJ$vectors[,positive,drop=FALSE];
        vcovMatrix[keep,keep] <- vectorsKeep %*% (t(vectorsKeep)/eigenJ$values[positive]);
    }
    return(vcovMatrix);
}

# OPG covariance for the ETS / ARIMA family (adam and the state-space ARIMA
# engine ssarima). Initial states are estimated parameters ONLY for
# initial="optimal"; for backcasting / gradient / complete they are derived, so
# the score spans the dynamics (persistence / phi / arma) only and the initials
# are re-derived (via the model's own initialType) at each perturbed evaluation.
# CES / GUM / sparma have their own parameterisations and dedicated functions
# (covarOPGces / covarOPGgum / covarOPGsparma).
covarOPG <- function(object, stepSize=.Machine$double.eps^(1/4)){
    engine <- if(ssarimaChecker(object)){ "ssarima"; } else { "adam"; }

    initialType <- object$initialType;
    initialsEstimated <- identical(initialType, "optimal");
    persistenceNames <- names(object$persistence);
    armaAr <- object$arma$ar;
    armaMa <- object$arma$ma;
    initialList <- object$initial;
    xregInitNames <- names(initialList$xreg);

    modelLags <- object$lags;
    modelString <- modelType(object);
    seasonalTypeOPG <- substr(modelString, nchar(modelString), nchar(modelString));
    modelOrders <- if(!is.null(object$orders)){ object$orders; } else { NULL; }
    regressorsMode <- object$regressors;
    baseArma <- if(length(c(names(armaAr), names(armaMa)))>0){ object$arma; } else { list(); }
    baseInitialArg <- if(initialsEstimated){ initialList; } else { initialType; }

    # The parameter of the distribution (shape of dgnorm) and the
    # constant (or drift) of ARIMA, provided at their values in the refits
    baseOther <- object$other[intersect(names(object$other), c("shape","nu"))];
    baseConstant <- if(is.numeric(object$constant)){ object$constant; } else { NULL; }

    refit <- function(persistence, phi, arma, initialArg, other, constant){
        if(engine=="adam"){
            # The distribution and the ETS form are those of the model: the refit at the
            # estimates has to reproduce its likelihood
            args <- c(list(data=object$data, model=modelString, lags=modelLags,
                           persistence=persistence, phi=phi, initial=initialArg,
                           distribution=object$distribution, ets=object$ets,
                           h=0, FI=FALSE, silent=TRUE),
                      lapply(other, unname));
            if(!is.null(regressorsMode)){ args$regressors <- regressorsMode; }
            if(!is.null(constant)){ args$constant <- unname(constant); }
        }
        else{
            # ssarima: data argument is named `y`.
            args <- list(y=object$data, lags=modelLags, initial=initialArg,
                         h=0, FI=FALSE, silent=TRUE);
        }
        if(!is.null(modelOrders)){ args$orders <- modelOrders; }
        if(length(arma)>0){ args$arma <- arma; }
        modelLocal <- try(suppressWarnings(do.call(engine, args)), silent=TRUE);
        if(inherits(modelLocal,"try-error")){
            return(NULL);
        }
        # A perturbation out of the bounds gives non-finite values, handled by the core
        return(as.numeric(suppressWarnings(pointLik(modelLocal))));
    }

    parametersNames <- names(coef(object));
    perturbedPointLik <- function(j, delta){
        persistence <- object$persistence;
        phi <- object$phi;
        arma <- baseArma;
        initialArg <- baseInitialArg;
        other <- baseOther;
        constant <- baseConstant;
        if(!is.null(j)){
            nameJ <- parametersNames[j];
            # The constant first: the persistence of ARIMA has an element "drift" too
            if(nameJ %in% c("constant","drift") && !is.null(constant) && engine=="adam"){
                constant <- constant+delta;
            }
            else if(nameJ %in% persistenceNames){
                persistence[nameJ] <- persistence[nameJ]+delta;
            }
            else if(nameJ=="other" && length(other)==1 && engine=="adam"){
                other[[1]] <- other[[1]]+delta;
            }
            else if(nameJ=="phi"){
                phi <- phi+delta;
            }
            else if(nameJ %in% names(armaAr)){
                arma$ar[nameJ] <- arma$ar[nameJ]+delta;
            }
            else if(nameJ %in% names(armaMa)){
                arma$ma[nameJ] <- arma$ma[nameJ]+delta;
            }
            else if(initialsEstimated){
                if(nameJ=="level"){
                    initialArg$level <- initialArg$level+delta;
                }
                else if(nameJ=="trend"){
                    initialArg$trend <- initialArg$trend+delta;
                }
                else if(substr(nameJ,1,8)=="seasonal"){
                    idx <- as.integer(sub("^seasonal_?","",nameJ));
                    # Only the first m-1 seasonal indices are free: the last one
                    # is determined by the normalisation (sum = 0 additive,
                    # product = 1 multiplicative), which is exactly how the
                    # estimator parameterises them. The score must therefore be
                    # taken along the constrained direction (bump index idx, let
                    # the last slot absorb it), matching the Hessian, which
                    # differentiates in B space with the filler applied.
                    seasonalRenormalise <- function(seasonalValues){
                        seasonalValues[idx] <- seasonalValues[idx]+delta;
                        m <- length(seasonalValues);
                        if(seasonalTypeOPG=="M"){
                            seasonalValues[m] <- 1/prod(seasonalValues[-m]);
                        }
                        else{
                            seasonalValues[m] <- -sum(seasonalValues[-m]);
                        }
                        return(seasonalValues);
                    }
                    if(is.list(initialArg$seasonal)){
                        initialArg$seasonal[[1]] <- seasonalRenormalise(initialArg$seasonal[[1]]);
                    }
                    else{
                        initialArg$seasonal <- seasonalRenormalise(initialArg$seasonal);
                    }
                }
                else if(substr(nameJ,1,10)=="ARIMAState"){
                    idx <- as.integer(sub("^ARIMAState","",nameJ));
                    initialArg$arima[idx] <- initialArg$arima[idx]+delta;
                }
                else if(nameJ %in% xregInitNames){
                    initialArg$xreg[nameJ] <- initialArg$xreg[nameJ]+delta;
                }
                else{
                    return(NULL);
                }
            }
            else{
                return(NULL);
            }
        }
        return(refit(persistence, phi, arma, initialArg, other, constant));
    }

    return(covarOPGCore(object, coef(object), perturbedPointLik, stepSize));
}

# OPG covariance for CES. CES has its own parameterisation: the smoothing
# parameters are complex (a, and b for seasonal models) with the coefficients
# alpha_0 / alpha_1 = Re(a) / Im(a) (and beta_0 / beta_1 = Re(b) / Im(b)); the
# remaining coefficients are the initial states, stored in `profileInitial`.
# ces() re-fitted with model=<perturbed clone> holds all of them (it reads
# parameters$a, parameters$b and profileInitial), so the clone is perturbed
# directly. Mirrors how the CES Hessian FI is computed (via model=object).
covarOPGces <- function(object, stepSize=.Machine$double.eps^(1/4)){
    parameterValues <- coef(object);
    parametersNames <- names(parameterValues);
    aValue <- object$parameters$a;
    bValue <- object$parameters$b;
    seasonalityType <- object$seasonality;

    # The smoothing coefficients (alpha_0/alpha_1 = Re/Im of a, beta_0/beta_1 =
    # Re/Im of b) come first; the rest are initial states in profileInitial
    # (states x head lags). The seasonal initial coefficients are unnamed, so the
    # initials are mapped BY POSITION: the non-seasonal states (level, potential;
    # absent for seasonality="simple") are a single free value each, repeated
    # across the head columns -- perturbing one perturbs the whole row; the
    # seasonal states fill their rows across the head columns in column-major
    # order (verified against coef()).
    # seasonality="partial" carries a REAL b named "beta" (no _0/_1 suffix), so
    # match the prefix rather than the complex-pair suffix -- otherwise the
    # initial-state coefficients are indexed from the wrong offset and the
    # profileInitial lookup runs off the end.
    nSmoothing <- sum(grepl("^(alpha|beta)", parametersNames));
    profile <- object$profileInitial;
    nCol <- ncol(profile);
    nNonSeasonalRows <- if(identical(seasonalityType, "simple")){ 0L } else { 2L };
    seasonalRows <- if(nrow(profile)>nNonSeasonalRows){
                        (nNonSeasonalRows+1):nrow(profile);
                    } else { integer(0); }
    nSeasonalRows <- length(seasonalRows);

    # The profileInitial cells perturbed by the k-th initial coefficient.
    initialCells <- function(k){
        if(k<=nNonSeasonalRows){
            return(list(rows=k, cols=seq_len(nCol)));   # constant state -> whole row
        }
        ks <- k-nNonSeasonalRows;
        list(rows=seasonalRows[((ks-1) %% nSeasonalRows)+1],
             cols=((ks-1) %/% nSeasonalRows)+1);
    }

    perturbedPointLik <- function(j, delta){
        clone <- object;
        if(!is.null(j)){
            nameJ <- parametersNames[j];
            if(nameJ=="alpha_0"){
                clone$parameters$a <- complex(real=Re(aValue)+delta, imaginary=Im(aValue));
            }
            else if(nameJ=="alpha_1"){
                clone$parameters$a <- complex(real=Re(aValue), imaginary=Im(aValue)+delta);
            }
            else if(nameJ=="beta_0"){
                clone$parameters$b <- complex(real=Re(bValue)+delta, imaginary=Im(bValue));
            }
            else if(nameJ=="beta_1"){
                clone$parameters$b <- complex(real=Re(bValue), imaginary=Im(bValue)+delta);
            }
            else if(substr(nameJ,1,4)=="beta"){
                # seasonality="partial": b is real, one value per seasonal lag
                idx <- if(length(bValue)>1){ match(nameJ, parametersNames[grepl("^beta", parametersNames)]); } else { 1L; }
                bNew <- bValue;
                bNew[idx] <- bNew[idx]+delta;
                clone$parameters$b <- bNew;
            }
            else{
                cell <- initialCells(j-nSmoothing);
                clone$profileInitial[cell$rows, cell$cols] <-
                    clone$profileInitial[cell$rows, cell$cols]+delta;
            }
        }
        modelLocal <- try(suppressWarnings(
            ces(object$data, seasonality=seasonalityType, lags=object$lags,
                model=clone, h=0)), silent=TRUE);
        if(inherits(modelLocal,"try-error")){
            return(NULL);
        }
        # A perturbation out of the bounds gives non-finite values, handled by the core
        return(as.numeric(suppressWarnings(pointLik(modelLocal))));
    }

    return(covarOPGCore(object, parameterValues, perturbedPointLik, stepSize));
}

# OPG covariance for GUM. Its coefficients are the persistence g1..gK, the free
# transition matrix F<row><col> (row-major) and the initial states vt1..vtK
# (estimated only under initial="optimal"). Initials are perturbed as free
# parameters only for optimal, where the model is re-fitted from a perturbed
# clone (gum() reads persistence, transition and -- for the initials -- the
# coefficient vector B, the same mechanism the GUM Hessian FI uses). For
# backcasting / gradient / complete the initials are derived, so the score spans
# g / F only and the initials are re-derived by re-fitting with the perturbed
# persistence / transition provided and the model's own initialType.
covarOPGgum <- function(object, stepSize=.Machine$double.eps^(1/4)){
    parameterValues <- coef(object);
    parametersNames <- names(parameterValues);
    persistenceNames <- names(object$persistence);
    transitionDim <- ncol(object$transition);
    # The transition is filled by columns from its coefficients (the filler of gum())
    transitionNames <- grep("^F", parametersNames, value=TRUE);
    initialsEstimated <- identical(object$initialType, "optimal");

    perturbTransitionCell <- function(transition, nameJ, delta){
        k <- match(nameJ, transitionNames);
        transition[k] <- transition[k]+delta;
        return(transition);
    }

    perturbedPointLik <- function(j, delta){
        if(initialsEstimated){
            clone <- object;
            if(!is.null(j)){
                nameJ <- parametersNames[j];
                if(nameJ %in% persistenceNames){
                    clone$persistence[nameJ] <- clone$persistence[nameJ]+delta;
                }
                else if(substr(nameJ,1,1)=="F"){
                    clone$transition <- perturbTransitionCell(clone$transition, nameJ, delta);
                }
                else{
                    # Initial state (vt): held through the coefficient vector B.
                    clone$B[nameJ] <- clone$B[nameJ]+delta;
                }
            }
            modelLocal <- try(suppressWarnings(
                gum(object$data, orders=object$orders, lags=object$lags, type=object$type,
                    model=clone, h=0)), silent=TRUE);
        }
        else{
            # Re-derive the initials: perturb only the provided dynamics.
            persistence <- object$persistence;
            transition <- object$transition;
            if(!is.null(j)){
                nameJ <- parametersNames[j];
                if(nameJ %in% persistenceNames){
                    persistence[nameJ] <- persistence[nameJ]+delta;
                }
                else if(substr(nameJ,1,1)=="F"){
                    transition <- perturbTransitionCell(transition, nameJ, delta);
                }
                else{
                    return(NULL);
                }
            }
            modelLocal <- try(suppressWarnings(
                gum(object$data, orders=object$orders, lags=object$lags, type=object$type,
                    persistence=persistence, transition=transition,
                    initial=object$initialType, h=0)), silent=TRUE);
        }
        if(inherits(modelLocal,"try-error")){
            return(NULL);
        }
        # A perturbation out of the bounds gives non-finite values, handled by the core
        return(as.numeric(suppressWarnings(pointLik(modelLocal))));
    }

    return(covarOPGCore(object, parameterValues, perturbedPointLik, stepSize));
}

# OPG covariance for the sparse ARMA engine. The coefficients are the free AR
# (phi<k>) and MA (theta<k>) parameters and, under initial="optimal", the ARIMA
# state initials (initial1..initialN). sparma() holds provided arma coefficients
# (arEstimate=FALSE fills matF / vecG from them) and, for the initials, accepts
# the free state values directly (front-padded to the dense companion length
# internally), so the model is re-fitted with the perturbed arma / initials
# supplied. For backcasting / gradient / complete the initials are derived, so
# the score spans the arma parameters only and the initials are re-derived.
covarOPGsparma <- function(object, stepSize=.Machine$double.eps^(1/4)){
    parameterValues <- coef(object);
    parametersNames <- names(parameterValues);
    armaArNames <- names(object$arma$ar);
    armaMaNames <- names(object$arma$ma);
    initialsEstimated <- identical(object$initialType, "optimal");
    freeInitial <- parameterValues[grepl("^initial", parametersNames)];

    perturbedPointLik <- function(j, delta){
        arma <- object$arma;
        initialArg <- if(initialsEstimated){ as.numeric(freeInitial); } else { object$initialType; }
        if(!is.null(j)){
            nameJ <- parametersNames[j];
            if(nameJ %in% armaArNames){
                arma$ar[nameJ] <- arma$ar[nameJ]+delta;
            }
            else if(nameJ %in% armaMaNames){
                arma$ma[nameJ] <- arma$ma[nameJ]+delta;
            }
            else if(initialsEstimated && grepl("^initial", nameJ)){
                idx <- as.integer(sub("^initial", "", nameJ));
                initialArg[idx] <- initialArg[idx]+delta;
            }
            else{
                return(NULL);
            }
        }
        modelLocal <- try(suppressWarnings(
            sparma(object$data, orders=object$orders, arma=arma,
                   initial=initialArg, h=0)), silent=TRUE);
        if(inherits(modelLocal,"try-error")){
            return(NULL);
        }
        # A perturbation out of the bounds gives non-finite values, handled by the core
        return(as.numeric(suppressWarnings(pointLik(modelLocal))));
    }

    return(covarOPGCore(object, parameterValues, perturbedPointLik, stepSize));
}

# Re-fit a sparma model with its free coefficients set to `pars` (the arma
# phi/theta and, under initial="optimal", the ARIMA state initials), returning
# the fitted object or NULL on failure. sparma() holds the supplied arma and
# initials (see covarOPGsparma), so this reproduces the fit at `pars`.
sparmaModelAtParams <- function(object, pars){
    parametersNames <- names(coef(object));
    armaArNames <- names(object$arma$ar);
    armaMaNames <- names(object$arma$ma);
    initialsEstimated <- identical(object$initialType, "optimal");
    freeInitial <- coef(object)[grepl("^initial", parametersNames)];
    arma <- object$arma;
    initialArg <- if(initialsEstimated){ as.numeric(freeInitial); } else { object$initialType; }
    for(k in seq_along(pars)){
        nameJ <- parametersNames[k];
        if(nameJ %in% armaArNames){
            arma$ar[nameJ] <- pars[k];
        }
        else if(nameJ %in% armaMaNames){
            arma$ma[nameJ] <- pars[k];
        }
        else if(initialsEstimated && grepl("^initial", nameJ)){
            idx <- as.integer(sub("^initial", "", nameJ));
            initialArg[idx] <- pars[k];
        }
    }
    modelLocal <- try(suppressWarnings(
        sparma(object$data, orders=object$orders, arma=arma,
               initial=initialArg, h=0)), silent=TRUE);
    if(inherits(modelLocal,"try-error")){
        return(NULL);
    }
    return(modelLocal);
}

# Observed Fisher Information covariance for sparma. adam(model=<sparma>) chokes
# on the sparse-order ARIMA polynomial reconstruction (utils-adam.R ariPolynomial
# tail is NA), so the FI is built natively here: a central-difference numerical
# Hessian of the log-likelihood at the estimate, negated (the observed FI) and
# inverted. Reuses the same coefficient->refit map as the OPG path. Returns NULL
# (so vcov falls back) if any refit fails or the FI is singular.
covarFIsparma <- function(object, stepSize=.Machine$double.eps^(1/4)){
    parameterValues <- coef(object);
    parametersNames <- names(parameterValues);
    nParam <- length(parameterValues);
    if(nParam==0 || object$loss!="likelihood"){
        return(NULL);
    }
    logLikAt <- function(pars){
        modelLocal <- sparmaModelAtParams(object, pars);
        if(is.null(modelLocal)){
            return(NA_real_);
        }
        return(as.numeric(logLik(modelLocal)));
    }

    hStep <- stepSize*pmax(1, abs(parameterValues));
    f0 <- logLikAt(parameterValues);
    hessian <- matrix(NA_real_, nParam, nParam,
                      dimnames=list(parametersNames, parametersNames));
    for(i in seq_len(nParam)){
        pUp <- pDown <- parameterValues;
        pUp[i] <- pUp[i]+hStep[i];
        pDown[i] <- pDown[i]-hStep[i];
        hessian[i,i] <- (logLikAt(pUp)-2*f0+logLikAt(pDown))/(hStep[i]^2);
    }
    if(nParam>1){
        for(i in seq_len(nParam-1)){
            for(j in (i+1):nParam){
                pUU <- pUD <- pDU <- pDD <- parameterValues;
                pUU[i] <- pUU[i]+hStep[i]; pUU[j] <- pUU[j]+hStep[j];
                pUD[i] <- pUD[i]+hStep[i]; pUD[j] <- pUD[j]-hStep[j];
                pDU[i] <- pDU[i]-hStep[i]; pDU[j] <- pDU[j]+hStep[j];
                pDD[i] <- pDD[i]-hStep[i]; pDD[j] <- pDD[j]-hStep[j];
                value <- (logLikAt(pUU)-logLikAt(pUD)-logLikAt(pDU)+logLikAt(pDD))/
                    (4*hStep[i]*hStep[j]);
                hessian[i,j] <- hessian[j,i] <- value;
            }
        }
    }
    if(any(!is.finite(hessian))){
        return(NULL);
    }
    # Observed Fisher Information is the negative Hessian of the log-likelihood.
    vcovMatrix <- try(solve(-hessian), silent=TRUE);
    if(inherits(vcovMatrix,"try-error")){
        return(NULL);
    }
    dimnames(vcovMatrix) <- list(parametersNames, parametersNames);
    return(vcovMatrix);
}

# Mutate a fitted adam-family clone's structured parameter slot named nameJ by
# delta: the persistence (alpha/beta/gamma...), phi, arma (ar/ma) and -- only
# when the initials are estimated (initialType=="optimal") -- the initial states
# (level, trend, seasonal, ARIMAState, xreg). Returns the mutated clone, or NULL
# if nameJ is not a recognised free slot (e.g. an initial under a derived
# initialType, where the states are re-derived rather than held). Shared by the
# om / omg OPG, whose engines re-enter via model=<clone> reading these slots.
perturbAdamClone <- function(clone, nameJ, delta, initialsEstimated){
    persistenceNames <- names(clone$persistence);
    armaArNames <- names(clone$arma$ar);
    armaMaNames <- names(clone$arma$ma);
    xregInitNames <- names(clone$initial$xreg);
    if(nameJ %in% persistenceNames){
        clone$persistence[nameJ] <- clone$persistence[nameJ]+delta;
    }
    else if(nameJ=="phi"){
        clone$phi <- clone$phi+delta;
    }
    else if(nameJ %in% armaArNames){
        clone$arma$ar[nameJ] <- clone$arma$ar[nameJ]+delta;
    }
    else if(nameJ %in% armaMaNames){
        clone$arma$ma[nameJ] <- clone$arma$ma[nameJ]+delta;
    }
    else if(initialsEstimated){
        if(nameJ=="level"){
            clone$initial$level <- clone$initial$level+delta;
        }
        else if(nameJ=="trend"){
            clone$initial$trend <- clone$initial$trend+delta;
        }
        else if(substr(nameJ,1,8)=="seasonal"){
            idx <- as.integer(sub("^seasonal_?","",nameJ));
            if(is.list(clone$initial$seasonal)){
                clone$initial$seasonal[[1]][idx] <- clone$initial$seasonal[[1]][idx]+delta;
            }
            else{
                clone$initial$seasonal[idx] <- clone$initial$seasonal[idx]+delta;
            }
        }
        else if(substr(nameJ,1,10)=="ARIMAState"){
            idx <- as.integer(sub("^ARIMAState","",nameJ));
            clone$initial$arima[idx] <- clone$initial$arima[idx]+delta;
        }
        else if(nameJ %in% xregInitNames){
            clone$initial$xreg[nameJ] <- clone$initial$xreg[nameJ]+delta;
        }
        else{
            return(NULL);
        }
    }
    else{
        return(NULL);
    }
    return(clone);
}

# OPG covariance for the occurrence model om(). om is an adam occurrence model
# (Bernoulli pointLik: log p when o_t=1, log(1-p) otherwise) that re-enters via
# model=<fitted object>, reading its structured persistence / phi / arma /
# initial slots and skipping the optimiser. The clone is perturbed one slot at a
# time and re-fitted; under initial="optimal" the held initials are perturbed as
# free parameters, while for backcasting / complete / gradient they are absent
# from coef() and re-derived, so the score spans the dynamics only.
covarOPGom <- function(object, stepSize=.Machine$double.eps^(1/4)){
    parameterValues <- coef(object);
    parametersNames <- names(parameterValues);
    initialsEstimated <- identical(object$initialType, "optimal");

    perturbedPointLik <- function(j, delta){
        clone <- object;
        if(!is.null(j)){
            clone <- perturbAdamClone(clone, parametersNames[j], delta, initialsEstimated);
            if(is.null(clone)){
                return(NULL);
            }
        }
        modelLocal <- try(suppressWarnings(
            om(object$data, model=clone, h=0, formula=formula(object))), silent=TRUE);
        if(inherits(modelLocal,"try-error")){
            return(NULL);
        }
        # A perturbation out of the bounds gives non-finite values, handled by the core
        return(as.numeric(suppressWarnings(pointLik(modelLocal))));
    }

    return(covarOPGCore(object, parameterValues, perturbedPointLik, stepSize));
}

# OPG covariance for the coupled general occurrence model omg(). The two ETS
# occurrence sub-models A and B are estimated jointly against a single coupled
# Bernoulli probability, so the parameter vector is the concatenation of the
# sub-model coefficient vectors c(modelA$B, modelB$B) and the per-observation
# score is of that shared coupled likelihood. omg re-enters via model=<clone>,
# reading each sub-model's B, so the joint vector is perturbed one coefficient
# at a time (routed to modelA$B or modelB$B by the A/B split) and re-fitted.
covarOPGomg <- function(object, stepSize=.Machine$double.eps^(1/4)){
    bA <- object$modelA$B;
    bB <- object$modelB$B;
    nA <- length(bA);
    parameterValues <- c(bA, bB);
    yData <- object$modelA$data;

    perturbedPointLik <- function(j, delta){
        clone <- object;
        # The refit takes its bounds from the sub-models: switched off, so that a
        # perturbation at a boundary is not a 1e+300 wall
        clone$modelA$bounds <- clone$modelB$bounds <- "none";
        if(!is.null(j)){
            if(j<=nA){
                clone$modelA$B[j] <- clone$modelA$B[j]+delta;
            }
            else{
                clone$modelB$B[j-nA] <- clone$modelB$B[j-nA]+delta;
            }
        }
        modelLocal <- try(suppressWarnings(omg(yData, model=clone, h=0)), silent=TRUE);
        if(inherits(modelLocal,"try-error")){
            return(NULL);
        }
        # A perturbation out of the bounds gives non-finite values, handled by the core
        return(as.numeric(suppressWarnings(pointLik(modelLocal))));
    }

    return(covarOPGCore(object, parameterValues, perturbedPointLik, stepSize));
}
