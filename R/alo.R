# Approximate Leave-One-Out (ALO) cross-validation curve.
#
# Computes the whole leave-one-out CV curve from a SINGLE full-data fit plus the
# active-set leverage diagonal H_ii (exported via `.alo_leverage_cpp`). For each
# lambda column and each observation i, one Newton step on the active-set fit
# gives the held-out predicted response mu-hat_{/i}; `cv_measure()` then maps the
# matrix of mu-hat_{/i} to a per-lambda loss exactly as the exact K-fold path
# does. See Rahnama Rad & Maleki (2020, JRSS-B) and Auddy et al. (2023, arXiv:2310.17629v1) for the
# one-Newton-step ALO derivation.

# Map a (possibly normalized) family spec to the integer code expected by
# `.alo_leverage_cpp` (0 = gaussian, 1 = binomial, 2 = poisson, 3 = Gamma/log,
# 4 = Gamma/inverse, 5 = Gamma/identity). The R wrapper supplies observed
# curvature and fitted means from the actual family/link, overriding this
# minimal native mapping for noncanonical links.
.alo_family_code <- function(family) {
  fam <- cv_family_name(family)
  if (identical(fam, "Gamma")) {
    fam_obj <- if (is.character(family)) get(family)()
              else if (is.function(family)) family()
              else family
    link <- fam_obj$link
    return(switch(link,
                  log      = 3L,
                  inverse  = 4L,
                  identity = 5L,
                  stop(sprintf(
                    "ALO is not implemented for family 'Gamma' with link '%s' (supported: log, inverse, identity).",
                    link)))
    )
  }
  switch(fam,
         gaussian = 0L,
         binomial = 1L,
         poisson  = 2L,
         stop(sprintf("ALO is not implemented for family '%s'", fam)))
}

#' Approximate-Leave-One-Out CV curve from one full-data fit
#'
#' Builds the leave-one-out CV curve over a `sparsenal` fit's lambda grid using
#' the one-Newton-step ALO approximation, avoiding any refitting. Returns the
#' per-lambda mean loss (`cvm`), its across-observation standard error (`cvsd`),
#' and a leverage-based reliability guard.
#'
#' @param full a fitted `sparsenal` object (the full-data fit).
#' @param x design matrix (n x p) used for `full`.
#' @param y response vector (length n).
#' @param weights optional prior weights (length n), which must match the fitted
#'   model; defaults to its prior weights, or 1 when the model has none.
#' @param family not used; the fitted family and link are used.
#' @param D not used; the fitted difference matrix is used.
#' @param gamma not used; the fitted generalized-lasso ratio
#'   is used.
#' @param type.measure resolved loss measure (no "default"); use
#'   [cv_resolve_measure()] first.
#' @return a list with `cvm`, `cvsd`, `max_Hii` (per-lambda max leverage), and
#'   `reliable` (logical: FALSE if any lambda has leverage near 1 or curvature/fit diagnostics fail).
#' @keywords internal
alo_curve <- function(full, x, y, weights = NULL, family = "gaussian",
                      D = NULL, gamma = 0, type.measure = "mse") {
  x <- .validate_x(x,preserve_sparse=TRUE); y <- as.numeric(y); n <- nrow(x)
  spec <- full$fit_spec
  if (is.null(spec)) stop("Refit this model before computing ALO.",call.=FALSE)
  if (!is.null(spec$capability)) .require_capability(spec$capability,"alo")
  resolved <- spec$resolved %||% full
  family <- spec$family
  if (is.null(weights)) weights <- spec$weights
  if (is.null(weights)) weights <- rep(1,n)
  weights <- as.numeric(weights)
  loss_weights <- weights
  if (!full$penalty %in% c("genlasso","groupfused"))
    loss_weights <- weights*n/sum(weights)
  offset <- if (is.null(spec$offset)) rep(0,n) else spec$offset
  eta <- sweep(as.matrix(x %*% full$beta),2,full$a0,"+") + offset
  bounded <- (family$family=="binomial" && family$link=="log") ||
    (family$family=="poisson" && family$link %in% c("identity","sqrt"))
  # Current ALO geometry omits active predictor-domain constraints. Tiny
  # interior polishing does not make a boundary optimum an interior fit.
  boundary <- if (family$family=="binomial") -eta else eta
  if (bounded && any(boundary <= 1e-7*(1+max(abs(eta))))) {
    return(list(cvm=rep(NA_real_,ncol(eta)),cvsd=rep(NA_real_,ncol(eta)),
      max_Hii=rep(NA_real_,ncol(eta)),reliable=FALSE,
      reason="active likelihood-domain boundary; use explicit cross-validation"))
  }
  geometry <- .alo_loss_geometry(eta,y,family,loss_weights)

  Dc <- NULL
  if (identical(full$penalty,"genlasso")) {
    D <- resolved$D
    # Both nonsmooth penalties constrain the active tangent space. Adding
    # gamma*I includes the zero-coordinate constraints of sparse fusion.
    if (full$gamma>0) D <- rbind(full$gamma*Matrix::Diagonal(ncol(x)),D)
    Dc <- methods::as(methods::as(D,"CsparseMatrix"),"dgCMatrix")
  }
  sgl_groups <- sgl_gw <- sgl_lam2 <- sgl_colmap <- gf_dgroups <- gf_lam <- NULL
  beta_alo <- full$beta
  if (identical(full$penalty,"sgl")) {
    sgl_gw <- as.numeric(resolved$group.weights)
    sgl_lam2 <- n*(1-full$alpha)*full$lambda
    if (!is.null(full$gamma) && is.list(full$groups)) {
      sgl_groups <- as.integer(resolved$gid)
      sgl_colmap <- as.integer(resolved$colmap)
      beta_alo <- as.matrix(full$gamma)
    } else sgl_groups <- as.integer(resolved$groups)
  }
  if (identical(full$penalty,"groupfused")) {
    Dc <- methods::as(methods::as(resolved$D,"CsparseMatrix"),"dgCMatrix")
    gf_dgroups <- as.integer(resolved$d.groups)
    sgl_gw <- as.numeric(resolved$group.weights)
    gf_lam <- full$lambda
  }

  info <- .alo_leverage_cpp(x,y,beta_alo,full$a0,loss_weights,
    .alo_family_code(family),Dc,0,spec$intercept,1e-8,
    groups=sgl_groups,group_weights=sgl_gw,lam2=sgl_lam2,colmap_r=sgl_colmap,
    dgroups=gf_dgroups,lam_gf=gf_lam,mu_override=geometry$mu,
    curvature_override=geometry$curvature,beta_scale=spec$scale,
    sparse_group=identical(full$penalty,"sgl") && full$alpha>0)
  H <- info$H
  # Sherman-Morrison applied to the observed loss Hessian. Q_i is the
  # unweighted quadratic form z_i' Hessian^{-1} z_i; H_i = curvature_i*Q_i.
  # Keeping Q separate also handles zero or negative individual curvature.
  eta_loo <- eta + geometry$score*info$Q/(1-H)
  mu_loo <- matrix(family$linkinv(as.numeric(eta_loo)),nrow=n)
  valid <- all(is.finite(H)) && all(is.finite(mu_loo)) &&
           all(family$valideta(as.numeric(eta_loo))) &&
           all(family$validmu(as.numeric(mu_loo)))
  max_Hii <- apply(H,2,max)
  reasons <- character()
  if (!all(full$certified)) reasons <- c(reasons,"uncertified full-data solution")
  if (!valid) reasons <- c(reasons,"singular curvature or invalid held-out prediction")
  if (any(max_Hii>1-1e-3,na.rm=TRUE)) reasons <- c(reasons,"max leverage near 1")
  reliable <- length(reasons)==0L

  if (!valid)
    return(list(cvm=rep(NA_real_,ncol(H)),cvsd=rep(NA_real_,ncol(H)),
                max_Hii=max_Hii,reliable=FALSE,reason=paste(reasons,collapse="; "),
                H=H,mu_loo=mu_loo,curvature=geometry$curvature))

  cvm <- cv_measure(y,mu_loo,family,type.measure,weights=weights)
  losses <- .alo_per_obs_loss(y,mu_loo,family,type.measure)
  mass <- sum(weights); squares <- sum(weights^2)
  denom <- mass-squares/mass
  n_eff <- mass^2/squares
  cvsd <- vapply(seq_len(ncol(losses)),function(j) {
    if (identical(type.measure,"auc")) return(0)
    center <- sum(weights*losses[,j])/mass
    sqrt(sum(weights*(losses[,j]-center)^2)/denom/n_eff)
  },numeric(1))
  list(cvm=cvm,cvsd=cvsd,max_Hii=max_Hii,reliable=reliable,
       reason=paste(reasons,collapse="; "),H=H,mu_loo=mu_loo,
       curvature=geometry$curvature)
}

# Derivatives of half unit deviance with respect to the actual linear predictor.
# For noncanonical links the observed Hessian includes a residual term that
# Fisher/IRLS curvature omits. Dispersion is excluded, matching the fit objective.
.alo_loss_geometry <- function(eta,y,family,weights) {
  n <- nrow(eta)
  ev <- as.numeric(eta)
  mu <- family$linkinv(ev)
  dmu <- family$mu.eta(ev)
  ddmu <- switch(family$link,
    identity=rep(0,length(ev)), log=mu, inverse=2*mu^3, sqrt=rep(2,length(ev)),
    logit=dmu*(1-2*mu), probit=-ev*stats::dnorm(ev),
    cloglog=exp(ev-exp(ev))*(1-exp(ev)),
    stop(sprintf("ALO derivatives are unavailable for link '%s'",family$link),call.=FALSE))
  variance <- family$variance(mu)
  dvar <- switch(family$family,gaussian=rep(0,length(ev)),
    binomial=1-2*mu,poisson=rep(1,length(ev)),Gamma=2*mu,
    stop("ALO derivatives are unavailable for this family",call.=FALSE))
  residual <- mu-rep(y,ncol(eta))
  score <- residual*dmu/variance
  curvature <- dmu^2/variance + residual*(ddmu/variance-dmu^2*dvar/variance^2)
  list(mu=matrix(mu,nrow=n),score=matrix(score,nrow=n)*weights,
       curvature=matrix(curvature,nrow=n)*weights)
}

# Per-observation loss matrix (n x nl) matching cv_measure's column means.
# cvm[j] == mean over rows of per_obs_loss[, j]. Used only for the across-obs SE.
.alo_per_obs_loss <- function(y, mu, family, type.measure) {
  fam <- cv_family_name(family)
  mu  <- as.matrix(mu)
  y   <- as.numeric(y)

  if (identical(type.measure, "mse"))
    return((y - mu)^2)
  if (identical(type.measure, "mae"))
    return(abs(y - mu))

  if (identical(type.measure, "deviance")) {
    if (fam == "gaussian") return((y - mu)^2)
    if (fam == "binomial") {
      return(.binomial_deviance(y, mu))
    }
    if (fam == "poisson") {
      mu <- pmax(mu, 1e-10)
      ylogy <- ifelse(y > 0, y * log(y / mu), 0)
      return(2 * (ylogy - (y - mu)))
    }
    if (fam == "Gamma") {
      # Matches cv_measure()'s Gamma unit-deviance formula exactly (R/cv-measures.R).
      mu <- pmax(mu, 1e-10)
      return(2 * (-log(y / mu) + (y - mu) / mu))
    }
    stop(sprintf("deviance measure not defined for family '%s'", fam))
  }

  if (identical(type.measure, "class")) {
    if (fam != "binomial")
      stop("type.measure = 'class' is only defined for the binomial family")
    return((mu > 0.5) != (y == 1))
  }

  if (identical(type.measure, "auc")) {
    # AUC is a rank statistic over the whole sample, not a per-observation loss;
    # fall back to a constant column so the SE is 0 (selection still uses cvm).
    nl <- ncol(mu)
    return(matrix(0.0, length(y), nl))
  }

  stop(sprintf("unknown type.measure '%s'", type.measure))
}
