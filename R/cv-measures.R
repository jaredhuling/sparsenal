# Per-family cross-validation loss measures.
#
# `cv_measure()` maps a held-out response and a matrix of RESPONSE-scale
# predictions (mu-hat, one column per lambda) to a numeric loss vector (one
# entry per lambda). The measure direction (smaller-better vs larger-better)
# is handled by the caller via `cv_measure_decreasing()`.

# Resolve a family specification (string, generator, or family object) to its
# canonical family-name string ("gaussian", "binomial", "poisson", ...), to
# match the `$family` slot stored on a `sparsenal` object.
cv_family_name <- function(family) {
  if (is.character(family)) return(family)
  if (is.function(family)) family <- family()
  # Negative binomial objects are "negbin"; Tweedie objects "Tweedie", or the
  # stats family for var.power 0, 1, 2 and 3 (see .family_name).
  if (inherits(family, "family")) return(as.vector(.family_name(family)))
  stop("`family` must be a family name, family generator, or family object")
}

# Measures allowed per family. "default" is always allowed (resolved later).
.cv_allowed_measures <- list(
  gaussian = c("default", "mse", "mae", "deviance"),
  binomial = c("default", "mse", "mae", "deviance", "class", "auc"),
  poisson  = c("default", "mse", "mae", "deviance"),
  Gamma    = c("default", "mse", "mae", "deviance"),
  inverse.gaussian = c("default", "mse", "mae", "deviance"),
  negbin   = c("default", "mse", "mae", "deviance"),
  Tweedie  = c("default", "mse", "mae", "deviance")
)

# Resolve "default" to the family's canonical measure.
.cv_default_measure <- c(gaussian = "mse", binomial = "deviance",
                         poisson = "deviance", Gamma = "deviance",
                         inverse.gaussian = "deviance", negbin = "deviance",
                         Tweedie = "deviance")

# Held-out deviance matrix (n x nl) of a family object's own unit deviance
# (inverse Gaussian, fixed-theta negative binomial, Tweedie), one column per
# lambda. A zero or negative predicted mean (outside every one of these
# families' domains) is clamped to 1e-10, as for the Poisson and Gamma, unless
# clamp = FALSE (cross-validation, whose held-out means are checked first:
# .cv_fold_loss).
.family_deviance_matrix <- function(y, mu, family, clamp = TRUE) {
  mu <- as.matrix(mu)
  if (clamp) mu <- pmax(mu, 1e-10)
  one <- rep(1, length(y))
  out <- matrix(0, length(y), ncol(mu))
  for (j in seq_len(ncol(mu))) out[, j] <- family$dev.resids(y, mu[, j], one)
  out
}

# Held-out loss for family = "negbin" (theta estimated separately at each
# lambda): -2 times the negative binomial log-likelihood at that lambda's own
# theta, so that columns fitted with different theta are on one scale (the
# deviance's saturated term depends on theta). theta has one entry per column.
# The lgamma form (.nb_loglik_obs) keeps non-integer y finite, as in MASS.
.negbin_m2loglik_matrix <- function(y, mu, theta, clamp = TRUE) {
  mu <- as.matrix(mu)
  if (clamp) mu <- pmax(mu, 1e-10)
  out <- matrix(0, length(y), ncol(mu))
  for (j in seq_len(ncol(mu)))
    out[, j] <- -2 * .nb_loglik_obs(y, mu[, j], theta[j])
  out
}

#' Resolve and validate `type.measure` for a family
#'
#' Returns the concrete measure name (never `"default"`).
#'
#' @param family family specification (string, generator, or family object).
#' @param type.measure requested measure, or `"default"`.
#' @return the resolved measure name.
#' @keywords internal
cv_resolve_measure <- function(family, type.measure) {
  fam <- cv_family_name(family)
  allowed <- .cv_allowed_measures[[fam]]
  if (is.null(allowed))
    stop(sprintf("cross-validation measures are not defined for family '%s'", fam))
  type.measure <- match.arg(type.measure, allowed)
  if (identical(type.measure, "default")) type.measure <- .cv_default_measure[[fam]]
  type.measure
}

# Is smaller cvm better for this (resolved) measure? AUC is the only
# larger-is-better measure.
cv_measure_decreasing <- function(type.measure) {
  !identical(type.measure, "auc")
}

# Human-readable label for a resolved measure (for `$name`).
cv_measure_name <- function(type.measure) {
  switch(type.measure,
         mse      = "Mean-Squared Error",
         mae      = "Mean Absolute Error",
         deviance = "Deviance",
         class    = "Misclassification Error",
         auc      = "AUC",
         type.measure)
}

# Stable binomial unit deviance for a response vector and an n x nl matrix of
# response-scale probabilities.  Clip only values that cannot be represented
# inside the open unit interval: an arbitrary modelling clamp (formerly 1e-5)
# makes every more-extreme prediction look equally bad.  `log1p(-p)` retains
# relative accuracy near one.
.binomial_deviance <- function(y, mu) {
  muc <- pmin(pmax(as.matrix(mu), .Machine$double.xmin),
              1 - .Machine$double.eps)
  -2 * (as.numeric(y) * log(muc) +
          (1 - as.numeric(y)) * log1p(-muc))
}

# Simple rank-based AUC for a binary response y in {0,1} and scores `score`.
# Uses the Mann-Whitney U identity (ties handled via mid-ranks). Returns NA if
# y is single-class.
.cv_auc <- function(y, score, weights = NULL) {
  w <- if (is.null(weights)) rep(1, length(y)) else as.numeric(weights)
  w1 <- sum(w[y == 1]); w0 <- sum(w[y == 0])
  if (w1 <= 0 || w0 <= 0) return(NA_real_)
  pair_mass <- w1*w0
  if (!is.finite(pair_mass) || pair_mass==0) {
    # AUC is invariant to rescaling each class's weights. Separate class
    # normalization also preserves a small class when the other is very large.
    for (value in c(0,1)) {
      ind <- y==value
      w[ind] <- w[ind]/max(w[ind])
      w[ind] <- w[ind]/sum(w[ind])
    }
    w1 <- w0 <- 1
  }
  ord <- order(score)
  ys <- y[ord]; ss <- score[ord]; ws <- w[ord]
  groups <- split(seq_along(ss), cumsum(c(TRUE, diff(ss) != 0)))
  neg_below <- 0
  wins <- 0
  for (idx in groups) {
    pos <- sum(ws[idx][ys[idx] == 1])
    neg <- sum(ws[idx][ys[idx] == 0])
    wins <- wins + pos * (neg_below + 0.5 * neg)
    neg_below <- neg_below + neg
  }
  wins / (w1 * w0)
}

# Weighted mean over held-out rows of each column of the loss matrix z, with
# validated prior weights w: crossprod(w, z) / sum(w).
.cv_wmean <- function(z, w) {
  result <- as.numeric(crossprod(w, z)) / sum(w)
  keep <- w > 0
  # Preserve ordinary finite arithmetic. Normalize only when multiplying
  # finite losses by raw prior weights overflows or completely underflows.
  bad <- !is.finite(result)
  for (j in which(result == 0 & !bad)) {
    values <- z[keep,j]
    bad[j] <- any(values!=0) && all(w[keep]*values==0)
  }
  if (any(bad)) {
    alpha <- w[keep] / max(w[keep])
    alpha <- alpha / sum(alpha)
    for (j in which(bad)) {
      values <- z[keep,j]
      if (all(is.finite(values))) result[j] <- sum(alpha * values)
    }
  }
  result
}

#' Cross-validation loss measures
#'
#' Computes a per-lambda loss vector from held-out responses and a matrix of
#' response-scale (mu-hat) predictions.
#'
#' @param y held-out response vector (length n_test).
#' @param pred_response n_test x nl matrix of response-scale predictions.
#' @param family family specification (string, generator, or family object).
#' @param type.measure resolved measure name (no "default"); use
#'   [cv_resolve_measure()] first.
#' @param weights optional nonnegative held-out prior weights.
#' @param theta negative binomial theta per column (`family = "negbin"`).
#' @param clamp whether Poisson, Gamma, inverse Gaussian, negative binomial and
#'   Tweedie means are clamped to at least 1e-10 (default); cross-validation
#'   checks its held-out means first and passes `FALSE`.
#' @return numeric vector of length `ncol(pred_response)`.
#' @keywords internal
cv_measure <- function(y, pred_response, family, type.measure, weights = NULL,
                       theta = NULL, clamp = TRUE) {
  fam <- cv_family_name(family)
  mu  <- as.matrix(pred_response)
  y   <- as.numeric(y)
  nl  <- ncol(mu)
  w <- if (is.null(weights)) rep(1, length(y)) else as.numeric(weights)
  if (length(w) != length(y))
    stop("weights must have the same length as the held-out response")
  if (anyNA(w) || any(!is.finite(w)) || any(w < 0) || sum(w) <= 0)
    stop("held-out weights must be finite, nonnegative, and have positive sum")
  wmean <- function(z) .cv_wmean(z, w)

  if (identical(type.measure, "mse"))
    return(wmean((y - mu)^2))
  if (identical(type.measure, "mae"))
    return(wmean(abs(y - mu)))

  if (identical(type.measure, "deviance")) {
    if (fam == "gaussian") return(wmean((y - mu)^2))
    if (fam == "binomial") {
      return(wmean(.binomial_deviance(y, mu)))
    }
    if (fam == "poisson") {
      # 2[y log(y/mu) - (y - mu)]; the y log(y/mu) term -> 0 as y -> 0.
      # Clamp mu away from 0 so log(y/mu) and the loss stay finite when a
      # predicted mean is (numerically) zero while y > 0.
      if (clamp) mu <- pmax(mu, 1e-10)
      # ifelse's output length follows its condition. A length-n condition
      # silently retained only the first column of this n x path log term.
      ylogy <- matrix(0,nrow(mu),ncol(mu))
      positive <- y>0
      ylogy[positive,] <- y[positive]*log(y[positive]/mu[positive,,drop=FALSE])
      dev <- 2 * (ylogy - (y - mu))
      return(wmean(dev))
    }
    if (fam == "Gamma") {
      # Gamma unit deviance: 2[-log(y/mu) + (y - mu)/mu]. y is strictly
      # positive for a Gamma outcome (no y = 0 boundary case to guard,
      # unlike Poisson); clamp mu away from 0 only to protect against a
      # pathological near-zero prediction on the held-out fold (clamp = FALSE:
      # cross-validation, which checks its held-out means first).
      if (clamp) mu <- pmax(mu, 1e-10)
      dev <- 2 * (-log(y / mu) + (y - mu) / mu)
      return(wmean(dev))
    }
    if (fam == "negbin" && is.character(family)) {
      if (is.null(theta) || length(theta) != nl)
        stop("family = 'negbin' held-out loss needs the fitted theta at each lambda")
      return(wmean(.negbin_m2loglik_matrix(y, mu, theta, clamp = clamp)))
    }
    if (fam %in% c("negbin", "Tweedie", "inverse.gaussian"))
      return(wmean(.family_deviance_matrix(y, mu, .fit_family_object(family), clamp = clamp)))
    stop(sprintf("deviance measure not defined for family '%s'", fam))
  }

  if (identical(type.measure, "class")) {
    if (fam != "binomial")
      stop("type.measure = 'class' is only defined for the binomial family")
    return(wmean((mu > 0.5) != (y == 1)))
  }

  if (identical(type.measure, "auc")) {
    if (fam != "binomial")
      stop("type.measure = 'auc' is only defined for the binomial family")
    return(vapply(seq_len(nl), function(j) .cv_auc(y, mu[, j], w), numeric(1)))
  }

  stop(sprintf("unknown type.measure '%s'", type.measure))
}
