# Map an R family spec (string or family object) to a native fglm code + params,
# with R-callback closures for the FAM_UNKNOWN fallback path.
# Codes mirror the FamilyCode enum in inst/include/families.h.
.glm_family_codes <- c(
  "gaussian.identity" = 0L, "gaussian.log" = 1L, "gaussian.inverse" = 2L,
  "binomial.logit" = 3L, "binomial.probit" = 4L, "binomial.cloglog" = 5L,
  "binomial.log" = 6L,
  "poisson.log" = 7L, "poisson.identity" = 8L, "poisson.sqrt" = 9L,
  "Gamma.log" = 10L, "Gamma.inverse" = 11L, "Gamma.identity" = 12L,
  "inverse.gaussian.1/mu^2" = 13L, "inverse.gaussian.inverse" = 16L,
  "negbin.log" = 17L,
  "Tweedie.log" = 20L, "Tweedie.inverse" = 22L
)

# Family/link pairs with native C++ codes (families.h: inverse Gaussian log 14
# and identity 15, negative binomial sqrt 18 and identity 19, Tweedie identity
# 21 and sqrt 23) that are refused because their loss is not convex in the
# linear predictor (.family_eta_convex): their fits could carry only a
# stationarity residual, and those at the mu = 0 boundary could not be
# certified . The Tweedie log and inverse links
# are refused for the powers at which they are not convex (glm_family_spec).
.refused_family_keys <- c("inverse.gaussian.log", "inverse.gaussian.identity",
                          "negbin.sqrt", "negbin.identity",
                          "Tweedie.identity", "Tweedie.sqrt")

.refused_family_error <- function(fname, link, var_power = NA_real_) {
  use <- switch(fname,
    negbin = "the log link (MASS::negative.binomial(theta, link = \"log\"))",
    inverse.gaussian = "the \"1/mu^2\" or \"inverse\" link",
    Tweedie = if (var_power <= 2) "the log link (link.power = 0)" else
      if (var_power <= 3) "the inverse link (link.power = -1)" else
        "a var.power of at most 3 (no link is convex for var.power > 3)",
    "the log link")
  stop(sprintf(paste0("family/link '%s/%s'%s is not supported: its loss is not convex ",
                      "in the linear predictor, so its fits, in particular those at the ",
                      "mu = 0 boundary, cannot be certified. Use %s."),
               fname, link,
               if (identical(fname, "Tweedie")) sprintf(" (var.power = %g)", var_power) else "",
               use), call. = FALSE)
}

# Family name used by the code table: a MASS::negative.binomial(theta) object
# (family "Negative Binomial(theta)") is "negbin"; a statmod::tweedie() object
# is "Tweedie" (Tweedie objects with var.power 0, 1, 2 or 3 are mapped to the
# stats families by glm_family_spec and never reach the table as Tweedie).
.native_family_name <- function(family) {
  nm <- family$family
  if (is.character(nm) && length(nm) == 1L && startsWith(nm, "Negative Binomial("))
    return("negbin")
  nm
}

# Family and link parts of a .glm_family_codes key ("inverse.gaussian.log" is
# family "inverse.gaussian", link "log"; no link name contains a dot).
.family_key_family <- function(key) sub("\\.[^.]*$", "", key)
.family_key_link <- function(key) sub("^.*\\.", "", key)

# A representative family object for a .glm_family_codes key, or NULL when the
# constructing package (MASS, statmod) is not installed.
.family_from_key <- function(key) {
  fam <- .family_key_family(key); link <- .family_key_link(key)
  if (identical(fam, "negbin"))
    return(if (requireNamespace("MASS", quietly = TRUE))
      MASS::negative.binomial(1, link = link))
  if (identical(fam, "Tweedie")) {
    if (!requireNamespace("statmod", quietly = TRUE)) return(NULL)
    # a power at which the link is convex (log: 1.5, inverse: 2.5)
    lp <- c(log = 0, inverse = -1)[[link]]
    return(statmod::tweedie(var.power = if (lp == 0) 1.5 else 2.5, link.power = lp))
  }
  get(fam, envir = asNamespace("stats"))(link)
}

# theta of a MASS::negative.binomial() object (stored as .Theta in the
# closure environment of its variance function).
.nb_theta <- function(family) {
  # .Theta lives in the closure environment shared by the family's callbacks;
  # read it from the first that has it, so a replaced callback is caught by
  # .validate_native_family rather than here.
  th <- NA_real_
  for (cb in c("variance", "dev.resids", "aic", "validmu")) {
    env <- if (is.function(family[[cb]])) environment(family[[cb]])
    if (!is.null(env) && exists(".Theta", envir = env, inherits = FALSE)) {
      th <- get(".Theta", envir = env, inherits = FALSE); break
    }
  }
  if (!is.numeric(th) || length(th) != 1L || !is.finite(th) || th <= 0)
    stop("negative binomial family objects must carry a single finite theta > 0",
         call. = FALSE)
  as.numeric(th)
}

# var.power and link.power of a statmod::tweedie() object.
.tweedie_powers <- function(family) {
  vp <- tryCatch(get("var.power", envir = environment(family$variance), inherits = FALSE),
                 error = function(e) NA_real_)
  lp <- tryCatch(get("link.power", envir = environment(family$linkfun), inherits = FALSE),
                 error = function(e) NA_real_)
  if (!is.numeric(vp) || length(vp) != 1L || !is.finite(vp) ||
      !is.numeric(lp) || length(lp) != 1L || !is.finite(lp))
    stop("Tweedie family objects must come from statmod::tweedie()", call. = FALSE)
  c(var_power = as.numeric(vp), link_power = as.numeric(lp))
}

# Link name of a Tweedie link power (statmod labels links "mu^<power>").
.tweedie_link_name <- function(link_power) {
  if (link_power == 0) "log" else if (link_power == 1) "identity" else
    if (link_power == -1) "inverse" else if (link_power == 0.5) "sqrt" else
      if (link_power == -2) "1/mu^2" else NA_character_
}

# The reference constructor call for a family object: native dispatch uses its
# mathematical definition, so the object's callbacks must match it.
.native_family_reference <- function(family) {
  switch(.native_family_name(family),
    negbin = {
      if (!requireNamespace("MASS", quietly = TRUE))
        stop("negative binomial families require the MASS package", call. = FALSE)
      MASS::negative.binomial(.nb_theta(family), link = family$link)
    },
    Tweedie = {
      if (!requireNamespace("statmod", quietly = TRUE))
        stop("Tweedie families require the statmod package", call. = FALSE)
      pw <- .tweedie_powers(family)
      statmod::tweedie(var.power = pw[["var_power"]], link.power = pw[["link_power"]])
    },
    get(family$family, envir = asNamespace("stats"))(family$link))
}

# Is the per-observation loss convex in the linear predictor? This decides
# whether a fit can carry a duality-gap (optimality) certificate or only the
# stationarity residual. Derivations: with l(mu) = -int (y - mu)/V(mu) dmu,
# d2l/deta2 = mu_eta^2 [1/V - (mu - y) V'/V^2] + (mu - y) mu''/V.
#   Gaussian log/inverse (1, 2), Gamma identity (12): not convex (existing).
#   inverse Gaussian: 1/mu^2 (13) and inverse (16, loss y eta^2/2 - eta) are
#     convex; log (14, curvature (2y - mu)/mu^2) and identity (15, curvature
#     (3y - 2mu)/mu^4 in mu) are not.
#   negative binomial (fixed theta): log (17) is convex, curvature
#     (y + theta) theta mu/(theta + mu)^2; sqrt (18, at y = 0 curvature
#     2 theta (theta - mu)/(theta + mu)^2) and identity (19, at y = 0 curvature
#     -theta/(theta + mu)^2) are not.
#   Tweedie, V = mu^q with 1 < q (q = 2 and 3 are mapped to Gamma and inverse
#     Gaussian): log (20) curvature -y(1 - q)e^{(1-q)eta} + (2 - q)e^{(2-q)eta},
#     convex iff q <= 2; identity (21) curvature mu^{-q-1}((1 - q)mu + q y),
#     never convex for q > 1; inverse (22) curvature
#     eta^{q-4}((q - 2) y/mu + 3 - q), convex iff 2 <= q <= 3; sqrt (23)
#     curvature mu^{-q}((6 - 4q)mu + (4q - 2)y), convex iff q <= 1.5 on
#     eta > 0, but its likelihood domain eta != 0 has two components, so it
#     is classed as not convex.
.family_eta_convex <- function(spec) {
  code <- spec$code
  if (code %in% c(1L, 2L, 12L, 14L, 15L, 18L, 19L, 21L, 23L)) return(FALSE)
  q <- spec$var_power
  if (code == 20L) return(q <= 2)
  if (code == 22L) return(q >= 2 && q <= 3)
  TRUE
}

#' Stop with a "family/link not supported" error that lists the supported pairs
#' @keywords internal
.native_family_error <- function(fam_name, link) {
  pairs <- names(.glm_family_codes)
  stop(sprintf(
    "family/link '%s/%s' is not natively supported. Supported pairs: %s.",
    fam_name, link, paste(pairs, collapse = ", ")), call. = FALSE)
}

# Native dispatch uses the mathematical family/link, not user callbacks. Check
# both the function definition and its referenced bindings: identical bodies in
# a fresh environment are fine, but a shadowed operator or constant is not.
.native_family_callback_matches <- function(fun, reference) {
  if (!is.function(fun) ||
      !identical(formals(fun), formals(reference)) ||
      !identical(body(fun), body(reference))) return(FALSE)
  symbols <- setdiff(all.names(body(reference), functions=TRUE, unique=TRUE),
                     names(formals(reference)))
  ref_env <- environment(reference)
  fun_env <- environment(fun)
  all(vapply(symbols, function(symbol) {
    if (!exists(symbol, ref_env, inherits=TRUE)) return(TRUE) # local variable
    exists(symbol, fun_env, inherits=TRUE) &&
      identical(get(symbol, fun_env, inherits=TRUE),
                get(symbol, ref_env, inherits=TRUE))
  }, logical(1)))
}

.validate_native_family <- function(family) {
  canonical <- .native_family_reference(family)
  callbacks <- c("dev.resids", "variance", "linkfun", "linkinv", "mu.eta",
                 "validmu", "valideta")
  changed <- callbacks[!vapply(callbacks, function(k)
    .native_family_callback_matches(family[[k]], canonical[[k]]), logical(1))]
  if (length(changed)) stop(sprintf(
    paste0("Modified family callback(s) %s are unsupported for native '%s/%s'. ",
           "Use the corresponding stats family constructor; native solvers ",
           "and certificates use its mathematical definition."),
    paste(changed, collapse=", "), family$family, family$link), call.=FALSE)
  invisible(family)
}

#' Map a family specification to a native family code and parameters
#'
#' Accepts a family name (string), a family generator function, or a family
#' object.  Returns a list with the integer code for the native C++ path,
#' plus `theta`, `var_power`, `fallback`, and the original `family` object.
#' When the family/link combination is not natively supported, `code = -1L`
#' and `fallback = TRUE`.
#'
#' @param family a family name string, a family generator, or a `family` object.
#' @return a named list with elements `code`, `theta`, `var_power`, `fallback`,
#'   and `family`.
#' @keywords internal
glm_family_spec <- function(family) {
  # family = "negbin": negative binomial (log link) with theta estimated along
  # the path (.sparsenal_negbin). The returned theta is a placeholder used only
  # for structural checks; the fits themselves use MASS-style family objects.
  if (identical(family, "negbin")) {
    if (!requireNamespace("MASS", quietly = TRUE))
      stop("family = 'negbin' requires the MASS package", call. = FALSE)
    return(list(code = 17L, theta = 1.0, var_power = 0.0, fallback = FALSE,
                family = MASS::negative.binomial(1, link = "log"),
                theta_estimated = TRUE))
  }
  if (is.character(family)) family <- get(family, mode = "function")()
  if (is.function(family)) family <- family()
  if (!inherits(family, "family"))
    stop("`family` must be a family name, family generator, or family object")
  fname <- .native_family_name(family)
  link <- family$link
  theta <- 1.0; var_power <- 0.0
  if (identical(fname, "Tweedie")) {
    pw <- .tweedie_powers(family)
    link <- .tweedie_link_name(pw[["link_power"]])
    vp <- pw[["var_power"]]
    target <- c("0" = "gaussian", "1" = "poisson", "2" = "Gamma",
                "3" = "inverse.gaussian")[as.character(vp)]
    if (!is.na(target) && !is.na(link) &&
        !is.na(.glm_family_codes[paste(target, link, sep = ".")])) {
      # Integer powers are the stats families themselves (same variance,
      # deviance and link); use their native codes and domain handling.
      .validate_native_family(family)
      return(glm_family_spec(get(target, envir = asNamespace("stats"))(link)))
    }
    if (!(vp > 1) || is.na(link) || identical(link, "1/mu^2"))
      return(list(code = -1L, theta = 1.0, var_power = 0.0, fallback = TRUE,
                  family = family))
    var_power <- vp
  }
  key <- paste(fname, link, sep = ".")
  if (key %in% .refused_family_keys) .refused_family_error(fname, link, var_power)
  code <- .glm_family_codes[key]
  if (!is.na(code) && identical(fname, "Tweedie") &&
      !.family_eta_convex(list(code = as.integer(code), var_power = var_power)))
    .refused_family_error(fname, link, var_power)
  if (is.na(code)) {
    return(list(code = -1L, theta = 1.0, var_power = 0.0, fallback = TRUE,
                family = family))
  }
  if (identical(fname, "negbin")) theta <- .nb_theta(family)
  .validate_native_family(family)
  list(code = as.integer(code), theta = theta, var_power = var_power, fallback = FALSE,
       family = family)
}

# Intercept-only IRLS head gradient g = Xs^T W (y - mu0) * fac / n (length p, physical).
# Shared by glm_lambda_max / glm_lambda_max_sgl / glm_overlap_lambda_max_sgl: this is
# the ONE place the link-specific `fac` factor and its factor-one special-case list
# (gaussian/identity 0, binomial/logit 3, poisson/log 7) live.
#
# @param xs standardized design (n x p), no intercept.
# @param y response of length n.
# @param spec output of [glm_family_spec()].
# @param weights prior weights (length n).
# @param offset offset (length n).
# @return numeric length-p physical head gradient.
# @keywords internal
#' Converged intercept-only GLM intercept
#'
#' Runs a one-dimensional IRLS fit from a link-valid interior mean. This avoids
#' variance-zero boundary starts for bounded links and is shared by the GLM
#' lambda-head calculation and native path initialization.
#'
#' @param y response of length n (coerced to double internally).
#' @param spec output of [glm_family_spec()].
#' @param weights prior weights (length n; coerced to double internally).
#' @param offset offset (length n).
#' @return scalar: the converged null intercept a0.
#' @keywords internal
.glm_null_intercept <- function(y, spec, weights, offset) {
  # Ensure y and weights are double (rbinom returns integer; probe_cpp needs double).
  y <- as.double(y)
  weights <- as.double(weights)
  fam <- spec$family
  sw <- sum(weights)
  ybar <- if (sw > 0) sum(weights * y) / sw else mean(y)
  mu_start <- switch(if (is.null(fam)) "" else .native_family_name(fam),
    negbin   = max(ybar, 0.1),                         # > 0
    Tweedie  = max(ybar, 0.1),                         # > 0
    binomial = (sum(weights * y) + 0.5) / (sw + 1),   # in (0, 1)
    poisson  = max(ybar, 0.1),                         # > 0
    Gamma    = max(ybar, 1e-2),                         # > 0
    inverse.gaussian = max(ybar, 1e-2),                 # > 0
    ybar)
  a0 <- if (!is.null(fam)) tryCatch(as.numeric(fam$linkfun(mu_start)),
                                    error = function(e) NA_real_) else NA_real_
  if (!is.finite(a0)) a0 <- 0
  # With a bounded link an offset can make this intercept invalid in some rows,
  # for example Gamma("inverse"), where a0 + offset must be positive. The first
  # valid one of a few intercepts shifted by the offset is used instead.
  valid <- function(a) {
    e <- a + offset
    ok <- tryCatch({
      m <- fam$linkinv(e)
      all(is.finite(m)) && (is.null(fam$valideta) || isTRUE(fam$valideta(e))) &&
        (is.null(fam$validmu) || isTRUE(fam$validmu(m)))
    }, error = function(e) FALSE)
    isTRUE(ok) && !(.native_family_name(fam) %in% c("Gamma", "poisson", "inverse.gaussian") && any(m <= 0))
  }
  shifted <- FALSE
  if (!is.null(fam) && any(offset != 0) && !valid(a0)) {
    for (s in c(mean(offset), mean(range(offset)), min(offset), max(offset)))
      if (valid(a0 - s)) { a0 <- a0 - s; shifted <- TRUE; break }
  }
  for (it in seq_len(50)) {
    eta <- a0 + offset
    pr <- glm_family_probe_cpp(spec$code, spec$theta, spec$var_power, eta, y, weights)
    mu <- pr$mu; me <- pr$mu_eta
    w <- weights * me^2 / pr$variance
    z <- (eta - offset) + (y - mu) / me
    denom <- sum(w)
    # Guard the degenerate step (Inf/NaN weights): keep the last finite a0.
    a0new <- if (is.finite(denom) && denom > 0) sum(w * z) / denom else a0
    if (!is.finite(a0new)) break
    if (shifted) for (h in 1:30) { if (valid(a0new)) break; a0new <- (a0new + a0) / 2 }
    if (abs(a0new - a0) < 1e-10) { a0 <- a0new; break }
    a0 <- a0new
  }
  a0
}

# Average working weight at the intercept-only fit, with prior weights scaled
# to mean 1: the curvature of the averaged loss along a standardized predictor.
.glm_null_curvature <- function(y, family, weights = NULL, offset = NULL) {
  spec <- glm_family_spec(family)
  n <- length(y)
  weights <- if (is.null(weights)) rep(1, n) else as.double(weights) * (n / sum(weights))
  offset <- if (is.null(offset)) rep(0, n) else as.double(offset)
  eta <- .glm_null_intercept(y, spec, weights, offset) + offset
  mu <- spec$family$linkinv(eta)
  value <- mean(weights * spec$family$mu.eta(eta)^2 / spec$family$variance(mu))
  if (is.finite(value) && value > 0) value else 1
}

# Unpenalized GLM on the columns of Z, the first of which is the intercept.
# Newton steps start at the intercept-only fit, which is valid for every
# family, and are halved until the fit is valid and the deviance falls (the
# safeguard of fastglm, after Marschner 2011). glm.fit starts from the family's
# starting means instead and can fail or diverge with bounded links, probit
# and cloglog. It is used only when the score does not vanish, and the fit
# with the smaller loss is returned.
.glm_unpenalized_fit <- function(Z, y, spec, weights, offset, full_rank = FALSE) {
  y <- as.double(y); weights <- as.double(weights); offset <- as.double(offset)
  if (!full_rank && ncol(Z) > 1L) {
    # Dependent columns get the coefficient zero.
    qz <- qr(Z, tol = 1e-9)
    if (qz$rank < ncol(Z)) {
      keep <- sort(qz$pivot[seq_len(qz$rank)])
      fit <- .glm_unpenalized_fit(Z[, keep, drop = FALSE], y, spec, weights, offset)
      cf <- numeric(ncol(Z)); cf[keep] <- fit$coefficients
      fit$coefficients <- cf
      return(fit)
    }
  }
  newton <- function(cf) {
    rf <- glm_gap_refit_cpp(Z, as.numeric(Z %*% cf), y, weights, offset,
                            spec$code, spec$theta, spec$var_power, max_iter = 100L)
    if (isTRUE(rf$valid) && all(is.finite(rf$delta)))
      list(coefficients = cf + rf$delta, linear.predictors = rf$eta + offset,
           ok = isTRUE(rf$score_ok), loss = rf$loss)
  }
  fit <- newton(c(.glm_null_intercept(y, spec, weights, offset), numeric(ncol(Z) - 1L)))
  if (!is.null(fit) && fit$ok) return(fit)
  hf <- tryCatch(suppressWarnings(glm.fit(Z, y, weights = weights, offset = offset, family = spec$family,
                                          control = glm.control(epsilon = 1e-12, maxit = 100L))),
                 error = function(e) if (is.null(fit)) stop(e) else NULL)
  if (is.null(hf)) return(fit)
  cf <- hf$coefficients; cf[is.na(cf)] <- 0
  other <- newton(cf)
  if (is.null(other)) return(if (is.null(fit)) hf else fit)
  if (is.null(fit) || other$ok || other$loss < fit$loss) other else fit
}

# GLM head fit with unpenalized coordinates (pf_j = 0): the unpenalized GLM on
# those columns of the standardized design (implicitly standardized when
# center/scale are given), every penalized coordinate at zero. Returns the
# intercept, the full-length coefficient vector and the linear predictor.
.glm_head_start <- function(xs, y, spec, weights, offset, unpenalized,
                            center = NULL, scale = NULL) {
  n <- length(y)
  Z0 <- if (is.null(center)) xs[, unpenalized, drop = FALSE] else
    .sparse_standardized_columns(xs, list(center = center, scale = scale), unpenalized)
  Z <- cbind(`(Intercept)` = 1, as.matrix(Z0))
  hf <- .glm_unpenalized_fit(Z, y, spec, weights, offset)
  eta <- as.numeric(hf$linear.predictors)
  if (length(eta) != n || any(!is.finite(eta)))
    stop("unpenalized GLM head fit did not produce finite linear predictors",
         call. = FALSE)
  cf <- as.numeric(hf$coefficients); cf[is.na(cf)] <- 0
  x <- numeric(length(unpenalized)); x[unpenalized] <- cf[-1]
  list(a0 = cf[1], x = x, eta = eta)
}

# Linear predictor of the GLM head fit: the intercept-only fit, or with
# unpenalized coordinates (pf_j = 0) the unpenalized GLM on those columns.
.glm_head_eta <- function(xs, y, spec, weights, offset, unpenalized = NULL,
                          center = NULL, scale = NULL) {
  if (is.null(unpenalized) || !any(unpenalized))
    return(.glm_null_intercept(as.double(y), spec, as.double(weights), offset) + offset)
  .glm_head_start(xs, y, spec, weights, offset, unpenalized, center, scale)$eta
}

.glm_head_gradient <- function(xs, y, spec, weights, offset,
                               unpenalized = NULL, center = NULL, scale = NULL,
                               curvature = FALSE) {
  n <- length(y)
  y <- as.double(y)
  weights <- as.double(weights)
  if (is.null(unpenalized) || !any(unpenalized)) {
    # Preserve the inexpensive intercept-only native loop for the overwhelmingly
    # common case. See .glm_null_intercept for the link-valid interior start.
    a0 <- .glm_null_intercept(y, spec, weights, offset)
    eta <- a0 + offset
  } else {
    # With pf_j = 0 the head solution contains an unpenalized GLM, not merely an
    # intercept. glm.fit's pivoted QR handles dependent zero-factor columns.
    Z0 <- if (is.null(center)) xs[, unpenalized, drop = FALSE] else
      .sparse_standardized_columns(xs, list(center = center, scale = scale), unpenalized)
    Z <- cbind(`(Intercept)` = 1, Z0)
    hf <- .glm_unpenalized_fit(as.matrix(Z), y, spec, weights, offset)
    eta <- as.numeric(hf$linear.predictors)
    if (length(eta) != n || any(!is.finite(eta)))
      stop("unpenalized GLM head fit did not produce finite linear predictors",
           call. = FALSE)
  }
  pr0 <- glm_family_probe_cpp(spec$code, spec$theta, spec$var_power, eta, y, weights)
  mu0 <- pr0$mu
  # True gradient carries me/var; factor-one links (gaussian/identity 0,
  # binomial/logit 3, poisson/log 7) skip it -- identical to the old code there.
  fac <- if (spec$code %in% c(0L, 3L, 7L)) 1 else pr0$mu_eta / pr0$variance
  score <- weights * (y - mu0) * fac
  g <- as.numeric(crossprod(xs, score)) / n
  if (!is.null(center)) g <- (g - center * sum(score) / n) / scale
  if (!curvature) return(g)
  # Weighted, weighted-centered coordinate curvature at the null model (the
  # intercept is re-optimized): d_j = (1/n) sum_i w_i (x_ij - xbar_w,j)^2 on the
  # standardized columns, w = weights * mu_eta^2 / variance.
  w <- weights * pr0$mu_eta^2 / pr0$variance
  sw <- sum(w)
  s1 <- as.numeric(crossprod(xs, w)); s2 <- as.numeric(crossprod(xs^2, w))
  if (!is.null(center)) {
    s2 <- (s2 - 2 * center * s1 + center^2 * sw) / scale^2
    s1 <- (s1 - center * sw) / scale
  }
  list(gradient = g, curvature = pmax((s2 - s1^2 / sw) / n, 0))
}

#' Largest lambda yielding the all-zero solution for the GLM lasso
#'
#' @param xs already-standardized design (n x p), no intercept.
#' @param y response of length n.
#' @param spec output of [glm_family_spec()].
#' @param weights observation weights.
#' @param offset offset vector.
#' @param pf optional length-p penalty.factor vector (glmnet convention); when
#'   supplied, the head threshold divides the per-coordinate gradient by `pf`
#'   over the finite, positive entries (mirrors [lambda_max()]).
#' @return the largest lambda at which the all-zero solution is optimal.
#' @keywords internal
glm_lambda_max <- function(xs, y, spec, weights, offset, pf = NULL) {
  unpenalized <- if (is.null(pf)) NULL else pf == 0
  g <- .glm_head_gradient(xs, y, spec, weights, offset, unpenalized)
  if (is.null(pf)) return(max(abs(g)))
  keep <- pf > 0 & is.finite(pf)
  max(abs(g[keep]) / pf[keep])
}

#' Largest lambda yielding the all-zero solution for the GLM sparse group lasso
#'
#' GLM analogue of [glm_lambda_max()] for `penalty = "sgl"`: fits the
#' intercept-only model under the GLM family (1-D IRLS), forms the head gradient
#' `g = X^T W (y - mu0) (mu_eta/var) / n` in the SAME standardized,
#' 1/n-scaled space the GLM-SGL engine works in, then applies the
#' sparse-group-lasso path-head rule (the per-group `soft`/bisection logic from
#' [lambda_max_sgl()]) to `g`. At `beta = 0` the SGL optimality condition is, for
#' every group g, `||soft(g_g, alpha*lambda)||_2 <= (1-alpha)*lambda*w_g`; the
#' smallest lambda satisfying it for all groups is the path head. For `alpha = 1`
#' this reduces to `max|g| = glm_lambda_max`, matching the GLM-lasso head.
#'
#' @param xs already-standardized design (n x p), no intercept.
#' @param y response of length n.
#' @param spec output of [glm_family_spec()].
#' @param weights prior weights (length n).
#' @param offset offset (length n).
#' @param groups length-p 0-based group ids (contiguous, partition 1..p).
#' @param w length-#groups group weights.
#' @param alpha mixing in `[0, 1]`: lam1 = alpha*lambda, lam2 = (1-alpha)*lambda.
#' @keywords internal
glm_lambda_max_sgl <- function(xs, y, spec, weights, offset, groups, w, alpha) {
  # Shared intercept-only IRLS head gradient (physical, length p), then apply the
  # SGL group/bisection head rule (operates directly on the gradient vector).
  g <- .glm_head_gradient(xs, y, spec, weights, offset)
  .lambda_max_sgl_from_grad(g, groups, w, alpha)
}

#' Path-head lambda for the OVERLAPPING GLM sparse group lasso (latent reduction)
#'
#' GLM analogue of [overlap_lambda_max()]: computes `lambda_max` for the
#' overlapping group lasso under a GLM family using the SAME standardized GLM
#' head gradient `g` as [glm_lambda_max_sgl()] (intercept-only IRLS, head
#' gradient `X^T W (y - mu0) (mu_eta/var) / n`), then EXPANDS that physical
#' length-`p` gradient to the latent length-`P` space via the column map (latent
#' coord `c` reads `g[colmap[c] + 1]`, exactly the expanded design `X~ = X S` the
#' GLM-SGL engine sees) and applies the shared latent-group SGL rule. This is
#' identical to the non-overlap GLM-SGL head when the latent groups partition
#' (disjoint), so a disjoint list reproduces the factor path's `lambda_max`.
#'
#' @param xs already-standardized PHYSICAL design (n x p), no intercept.
#' @param y response of length n.
#' @param spec output of [glm_family_spec()].
#' @param weights prior weights (length n).
#' @param offset offset (length n).
#' @param m output of [build_overlap_map()] (latent groups `gid`, weights `w`,
#'   0-based `colmap`).
#' @param alpha mixing in `[0, 1]`.
#' @keywords internal
glm_overlap_lambda_max_sgl <- function(xs, y, spec, weights, offset, m, alpha) {
  # Shared intercept-only IRLS head gradient (physical, length p), then EXPAND to
  # the latent length-P space via the column map and apply the latent-group SGL rule.
  g <- .glm_head_gradient(xs, y, spec, weights, offset)
  g_lat <- g[m$colmap + 1L]   # expand to latent (length P)
  .lambda_max_sgl_from_grad(g_lat, m$gid, m$w, alpha)
}

# Endpoints (0-based) and weights of a D whose nonzero rows are all weighted
# incidence rows c (e_i - e_j); NULL for any other row structure.
.graph_incidence <- function(Ds) {
  tr <- Matrix::summary(Ds)
  tr <- tr[tr$x != 0, , drop = FALSE]
  if (!nrow(tr)) return(NULL)
  cnt <- tabulate(tr$i, nrow(Ds))
  if (any(cnt != 2L & cnt != 0L)) return(NULL)
  tr <- tr[order(tr$i, tr$j), , drop = FALSE]
  odd <- seq(1L, nrow(tr), by = 2L)
  a <- tr[odd, , drop = FALSE]; b <- tr[odd + 1L, , drop = FALSE]
  if (any(a$x != -b$x)) return(NULL)
  list(from = as.integer(a$j - 1L), to = as.integer(b$j - 1L), w = abs(a$x))
}

#' Sparse basis for the null space of a difference matrix D
#'
#' Returns a basis for `null(D)` without a dense SVD, complete `p x p` QR
#' factor, or dense `ginv`. When each row selects one coefficient, the
#' unselected coordinate vectors form the basis. For other operators the
#' C++ engine shared with adaptive sieving finds connected components
#' of exact pairwise differences. A row selecting a single coefficient
#' fixes its entire component to zero. Each remaining component contributes
#' one indicator column, including isolated unconstrained coefficients.
#' Rows that are all `q`-th order difference
#' stencils with `q >= 2` (trend filtering) take a banded discrete B-spline basis,
#' while general operators use SparseQR and apply `Q`
#' only to the required `p - rank(D)` trailing unit vectors.
#'
#' Returns `NULL` if a verified null basis cannot be extracted (callers then
#' fall back to the intercept-only base point, a safe over-estimate).
#'
#' @param D a difference matrix (matrix or Matrix), m x p.
#' @param tol relative tolerance for the null-column test.
#' @return a sparse p x k basis matrix or `NULL`.
#' @keywords internal
.sparse_null_basis <- function(D, tol = 1e-7) {
  Ds <- .as_dgC_matrix(D, allow_empty_rows = TRUE)
  # No rows (every row of a majorant unpenalized): null(D) = R^p.
  if (nrow(Ds) == 0L) return(methods::as(Matrix::Diagonal(ncol(Ds)), "CsparseMatrix"))
  # The last result is kept: the path-head search, the duality-gap setup and
  # the GLM gap each need the basis of the same D (11 s for a stacked
  # p = 4000 operator through the general sparse-QR route).
  if (identical(.null_basis_cache$tol, tol) && identical(.null_basis_cache$D, Ds))
    return(.null_basis_cache$N)
  N <- .sparse_null_basis_compute(Ds, tol)
  .null_basis_cache$D <- Ds; .null_basis_cache$tol <- tol; .null_basis_cache$N <- N
  N
}
.null_basis_cache <- new.env(parent = emptyenv())
.sparse_null_basis_compute <- function(Ds, tol) {
  # Each selected coefficient is constrained to zero, regardless of
  # multiplicity or sign. The other coordinate vectors span null(D).
  cols <- .selection_columns(Ds)
  if (!is.null(cols)) {
    free <- which(tabulate(cols, ncol(Ds)) == 0L)
    return(Matrix::sparseMatrix(i = free, j = seq_along(free),
      x = rep(1, length(free)), dims = c(ncol(Ds), length(free))))
  }
  out <- tryCatch(.null_basis_check(Ds), error = function(e) NULL)
  if (is.null(out)) return(NULL)
  # Verify: columns must genuinely lie in null(D).
  if (ncol(out) > 0 &&
      max(abs(Ds %*% out)) > tol * max(abs(Ds@x), 1))
    return(NULL)
  out
}

#' @importFrom stats glm.fit glm.control
NULL

#' Test whether a generalized-lasso dual box makes beta = 0 optimal
#'
#' Solves the denoising problem with response `g` at `lambda` (beta = 0 is its
#' solution iff the head dual box is feasible) and returns the solver's
#' verdict together with its final dual `[z1; z2]`, from which
#' `.genlasso_head_dual_bound()` builds an exact certificate. The verdict
#' (`feasible`) is the long-standing test: certified solve and
#' `max|beta| <= 1e-8 (1 + max|g|)`. It is not a proof either way: when D is
#' badly conditioned the computed beta carries a residue that grows with
#' lambda (about 1e-2 at lambda = 1e10 for first differences stacked over
#' 1e-6 times the identity), so the test fails at every lambda.
#' @keywords internal
#' @noRd
.genlasso_zero_probe <- function(g, D, gamma, lambda, solver_tol = 1e-8) {
  g <- as.double(g)
  # With gamma > 0 and differences along a line or the edges of a graph, the
  # exact solvers of R/fit.R decide the question.
  ans <- if (gamma > 0 && (.fused1d_exact_on() || .graph_exact_on())) tryCatch(
    fused1d_path_cpp(g, .as_dgC_matrix(D), lambda, gamma, tol = solver_tol, fdev = 0, devmax = 2,
                     return_dual = TRUE, chain = .fused1d_exact_on(), trend = FALSE, graph = .graph_exact_on()),
    error = function(e) NULL)
  if (!isTRUE(ans$recognized)) ans <- tryCatch(
    ssnal_genlasso_path_cpp(
      matrix(0, 1, 1), g, .as_dgC_matrix(D),
      lambda = lambda, gamma = gamma,
      sigma0 = 1, tol = solver_tol, max_outer = 300L, max_inner = 100L,
      is_identity = TRUE, Xsparse = NULL,
      dfmax = -1L, pmax = -1L, fdev = 0, devmax = 2, nulldev = 0,
      return_dual = TRUE
    ),
    error = function(e) NULL
  )
  feasible <- !is.null(ans) &&
    all(is.finite(ans$beta)) && all(is.finite(ans$kkt)) &&
    max(abs(ans$beta)) <= 1e-8 * (1 + max(abs(g))) &&
    max(ans$kkt) <= max(1e-6, 10 * solver_tol)
  list(feasible = feasible, z = if (!is.null(ans)) ans$dual_last)
}

.genlasso_zero_feasible <- function(g, D, gamma, lambda, solver_tol = 1e-8)
  .genlasso_zero_probe(g, D, gamma, lambda, solver_tol)$feasible

#' Exact dual certificate for the generalized-lasso path head
#'
#' Any `u = (z1, z2)` with `z1 + D' z2 = g` gives the upper bound
#' `lambda_max <= max(||z1||_inf / gamma, ||z2||_inf)` (for `gamma = 0`,
#' `z1 = 0` and the bound is `||z2||_inf`), because beta = 0 is then optimal at
#' that lambda. The denoising solver's dual satisfies the equation only to its
#' tolerance, so it is completed. `z2` is clipped to its box. For
#' `gamma > 0` the residual `g - D' z2` is moved into `z1`, which satisfies the
#' equation by construction (up to the rounding of `D' z2`). For `gamma = 0`
#' the residual is removed by corrections `c` in range(D) with `D'c` = the
#' residual's part in row(D) (`.genlasso_row_space_solver()`: a sparse QR of
#' D' for D of full row rank, a grounded graph-Laplacian Cholesky for
#' incidence D, otherwise the bordered LU of `[D'D N; N' 0]` for small p;
#' N a verified basis of null(D)), repeated while the residual falls. The bound is then made a posteriori:
#' one more correction `c` of the remaining residual is formed, the
#' row-space part of what that correction leaves must be at the rounding
#' level of the product
#' (`64 eps (max|g| + max_j sum_i |D_ij| ||u + c||_inf)`), and the bound
#' returned is `||u + c||_inf`, for a dual that solves the equation to that
#' rounding whatever the conditioning of D. That is a backward error: the
#' value is an exact bound for a gradient `g + delta`, and for `g` itself it
#' may fall short by at most `sqrt(p) ||delta||_inf / sigma_min+(D)` (about
#' 2e-6 relative for a third-order trend operator with p = 600), far inside
#' the 0.5 percent cushion of `.genlasso_head_lambda_max()`. The part of `r` in null(D) is the
#' head gradient's component along unpenalized directions, zero at the exact
#' head fit; it is held to `1e-10 (1 + max|g|)`, the tolerance
#' `.genlasso_rankdef_lambda_max()` already allows for a head gradient outside
#' row(D). Returns `Inf` when no certificate is formed, otherwise the bound
#' with attribute `"dual"`, the completed `[z1; z2]` (with
#' `z1 + D' z2 = g`).
#' @keywords internal
#' @noRd
.genlasso_head_dual_bound <- function(g, Ds, gamma, lambda, z, solver = NULL) {
  p <- ncol(Ds); m <- nrow(Ds)
  if (is.null(z) || length(z) != p + m || any(!is.finite(z))) return(Inf)
  z2 <- pmin(pmax(z[p + seq_len(m)], -lambda), lambda)
  gmax <- max(abs(g))
  cap <- if (m > 0) max(Matrix::colSums(abs(Ds))) else 0
  Dtz <- function(v) as.numeric(Matrix::crossprod(Ds, v))
  rounding <- function(v) 64 * .Machine$double.eps * (gmax + cap * max(abs(v)))
  if (gamma > 0) {
    z1 <- g - Dtz(z2)
    bound <- max(max(abs(z1)) / gamma, max(abs(z2)))
    ok <- is.finite(bound) && max(abs(z1 + Dtz(z2) - g)) <= rounding(c(z1, z2))
    return(if (ok) structure(bound, dual = c(z1, z2)) else Inf)
  }
  u <- .head_dual_complete(g, Ds, z2, solver)
  if (is.null(u)) return(Inf)
  bound <- max(abs(u))
  if (is.finite(bound)) structure(bound, dual = c(numeric(p), u)) else Inf
}

# Completion of a path-head dual: from `u` with D'u close to g, corrections in
# range(D) (`solver`, from .genlasso_row_space_solver()) repeated while the
# residual g - D'u falls, then one more correction checked a posteriori, as
# described for .genlasso_head_dual_bound(). Returns the completed u, which
# solves D'u = g to the rounding level of the product, or NULL when the check
# fails or no solver is available.
.head_dual_complete <- function(g, Ds, u, solver) {
  if (is.null(solver)) return(NULL)
  gmax <- max(abs(g))
  cap <- if (nrow(Ds) > 0) max(Matrix::colSums(abs(Ds))) else 0
  Dtz <- function(v) as.numeric(Matrix::crossprod(Ds, v))
  rounding <- function(v) 64 * .Machine$double.eps * (gmax + cap * max(abs(v)))
  resid <- max(abs(g - Dtz(u)))
  for (it in seq_len(8L)) {
    cu <- solver$solve(g - Dtz(u))
    if (is.null(cu) || any(!is.finite(cu))) break
    un <- u + cu
    rn <- max(abs(g - Dtz(un)))
    if (!(rn < resid)) break
    u <- un; resid <- rn
  }
  # A posteriori: one more correction of the remaining residual.
  r <- g - Dtz(u)
  cu <- solver$solve(r)
  if (is.null(cu) || any(!is.finite(cu))) return(NULL)
  u <- u + cu
  r2 <- r - Dtz(cu)
  r_null <- solver$null_part(r2)
  if (is.null(r_null)) return(NULL)
  ok <- max(abs(r2 - r_null)) <= rounding(u) && max(abs(r_null)) <= 1e-10 * (1 + gmax)
  if (ok && all(is.finite(u))) u else NULL
}

# Solver for D'c = r on the row space of D: c in range(D) with D'c equal to
# the projection of r onto row(D) (the minimum-norm solution), and the
# projection onto null(D). NULL when no verified null basis or no
# factorization within the memory gate is available; the certificate is then
# not formed. `N`, when the caller already holds a verified basis of null(D),
# is used as is. Callers use the solver only through a posteriori residual
# checks, so an inaccurate solve loosens or forfeits a bound, never
# invalidates it.
#
# The bordered matrix [D'D N; N' 0] couples every row through the dense border N,
# and its sparse LU had
# a dense U ((p + 1)^2 / 2 nonzeros: 0.6 GB at p = 10^4 for first
# differences and trend filters), so the method depends on D:
#   - D of full column rank (dim null(D) = 0, e.g. a fusion operator stacked
#     over kappa I): row(D) is all of R^p, c = D w with D'D w = r, from a
#     sparse Cholesky of D'D (no border).
#   - D of full row rank (m = p - dim null(D): chains, trend filters): a
#     sparse QR of D' (Householder, fill-reducing column ordering);
#     c = argmin ||D'c - r|| = (D')^+ r, whose D'c is the projection of r onto
#     range(D') = row(D). Its conditioning is that of D, not D'D.
#   - D a graph incidence matrix, optionally with singleton constraints:
#     null(D) is spanned by the free component indicators. With one vertex
#     per free component grounded (w = 0 there) the reduced L = D'D is
#     positive definite, L w = r_row is solved on the other vertices, and the
#     grounded equations hold because 1_C'L = 0 and 1_C'r_row = 0; c = D w.
#     By sparse Cholesky when its fill passes the gate, otherwise by
#     conjugate gradients with the Jacobi preconditioner (O(nnz) memory; graphs
#     without small separators, such as random graphs, are well conditioned).
#   - Otherwise (general D with a nontrivial null space that is neither of the
#     above): the bordered LU, only when p + dim null(D) <= 3000, where its
#     dense U stays below about 40 MB.
# Memory gate: every sparse Cholesky, and the QR (whose R has the pattern of
# the Cholesky factor of D D'), is admitted only if the symbolic fill of the
# Cholesky factor, computed before any numeric work (chol_fill_estimate_cpp:
# AMD ordering, elimination tree, row counts, stopped at the cap), is at most
# 30 (nnz(D) + p) entries. The count is exact for Eigen's AMD ordering and an
# estimate of the factor CHOLMOD builds, which orders independently (within 1
# percent above to 23 percent below on graphs and grids);
# for the QR it counts R only, and the Householder vectors are of similar size,
# so the QR can allocate up to about twice the gated count.
.genlasso_row_space_solver <- function(Ds, N = NULL) {
  Ds <- .as_dgC_matrix(Ds)
  if (is.null(N)) N <- .sparse_null_basis(Ds)
  if (is.null(N)) return(NULL)
  N <- methods::as(Matrix::Matrix(N, sparse = TRUE), "CsparseMatrix")
  p <- ncol(Ds); m <- nrow(Ds); k <- ncol(N)
  fill_cap <- 30 * (length(Ds@x) + p)
  fill_ok <- function(S) {
    S <- methods::as(methods::as(S, "generalMatrix"), "CsparseMatrix")
    est <- tryCatch(chol_fill_estimate_cpp(S, fill_cap), error = function(e) Inf)
    is.finite(est) && est <= fill_cap
  }
  # With disjoint basis supports N'N is diagonal. Graph components and
  # unselected coordinates both have this structure. Keep the general
  # projection for supplied bases with overlapping supports.
  disjoint <- k > 0L && inherits(N, "dgCMatrix") && !anyDuplicated(N@i)
  if (disjoint) {
    norms2 <- Matrix::colSums(N^2)
    disjoint <- all(is.finite(norms2) & norms2 > 0)
  }
  NtN <- if (k > 0 && !disjoint) as.matrix(Matrix::crossprod(N)) else NULL
  null_part <- function(v) {
    if (k == 0) return(numeric(length(v)))
    rhs <- as.numeric(Matrix::crossprod(N, v))
    a <- if (disjoint) rhs / norms2 else
      tryCatch(solve(NtN, rhs), error = function(e) NULL)
    if (is.null(a)) NULL else as.numeric(N %*% a)
  }
  out <- function(solve) list(solve = solve, null_part = null_part)
  if (k == 0) {
    DtD <- Matrix::crossprod(Ds)
    if (!fill_ok(DtD)) return(NULL)
    ch <- tryCatch(Matrix::Cholesky(Matrix::forceSymmetric(DtD), perm = TRUE, LDL = FALSE),
                   error = function(e) NULL)
    if (is.null(ch)) return(NULL)
    return(out(function(r) {
      w <- tryCatch(as.numeric(Matrix::solve(ch, as.numeric(r), system = "A")), error = function(e) NULL)
      if (is.null(w) || any(!is.finite(w))) NULL else as.numeric(Ds %*% w)
    }))
  }
  if (m > 0 && m == p - k && fill_ok(Matrix::tcrossprod(Ds))) {
    qrD <- tryCatch(Matrix::qr(Matrix::t(Ds)), error = function(e) NULL)
    if (!is.null(qrD) && methods::is(qrD, "sparseQR")) {
      d <- abs(Matrix::diag(qrD@R))
      if (length(d) == m && all(is.finite(d)) && min(d) > 1e3 * .Machine$double.eps * m * max(d))
        return(out(function(r) {
          cc <- tryCatch(as.numeric(Matrix::qr.coef(qrD, as.numeric(r))), error = function(e) NULL)
          if (is.null(cc) || any(!is.finite(cc))) NULL else cc
        }))
    }
  }
  indicators <- disjoint && all(N@x == 1) && all(tabulate(Ds@i + 1L, m) <= 2L)
  if (indicators || !is.null(.graph_incidence(Ds))) {
    # To solve D'D w = r after projection, set one entry of w to zero
    # per free component. A pinned component has no null direction, so
    # retain every one of its coordinates in the principal submatrix.
    keep <- if (indicators) {
      seq_len(p)[-(N@i[N@p[seq_len(k)] + 1L] + 1L)]
    } else {
      key <- apply(signif(as.matrix(N), 8), 1, paste, collapse = ",")
      which(duplicated(key))
    }
    if (length(keep) == 0) return(out(function(r) numeric(m)))
    L <- methods::as(Matrix::crossprod(Ds)[keep, keep, drop = FALSE], "CsparseMatrix")
    restrict <- function(r) { rr <- as.numeric(r); np <- null_part(rr); if (is.null(np)) NULL else (rr - np)[keep] }
    lift <- function(wk) { if (is.null(wk) || any(!is.finite(wk))) return(NULL)
      w <- numeric(p); w[keep] <- wk; as.numeric(Ds %*% w) }
    if (fill_ok(L)) {
      ch <- tryCatch(Matrix::Cholesky(Matrix::forceSymmetric(L), perm = TRUE, LDL = FALSE),
                     error = function(e) NULL)
      if (!is.null(ch)) return(out(function(r) {
        rk <- restrict(r); if (is.null(rk)) return(NULL)
        lift(tryCatch(as.numeric(Matrix::solve(ch, rk, system = "A")), error = function(e) NULL))
      }))
    }
    dinv <- 1 / Matrix::diag(L)
    if (all(is.finite(dinv)))
      return(out(function(r) {
        rk <- restrict(r); if (is.null(rk)) return(NULL)
        lift(.gl_pcg(L, rk, dinv))
      }))
    return(NULL)
  }
  if (p + k > 3000) return(NULL)
  DtD <- Matrix::crossprod(Ds)
  K <- rbind(cbind(DtD, N), cbind(Matrix::t(N), Matrix::Matrix(0, k, k, sparse = TRUE)))
  K <- methods::as(K, "CsparseMatrix")
  fac <- tryCatch(Matrix::lu(K), error = function(e) NULL)
  if (is.null(fac)) return(NULL)
  out(function(r) {
    w <- tryCatch(as.numeric(Matrix::solve(fac, c(r, numeric(k))))[seq_len(p)],
                  error = function(e) NULL)
    if (is.null(w)) NULL else as.numeric(Ds %*% w)
  })
}

# Jacobi-preconditioned conjugate gradients for an SPD sparse L, to a relative
# residual of 1e-15 (or until it stops falling), at most 20000 iterations. The
# callers check the result a posteriori. The residual of conjugate gradients is
# not monotone and plateaus on badly conditioned graphs, so the stall window
# grows with the iteration count (a quarter of it, at least 50; a fixed window of
# 50 stopped at relative residuals of 5e-4).
.gl_pcg <- function(L, b, dinv, tol = 1e-15, maxit = 20000L) {
  x <- numeric(length(b)); r <- b; z <- dinv * r; pv <- z; rz <- sum(r * z)
  nb <- sqrt(sum(b^2)); if (nb == 0) return(x)
  best <- Inf; stall <- 0L
  for (it in seq_len(maxit)) {
    Lp <- as.numeric(L %*% pv); a <- rz / sum(pv * Lp)
    if (!is.finite(a)) break
    x <- x + a * pv; r <- r - a * Lp
    rn <- sqrt(sum(r^2)) / nb
    if (rn <= tol) break
    if (rn < best * 0.999) { best <- rn; stall <- 0L } else if ((stall <- stall + 1L) > max(50L, it %/% 4L)) break
    z <- dinv * r; rz2 <- sum(r * z); pv <- z + (rz2 / rz) * pv; rz <- rz2
  }
  x
}

# Probe used by the two path-head searches below. A lambda is accepted when
# the solver's zero test passes (the long-standing rule, kept so that designs
# it resolves keep their lambda_max) or when the exact certificate built from
# the same solve gives a bound <= lambda, which proves beta = 0 optimal there.
# The certificate is formed only when the solver's test fails, plus once at the
# final endpoint; `state$best` keeps the smallest certified bound seen and
# `state$best_dual` its dual.
.genlasso_head_probe <- function(g, Ds, gamma, lambda, solver_tol, state) {
  pr <- .genlasso_zero_probe(g, Ds, gamma, lambda, solver_tol)
  if (pr$feasible) return(list(ok = TRUE, by_solver = TRUE, z = pr$z))
  b <- .genlasso_head_dual_bound(g, Ds, gamma, lambda, pr$z, .genlasso_head_row_solve(Ds, gamma, state))
  .genlasso_head_keep(state, b)
  list(ok = b <= lambda, by_solver = FALSE, z = pr$z)
}

.genlasso_head_keep <- function(state, b) {
  if (b < state$best) { state$best <- as.numeric(b); state$best_dual <- attr(b, "dual") }
}

# The row-space solver, built on first use and kept in `state$cache` (an
# environment the caller can share across searches with the same D, as
# fit_robust()'s pilot does; it may hold a verified null basis `N`).
.genlasso_head_row_solve <- function(Ds, gamma, state) {
  if (gamma > 0) return(NULL)
  cache <- state$cache
  if (is.null(cache$built)) {
    cache$solver <- .genlasso_row_space_solver(Ds, N = cache$N)
    cache$built <- TRUE
  }
  cache$solver
}

.genlasso_head_state <- function(cache = NULL) {
  state <- new.env(parent = emptyenv())
  state$best <- Inf; state$best_dual <- NULL
  state$cache <- if (is.null(cache)) new.env(parent = emptyenv()) else cache
  state
}

# Certified return value: the bisection endpoint `upper` when a certificate
# shows it is an upper bound (some certified bound <= upper), otherwise the
# smallest certified bound. Without any certificate (no verified null basis,
# or no factorization) the solver-based endpoint is returned as before. The
# attribute "head_dual" carries the certifying dual (`z1 + D' z2 = g`), valid
# at every lambda at or above the returned value.
.genlasso_head_finish <- function(g, Ds, gamma, upper, z_upper, state) {
  b <- .genlasso_head_dual_bound(g, Ds, gamma, upper, z_upper, .genlasso_head_row_solve(Ds, gamma, state))
  .genlasso_head_keep(state, b)
  if (!is.finite(state$best)) return(upper)
  structure(max(upper, state$best), head_dual = state$best_dual)
}

#' Joint generalized-lasso/lasso path-head certificate
#'
#' For `gamma > 0`, the head condition is
#' `g + z1 + D' z2 = 0`, with `|z1_j| <= gamma * lambda` and
#' `|z2_i| <= lambda`.  The two dual terms share the same lambda, so taking the
#' maximum of their separate thresholds is generally too large.  This routine
#' brackets the joint gauge with the denoising solver as a feasibility probe
#' (`.genlasso_head_probe()`) and returns an endpoint certified by an exact
#' dual (`.genlasso_head_dual_bound()`), capped at `max|g| / gamma`, which
#' `z1 = g`, `z2 = 0` always certifies; the caller adds the usual
#' finite-tolerance cushion.
#' @keywords internal
#' @noRd
.genlasso_joint_lambda_max <- function(g, D, gamma, rel_tol = 1e-4,
                                       solver_tol = 1e-8) {
  stopifnot(gamma > 0)
  Ds <- .as_dgC_matrix(D)
  g <- as.double(g)
  gmax <- max(abs(g))
  if (!is.finite(gmax) || gmax == 0) return(gmax)

  # Coordinatewise necessary bound:
  # |g_j| <= lambda * (gamma + sum_i |D_ij|).
  col_capacity <- Matrix::colSums(abs(Ds))
  lower <- max(abs(g) / (gamma + col_capacity))
  # Always feasible using z2 = 0 and z1 = -g.
  upper <- gmax / gamma
  trivial <- structure(upper, head_dual = c(g, numeric(nrow(Ds))))
  if (upper <= lower * (1 + rel_tol)) return(trivial)

  state <- .genlasso_head_state()
  z_upper <- c(-g, numeric(nrow(Ds)))
  for (iter in seq_len(30L)) {
    if ((upper - lower) <= rel_tol * max(upper, .Machine$double.eps))
      break
    mid <- (lower + upper) / 2
    pr <- .genlasso_head_probe(g, Ds, gamma, mid, solver_tol, state)
    if (pr$ok) { upper <- mid; z_upper <- pr$z } else lower <- mid
  }
  out <- .genlasso_head_finish(g, Ds, gamma, upper, z_upper, state)
  if (out > gmax / gamma) trivial else out
}

#' Minimum-L-infinity certificate for rank-deficient pure generalized lasso
#'
#' The Moore-Penrose solution minimizes L2 norm, not the L-infinity norm required
#' by the generalized-lasso dual box. Starting from a coordinatewise necessary
#' lower bound, this routine doubles until the denoising probe
#' (`.genlasso_head_probe()`) accepts, then bisects the accepted upper endpoint,
#' and returns it certified by an exact dual (`.genlasso_head_dual_bound()`).
#' The bisection forms certificates only when the bracket had to be accepted
#' by one (the solver's own test has then shown it cannot accept; first
#' differences stacked over 1e-6 times the identity); otherwise it uses the
#' solver's test alone, as before, and only the endpoint is certified. Each
#' certificate costs a sparse solve. `solver_cache`, an environment, lets
#' callers that search many gradients with the same D (fit_robust()'s pilot,
#' 200 per fit) share the row-space solver, built on first use; it may hold
#' a verified null basis `N`.
#' @keywords internal
#' @noRd
.genlasso_rankdef_lambda_max <- function(g, D, rel_tol = 1e-4,
                                         solver_tol = 1e-8, solver_cache = NULL) {
  Ds <- .as_dgC_matrix(D)
  g <- as.double(g)
  gmax <- max(abs(g))
  if (!is.finite(gmax) || gmax == 0) return(gmax)

  capacity <- Matrix::colSums(abs(Ds))
  ratio <- numeric(length(g))
  nz <- capacity > 0
  ratio[nz] <- abs(g[nz]) / capacity[nz]
  ratio[!nz & abs(g) > 1e-10 * (1 + gmax)] <- Inf
  lower <- max(ratio)
  if (!is.finite(lower))
    stop("rank-deficient generalized-lasso head gradient is outside row(D)",
         call. = FALSE)

  state <- .genlasso_head_state(solver_cache)
  upper <- max(lower, .Machine$double.eps * (1 + gmax))
  pr <- .genlasso_head_probe(g, Ds, 0, upper, solver_tol, state)
  for (iter in seq_len(60L)) {
    if (pr$ok) break
    upper <- 2 * upper
    pr <- .genlasso_head_probe(g, Ds, 0, upper, solver_tol, state)
  }
  if (!pr$ok)
    stop("could not bracket the rank-deficient generalized-lasso path head",
         call. = FALSE)
  z_upper <- pr$z
  use_certificate <- !pr$by_solver

  for (iter in seq_len(30L)) {
    if ((upper - lower) <= rel_tol * max(upper, .Machine$double.eps))
      break
    mid <- (lower + upper) / 2
    pr <- if (use_certificate) .genlasso_head_probe(g, Ds, 0, mid, solver_tol, state) else {
      zp <- .genlasso_zero_probe(g, Ds, 0, mid, solver_tol)
      list(ok = zp$feasible, z = zp$z)
    }
    if (pr$ok) { upper <- mid; z_upper <- pr$z } else lower <- mid
  }
  .genlasso_head_finish(g, Ds, 0, upper, z_upper, state)
}

#' Genlasso lambda_max via the working gradient at the path-head fit
#'
#' Shared head-threshold engine for both the Gaussian and the general-GLM
#' generalized lasso. Fits the (GL)M over the unpenalized directions of the head
#' solution, then applies the exact dual formula for the smallest lambda at
#' which that head solution is optimal for the genlasso objective (raw
#' convention, no 1/n).
#'
#' For gamma > 0 the head is beta = 0 exactly, so the base point is the
#' intercept-only fit. For gamma = 0 the unpenalized directions are null(D):
#' the head solution is beta* in null(D) (for a fused D, beta* = c*1), which is
#' NOT absorbable by the intercept for general X, so the base point is the (GL)M
#' fit over `span{intercept, X N}` with N a basis for null(D).
#'
#' With `g = X^T W (mu - y) mu_eta / var` the gradient at the base point,
#' `gamma > 0` requires the joint certificate
#' `g + z1 + D' z2 = 0`, `||z1||_inf <= gamma*lambda`,
#' `||z2||_inf <= lambda`; `.genlasso_joint_lambda_max()` computes its gauge.
#' For `gamma = 0` and full-row-rank `D`,
#' `u_star = (DD^T)^{-1} D g` and `lambda_max = ||u_star||_inf`.
#'
#' All linear algebra on D is SPARSE: `null(D)` via [.sparse_null_basis()]
#' (sparse QR, no dense SVD), and `(DD^T) u = D g` via a sparse Cholesky solve on
#' the banded `DD^T` (O(m) for chain / fused D). No dense `ginv` / `solve`.
#'
#' @param x design matrix (n x p), no intercept.
#' @param y response of length n.
#' @param Dm difference matrix (matrix or Matrix), m x p.
#' @param fam a `family` object (e.g. `gaussian()`, `binomial()`).
#' @param weights prior weights (length n).
#' @param offset offset (length n).
#' @param gamma the lasso weight ratio lambda1/lambda2 (0 for pure genlasso).
#' @param intercept logical: does the model carry a separate intercept term?
#'   `TRUE` for the GLM path (which fits `a0`); `FALSE` for the RAW Gaussian
#'   genlasso path (no intercept, `a0 = 0`). This is load-bearing: adding a
#'   spurious intercept column to the head base-point fit shifts the residual
#'   gradient and UNDER-estimates lambda_max for general (non-fused) D.
#' @param keep_dual logical: attach attribute `"head_dual"`, the dual
#'   `[z1; z2]` (with `z1 + D'z2 = g`) behind the value when one was formed,
#'   used by `sparsenal()` to certify the head point of the path, and
#'   attribute `"head_fit"`, `list(beta, a0)`, the head solution itself (the
#'   base-point fit: `beta` in null(D), or 0 when gamma > 0), which seeds the
#'   first lambda of the GLM path.
#' @keywords internal
.genlasso_head_lambda_max <- function(x, y, Dm, fam, weights, offset,
                                       gamma = 0, intercept = TRUE, keep_dual = FALSE) {
  y <- as.double(y); weights <- as.double(weights)
  n <- length(y)
  Ds <- .as_dgC_matrix(Dm)
  one <- if (intercept) matrix(1.0, n, 1) else NULL
  N <- trend <- NULL
  full_rank <- FALSE
  if (gamma > 0) {
    # gamma > 0: the head is beta = 0 exactly; base point = intercept-only fit
    # (or the empty fit when there is no intercept).
    Z <- one
    zcol <- if (intercept) 0L else integer(0)
  } else {
    # gamma == 0: base point = (GL)M fit over span{[intercept,] X %*% null(D)}.
    # Trends of order three and four: polynomials in the positions.
    trend <- if (.trend_exact_on()) trend_order_head_cpp(Ds)
    N <- if (is.null(trend)) .sparse_null_basis(Ds) else {
      u <- 2 * (trend$x - trend$x[1]) / (trend$x[length(trend$x)] - trend$x[1]) - 1
      .as_dgC_matrix(qr.Q(qr(outer(u, seq_len(trend$order) - 1L, `^`))))
    }
    # x = NULL (denoising, A = I): the unpenalized directions are null(D) itself.
    XN <- if (is.null(N) || ncol(N) == 0) NULL else if (is.null(x)) N else .dense_mult(x, N)
    Z <- cbind(one, XN)
    if (!is.null(Z)) Z <- as.matrix(Z)
    # zcol: the source of each column of Z, 0 for the intercept and k for
    # column k of N (kept through the subsetting below for the head fit).
    zcol <- c(if (intercept) 0L, if (!is.null(XN)) seq_len(ncol(N)))
    # The intercept can lie in span(X N) (x = diag(n) with a connected D has
    # null(D) = span{1}); glm.fit would alias a coefficient to NA. The base
    # point depends only on span(Z), so keep a basis of it.
    if (!is.null(Z) && ncol(Z) > 1) {
      qz <- qr(Z, tol = 1e-9)
      full_rank <- qz$rank == ncol(Z)
      if (qz$rank < ncol(Z)) {
        keep <- qz$pivot[seq_len(qz$rank)]
        Z <- Z[, keep, drop = FALSE]; zcol <- zcol[keep]
      }
    }
  }
  head_fit <- NULL
  if (is.null(Z) || ncol(Z) == 0) {
    # No unpenalized directions and no intercept: base point is mu(offset).
    eta <- offset
  } else {
    spec <- if (identical(fam$family, "gaussian")) NULL else tryCatch(glm_family_spec(fam), error = function(e) NULL)
    if (is.null(spec) || !intercept) {
      hf <- suppressWarnings(glm.fit(Z, y, weights = weights, offset = offset, family = fam,
                                     control = glm.control(epsilon = 1e-12, maxit = 100L)))
    } else {
      hf <- .glm_unpenalized_fit(Z, y, spec, weights, offset, full_rank = full_rank)
    }
    eta <- as.numeric(Z %*% hf$coefficients) + offset
    # The head solution as (beta, a0): eta - offset = a0 + x beta with
    # beta = N c (GLM path only, which carries the intercept). Z has full
    # column rank after the subsetting above; a non-finite coefficient would
    # only make the seed unusable, so it is zeroed (the seed is a start point,
    # certified or improved by the engine like any other).
    if (keep_dual && intercept) {
      cf <- as.numeric(hf$coefficients); cf[!is.finite(cf)] <- 0
      kN <- zcol > 0L
      hb <- if (any(kN)) as.numeric(N[, zcol[kN], drop = FALSE] %*% cf[kN]) else numeric(ncol(Ds))
      head_fit <- list(beta = hb, a0 = sum(cf[zcol == 0L]))
    }
  }
  if (keep_dual && intercept && is.null(head_fit))
    head_fit <- list(beta = numeric(ncol(Ds)), a0 = 0)
  mu <- fam$linkinv(eta); me <- fam$mu.eta(eta); v <- fam$variance(mu)
  score <- weights * (mu - y) * me / v
  # 0/0 where a mean equals an outcome on the boundary of its range: the limit.
  lim <- which(is.nan(score))
  if (length(lim) && fam$family %in% c("poisson", "binomial"))
    score[lim] <- (weights * me * if (fam$family == "poisson") 1 else ifelse(y == 0, 1, -1))[lim]
  g <- if (is.null(x)) as.numeric(score) else as.numeric(.dense_crossprod(x, score))   # raw, no 1/n
  # A fitted mean on the boundary of its range (a zero mean under
  # poisson("identity"), a mean of 1 under binomial("log")) keeps a nonzero
  # score, balanced by the constraint. The part of g along null(D) is that
  # multiplier, so it is removed before the dual of the rows of D is formed.
  if (gamma == 0 && !is.null(N) && ncol(N) > 0 && any(g != 0) &&
      paste(fam$family, fam$link) %in% c("poisson identity", "poisson sqrt", "binomial log", "binomial identity")) {
    Ng <- as.numeric(Matrix::crossprod(N, g))
    if (max(abs(Ng)) > 1e-10 * (1 + max(abs(g))))
      g <- g - as.numeric(N %*% Matrix::solve(Matrix::crossprod(N), Ng))
  }
  if (gamma > 0) {
    lmax <- .genlasso_joint_lambda_max(g, Ds, gamma)
  } else {
    # rank(D) = p - ncol(N) < nrow(D) means DD^T is singular (every graph with
    # a cycle); its sparse LU then only fails, after filling to near-dense on
    # expander-like graphs (533 s for an Erdos-Renyi graph with p = 1e4).
    rank_deficient <- !is.null(N) && nrow(Ds) > ncol(Ds) - ncol(N)
    lmax <- NA_real_
    u <- if (!is.null(trend)) trend_order_head_cpp(Ds, g)
    if (!is.null(u) && all(is.finite(u))) {
      lmax <- structure(max(abs(u)), head_dual = c(numeric(ncol(Ds)), u))
    } else if (rank_deficient) {
      # Graph rows: exact head by max-flow (utilities.cpp).
      graph <- .graph_incidence(Ds)
      if (!is.null(graph))
        lmax <- graph_head_lambda_max_cpp(graph$from, graph$to, graph$w, g)
      if (is.na(lmax)) lmax <- .genlasso_rankdef_lambda_max(g, Ds)
    } else {
      Dg <- as.numeric(Ds %*% g)
      DDt <- Ds %*% Matrix::t(Ds)              # sparse x sparse -> sparse (banded)
      # u solves DD^T u = D g. For full-row-rank D this is the unique sparse
      # Cholesky certificate. If DD^T is singular, refine the dual-box gauge with
      # the certified denoising feasibility oracle rather than using the
      # minimum-L2 pseudoinverse as though it minimized L-infinity norm.
      u <- tryCatch(suppressWarnings(as.numeric(Matrix::solve(DDt, Dg))),
                    error = function(e) NULL)
      if (is.null(u) || any(!is.finite(u))) {
        lmax <- .genlasso_rankdef_lambda_max(g, Ds)
      } else {
        lmax <- structure(max(abs(u)), head_dual = c(numeric(ncol(Ds)), u))
      }
    }
  }
  # At the head threshold the solution is marginal and the solver can leave a
  # tolerance-scale residue. A 0.5% cushion makes the returned head safely
  # inactive. The rank-deficient gamma=0 certificate is handled separately.
  # keep_dual: attribute "head_dual", the dual [z1; z2] with z1 + D'z2 = g
  # behind the value (when one was formed), for the head-point polish
  # candidate in sparsenal(); the head's KKT dual is its negative.
  out <- as.numeric(lmax) * (1 + 5e-3)
  if (keep_dual && !is.null(attr(lmax, "head_dual"))) attr(out, "head_dual") <- attr(lmax, "head_dual")
  if (!is.null(head_fit)) attr(out, "head_fit") <- head_fit
  out
}

#' Genlasso-GLM lambda_max via the working gradient at the path-head fit
#'
#' Thin wrapper over [.genlasso_head_lambda_max()] for the general-GLM
#' generalized lasso path. See that function for the formula and the sparse
#' (no dense SVD / ginv) construction of `null(D)` and `(DD^T)^{-1}`.
#'
#' @param gamma the lasso weight ratio lambda1/lambda2 (0 for pure genlasso).
#' @param keep_dual logical: attach attribute `"head_dual"`, the dual
#'   `[z1; z2]` (with `z1 + D'z2 = g`) behind the value when one was formed,
#'   used by `sparsenal()` to certify the head point of the path, and
#'   attribute `"head_fit"`, `list(beta, a0)`, the head solution itself (the
#'   null(D) fit, or beta = 0 when gamma > 0), which seeds the first lambda of
#'   the wide (y-form) GLM path.
#' @keywords internal
glm_lambda_max_genlasso <- function(x, y, Dm, spec, weights, offset, gamma = 0,
                                    keep_dual = FALSE) {
  # GLM path carries a separate intercept a0. For x = NULL with D 1 = 0 the
  # intercept direction 1 already lies in null(D), so it is not added again.
  .genlasso_head_lambda_max(x, y, Dm, spec$family, weights, offset, gamma,
                            intercept = !is.null(x), keep_dual = keep_dual)
}
