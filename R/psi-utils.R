#' Scaled-lasso noise-standard-deviation estimator (Sun & Zhang, 2012)
#'
#' Jointly estimates `sigma` and the lasso fit by fixed-point iteration: at
#' the current `sigma`, refit the lasso at `lambda = lambda0 * sigma` for the
#' universal penalty level `lambda0 = sqrt(2 log(p) / n)`, then update `sigma`
#' from that fit's residual mean square, and repeat to convergence. An
#' available alternative to [psi_estimate_sigma()]'s default, but not used by
#' default: a larger-scale calibration check (paired against the naive
#' estimator, 200 replications, n = 100, p = 250, correlated design) found no
#' coverage advantage over the naive estimator, and roughly 3x wider
#' confidence intervals, so it is not obviously better for this package's
#' purposes and is kept here as a documented option, not the default.
#'
#' @keywords internal
psi_scaled_lasso_sigma <- function(x, y, tol = 1e-6, maxit = 50, ...) {
  n <- nrow(x); p <- ncol(x)
  lambda0 <- sqrt(2 * log(p) / n)
  sigma <- stats::sd(y)
  for (it in seq_len(maxit)) {
    lambda <- lambda0 * sigma
    fit <- .sparsenal_quiet(x = x, y = y, penalty = "lasso", lambda = lambda, tol = 1e-8, ...)
    resid <- y - (fit$a0[1] + as.numeric(x %*% fit$beta[, 1]))
    sigma_new <- max(sqrt(mean(resid^2)), 1e-8)
    if (abs(sigma_new - sigma) < tol * sigma) { sigma <- sigma_new; break }
    sigma <- sigma_new
  }
  sigma
}

#' Noise-standard-deviation estimator used by [lasso_infer()] when `sigma`
#' is not supplied
#'
#' Fits a cross-validated path and returns `sqrt(RSS / (n - df - 1))`,
#' where `df` counts nonzero coefficients. This is a plug-in estimate. The
#' fixed-lambda Gaussian selective-inference theorem assumes a known variance;
#' empirical coverage in a particular design does not establish finite-sample
#' validity after replacing that variance by this estimate.
#'
#' @keywords internal
psi_estimate_sigma <- function(x, y, penalty = "lasso", nfolds = 10, ...) {
  n <- nrow(x)
  cvfit <- .cv_sparsenal_quiet(x = x, y = y, penalty = penalty, nfolds = nfolds, ...)
  b <- as.numeric(coef(cvfit, s = "lambda.min"))
  fitted <- as.numeric(predict(cvfit, x, s = "lambda.min"))
  df <- sum(abs(b[-1]) > 1e-8)
  rss <- sum((y - fitted)^2)
  denom <- max(1, n - df - 1)
  sqrt(rss / denom)
}

#' Historical upper-bound working sigma estimate for randomized inference
#'
#' Inflates the residual point estimate using the upper endpoint of a nominal
#' chi-squared variance interval. The chi-squared reference is approximate
#' after CV selection and penalized fitting. The name is retained for
#' compatibility; this is a heuristic working estimate, not a guarantee of
#' conservative post-selection coverage.
#'
#' For a fixed working standard deviation `s`, Gaussian fission has
#' `Cov(U,V) = (sigma_true^2 - s^2) I`. Both underestimation and overestimation
#' invalidate independence. Estimation from the same response adds further
#' dependence. An upper endpoint cannot repair this theorem premise, so
#' [split_infer()] labels results using this estimate approximate plug-in.
#'
#' @param confidence_alpha tail probability for the working variance interval;
#'   distinct from the penalty's `alpha` passed through `...`.
#' @keywords internal
psi_estimate_sigma_conservative <- function(x, y, penalty = "lasso", nfolds = 10,
                                            confidence_alpha = 0.1, ...) {
  if (length(confidence_alpha)!=1L || !is.finite(confidence_alpha) ||
      confidence_alpha<=0 || confidence_alpha>=1)
    stop("confidence_alpha must be strictly between 0 and 1.",call.=FALSE)
  n <- nrow(x)
  cvfit <- .cv_sparsenal_quiet(x = x, y = y, penalty = penalty, nfolds = nfolds, ...)
  b <- as.numeric(coef(cvfit, s = "lambda.min"))
  fitted <- as.numeric(predict(cvfit, x, s = "lambda.min"))
  df_active <- sum(abs(b[-1]) > 1e-8)
  rss <- sum((y - fitted)^2)
  df_resid <- max(1, n - df_active - 1)
  sigma_hat <- sqrt(rss / df_resid)
  # upper endpoint of the two-sided (1-alpha) CI for sigma
  sigma_hat * sqrt(df_resid / stats::qchisq(confidence_alpha / 2, df_resid))
}

#' Degrees-of-freedom-corrected noise-standard-deviation estimator used by
#' [genlasso_infer()] when `sigma` is not supplied
#'
#' Identical in structure to [psi_estimate_sigma()] (fit a cross-validated
#' path, take `lambda.min`, estimate `sigma` from the residual sum of
#' squares), but with a corrected degrees-of-freedom term. A generalized
#' lasso fit (`penalty = "genlasso"`) is typically *dense* in `beta` even
#' when `D \%*\% beta` is sparse (e.g. a fused-lasso fit with 3 piecewise
#' levels has p nonzero coefficients but only 3 free degrees of freedom),
#' so [psi_estimate_sigma()]'s `sum(abs(beta) > tol)` formula --- correct
#' for the ordinary lasso, where nonzero `beta_j` \emph{is} the degrees of
#' freedom --- silently overstates `df` for genlasso fits, understating the
#' true residual degrees of freedom. The correct count is
#' ` r <- p - rank(D[Bc, ])` (`Bc` the inactive rows of `D`, or of
#' `D_full = rbind(gamma * diag(p), D)` when `gamma > 0`, at the
#' `lambda.min` fit), computed via the same verified null-space extractor
#' ([.sparse_null_basis()]) [genlasso_infer()] itself uses for the
#' inference construction. Unlike `genlasso_infer()`'s own regularity check,
#' this is only an ancillary plug-in estimate, so a rank-deficient inactive
#' block here falls back to the naive nonzero-count `df` with a warning
#' rather than erroring; the fixed-lambda inference construction's own
#' regularity check (at the user-supplied `lambda`, not `lambda.min`) is
#' the one that must never silently proceed on a degenerate fit.
#'
#' No separate `-1` degrees of freedom is subtracted for an intercept
#' (unlike [psi_estimate_sigma()]'s `n - df - 1`): `penalty = "genlasso"`
#' fits no separate intercept (`a0 \%in\% 0` always), and whenever `D`'s
#' null space contains a constant vector (as it does for fusion and
#' trend-filtering operators) an intercept-like unpenalized direction is
#' already counted inside `r` itself.
#'
#' @keywords internal
psi_estimate_sigma_genlasso <- function(x, y, D, gamma = 0, nfolds = 10, ...) {
  p <- ncol(D)
  denoising <- is.null(x)
  n <- if (denoising) p else nrow(x)
  # cv.sparsenal() (unlike sparsenal() itself) has no is.null(x) denoising
  # dispatch of its own -- it unconditionally does x <- as.matrix(x), which
  # errors outright on x = NULL. Rather than extend cv.sparsenal() (shared
  # by many other call sites, out of scope here), pass it an explicit
  # identity design for the denoising case; this is mathematically identical
  # to the denoising model (A = I_p), just materialized rather than routed
  # through sparsenal()'s internal gl_identity dispatch. The fitted-value
  # shortcut below (beta_hat, not predict()) is unaffected either way.
  cvfit <- .cv_sparsenal_quiet(x = if (denoising) diag(p) else x, y = y,
                        penalty = "genlasso", D = D, gamma = gamma,
                        nfolds = nfolds, ...)
  b <- as.numeric(coef(cvfit, s = "lambda.min"))
  beta_hat <- b[-1]
  # predict.cv.sparsenal()/predict.sparsenal() require a concrete `newx` and
  # do not accept x = NULL (as.matrix(NULL) would give a 0 x 0 matrix, not
  # the identity); for the denoising design (x = I_p), x %*% beta is just
  # beta itself, so the fitted values are beta_hat directly rather than
  # going through predict().
  fitted <- if (denoising) beta_hat else as.numeric(predict(cvfit, x, s = "lambda.min"))
  rss <- sum((y - fitted)^2)

  Dfull <- if (gamma > 0) rbind(gamma * diag(p), D) else D
  Db <- as.numeric(Dfull %*% beta_hat)
  Bc <- which(abs(Db) <= 1e-8)
  N <- if (length(Bc) > 0) .sparse_null_basis(Dfull[Bc, , drop = FALSE]) else diag(p)
  r <- if (!is.null(N)) ncol(N) else {
    warning("psi_estimate_sigma_genlasso(): null-space extraction failed at ",
            "the lambda.min fit; falling back to the naive nonzero-",
            "coefficient degrees-of-freedom count (may understate sigma for ",
            "a dense-beta fusion fit).")
    sum(abs(beta_hat) > 1e-8)
  }
  denom <- max(1, n - r)
  sqrt(rss / denom)
}

#' Lower-bound working Gamma shape estimate
#'
#' Returns a Pearson-dispersion point estimate adjusted downward on its log
#' scale. Its information approximation and degrees of freedom are heuristic
#' after penalized CV selection.
#'
#' Beta-Gamma thinning gives independent responses only at the true shape.
#' For fixed working shape `a` and true shape `alpha`,
#' `Cov(U_i,V_i) = eps*(1-eps)*mu_i^2*(a-alpha)/(alpha*(a+1))`.
#' Both directions of misspecification break independence; lowering the shape
#' does not establish conservative inference for an arbitrary selector.
#' [split_infer()] labels estimated-shape results approximate plug-in.
#'
#' @param confidence_alpha tail probability for the working shape adjustment;
#'   distinct from the penalty's `alpha` passed through `...`.
#' @keywords internal
psi_estimate_shape_conservative <- function(x, y, penalty = "lasso", nfolds = 10,
                                            confidence_alpha = 0.1, ...) {
  if (length(confidence_alpha)!=1L || !is.finite(confidence_alpha) ||
      confidence_alpha<=0 || confidence_alpha>=1)
    stop("confidence_alpha must be strictly between 0 and 1.",call.=FALSE)
  n <- nrow(x)
  cvfit <- .cv_sparsenal_quiet(x = x, y = y, family = stats::Gamma(link = "log"), penalty = penalty,
                        nfolds = nfolds, ...)
  b <- as.numeric(coef(cvfit, s = "lambda.min"))
  fitted_mu <- as.numeric(predict(cvfit, x, s = "lambda.min", type = "response"))
  df_active <- sum(abs(b[-1]) > 1e-8)
  df_resid <- max(1, n - df_active - 1)
  pearson_resid <- (y - fitted_mu) / fitted_mu
  phi_hat <- sum(pearson_resid^2) / df_resid
  alpha_hat <- 1 / phi_hat
  z <- stats::qnorm(1 - confidence_alpha / 2)
  se_log_alpha <- sqrt(1 / (df_resid * alpha_hat^2 * trigamma(alpha_hat)))
  exp(log(alpha_hat) - z * se_log_alpha)
}

#' log P(lo < Z < hi) for standard normal Z, numerically stable in the tails
#'
#' Uses the upper-tail (survival) log when the interval sits in the positive
#' half-line and the lower-tail log when it sits in the negative half-line, so
#' the subtraction never cancels two numbers that have both underflowed to 0.
#'
#' @keywords internal
.log_prob_between <- function(lo, hi) {
  if (hi <= lo) return(-Inf)
  if (lo >= 0) {
    # both bounds non-negative: work in the upper tail, which stays well away
    # from 0 there (pnorm(x) itself would underflow for large x).
    la <- stats::pnorm(lo, lower.tail = FALSE, log.p = TRUE)
    lb <- stats::pnorm(hi, lower.tail = FALSE, log.p = TRUE)
    # P(lo<Z<hi) = Q(lo) - Q(hi); log-diff via log1p(-exp(lb-la)) (lb<=la)
    return(la + log1p(-exp(lb - la)))
  }
  if (hi <= 0) {
    # both bounds non-positive: symmetric mirror of the case above.
    la <- stats::pnorm(lo, lower.tail = TRUE, log.p = TRUE)
    lb <- stats::pnorm(hi, lower.tail = TRUE, log.p = TRUE)
    return(lb + log1p(-exp(la - lb)))
  }
  # interval straddles 0: neither tail underflows near the middle.
  log(stats::pnorm(hi) - stats::pnorm(lo))
}

#' CDF of a truncated N(mean, sd^2) distribution on `[lo, hi]`, evaluated at x
#'
#' `F(x) = P(Z <= x | lo < Z < hi)` for `Z ~ N(mean, sd^2)`. Implemented in
#' log-space via [.log_prob_between()] so it stays accurate when `[lo, hi]` is
#' far in the tail of `N(mean, sd^2)` -- the regime that produces the long
#' post-selection confidence intervals documented in the literature.
#'
#' @keywords internal
tnorm_cdf <- function(x, mean, sd, lo, hi) {
  if (!is.finite(sd) || sd <= 0) return(NA_real_)
  a <- (lo - mean) / sd
  b <- (hi - mean) / sd
  z <- (x - mean) / sd
  z <- min(max(z, a), b)
  denom <- .log_prob_between(a, b)
  if (!is.finite(denom)) return(NA_real_)
  numer <- .log_prob_between(a, z)
  val <- exp(numer - denom)
  min(max(val, 0), 1)
}

#' Two-sided p-value for H0: mean = null_mean against a truncated-normal pivot
#' @keywords internal
tnorm_pvalue <- function(x, null_mean, sd, lo, hi) {
  p <- tnorm_cdf(x, null_mean, sd, lo, hi)
  if (is.na(p)) return(NA_real_)
  2 * min(p, 1 - p)
}

#' Invert the truncated-normal pivot for a (1-alpha) confidence interval
#'
#' `F_mu(x)` is monotone decreasing in `mu` for fixed `x`; the two-sided CI is
#' `{mu : alpha/2 <= F_mu(x) <= 1-alpha/2}`, so the lower endpoint solves
#' `F_mu(x) = 1-alpha/2` and the upper endpoint solves `F_mu(x) = alpha/2`.
#' The root-finding bracket expands geometrically until it brackets the root
#' or a generous cap is hit (a very wide/uninformative interval is a real,
#' reportable outcome for post-selection CIs, not a failure to hide).
#'
#' @keywords internal
tnorm_ci <- function(x, sd, lo, hi, level = 0.95) {
  alpha <- 1 - level
  target_lo <- 1 - alpha / 2   # solved by the CI's LOWER endpoint
  target_hi <- alpha / 2       # solved by the CI's UPPER endpoint

  solve_for <- function(target) {
    f <- function(mu) tnorm_cdf(x, mu, sd, lo, hi) - target
    span <- 10 * sd
    for (k in 1:8) {
      lower <- x - span; upper <- x + span
      fl <- f(lower); fu <- f(upper)
      if (is.finite(fl) && is.finite(fu) && fl * fu <= 0) {
        return(stats::uniroot(f, c(lower, upper), tol = sd * 1e-8)$root)
      }
      span <- span * 4
    }
    NA_real_
  }
  c(lo = solve_for(target_lo), hi = solve_for(target_hi))
}

# Labels for a set of indices: predictor names when known, "rows ..." of D for
# boundary rows; at most `max` shown.
.psi_set_label <- function(idx, labels = NULL, rows = FALSE, max = 20L) {
  if (!length(idx)) return("none")
  lab <- if (!is.null(labels) && length(labels) == length(idx)) as.character(labels)
         else as.character(idx)
  more <- length(lab) > max
  out <- paste(utils::head(lab, max), collapse = ", ")
  if (more) out <- paste0(out, ", ... (", length(lab), " in all)")
  if (rows) paste("rows", out) else out
}

# The plain-language header of a sparsenal_psi object, one string per line:
# the procedure, how the selection was made, what the estimates are, the
# selected set, and a note when the fit's own set differs from it.
.psi_header_lines <- function(x) {
  num <- function(v) format(signif(v, 4))
  split <- identical(x$method, "split")
  rows <- !is.null(x$boundary)
  sel <- if (!is.null(x$selected)) x$selected else if (rows) x$boundary else x$active
  terms <- if (!rows && !is.null(x$table$term))
    setdiff(as.character(x$table$term), "(Intercept)") else NULL
  out <- character(0)
  if (split) {
    copy <- switch(x$family %||% "gaussian",
      gaussian = sprintf("a randomized copy of y (noise ratio %s)", num(x$noise_ratio)),
      binomial = sprintf("a randomly flipped copy of y (flip probability %s)", num(x$thin_frac)),
      sprintf("a thinned copy of y (thinning fraction %s)", num(x$thin_frac)))
    lam <- x$selection_lambda
    tun <- x$selection_tuning
    selection <- if (is.null(lam)) {
      "Selection: supplied through `active`"
    } else if (!is.null(tun)) {
      sprintf("Selection: repeated on %s; %s = %s, tuned by %s on that copy", copy,
              x$select_s %||% tun$select_s, num(lam),
              if (identical(tun$method, "thin")) "data thinning" else "SURE")
    } else if (!is.null(x$select_s)) {
      sprintf("Selection: repeated on %s; %s = %s on that copy", copy, x$select_s, num(lam))
    } else {
      sprintf("Selection: on %s at the supplied lambda = %s", copy, num(lam))
    }
    estimates <- if (!is.null(x$structure)) {
      "Estimates: least-squares refit of the independent inference copy on the selected structure"
    } else switch(x$family %||% "gaussian",
      gaussian = "Estimates: unpenalized least-squares refit on the independent inference copy of y",
      poisson = "Estimates: unpenalized Poisson GLM refit on the independent inference copy of y",
      gamma = "Estimates: unpenalized Gamma GLM refit on the independent inference copy of y",
      binomial = "Estimates: unpenalized logistic refit of y, with an offset for the flipped copy")
    out <- c("Post-selection inference by randomized splitting", selection, estimates)
  } else if (grepl("polyhedral", x$method %||% "")) {
    pen <- if (grepl("^genlasso", x$method)) "generalized lasso" else "lasso"
    out <- c(sprintf("Post-selection inference by the polyhedral method (%s)", pen),
             sprintf("Inference: conditional on the selection event at the fixed lambda = %s, using all of y",
                     num(x$lambda)))
  } else {
    out <- paste0("Post-selection inference (", x$method, ")")
  }
  what <- if (rows) {
    if (!is.null(x$gamma) && isTRUE(x$gamma > 0) && !split) "Selected rows of rbind(gamma I, D)"
    else "Selected boundary rows of D"
  } else "Selected"
  out <- c(out, sprintf("%s (%d): %s", what, length(sel), .psi_set_label(sel, terms)))
  fs <- x$fit_selected
  if (!is.null(fs) && !setequal(as.integer(fs), as.integer(sel))) {
    lab <- .psi_set_label(fs, names(fs), rows = rows)
    out <- c(out, if (split)
      sprintf("The fit's own set from all of y (%s) is shown for comparison only and is not tested.", lab)
    else
      sprintf("The path fit's set at this lambda (%s) differs from that of the fixed-lambda refit, which is the set tested.", lab))
  }
  out
}

#' @method print sparsenal_psi
#' @export
print.sparsenal_psi <- function(x, digits = 4, ...) {
  cat(.psi_header_lines(x), sep = "\n")
  if (!is.null(x$validity)) cat("Validity: ", x$validity, "\n", sep="")
  if (!is.null(x$active) && length(x$active) == 0) {
    cat("No variables selected -- nothing to report.\n")
    return(invisible(x))
  }
  print(as.data.frame(lapply(x$table, function(col) {
    if (is.numeric(col)) round(col, digits) else col
  })), row.names = FALSE)
  invisible(x)
}

#' Confidence intervals from a sparsenal post-selection-inference object
#' @param object a `sparsenal_psi` object.
#' @param parm optional character vector subsetting rows by `term`.
#' @param level ignored except as a guard: if supplied and different from the
#'   object's fitted level, an error is raised (the intervals were computed at
#'   the fitted level and cannot be re-levelled without re-running inference).
#' @param ... ignored.
#' @return a two-column matrix (`conf.low`, `conf.high`) with `term` rownames.
#' @export
confint.sparsenal_psi <- function(object, parm = NULL, level = NULL, ...) {
  if (!is.null(level) && !isTRUE(all.equal(level, object$level)))
    stop("confint cannot re-compute at a different level; refit infer() ",
         "with the desired level.")
  tab <- object$table
  m <- as.matrix(tab[, c("conf.low", "conf.high")])
  rownames(m) <- as.character(tab$term)
  colnames(m) <- c("conf.low", "conf.high")
  if (!is.null(parm)) m <- m[as.character(parm), , drop = FALSE]
  m
}

#' Point estimates from a sparsenal post-selection-inference object
#' @param object a `sparsenal_psi` object.
#' @param ... ignored.
#' @return a numeric vector of estimates named by `term`.
#' @export
coef.sparsenal_psi <- function(object, ...) {
  stats::setNames(object$table$estimate, as.character(object$table$term))
}

#' Summarize a sparsenal post-selection-inference object
#' @param object a `sparsenal_psi` object.
#' @param ... ignored.
#' @return the object, invisibly (called for its printed side effect).
#' @method summary sparsenal_psi
#' @export
summary.sparsenal_psi <- function(object, ...) {
  cat(.psi_header_lines(object), sep = "\n")
  if (!is.null(object$validity)) cat("Validity:",object$validity,"\n")
  cat("Confidence level:", object$level, "\n")
  print(object$table)
  invisible(object)
}
