#' Exact post-selection inference for the lasso at a fixed lambda
#'
#' Conditional selective inference for the lasso's selected variables,
#' following the polyhedral construction of Lee, Sun, Sun & Taylor (2016,
#' Annals of Statistics). At a *fixed* `lambda`, the lasso's active set and
#' signs determine a polyhedron `{y : Gamma \%*\% y <= b}` in outcome space
#' (the event "this exact selection happens"); conditional on that event, a
#' linear contrast of `y` targeting an active coefficient follows a truncated
#' Gaussian distribution with truncation limits computable in closed form,
#' giving exact finite-sample p-values and confidence intervals for the
#' selected model's coefficients.
#'
#' @details
#' The inferential target for the `j`-th active coefficient is the
#' population OLS coefficient of `x_j` in the regression of the mean
#' response on the *selected* design (the "OLS-in-active-set" target, also
#' called the projection or partial-regression target in this literature) --
#' not the lasso's own shrunk coefficient. This is the standard target for
#' polyhedral selective inference; see Lee et al. (2016), Section 2.
#'
#' The polyhedron is built exactly against `sparsenal`'s own fitting
#' convention: columns of `x` are centered and scaled to population unit
#' variance, `y` is centered, and the standardized-scale objective is
#' `(1/2n) ||yc - Xs beta||^2 + lambda ||beta||_1` (matching
#' `sparsenal(..., penalty = "lasso")` exactly). `sparsenal`'s semismooth
#' Newton solver is run at the supplied `lambda` with a tight tolerance, so
#' the recovered active set and signs -- the input to the polyhedron -- are
#' certified to a KKT residual far tighter than the active-set tolerances
#' typically used by lasso solvers for this purpose; an approximate solve
#' with a misidentified active set or sign would silently condition on the
#' wrong event and invalidate the guarantee.
#'
#' **`lambda` must be fixed independently of `y`.** Selective inference at a
#' cross-validation-chosen `lambda` is not solved by this construction (the
#' CV choice depends on `y`, which is exactly what invalidates the fixed-
#' lambda conditioning argument); treating a CV-chosen `lambda` as fixed here
#' is common informal practice but is not the guarantee this function
#' documents. Use [split_infer()] if `lambda` must be chosen adaptively.
#'
#' Exact Gaussian pivots require the correct noise standard deviation. If
#' `sigma` is estimated from `y`, the returned intervals are approximate
#' plug-in intervals; the fixed-lambda theorem does not establish their
#' finite-sample coverage.
#'
#' @param x design matrix (n x p), original (unstandardized) scale.
#' @param y response vector (length n).
#' @param lambda a single lambda value, on the same scale as
#'   `sparsenal(x, y, penalty = "lasso", lambda = lambda)`, fixed
#'   independently of `y` (see Details).
#' @param sigma known or plug-in noise standard deviation; estimated via
#'   [psi_estimate_sigma()] if `NULL` (default).
#' @param level confidence level (default `0.95`).
#' @param nfolds folds used only for the internal sigma estimate, when
#'   `sigma` is not supplied.
#' @param tol KKT tolerance for the fixed-lambda solve (default `1e-8`,
#'   tighter than the package default, since the active set and signs feed
#'   directly into the conditioning polyhedron).
#' @param standardize whether to scale the centered columns, matching the
#'   fixed-lambda fitting convention (default TRUE).
#' @param ... passed to [sparsenal()] for the fixed-lambda fit.
#'
#' @return An object of class `c("lasso_infer", "sparsenal_psi")`: a list
#'   with `table` (columns `term`, `estimate`, `std.error`, `statistic`,
#'   `p.value`, `conf.low`, `conf.high`), `active`, `signs`, `lambda`,
#'   `sigma`, `level`, and `call`.
#'
#' @references
#' Lee, J. D., Sun, D. L., Sun, Y. and Taylor, J. E. (2016). Exact
#' post-selection inference, with application to the lasso. *Annals of
#' Statistics*, 44(3), 907-927.
#'
#' @seealso [infer], the unified fit-first entry point that dispatches to this engine.
#'
#' @examples
#' set.seed(1)
#' n <- 200; p <- 50
#' x <- matrix(rnorm(n * p), n, p)
#' beta <- c(2, -2, 1.5, rep(0, p - 3))
#' y <- as.numeric(x %*% beta) + rnorm(n)
#' fit <- lasso_infer(x, y, lambda = 0.2, sigma = 1)
#' print(fit)
#'
#' @export
lasso_infer <- function(x, y, lambda, sigma = NULL, level = 0.95, nfolds = 10,
                        tol = 1e-8, standardize = TRUE, ...) {
  if (missing(lambda) || is.null(lambda) || length(lambda) != 1) {
    stop("lasso_infer() requires a single explicit `lambda`, fixed ",
         "independently of y; see ?lasso_infer for why (selective ",
         "inference at a cross-validated lambda is not what this function ",
         "guarantees -- use split_infer() if lambda must be chosen ",
         "adaptively).")
  }
  x <- .validate_x(x,preserve_sparse=TRUE); y <- as.numeric(y)
  n <- nrow(x); p <- ncol(x)

  dots <- list(...)
  if (!is.null(dots$penalty.factor))
    stop("Polyhedral lasso inference does not support penalty.factor; use split_infer().",call.=FALSE)
  if (!is.null(dots$ridge) && !isTRUE(dots$ridge == 0))
    stop("Polyhedral lasso inference does not support ridge; use split_infer().",call.=FALSE)
  if (!is.null(dots$family) && !.is_gaussian_identity(dots$family))
    stop("Polyhedral lasso inference requires Gaussian identity errors.",call.=FALSE)
  sigma_supplied <- !is.null(sigma)
  sparse_x <- methods::is(x,"sparseMatrix")
  s <- if (sparse_x) .sparse_standardize_inputs(x,y,standardize) else
    standardize_inputs(x, y, standardize)
  Xs <- s$Xs; yc <- s$yc; scale <- s$scale

  fit <- .sparsenal_quiet(x = x, y = y, penalty = "lasso", lambda = lambda, tol = tol,
                   standardize = standardize, ...)
  if (!isTRUE(fit$certified[1]))
    stop("Polyhedral inference requires a certified fixed-lambda refit.",call.=FALSE)
  beta_orig <- fit$beta[, 1]
  active <- which(abs(beta_orig) > 1e-8)
  signs <- sign(beta_orig[active])
  kA <- length(active)

  colnms <- colnames(x)
  term_names <- if (!is.null(colnms)) colnms[active] else paste0("V", active)

  empty_out <- function() {
    out <- list(method = "lasso (polyhedral)", table = data.frame(
                  term = character(0), estimate = numeric(0), std.error = numeric(0),
                  statistic = numeric(0), p.value = numeric(0),
                  conf.low = numeric(0), conf.high = numeric(0)),
                active = integer(0), signs = numeric(0), lambda = lambda,
                sigma = sigma, level = level,
                validity = if (sigma_supplied) "conditional Gaussian" else "approximate plug-in",
                nuisance_source = if (sigma_supplied) "supplied" else "estimated",
                standardize = standardize, call = match.call())
    class(out) <- c("lasso_infer", "sparsenal_psi")
    out
  }
  if (kA == 0) return(empty_out())
  if (kA >= n - 1) {
    stop("Active set (", kA, " variables) leaves too few degrees of freedom ",
         "for the active-set OLS target to be identified (n = ", n, "); ",
         "choose a larger lambda.")
  }

  if (is.null(sigma)) sigma <- psi_estimate_sigma(x, y, penalty = "lasso", nfolds = nfolds,
                                               standardize = standardize)
  if (!is.finite(sigma) || sigma <= 0) stop("Estimated/supplied sigma is not a positive finite number.")

  lambda_eff <- n * lambda

  Xs_A <- if (sparse_x) .sparse_standardized_columns(x,s,active) else
    Xs[, active, drop = FALSE]
  G <- crossprod(Xs_A)
  Ginv <- tryCatch(solve(G), error = function(e) {
    stop("Active-set Gram matrix is singular or near-singular; the active ",
         "set may be collinear. Original error: ", conditionMessage(e))
  })

  # A1: active-coordinate sign constraints (diag(signs) beta_hat_A >= 0).
  GinvXtA <- Ginv %*% t(Xs_A)                 # |A| x n
  A1 <- -GinvXtA * signs                      # scales row i by signs[i]
  b1 <- -lambda_eff * signs * as.numeric(Ginv %*% signs)

  inactive <- setdiff(seq_len(p), active)
  inactive_product <- function(v) {
    all <- if (sparse_x)
      (as.numeric(Matrix::crossprod(x,v))-s$center*sum(v))/s$scale else
      as.numeric(crossprod(Xs,v))
    all[inactive]
  }
  if (length(inactive) > 0) {
    cvec <- inactive_product(as.numeric(Xs_A %*% (Ginv %*% signs)))
    bvec <- c(b1, lambda_eff * (1 - cvec), lambda_eff * (1 + cvec))
  } else {
    bvec <- b1
  }
  # Apply the complete polyhedron without storing its inactive n x p block:
  # R v = X_I' (I - X_A G_A^{-1} X_A') v. The selection event is unchanged.
  constraint_product <- function(v) {
    active_part <- as.numeric(A1 %*% v)
    if (!length(inactive)) return(active_part)
    projected <- as.numeric(v-Xs_A %*% (Ginv %*% crossprod(Xs_A,v)))
    r <- inactive_product(projected)
    c(active_part,r,-r)
  }

  viol <- constraint_product(yc) - bvec
  tolcheck <- 1e-3 * pmax(1, abs(bvec))
  if (any(viol > tolcheck)) {
    warning("Reconstructed polyhedral constraints are violated by the ",
            "observed data by more than the expected numerical tolerance ",
            "(max violation ", signif(max(viol - tolcheck), 3), "); this ",
            "should not happen at a certified KKT solution and may indicate ",
            "an active-set/sign mismatch. Results may be unreliable.")
  }

  rows <- lapply(seq_along(active), function(idx) {
    ej <- numeric(kA); ej[idx] <- 1
    eta <- as.numeric(Xs_A %*% (Ginv %*% ej))
    eta_norm2 <- sum(eta^2)
    sigma_eta <- sigma * sqrt(eta_norm2)
    c_pivot <- eta / eta_norm2
    t_obs <- sum(eta * yc)
    z <- yc - c_pivot * t_obs
    Gz <- constraint_product(z)
    Gc <- constraint_product(c_pivot)
    resid <- bvec - Gz
    pos <- Gc > 1e-10; neg <- Gc < -1e-10
    Vup <- if (any(pos)) min(resid[pos] / Gc[pos]) else Inf
    Vlo <- if (any(neg)) max(resid[neg] / Gc[neg]) else -Inf

    pval <- tnorm_pvalue(t_obs, 0, sigma_eta, Vlo, Vup)
    ci <- tnorm_ci(t_obs, sigma_eta, Vlo, Vup, level)
    scl <- scale[active[idx]]
    c(estimate = t_obs / scl, std.error = sigma_eta / scl,
      statistic = t_obs / sigma_eta, p.value = pval,
      conf.low = unname(ci["lo"]) / scl, conf.high = unname(ci["hi"]) / scl)
  })
  tbl <- as.data.frame(do.call(rbind, rows))
  tbl <- cbind(term = term_names, tbl)
  rownames(tbl) <- NULL

  out <- list(method = "lasso (polyhedral)", table = tbl, active = active,
             signs = signs, lambda = lambda, sigma = sigma, level = level,
             validity = if (sigma_supplied) "conditional Gaussian" else "approximate plug-in",
             nuisance_source = if (sigma_supplied) "supplied" else "estimated",
             standardize = standardize, call = match.call())
  class(out) <- c("lasso_infer", "sparsenal_psi")
  out
}
