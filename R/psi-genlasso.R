#' Exact post-selection inference for the generalized lasso at a fixed lambda
#'
#' Conditional selective inference for the generalized lasso's boundary set
#' (`penalty = "genlasso"`: fusion, trend filtering, graph fusion, and, with
#' `gamma > 0`, sparse fusion), at a *fixed* `lambda`, generalizing
#' [lasso_infer()]'s polyhedral construction (Lee, Sun, Sun and Taylor, 2016)
#' from `D = I` to an arbitrary difference matrix `D`. The full derivation
#' --- KKT stationarity, the null-space closed form for the fit, the
#' sign-consistency and inactive-dual-box polyhedral pieces, and the
#' `gamma > 0` reduction via `D_full = rbind(gamma * diag(p), D)` --- is
#' proved in `docs/genlasso-selective-inference-math.tex` (repository root,
#' one level above the package); this function implements that construction
#' directly.
#'
#' @details
#' **Scale.** Unlike [lasso_infer()], this function performs **no
#' standardization**: `x` and `y` are used exactly as supplied, matching
#' `sparsenal(..., penalty = "genlasso")`'s own raw-scale convention (that
#' engine's `standardize` argument is documented as ignored for this
#' penalty, and it fits no separate intercept). Reported `estimate` and
#' `std.error` are therefore on the raw scale of whatever `x`, `y` are
#' passed in; if `x` is not already centered/scaled, the reported
#' coefficients are not on the same scale as [lasso_infer()]'s (which are
#' always converted back to the original, unstandardized `x` scale).
#'
#' **Target.** For coefficient index `j`, the target is the `j`-th
#' coordinate of the population OLS fit restricted to `null(D[Bc, ])`
#' (`Bc` the inactive rows of `D`, or of `D_full` when `gamma > 0`) --- the
#' direct generalization of [lasso_infer()]'s "OLS-in-active-set" target,
#' defined for every `j` in `1:p` (not only an active subset, since
#' "active" for a general `D` refers to boundary rows of `D`, not
#' individual coefficients). Use `which` to restrict which coefficients are
#' reported.
#'
#' **`gamma > 0`** (the mixed `lambda*gamma*||beta||_1 + lambda*||D
#' beta||_1` sparse-fusion penalty) is handled by constructing `D_full =
#' rbind(gamma * diag(p), D)` once and running the identical single-`D`
#' construction on it; this is exact, not an approximation (the mixed
#' penalty is algebraically identical to a pure `D_full`-penalty problem).
#'
#' **Regularity.** The construction requires `D[Bc, ]` (or `D_full[Bc, ]`)
#' to have full row rank at the observed boundary set (e.g. this can fail
#' for a graph-fusion `D` whose inactive edges contain a cycle). This is
#' checked at runtime; on failure, `genlasso_infer()` errors rather than
#' silently returning a possibly-invalid interval.
#'
#' `lambda` must be fixed independently of `y`, for the same reason as in
#' [lasso_infer()]: a cross-validation-chosen `lambda` depends on `y`,
#' invalidating the fixed-lambda conditioning argument. Use [split_infer()]
#' if `lambda` must be chosen adaptively (at the cost of covering only a
#' data-fission target, not this function's boundary-set target).
#' Exact Gaussian pivots additionally require the correct noise standard
#' deviation. Estimated `sigma` gives approximate plug-in inference, recorded
#' in the returned `validity` field.
#'
#' @param x design matrix (n x p), used on its raw (unstandardized) scale,
#'   or `NULL` for the denoising / signal-approximation mode (`x` acts as
#'   the identity, matching `sparsenal(x = NULL, penalty = "genlasso")`).
#' @param y response vector (length n if `x` is supplied, length p if
#'   `x = NULL`), raw (uncentered) scale.
#' @param D the `m x p` difference/penalty matrix (`ncol(D)` must equal
#'   `p`); see [fusion_matrix_1d()], [trendfilter_matrix()],
#'   [graph_diff_matrix()].
#' @param gamma nonnegative sparse-fusion weight (default `0`, pure
#'   generalized lasso); see Details.
#' @param lambda a single lambda value, fixed independently of `y` (see
#'   Details).
#' @param which optional integer vector of coefficient indices (`1:p`) to
#'   report; `NULL` (default) reports all `p`.
#' @param sigma known or plug-in noise standard deviation; estimated via
#'   [psi_estimate_sigma_genlasso()] if `NULL` (default).
#' @param level confidence level (default `0.95`).
#' @param nfolds folds used only for the internal sigma estimate, when
#'   `sigma` is not supplied.
#' @param tol KKT tolerance for the fixed-lambda solve (default `1e-8`).
#' @param ... passed to [sparsenal()] for the fixed-lambda fit.
#'
#' @return An object of class `c("genlasso_infer", "sparsenal_psi")`: a
#'   list with `table` (columns `term`, `estimate`, `std.error`,
#'   `statistic`, `p.value`, `conf.low`, `conf.high`), `boundary` (indices
#'   of the active/boundary rows of `D`, or of `D_full` when `gamma > 0`),
#'   `signs`, `lambda`, `gamma`, `sigma`, `level`, and `call`.
#'
#' @references
#' Lee, J. D., Sun, D. L., Sun, Y. and Taylor, J. E. (2016). Exact
#' post-selection inference, with application to the lasso. *Annals of
#' Statistics*, 44(3), 907-927.
#'
#' @seealso [infer], the unified fit-first entry point that dispatches to this engine.
#'
#' @examples
#' set.seed(3)
#' p <- 60
#' true_signal <- rep(c(0, 4, -2), each = p / 3)
#' y <- true_signal + rnorm(p)
#' D <- fusion_matrix_1d(p)
#' fit <- genlasso_infer(x = NULL, y = y, D = D, lambda = 1, sigma = 1)
#' print(fit$table)
#'
#' @export
genlasso_infer <- function(x = NULL, y, D, gamma = 0, lambda, which = NULL,
                           sigma = NULL, level = 0.95, nfolds = 10,
                           tol = 1e-8, ...) {
  if (missing(lambda) || is.null(lambda) || length(lambda) != 1) {
    stop("genlasso_infer() requires a single explicit `lambda`, fixed ",
         "independently of y; see ?genlasso_infer for why (selective ",
         "inference at a cross-validated lambda is not what this function ",
         "guarantees -- use split_infer() if lambda must be chosen ",
         "adaptively).")
  }
  D <- .as_dgC_matrix(D); m <- nrow(D); p <- ncol(D)
  y <- as.numeric(y)
  denoising <- is.null(x)
  Xs <- if (denoising) NULL else .validate_x(x,preserve_sparse=TRUE)  # NULL sentinel: identity design
  if (!denoising && ncol(Xs) != p) {
    stop(sprintf("ncol(x) = %d must equal ncol(D) = %d", ncol(Xs), p))
  }
  n <- if (denoising) p else nrow(Xs)
  yc <- y  # RAW, uncentered (Remark rmk:convention: no standardization)

  sigma_supplied <- !is.null(sigma)
  dots <- list(...)
  if (!is.null(dots$family) && !.is_gaussian_identity(dots$family))
    stop("Polyhedral generalized-lasso inference requires Gaussian identity errors.",call.=FALSE)

  fit <- .sparsenal_quiet(x = x, y = y, penalty = "genlasso", D = D, gamma = gamma,
                   lambda = lambda, tol = tol, ...)
  if (!isTRUE(fit$certified[1]))
    stop("Polyhedral inference requires a certified fixed-lambda refit.",call.=FALSE)
  beta_hat <- fit$beta[, 1]
  lambda_n <- lambda  # raw scale: NOT n * lambda

  if (gamma > 0) {
    Dfull <- rbind(gamma * Matrix::Diagonal(p), D)
    mfull <- p + m
  } else {
    Dfull <- D
    mfull <- m
  }

  Db <- as.numeric(Dfull %*% beta_hat)
  B  <- which(abs(Db) > 1e-8)
  Bc <- setdiff(seq_len(mfull), B)
  sB <- sign(Db[B])
  kB <- length(B)

  r_expected <- p - length(Bc)
  N <- if (length(Bc) > 0) .sparse_null_basis(Dfull[Bc, , drop = FALSE]) else Matrix::Diagonal(p)
  if (is.null(N) || ncol(N) != r_expected) {
    stop("genlasso_infer(): the inactive block D[Bc, ] (D_full when ",
         "gamma > 0) is rank-deficient at this lambda (the row-rank ",
         "regularity condition fails; see the math document's Remark on ",
         "the degenerate case, e.g. a cycle in a graph-fusion D restricted ",
         "to the inactive edges). Exact inference is not certified by this ",
         "construction at this lambda/D combination.")
  }

  XsN <- if (denoising) N else as.matrix(Xs %*% N)
  G_N <- as.matrix(Matrix::crossprod(XsN))
  GinvN <- tryCatch(if(ncol(N)) solve(G_N) else matrix(0,0,0), error = function(e) {
    stop("genlasso_infer(): the design restricted to null(D[Bc, ]) is ",
         "rank-deficient; the null-space-restricted OLS target is not ",
         "identified. Original error: ", conditionMessage(e))
  })

  DB <- Dfull[B, , drop = FALSE]
  DBN <- as.matrix(DB %*% N)
  # Complete event products in the reduced null-space coordinates. No p x p
  # projector, p x n residual operator, or m x n polyhedron is materialized.
  active_product <- function(v) {
    if (!kB) return(numeric(0))
    -sB*as.numeric(DBN %*% (GinvN %*% Matrix::crossprod(XsN,v)))
  }
  b1 <- if(kB) -lambda_n*sB*as.numeric(DBN %*% (GinvN %*% crossprod(DBN,sB))) else numeric(0)
  DBc <- Dfull[Bc, , drop = FALSE]
  if(length(Bc)) {
    inactive_factor <- Matrix::Cholesky(Matrix::tcrossprod(DBc),LDL=FALSE)
    inactive_solve <- function(v) as.numeric(Matrix::solve(inactive_factor,v,system="A"))
    inactive_product <- function(v) {
      raw <- if(denoising) v else as.numeric(Matrix::crossprod(Xs,v))
      proj <- as.numeric(XsN %*% (GinvN %*% Matrix::crossprod(XsN,v)))
      projected <- if(denoising) proj else as.numeric(Matrix::crossprod(Xs,proj))
      inactive_solve(DBc %*% (raw-projected))
    }
    Qb <- if(kB) as.numeric(Matrix::crossprod(DB,sB)) else numeric(p)
    proj_q <- as.numeric(XsN %*% (GinvN %*% Matrix::crossprod(N,Qb)))
    Qterm <- if(denoising) proj_q else as.numeric(Matrix::crossprod(Xs,proj_q))
    shift <- inactive_solve(DBc %*% (lambda_n*(Qb-Qterm)))
    b2 <- lambda_n+shift;b2p <- lambda_n-shift
  } else {b2<-b2p<-numeric(0)}
  constraint_product <- function(v) {
    a <- active_product(v)
    if(!length(Bc)) return(a)
    r <- inactive_product(v)
    c(a,r,-r)
  }
  bvec <- c(b1,b2,b2p)

  viol <- constraint_product(yc) - bvec
  tolcheck <- 1e-3 * pmax(1, abs(bvec))
  if (any(viol > tolcheck)) {
    warning("genlasso_infer(): reconstructed polyhedral constraints are ",
            "violated by the observed data beyond numerical tolerance ",
            "(max violation ", signif(max(viol - tolcheck), 3), "); this ",
            "should not happen at a certified KKT solution and may indicate ",
            "a boundary-set/sign mismatch. Results may be unreliable.")
  }

  which_idx <- if (is.null(which)) seq_len(p) else as.integer(which)
  if (any(which_idx < 1L) || any(which_idx > p)) {
    stop("genlasso_infer(): `which` must contain integer indices between 1 ",
         "and ncol(D) = ", p, ".")
  }
  if (is.null(sigma)) {
    sigma <- psi_estimate_sigma_genlasso(x, y, D = D, gamma = gamma,
                                         nfolds = nfolds)
  }
  if (!is.finite(sigma) || sigma <= 0) {
    stop("Estimated/supplied sigma is not a positive finite number.")
  }

  rows <- lapply(which_idx, function(j) {
    eta <- as.numeric(XsN %*% (GinvN %*% as.numeric(N[j,])))
    eta_norm2 <- sum(eta^2)
    if (eta_norm2 < 1e-12) {
      return(c(estimate = NA_real_, std.error = NA_real_, statistic = NA_real_,
               p.value = NA_real_, conf.low = NA_real_, conf.high = NA_real_))
    }
    sigma_eta <- sigma * sqrt(eta_norm2)
    c_pivot <- eta / eta_norm2
    t_obs <- sum(eta * yc)
    z <- yc - c_pivot * t_obs
    Gz <- constraint_product(z); Gc <- constraint_product(c_pivot)
    resid <- bvec - Gz
    pos <- Gc > 1e-10; neg <- Gc < -1e-10
    Vup <- if (any(pos)) min(resid[pos] / Gc[pos]) else Inf
    Vlo <- if (any(neg)) max(resid[neg] / Gc[neg]) else -Inf
    pval <- tnorm_pvalue(t_obs, 0, sigma_eta, Vlo, Vup)
    ci <- tnorm_ci(t_obs, sigma_eta, Vlo, Vup, level)
    c(estimate = t_obs, std.error = sigma_eta, statistic = t_obs / sigma_eta,
      p.value = pval, conf.low = unname(ci["lo"]), conf.high = unname(ci["hi"]))
  })
  tbl <- as.data.frame(do.call(rbind, rows))
  colnms <- if (!denoising && !is.null(colnames(Xs))) colnames(Xs)[which_idx]
           else paste0("V", which_idx)
  tbl <- cbind(term = colnms, tbl); rownames(tbl) <- NULL

  out <- list(method = "genlasso (polyhedral)", table = tbl, boundary = B,
             signs = sB, lambda = lambda, gamma = gamma, sigma = sigma,
             level = level,
             validity = if (sigma_supplied) "conditional Gaussian" else "approximate plug-in",
             nuisance_source = if (sigma_supplied) "supplied" else "estimated",
             call = match.call())
  class(out) <- c("genlasso_infer", "sparsenal_psi")
  out
}
