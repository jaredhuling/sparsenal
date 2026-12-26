# A workspace is local to one CV analysis fold and is discarded before the next.
# It contains no validation rows and is never included in the returned fit.
# The native quadratic workspace (a dense Gram of order p + n on tall designs)
# is built on first use: when the direct Huber route accepts every fit of a
# fold it is never needed, and at n = 20000 building it took 92% of a CV run.
# The nonconvex stages (R/robust-nonconvex.R) use one with observation weights.
.robust_cv_workspace <- function(x, y, D, delta, intercept, weights = rep(1, length(y))) {
  forced_beta <- Sys.getenv("SSNAL_GF_BETA", "")
  if (nzchar(forced_beta) && !startsWith(forced_beta, "0")) return(NULL)
  aug <- .robust_build_augmentation(x, y, D, 1, delta, weights, intercept)
  cache <- new.env(parent = emptyenv())
  cache$b <- aug$b
  list(augmentation = aug, cache = cache, delta = delta,
    outlier_penalty = aug$outlier_penalty)
}

# The native workspace of a CV workspace, created once and then shared by the
# fold's later fits; a workspace without a cache carries it directly.
.robust_workspace_native <- function(workspace) {
  cache <- workspace$cache
  if (is.null(cache)) return(workspace$native)
  if (is.null(cache$native)) {
    cache$native <- .robust_workspace_create(.robust_augmentation_A(workspace$augmentation),
      cache$b)
    cache$b <- NULL
  }
  cache$native
}

.robust_workspace_augmentation <- function(workspace, lambda) {
  lambda <- .robust_scalar(lambda, "lambda", 0)
  aug <- workspace$augmentation
  # The design, response and outlier block are constant. Rebuild only E.
  t0 <- proc.time()[3]
  cache <- workspace$cache
  if (!is.null(cache) && identical(cache$E_lambda, lambda)) {
    aug$E <- cache$E
    aug$metrics$construction_seconds <- 0
    return(aug)
  }
  op <- workspace$outlier_penalty
  if (is.null(op)) op <- rep(workspace$delta, aug$n)
  aug$E <- if (lambda == 0) {
    .robust_as_csc(cbind(Matrix::Matrix(0, aug$n, aug$p, sparse = TRUE),
      Matrix::Diagonal(x = op)))
  } else .robust_as_csc(Matrix::bdiag(lambda * aug$DF, Matrix::Diagonal(x = op)))
  aug$metrics$construction_seconds <- unname(proc.time()[3] - t0)
  # Successive fits at one lambda (the nonconvex stages) reuse E.
  if (!is.null(cache)) { cache$E <- aug$E; cache$E_lambda <- lambda }
  aug
}

.robust_cv_start <- function(previous, workspace, lambda) {
  if (is.null(previous) || !isTRUE(previous$audit$valid) || lambda <= 0 ||
      is.null(previous$configuration$lambda) || previous$configuration$lambda <= 0)
    return(NULL)
  aug <- workspace$augmentation
  primal <- c(previous$beta_full, previous$outlier[aug$keep])
  # Audit duals are in the original objective's units. Convert coefficient
  # blocks to the new lambda-scaled operator. The dual of outlier row i is
  # psi(r_i) / delta = score_i / (delta w_i) (it was score_i / delta, off by w_i
  # for non-unit weights). The native z-form projects the resulting dual onto
  # its current group balls.
  dual <- c(previous$audit$penalty_dual / lambda,
    previous$audit$score[aug$keep] / (workspace$delta *
      if (is.null(aug$weights_keep)) 1 else aug$weights_keep))
  if (length(primal) != .robust_augmentation_columns(aug) || length(dual) != nrow(aug$E) ||
      any(!is.finite(c(primal, dual)))) return(NULL)
  # The separable route also continues from the sigma its previous solve
  # would carry to a next penalty (NULL when that solve was not separable).
  out <- list(primal = as.numeric(primal), dual = as.numeric(dual))
  out$sigma <- previous$configuration$separable_sigma_next
  out
}

# Report native input validation after C++ stack resources have been released.
.robust_workspace_create <- function(a, b) {
  ans <- .robust_workspace_create_cpp(a, b)
  if (is.list(ans) && !is.null(ans$error)) stop(ans$error, call. = FALSE)
  ans
}

.robust_workspace_solve <- function(workspace, D, id, weights, tol,
                                     max_outer, max_inner, diagonal_bound,
                                     strict_inner, primal = NULL, dual = NULL) {
  ans <- .robust_workspace_solve_cpp(workspace, D, id, weights, tol,
    max_outer, max_inner, diagonal_bound, strict_inner, primal, dual)
  if (!is.null(ans$error)) stop(ans$error, call. = FALSE)
  ans
}
