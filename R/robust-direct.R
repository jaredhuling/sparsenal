# Direct proximal Newton solve of the original Huber objective,
#   F(theta) = sum_i w_i H_delta(y_i - xbar_i' theta) + lambda P(D theta),
# theta = (intercept, beta) as in aug$X and aug$DF. H_delta is quadratic on
# |r| < delta and linear outside, so on a fixed inlier set S the loss equals a
# quadratic with Hessian Xbar_S' W_S Xbar_S; that model is exact on the whole
# partition cell, not only to second order. Each step minimizes
#   (theta - theta_N)' M (theta - theta_N) / 2 + lambda P(D theta),
# M = Xbar_S' W_S Xbar_S + tau I, theta_N = theta - M^{-1} g, which equals the
# proximal Newton subproblem up to a constant. The dense z-form engine solves
# it from M and M theta_N, with the square factor R (R'R = M) and R theta_N for
# its gradient check, so its dimension is p + 1 rather than the n + p + 1 of
# the augmented solve. An Armijo search on F with a rounding
# allowance keeps every step a descent step; the solve stops when the
# proximal Newton decrement is below the objective's rounding scale. The
# original-Huber audit decides acceptance, as for every other attempt.
#
# Development study (October 2026, t3 noise with 10% shifted outliers, four
# penalties, n = 5000 to 20000, p = 50 and 200): 48 of 48 fits validated with
# 5 to 9 steps, 12 to 394 times faster than the augmented solve, objectives
# never above it by more than 5e-14 (relative). With p > n the inlier Hessian
# is rank deficient and the steps are poorly determined, so the route is used
# only when the design has at least as many rows as coefficients.
.robust_direct_eligible <- function(aug, lambda) {
  !isFALSE(getOption("sparsenal.robust_direct", TRUE)) && lambda > 0 &&
    aug$n >= aug$p && aug$p <= 4000L
}

# The design rows of the direct route. The augmentation stores X sparse; a
# dense crossproduct is much faster once more than a quarter of the entries are
# nonzero. The copy is made once per augmentation and kept in its lazy
# environment, so the points of a path share it: made at every point, the
# sparse row subset and its dense copy (115 MB and 76 MB at n = 10000,
# p = 1000) were the direct route's peak.
.robust_direct_design <- function(aug) {
  lazy <- .subset2(aug, "lazy")
  if (is.environment(lazy) && !is.null(lazy$direct_X)) return(lazy$direct_X)
  X <- .robust_keep_rows(aug$X, aug$keep)
  if (methods::is(X, "sparseMatrix") && .robust_nnzero(X) > 0.25 * prod(dim(X))) X <- as.matrix(X)
  if (is.environment(lazy)) lazy$direct_X <- X
  X
}

.robust_direct_newton <- function(aug, y, weights, lambda, delta, group_spec,
                                  intercept = TRUE, tol = 1e-9, max_steps = 50L,
                                  theta0 = NULL) {
  X <- .robust_direct_design(aug)
  yk <- y[aug$keep]; wk <- as.numeric(weights)[aug$keep]
  p <- ncol(X)
  # Weighted inlier Gram: Eigen's symmetric rank-k update for dense X (R's
  # reference BLAS was half the solve time), Matrix for sparse X.
  gram <- function(rows, scale) {
    if (is.logical(rows)) rows <- which(rows)
    if (is.matrix(X)) return(.robust_weighted_gram_cpp(X, as.integer(rows), as.numeric(scale)))
    as.matrix(Matrix::crossprod(sqrt(scale) * X[rows, , drop = FALSE]))
  }
  # Upper Cholesky factor of the Newton matrix, NULL when it is not positive
  # definite. The compiled factor (.robust_chol_upper_cpp) replaces base chol(),
  # which runs on R's BLAS: with the reference BLAS of CRAN's builds it was 0.3 s
  # per step at p = 1000 and most of a tall Huber lasso path.
  # SSNAL_ROBUST_CHOL_R=1 restores base chol().
  factor <- if (startsWith(Sys.getenv("SSNAL_ROBUST_CHOL_R", ""), "1"))
    function(M) tryCatch(chol(M), error = function(e) NULL) else
    function(M) tryCatch(.robust_chol_upper_cpp(M), error = function(e) NULL)
  DF <- aug$DF
  Dl <- .as_dgC_matrix(lambda * DF)
  id0 <- as.integer(group_spec$id - 1L)
  qw <- as.numeric(group_spec$group.weights)
  ng <- length(qw)
  # Lasso subproblem engine. When the penalty is a weighted lasso (D selects
  # coefficients, one row per group), the step |b - R x|^2/2 + sum_j pf_j |x_j|
  # is solved by the Gaussian lasso engine with design R, whose Newton systems
  # have the order of the active set, instead of the dense z-form, which
  # factors a matrix of order p + 1 at every Newton step: on a 3000 x 1000
  # Huber lasso path the z-form took 0.1 to 0.5 s per step and the lasso engine
  # 0.03 s, with objectives equal to 1e-15 (relative). The step only proposes
  # a point; the Armijo search, the decrement test and the original-Huber
  # audit are unchanged. Per step the two took the same time at p = 21 and
  # the lasso engine 0.04 ms against 0.22 ms at p = 51, while the setup below
  # made cross-validation of small designs (n = 200, p = 20, Huber MCP) 25
  # percent slower, so the lasso engine is used from 50 columns of the
  # design (the intercept column included). Its tolerance is
  # max(tol, 1e-6): the step is a proposal, and accuracy is set by the
  # decrement test and the audit (audit KKT 1e-8 or better on the designs
  # checked). A step not certified within 100 passes is taken by the z-form,
  # as is the rest of that solve. Failures are counted in the augmentation's
  # lazy environment, shared by the points of a path and the fits of a CV
  # fold: after 3 consecutive solves with a failure the later ones use the
  # z-form at once, and a solve without one resets the count. On a 2000 x 500
  # design with column scales from 1e-2 to 1e2 the engine reached only
  # relative KKT 1e-2 in 1000 passes at 1e-9, but at 1e-6 it failed only on
  # isolated points, and stopping it after the first failure made that path
  # 51 s instead of 11 s.
  # SSNAL_ROBUST_DIRECT_LASSO=0 restores the z-form.
  lazy <- .subset2(aug, "lazy")
  failures <- if (is.environment(lazy) && !is.null(lazy$direct_lasso_failures))
    lazy$direct_lasso_failures else 0L
  sel <- if (p >= 50L && ng == nrow(DF) && failures < 3L &&
             !startsWith(Sys.getenv("SSNAL_ROBUST_DIRECT_LASSO", ""), "0"))
    .robust_selection_D(DF) else NULL
  if (!is.null(sel)) {
    pf_lasso <- numeric(p); pf_lasso[sel] <- lambda * qw[group_spec$id]
  }
  lasso_tol <- max(tol, 1e-6)
  # Pass budget of the nested step; the option exists for tests of the fallback.
  lasso_passes <- as.integer(getOption("sparsenal.robust_direct_lasso_passes", 100L))
  lasso_steps <- 0L; zform_steps <- 0L; lasso_fallback <- FALSE
  penalty <- function(theta) {
    u <- as.numeric(DF %*% theta)
    sum(qw * sqrt(as.numeric(rowsum(u^2, group_spec$id, reorder = TRUE)[, 1L][seq_len(ng)])))
  }
  objective <- function(theta) {
    r <- yk - as.numeric(X %*% theta)
    sum(wk * .robust_huber_loss(r, delta)) + lambda * penalty(theta)
  }
  theta <- if (!is.null(theta0) && length(theta0) == p && all(is.finite(theta0))) as.numeric(theta0) else
    if (intercept) c(stats::median(yk), numeric(p - 1L)) else numeric(p)
  z <- NULL; kkt <- NA_real_; steps <- 0L; halvings <- 0L; converged <- FALSE
  H <- NULL; inlier_prev <- NULL
  for (k in seq_len(max_steps)) {
    r <- yk - as.numeric(X %*% theta)
    inlier <- abs(r) < delta
    g <- -as.numeric(Matrix::crossprod(X, wk * pmax(-delta, pmin(delta, r))))
    # Inlier Gram X_S' W_S X_S: after the first step only rows that change
    # sides are added or removed, (rows changed) p^2 instead of n p^2.
    entered <- if (is.null(H)) NULL else which(inlier & !inlier_prev)
    left <- if (is.null(H)) NULL else which(!inlier & inlier_prev)
    fresh <- is.null(H) || length(entered) + length(left) > 0.5 * sum(inlier)
    if (fresh) H <- gram(inlier, wk[inlier]) else {
      if (length(entered)) H <- H + gram(entered, wk[entered])
      if (length(left)) H <- H - gram(left, wk[left])
    }
    inlier_prev <- inlier
    M <- H + diag(1e-9 * max(1, mean(diag(H))), p)
    R <- factor(M)
    if (is.null(R) && !fresh) {          # rounding from the updates: rebuild once
      H <- gram(inlier, wk[inlier]); M <- H + diag(1e-9 * max(1, mean(diag(H))), p)
      R <- factor(M)
    }
    if (is.null(R)) return(list(ok = FALSE, reason = "newton_matrix_not_positive_definite", steps = steps))
    theta_n <- theta - backsolve(R, backsolve(R, g, transpose = TRUE))
    lasso_step <- FALSE
    if (!is.null(sel)) {
      Rt <- as.numeric(R %*% theta_n)
      sol <- ssnal_solve_path_cpp(R, Rt, 1, 1, solver_code("auto"), lasso_tol, lasso_passes, 50L,
        1.5, 1e6, pf = pf_lasso, x_init = theta)
      kkt <- sol$kkt[1L]
      lasso_step <- is.finite(kkt) && kkt <= lasso_tol && all(is.finite(sol$beta[, 1L]))
      if (lasso_step) {
        theta_plus <- as.numeric(sol$beta[, 1L]); lasso_steps <- lasso_steps + 1L
        # The engine returns no dual in the z-form's units; a later z-form step
        # starts from a zero dual.
        z <- NULL
      } else {
        # Not certified within the pass budget: this step and the rest of the
        # solve use the z-form (see the failure count above).
        sel <- NULL; z <- NULL; lasso_fallback <- TRUE
      }
    }
    if (!lasso_step) {
    sol <- .robust_gram_solve_cpp(R, as.numeric(R %*% theta_n), M, as.numeric(M %*% theta_n),
      Dl, id0, qw, tol, 1000L, 300L, theta, if (is.null(z)) numeric(nrow(Dl)) else z)
    if (!is.null(sol$error)) stop(sol$error, call. = FALSE)
    theta_plus <- as.numeric(sol$beta[, 1L]); z <- as.numeric(sol$dual[, 1L]); kkt <- sol$kkt[1L]
    zform_steps <- zform_steps + 1L
    }
    d <- theta_plus - theta
    decrement <- sum(g * d) + lambda * (penalty(theta_plus) - penalty(theta))
    f0 <- objective(theta); steps <- k
    if (!is.finite(decrement)) return(list(ok = FALSE, reason = "nonfinite_step", steps = steps))
    if (-decrement <= 1e-12 * (1 + abs(f0))) { theta <- theta_plus; converged <- TRUE; break }
    rounding <- 64 * .Machine$double.eps * (1 + abs(f0)); step <- 1
    while (objective(theta + step * d) > f0 + 1e-4 * step * decrement + rounding && step > 1e-10) {
      step <- step / 2; halvings <- halvings + 1L
    }
    theta <- theta + step * d
  }
  if (is.environment(lazy) && (lasso_steps > 0L || lasso_fallback))
    lazy$direct_lasso_failures <- if (lasso_fallback) failures + 1L else 0L
  r_full <- y - as.numeric(aug$X %*% theta)
  outlier <- numeric(length(y)); outlier[aug$keep] <- .robust_soft_threshold(r_full[aug$keep], delta)
  list(ok = converged, reason = if (converged) "decrement" else "step_budget", beta = theta,
    outlier = outlier, z = if (is.null(z)) NULL else lambda * z, steps = steps,
    halvings = halvings, subsolver_kkt = kkt, lasso_steps = lasso_steps,
    zform_steps = zform_steps, lasso_fallback = lasso_fallback)
}
