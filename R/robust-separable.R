# Separable route for penalties whose D is a selection matrix: D = I (lasso,
# group lasso, their MCP forms) or [0, D] with D = I (the TWIN stages, whose
# intercept is an explicit column).
#
# With D = I the augmented Huber problem
#   min |b - A theta|^2 / 2 + sum_g lambda q_g ||beta_g|| + delta sum_i w_i |o_i|,
# A = W^{1/2} [Xbar, I], theta = (intercept, beta, o), is a weighted (group)
# lasso in theta: the intercept is unpenalized and each outlier coordinate is
# its own group. The general group-fused engine carries a dual block for all
# p + n penalty rows in every Newton system; the lasso and sparse-group-lasso
# engines eliminate it through the proximal map and factor only systems of
# order n restricted to active columns. Both are given the problem divided by
# n (A / sqrt(n), b / sqrt(n), weights / n), which has the same minimizer and
# matches the data scaling their absolute inner tolerances assume; on the raw
# scale the lasso engine's inner solves ran to their step limit.
#
# Development check (October 2026, DGP1 smoke problems, alpha 0.1 / 0.01 /
# 0.001): 1000 x 5000 lasso 0.26 / 2.1 / 5.3 s against 72 / 15 / 24 s for the
# general engine; 500 x 2000 group lasso 0.10 / 0.63 / 1.2 s against 7.4 /
# 1.9 / 1.8 s; objectives within 1e-12 (relative) of the best found. The
# original-Huber audit decides acceptance, as for every other route.

# The column selected by each row of D when D is a selection matrix (every row
# a distinct unit vector e_j'; unselected columns are unpenalized), else NULL.
# The lasso's D = I and the TWIN stages' [0, D] are selections.
.robust_selection_D <- function(D) {
  if (is.null(path <- .robust_memo$path)) return(.selection_columns(D, distinct_unit = TRUE))
  .robust_memo_get(path, "select", D, function() .selection_columns(D, distinct_unit = TRUE), 2L)
}

# TRUE when D is exactly the p x p identity.
.robust_identity_D <- function(D) {
  sel <- .robust_selection_D(D)
  !is.null(sel) && nrow(D) == ncol(D) && identical(sel, seq_len(ncol(D)))
}

# Dense storage of the augmentation is about 8 n (p + n) bytes; the route is
# used only below this bound and otherwise leaves the established route.
.robust_separable_max_bytes <- 1e9

.robust_separable_eligible <- function(aug, D, lambda) {
  !isFALSE(getOption("sparsenal.robust_separable", TRUE)) &&
    lambda > 0 && !is.null(.robust_selection_D(D)) &&
    8 * as.numeric(aug$n) * as.numeric(.robust_augmentation_columns(aug)) <= .robust_separable_max_bytes
}

# start (optional): a starting point (intercept, beta, outliers of the
# positive-weight rows in original units), normally the previous point of a
# penalty path. It enters the engine in its own coordinates, with scaled
# outliers o~ = o / outlier_scale. The engines carry a start from point to point
# within their own lambda paths; here the penalty factors of the coefficients
# and of the outliers change by different ratios between points, so each point
# is a separate call. A start changes where the engine begins, not the problem,
# its certificate or the audit. cache (optional): an environment, normally a CV
# or path workspace's, that keeps the dense scaled augmentation between calls
# that share the augmentation. sigma (optional): the lasso engine's proximal
# parameter to begin with, normally the one its previous solve would carry to
# a next lambda (returned as sigma_next); its own paths carry it the same way.
# The group lasso engine restarts sigma at every lambda of its own paths, so
# it is not carried there. The carried sigma is capped at
# .robust_separable_sigma_cap: uncapped, it reached the engine's limit 1e6 by
# the middle of a 1000 x 5000 lasso path and the points near the dense end
# took 10 to 25 s each (path 122 s) against 3 to 5 s from sigma = 1 (path
# 64 s). Over caps of 1e2, 1e3 and 1e4 (November 2026, 40-point paths, 10%
# shifted outliers) 1e4 was fastest on both that design (36 s) and 1000 x 1000
# (7.0 s against 10.9 s from sigma = 1). The cap is empirical, not derived; it
# changes the engine's starting parameter only, not its tolerance or the audit.
.robust_separable_sigma_cap <- 1e4

# Iteration budget of the engine. On a 1000 x 1000 Huber lasso path at
# solver_tol = 1e-9 (November 2026) converging points needed 4 to 247
# iterations, and the 7 points that did not converge stopped at 1000 with
# subsolver KKT near 1e-7 after about 35 s each; a point that reaches the
# budget is audited and finished by the exact polish (primal_route in
# R/robust-group.R), so the budget changes time, not acceptance. With 300 the
# path took 101 s against 263 s. The value is empirical.
.robust_separable_max_outer <- 300L

.robust_separable_solve <- function(aug, y, weights, lambda, delta, group_spec,
                                    intercept = TRUE, tol = 1e-9,
                                    max_outer = .robust_separable_max_outer,
                                    start = NULL, cache = NULL, sigma = NULL) {
  n <- aug$n; p <- aug$p
  q <- as.numeric(group_spec$group.weights); id <- group_spec$id; ng <- length(q)
  sel <- .robust_selection_D(aug$DF)          # columns of (intercept, beta)
  A <- if (!is.null(cache) && !is.null(cache$separable_A)) cache$separable_A else
    as.matrix(.robust_augmentation_A(aug)) / sqrt(n)
  if (!is.null(cache) && is.null(cache$separable_A)) cache$separable_A <- A
  b <- aug$b / sqrt(n)
  x_init <- if (!is.null(start) && length(start) == ncol(A) && all(is.finite(start))) {
    th <- as.numeric(start)
    th[p + seq_len(n)] <- th[p + seq_len(n)] / .robust_outlier_scale(aug)
    th
  } else NULL
  singletons <- ng == length(id)
  fit <- if (singletons) {
    pf <- numeric(p); pf[sel] <- lambda * q[id]
    sigma0 <- if (!is.null(x_init) && length(sigma) == 1L && is.finite(sigma) && sigma >= 1)
      min(sigma, .robust_separable_sigma_cap) else 1
    ssnal_solve_path_cpp(A, b, 1, sigma0, solver_code("auto"), tol, max_outer, 50L,
      1.5, 1e6, pf = c(pf, aug$outlier_penalty) / n, x_init = x_init)
  } else {
    # 0-based group ids: the penalty groups, one zero-weight group for each
    # unselected column (the intercept among them), then one per outlier.
    free <- setdiff(seq_len(p), sel)
    gid <- integer(p); gid[sel] <- id; gid[free] <- ng + seq_along(free)
    gid <- c(gid, ng + length(free) + seq_len(n)) - 1L
    ssnal_sgl_path_cpp(A, b, 1, as.integer(gid),
      c(lambda * q, numeric(length(free)), aug$outlier_penalty) / n, 0, 1, tol, max_outer, 300L,
      x_init = x_init)
  }
  theta <- as.numeric(fit$beta[, 1L])
  ok <- all(is.finite(theta)) && is.finite(fit$kkt[1L]) && fit$kkt[1L] <= tol
  beta <- theta[seq_len(p)]
  r_full <- y - as.numeric(aug$X %*% beta)
  outlier <- numeric(length(y)); outlier[aug$keep] <- .robust_soft_threshold(r_full[aug$keep], delta)
  list(ok = ok, reason = if (ok) "converged" else "subsolver_not_certified", beta = beta,
    outlier = outlier, steps = as.integer(fit[[if (singletons) "npasses" else "iter"]][1L]),
    subsolver_kkt = fit$kkt[1L], engine = if (singletons) "lasso" else "sgl",
    warm_started = !is.null(x_init), sigma_next = if (singletons) fit$sigma_next else NULL)
}

# Penalty dual for a selection D: stationarity Xbar' score = DF' z gives z_r as
# the gradient entry of the column that row r selects.
.robust_separable_dual <- function(X, DF, y, beta, weights, delta) {
  r <- y - .robust_xb(X, beta)
  g <- .robust_xs(X, as.numeric(weights) * pmax(-delta, pmin(delta, r)))
  g[.robust_selection_D(DF)]
}

# Gaussian scale pilot for D = I: |y - XF b|^2 / 2 + lambda sum_j |b_j| over
# the predictor columns, divided by the row count as in the Huber route.
# Returns NULL when the dense copy of XF would exceed the route's bound.
.robust_separable_pilot <- function(XF, y, lambda, intercept, tol = 1e-9) {
  m <- nrow(XF)
  if (8 * as.numeric(m) * as.numeric(ncol(XF)) > .robust_separable_max_bytes) return(NULL)
  pf <- rep(1, ncol(XF)); if (intercept) pf[1L] <- 0
  fit <- ssnal_solve_path_cpp(as.matrix(XF) / sqrt(m), as.numeric(y) / sqrt(m), 1, 1,
    solver_code("auto"), tol, 1000L, 50L, 1.5, 1e6, pf = lambda * pf / m)
  list(beta = fit$beta[, 1L, drop = FALSE], kkt = fit$kkt[1L],
    certified = is.finite(fit$kkt[1L]) && fit$kkt[1L] <= tol)
}
