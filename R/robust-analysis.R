# Newton route for penalties on D beta when D has dependent rows, such as the
# differences over a graph with cycles. The change of variables of
# R/robust-reduced.R does not exist there, so the solver works on the
# coefficients themselves with one multiplier per row of D
# (inst/include/huber_analysis.h); its systems have the order of beta. The
# multipliers are the penalty dual that the original-Huber audit checks.
# SSNAL_ROBUST_REDUCED=0 turns this route off together with that one.
.robust_analysis_max_p <- 2001L

.robust_analysis_eligible <- function(aug, D, lambda, group_spec) {
  !startsWith(Sys.getenv("SSNAL_ROBUST_REDUCED", ""), "0") && lambda > 0 &&
    is.null(.robust_selection_D(D)) && aug$p <= .robust_analysis_max_p && max(as.numeric(group_spec$group.weights)) > 0 &&
    8 * as.numeric(aug$n) * as.numeric(aug$p) <= .robust_separable_max_bytes
}

.robust_analysis_solve <- function(aug, y, weights, lambda, delta, group_spec,
                                   intercept = TRUE, tol = 1e-9, start = NULL,
                                   dual = NULL, max_outer = 60L, max_inner = 100L) {
  p <- aug$p; m <- nrow(aug$DF); lazy <- .subset2(aug, "lazy")
  sw <- sqrt(as.numeric(weights)[aug$keep])
  X <- lazy$analysis_X; G <- lazy$analysis_gram
  if (is.null(X)) {
    X <- as.matrix(.robust_keep_rows(aug$X, aug$keep)); dimnames(X) <- NULL
    if (any(sw != 1)) X <- X * sw
    G <- crossprod(X)
    if (is.environment(lazy)) { lazy$analysis_X <- X; lazy$analysis_gram <- G }
  }
  yk <- y[aug$keep] * sw; mu <- lambda * as.numeric(group_spec$group.weights)
  theta0 <- if (!is.null(start) && length(start) >= p && all(is.finite(start[seq_len(p)])))
    as.numeric(start[seq_len(p)]) else c(if (intercept) stats::median(y[aug$keep]), numeric(p - intercept))
  z0 <- if (length(dual) == m && all(is.finite(dual))) as.numeric(dual) else numeric(m)
  z0 <- .robust_group_project(z0, group_spec$id, mu)
  # Starting proximal parameters in the units of the problem, so that the
  # iterates are equivariant to the scales of y and of x.
  size <- stats::mad(yk); if (!is.finite(size) || size <= 0) size <- sqrt(mean(yk^2))
  if (!is.finite(size) || size <= 0) size <- 1
  unit <- sqrt(mean(X^2)) * mean(mu[mu > 0]) / size
  fit <- .robust_analysis_solve_cpp(X, G, yk, delta * sw, aug$DF, as.integer(group_spec$id - 1L),
    mu, theta0, z0, 0.2 / unit, 0.03 * size / (delta * mean(sw)), 30 * unit, .robust_newton_tol(tol), max_outer, max_inner)
  r <- y - as.numeric(aug$X %*% fit$beta)
  outlier <- numeric(length(y)); outlier[aug$keep] <- .robust_soft_threshold(r[aug$keep], delta)
  list(ok = isTRUE(fit$ok), reason = if (isTRUE(fit$ok)) "converged" else "subsolver_not_certified",
    beta = fit$beta, outlier = outlier, z = fit$dual, steps = as.integer(fit$inner), subsolver_kkt = fit$kkt)
}
