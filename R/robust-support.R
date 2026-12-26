# Exact zeros for a Huber point. The solvers return the penalty structure only
# to their tolerance: on t3 data with 10% outliers a validated lasso fit at
# n = 5000, p = 500 had no exact zeros and 470 coefficients between 1e-15 and
# 1e-8, and the augmented route left 437 of 500 outliers at that level on a
# wide design, so supports read from beta or outlier were wrong. Groups of
# D beta with norm at most 1e-7 (1 + max norm) are set to zero by the smallest
# change of beta (beta - D_Z' w, D_Z D_Z' w = D_Z beta, by conjugate
# gradients), then made exactly zero on rows that select one coefficient or
# difference two (.robust_snap_face). Outliers become the soft threshold of the
# new residuals, their exact minimizer given beta. Returns NULL if the
# projection does not produce finite values.
.robust_face_clean <- function(beta, X, DF, y, keep, delta, group_spec, max_iter,
                               threshold = 1e-7) {
  id <- group_spec$id; q <- as.numeric(group_spec$group.weights)
  unorm <- .robust_group_norms(as.numeric(DF %*% beta), id, length(q))
  zero_g <- q > 0 & unorm <= threshold * (1 + max(unorm))
  dusty <- sum(zero_g & unorm > 0)
  if (dusty) {
    DZ <- DF[which(zero_g[id]), , drop = FALSE]
    op <- function(v) as.numeric(DZ %*% Matrix::crossprod(DZ, v))
    cg <- .robust_cg_projection(op, as.numeric(DZ %*% beta),
      Matrix::rowSums(.robust_square(DZ)), max_iter = max_iter)
    if (!all(is.finite(cg$solution))) return(NULL)
    beta <- .robust_snap_face(DZ, beta - as.numeric(Matrix::crossprod(DZ, cg$solution)))
  }
  r <- y - .robust_xb(X, beta)
  outlier <- numeric(length(y)); outlier[keep] <- .robust_soft_threshold(r[keep], delta)
  list(beta = beta, outlier = outlier, zeroed_groups = dusty)
}

# The exact-support step for a validated fit. The direct route cleans its point
# before its audit, so this step usually finds nothing to change and costs no
# audit. Otherwise the cleaned point replaces the fit only if it passes the
# unchanged original-Huber audit with the incumbent penalty dual and its
# objective is not above the incumbent's by more than 1e-12 (relative).
# workspace (optional): the path or CV workspace of the solve, whose
# augmentation already holds [1, x] and [0, D] (the same matrices, built by
# .robust_design_csc); building them again at every path point held a third
# sparse copy of x.
.robust_exact_support <- function(fit, x, y, D, lambda, delta, weights, intercept,
                                  group_spec, audit_tol, projection_maxit, workspace = NULL) {
  if (!identical(fit$status, "validated_numerically") || is.null(fit$beta_full) ||
      is.null(fit$audit$penalty_dual) || !(lambda > 0)) return(fit)
  t0 <- proc.time()[3]
  weights <- as.numeric(weights); keep <- weights > 0
  aug <- workspace$augmentation; cs <- NULL
  if (is.null(aug)) {
    X <- .robust_design_csc(x, intercept)
    DF <- .robust_as_csc(if (intercept) cbind(Matrix::Matrix(0, nrow(D), 1, sparse = TRUE), D) else D)
  } else {
    X <- aug$X; DF <- aug$DF; cs <- .robust_augmentation_column_scale(aug, weights)
  }
  cl <- .robust_face_clean(fit$beta_full, X, DF, y, keep, delta, group_spec, projection_maxit)
  if (is.null(cl)) return(fit)
  beta <- cl$beta; outlier <- cl$outlier
  record <- list(attempted = TRUE, accepted = FALSE, zeroed_groups = cl$zeroed_groups,
    zeroed_outliers = sum(fit$outlier != 0 & outlier == 0))
  if (!cl$zeroed_groups && isTRUE(all(fit$outlier == outlier))) {
    fit$configuration$exact_support <- utils::modifyList(record, list(accepted = TRUE))
    return(fit)
  }
  audit <- tryCatch(.robust_group_audit(X, y, DF, beta, outlier, weights, lambda, delta,
    group_spec, fit$audit$penalty_dual, audit_tol, projection_maxit, cs = cs), error = function(e) e)
  incumbent <- fit$audit$objective
  accepted <- !inherits(audit, "error") && isTRUE(audit$valid) && is.finite(audit$objective) &&
    audit$objective <= incumbent + 1e-12 * (1 + abs(incumbent))
  seconds <- unname(proc.time()[3] - t0)
  record$accepted <- accepted; record$seconds <- seconds
  if (accepted) {
    audit$penalty_dual_source <- fit$audit$penalty_dual_source
    audit$final_audit_seconds <- audit$audit_seconds
    audit$audit_seconds <- fit$audit$audit_seconds + seconds
    fit$audit <- utils::modifyList(fit$audit, audit)
    fit$beta_full <- beta
    fit$beta <- stats::setNames(if (intercept) beta[-1L] else beta, names(fit$beta))
    fit$intercept <- if (intercept) beta[1L] else 0
    fit$outlier <- outlier
    fit$fitted <- as.numeric(X %*% beta); fit$residual <- y - fit$fitted
  } else fit$audit$audit_seconds <- fit$audit$audit_seconds + seconds
  fit$configuration$exact_support <- record
  fit
}

# The grouped-penalty solve used by fit_robust and cv_robust, followed by the
# exact-support step (the scalar solve applies it in .robust_solve).
.robust_group_solve_exact <- function(x, y, D, lambda, delta, weights = rep(1, length(y)),
                                      intercept = TRUE, solver_tol = 1e-9, audit_tol = 1e-6,
                                      max_outer = 1000L, max_inner = 300L, dual_maxit = 5000L,
                                      projection_maxit = 1000L, group_spec, workspace = NULL,
                                      start = NULL, audit_stage = TRUE) {
  fit <- .robust_group_solve(x, y, D, lambda, delta, weights, intercept, solver_tol,
    audit_tol, max_outer, max_inner, dual_maxit, projection_maxit, group_spec = group_spec,
    workspace = workspace, start = start, audit_stage = audit_stage)
  if (identical(fit$status, "stage_unaudited")) return(fit)
  .robust_exact_support(fit, x, y, D, lambda, delta, weights, intercept, group_spec,
    audit_tol, projection_maxit, workspace = workspace)
}

# After the projection, D_Z beta is zero only to rounding. Rows of D_Z of the
# forms c e_j and c (e_i - e_j) are made exactly zero: coefficients joined by
# difference rows form blocks that take their common (mean) value, and a block
# containing a coefficient selected by a single-entry row is set to zero. The
# change is at rounding level because the projected values already agree.
# Other rows (for example second differences) are left at rounding level.
.robust_snap_face <- function(DZ, beta) {
  nz <- Matrix::summary(DZ); nz <- nz[nz$x != 0, , drop = FALSE]
  count <- tabulate(nz$i, nbins = nrow(DZ))
  zero_cols <- nz$j[count[nz$i] == 1L]
  pairs <- nz[count[nz$i] == 2L, , drop = FALSE]
  pairs <- pairs[order(pairs$i), , drop = FALSE]
  edges <- NULL
  if (nrow(pairs)) {
    first <- pairs[c(TRUE, FALSE), ]; second <- pairs[c(FALSE, TRUE), ]
    diff_row <- first$x == -second$x
    edges <- cbind(first$j[diff_row], second$j[diff_row])
  }
  # Union-find over the difference rows; each root is its block's smallest index.
  parent <- seq_along(beta)
  find <- function(v) { while (parent[v] != v) v <- parent[v]; v }
  if (!is.null(edges)) for (k in seq_len(nrow(edges))) {
    a <- find(edges[k, 1]); b <- find(edges[k, 2])
    if (a != b) parent[max(a, b)] <- min(a, b)
  }
  root <- vapply(seq_along(beta), find, integer(1))
  joined <- root %in% root[duplicated(root)]
  if (any(joined)) {
    means <- tapply(beta[joined], root[joined], mean)
    beta[joined] <- means[as.character(root[joined])]
  }
  if (length(zero_cols)) beta[root %in% root[zero_cols]] <- 0
  beta
}
