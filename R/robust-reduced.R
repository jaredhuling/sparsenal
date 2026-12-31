# Reduced semismooth Newton route for penalties whose D is a selection matrix
# (lasso, group lasso, and the weighted stages of the nonconvex penalties) or
# has full row rank (one-dimensional fused lasso, trend filtering).
# The outliers of the augmented Huber problem enter its dual Newton system
# only through a diagonal, so the system is reduced exactly to the selected
# predictors (inst/include/huber_reduced.h). The separable route
# (R/robust-separable.R) solves the same problem as a lasso in [X, I], whose
# systems are of order n when most residuals are beyond delta, as in the LAD
# scale pilot. The original-Huber audit decides acceptance; a fit that does
# not converge continues with the routes used before.
# SSNAL_ROBUST_REDUCED=0 turns the route off.
.robust_reduced_eligible <- function(aug, D, lambda) {
  if (startsWith(Sys.getenv("SSNAL_ROBUST_REDUCED", ""), "0") || !(lambda > 0)) return(FALSE)
  cells <- as.numeric(aug$n) * as.numeric(aug$p)
  small <- 8 * cells <= .robust_separable_max_bytes
  # The route works on a dense copy of the design. Above the storage bound it is
  # used for a (group) lasso when more than a quarter of the entries are nonzero:
  # the direct route makes the same copy of such a design
  # (.robust_direct_design) and is slower. For fusion penalties the direct route
  # is the faster one at that size.
  if (!is.null(.robust_selection_D(D))) return(small || .robust_mostly_nonzero(aug))
  small && !is.null(.robust_reduced_map(aug))
}

# Counted once per augmentation, since the points of a path share the design.
.robust_mostly_nonzero <- function(aug) {
  lazy <- .subset2(aug, "lazy")
  if (is.environment(lazy) && !is.null(lazy$mostly_nonzero)) return(lazy$mostly_nonzero)
  out <- .robust_nnzero(aug$X) > 0.25 * as.numeric(aug$n) * as.numeric(aug$p)
  if (is.environment(lazy)) lazy$mostly_nonzero <- out
  out
}

# B = D'(DD')^{-1} for a D of full row rank, NULL otherwise.
.robust_right_inverse <- function(D) {
  m <- nrow(D); if (m > ncol(D) || ncol(D) > 2001L) return(NULL)
  R <- tryCatch(.robust_chol_upper_cpp(as.matrix(Matrix::tcrossprod(D))), error = function(e) NULL)
  if (is.null(R) || !(min(diag(R)) > 1e-6 * max(diag(R)))) return(NULL)
  as.matrix(Matrix::crossprod(D, backsolve(R, backsolve(R, diag(m), transpose = TRUE))))
}

# For (D b)_j = b_{j+1} - b_j, B = D' (D D')^{-1} maps differences
# to the unique coefficients with mean zero. Thus B v is the centered
# cumulative sum starting at zero, and (B' g)_j = sum_{i<=j} (mean(g) - g_i).
# A leading zero column of D leaves the intercept in the null space.
.robust_chain_map <- function(D) {
  m <- nrow(D)
  p <- m + 1L
  offset <- ncol(D) - p
  if (m < 1L || !(offset %in% 0:1) || !inherits(D, "dgCMatrix")) return(NULL)
  j <- seq_len(m)
  if (!identical(diff(D@p), c(integer(offset), 1L, rep(2L, m - 1L), 1L)) ||
      !identical(D@i, rep(j - 1L, each = 2L)) ||
      !identical(D@x, rep(c(-1, 1), m))) return(NULL)
  cols <- offset + seq_len(p)
  beta <- function(v) {
    b <- c(0, cumsum(v))
    c(numeric(offset), b - mean(b))
  }
  dual <- function(g) {
    v <- g[cols] - g[cols[1L]]
    -cumsum(v - mean(v))[j]
  }
  design <- function(X, N) {
    # Apply B' to each row. Subtract a common value before centering to
    # retain accuracy when the predictors have a large common offset.
    X <- as.matrix(X)
    ref <- X[, cols[1L]]
    avg <- rowMeans(X[, cols, drop = FALSE] - ref)
    out <- matrix(0, nrow(X), m + ncol(N))
    total <- numeric(nrow(X))
    for (k in j) {
      total <- total + (avg - (X[, offset + k] - ref))
      out[, k] <- total
    }
    out[, m + seq_len(ncol(N))] <- X %*% N
    out
  }
  list(beta = beta, dual = dual, design = design)
}


# Change of variables for a D of full row rank m (one-dimensional fusion and
# trend filtering, for example). With B = D'(DD')^{-1} and N a basis of
# null(D), theta = B a + N c is one-to-one, D theta = a, and the penalty on
# D theta is a (group) lasso in a with c unpenalized. Columns of the map are
# (a, c). NULL when D has dependent rows (graphs with cycles), is badly
# conditioned, or is large. Kept in the augmentation's lazy environment.
.robust_reduced_map <- function(aug) {
  lazy <- .subset2(aug, "lazy")
  if (!is.environment(lazy)) return(NULL)
  if (!is.null(lazy$reduced_map)) return(if (is.list(lazy$reduced_map)) lazy$reduced_map else NULL)
  D <- aug$DF; m <- nrow(D); p <- ncol(D); map <- FALSE
  chain <- if (p <= 2001L) .robust_chain_map(D)
  B <- if (is.null(chain)) .robust_right_inverse(D)
  if (!is.null(chain) || !is.null(B)) {
    N <- if (m < p) .sparse_null_basis(D) else matrix(0, p, 0L)
    if (!is.null(N) && ncol(N) == p - m) map <- list(B = B, N = as.matrix(N), chain = chain)
  }
  lazy$reduced_map <- map
  if (is.list(map)) map else NULL
}

# Penalty dual: D'z equals the loss score, so z = B' score (the score entries
# of the selected coefficients when D is a selection matrix).
.robust_reduced_dual <- function(aug, y, beta, weights, delta) {
  if (!is.null(.robust_selection_D(aug$DF)))
    return(.robust_separable_dual(aug$X, aug$DF, y, beta, weights, delta))
  r <- y - .robust_xb(aug$X, beta)
  g <- .robust_xs(aug$X, as.numeric(weights) * pmax(-delta, pmin(delta, r)))
  map <- .robust_reduced_map(aug)
  if (!is.null(map$chain)) map$chain$dual(g) else as.numeric(crossprod(map$B, g))
}

# Dense rows of the design with positive weights, scaled by the square roots
# of the weights. Kept in the augmentation's lazy environment for a path.
.robust_reduced_design <- function(aug, sw) {
  lazy <- .subset2(aug, "lazy")
  if (is.environment(lazy) && !is.null(lazy$reduced_X)) return(lazy$reduced_X)
  X <- .robust_keep_rows(aug$X, aug$keep)
  selection <- !is.null(.robust_selection_D(aug$DF))
  X <- if (!selection) {
    map <- .robust_reduced_map(aug)
    if (!is.null(map$chain)) map$chain$design(X, map$N) else as.matrix(X %*% cbind(map$B, map$N))
  } else as.matrix(X)
  if (any(sw != 1)) X <- X * sw else if (selection && all(aug$keep) &&
    !is.null(.robust_memo$path) && identical(aug$X, .robust_memo$path$X)) .robust_memo$path$dense <- X
  if (is.environment(lazy)) lazy$reduced_size <- sqrt(mean(X^2))
  if (is.environment(lazy)) lazy$reduced_X <- X
  X
}

# Newton systems are solved at least to the default accuracy of fit_robust():
# the last steps cost little, and a point stopped at a looser solver_tol fails
# the audit and then needs a repair that takes many times longer.
.robust_newton_tol <- function(tol) max(min(tol, 1e-8), 1e-10)

# The problem in the coordinates of its penalty: design, response, thresholds,
# groups with their weights q (zero for the unpenalized coefficients), and a
# starting value theta.
.robust_reduced_problem <- function(aug, y, weights, delta, group_spec, intercept, start) {
  p <- aug$p; sel <- .robust_selection_D(aug$DF)
  sw <- sqrt(as.numeric(weights)[aug$keep])
  X <- .robust_reduced_design(aug, sw); yk <- y[aug$keep] * sw
  q <- as.numeric(group_spec$group.weights)
  map <- if (is.null(sel)) .robust_reduced_map(aug) else NULL
  if (!is.null(map)) sel <- seq_len(nrow(aug$DF))
  free <- setdiff(seq_len(p), sel)
  gid <- integer(p); gid[sel] <- group_spec$id; gid[free] <- length(q) + seq_along(free)
  theta0 <- if (!is.null(start) && length(start) >= p && all(is.finite(start[seq_len(p)])))
    as.numeric(start[seq_len(p)]) else c(if (intercept) stats::median(y[aug$keep]), numeric(p - intercept))
  if (!is.null(map)) {
    apply_B <- if (!is.null(map$chain)) map$chain$beta else function(v) as.numeric(map$B %*% v)
    a0 <- as.numeric(aug$DF %*% theta0)
    theta0 <- c(a0, if (length(free)) qr.coef(qr(map$N), theta0 - apply_B(a0)))
  }
  list(X = X, y = yk, delta = delta * sw, gid = as.integer(gid - 1L), q = c(q, numeric(length(free))), start = theta0,
    size = .subset2(aug, "lazy")$reduced_size %||% sqrt(mean(X^2)),
    beta = function(theta) if (is.null(map)) theta else
      apply_B(theta[sel]) + if (length(free)) as.numeric(map$N %*% theta[free]) else 0)
}

# beta and the outliers of the rows with positive weights.
.robust_reduced_outlier <- function(aug, y, beta, delta) {
  r_full <- y - .robust_xb(aug$X, beta)
  outlier <- numeric(length(y)); outlier[aug$keep] <- .robust_soft_threshold(r_full[aug$keep], delta)
  outlier
}

# Starting values for all penalties of a path with scalar penalty rows, by
# Newton steps on a working set (inst/include/huber_path.h). Each point is then
# checked, and finished if needed, by .robust_reduced_solve() and the audit.
# NULL when the path does not apply. SSNAL_ROBUST_PATH=0 turns it off.
.robust_path_points <- function(workspace, y, lambdas, delta, weights, intercept, previous, tol) {
  aug <- workspace$augmentation; D <- aug$DF; m <- nrow(D)
  if (startsWith(Sys.getenv("SSNAL_ROBUST_PATH", ""), "0") || length(lambdas) < 2L || any(lambdas <= 0) ||
      any(diff(lambdas) >= 0) ||
      !.robust_reduced_eligible(aug, D, lambdas[1L])) return(NULL)
  tryCatch({
    from <- if (isTRUE(previous$audit$valid) && isTRUE(previous$configuration$lambda > lambdas[1L])) previous
    m <- .robust_reduced_problem(aug, y, weights, delta, list(id = seq_len(m), group.weights = rep(1, m)), intercept, from$beta_full)
    fit <- .robust_separable_path_cpp(m$X, m$y, m$delta, m$q[m$gid + 1L], lambdas, m$start,
      if (is.null(from)) 2 * lambdas[1L] else from$configuration$lambda, .robust_newton_tol(tol), 100L)
    lapply(seq_len(fit$points), function(l) {
      beta <- m$beta(fit$beta[, l])
      c(beta, .robust_reduced_outlier(aug, y, beta, delta)[aug$keep])
    })
  }, error = function(e) NULL)
}

.robust_reduced_solve <- function(aug, y, weights, lambda, delta, group_spec,
                                  intercept = TRUE, tol = 1e-9, start = NULL,
                                  max_outer = 60L, max_inner = 100L) {
  m <- .robust_reduced_problem(aug, y, weights, delta, group_spec, intercept, start)
  mu <- lambda * m$q
  # Starting proximal parameters in the units of the problem, so that the
  # iterates are equivariant to the scales of y and of x.
  size <- stats::mad(m$y); if (!is.finite(size) || size <= 0) size <- sqrt(mean(m$y^2))
  if (!is.finite(size) || size <= 0) size <- 1
  xs <- m$size; pen <- mean(mu[mu > 0])
  fit <- .robust_reduced_solve_cpp(m$X, m$y, m$delta, m$gid, mu, m$start,
    0.2 * size / (xs * pen), size / mean(m$delta), .robust_newton_tol(tol), max_outer, max_inner)
  beta <- m$beta(fit$beta)
  outlier <- .robust_reduced_outlier(aug, y, beta, delta)
  list(ok = isTRUE(fit$ok), reason = if (isTRUE(fit$ok)) "converged" else "subsolver_not_certified",
    beta = beta, outlier = outlier, steps = as.integer(fit$inner), subsolver_kkt = fit$kkt)
}
