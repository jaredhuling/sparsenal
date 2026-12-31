# Internal sparse Huber generalized-lasso solver and original-objective audit.
# The R-side augmentation stores its identity and analysis blocks sparsely.
# Native factorization storage depends on solver dispatch and matrix fill.

.robust_as_csc <- function(x) {
  if (inherits(x, "CsparseMatrix")) return(x)
  methods::as(Matrix::Matrix(x, sparse = TRUE), "CsparseMatrix")
}

.robust_soft_threshold <- function(x, t) sign(x) * pmax(abs(x) - t, 0)

# all(is.finite(v)) for a numeric vector or matrix without the two logical
# copies of v that any(!is.finite(v)) allocates (229 MB at n = 30000,
# p = 1000): the minimum or maximum is NA, NaN or infinite exactly when some
# entry is (range() would copy v).
.robust_all_finite <- function(v) !length(v) || (is.finite(min(v)) && is.finite(max(v)))

# Matrix::nnzero(X) for a general sparse X, counted over blocks of its stored
# values instead of through one logical copy of all of them.
.robust_nnzero <- function(X) {
  if (!methods::is(X, "dgCMatrix")) return(Matrix::nnzero(X))
  v <- X@x; m <- length(v); zeros <- 0
  if (m) for (s in seq.int(1, m, by = 2^20)) zeros <- zeros + sum(v[s:min(m, s + 2^20 - 1)] == 0)
  m - zeros
}

.robust_huber_loss <- function(r, delta) {
  a <- abs(r)
  ifelse(a <= delta, 0.5 * r^2, delta * a - 0.5 * delta^2)
}

.robust_huber_objective <- function(beta, X, y, D, lambda, delta, weights) {
  r <- y - as.numeric(X %*% beta)
  sum(weights * .robust_huber_loss(r, delta)) + lambda * sum(abs(D %*% beta))
}

.robust_cg_projection <- function(op, rhs, diagonal, tol = 1e-12,
                                  max_iter = 1000L) {
  sol <- numeric(length(rhs)); r <- rhs
  target <- tol * (1 + sqrt(sum(rhs^2)))
  diagonal <- pmax(diagonal, .Machine$double.eps)
  z <- r / diagonal; direction <- z; rz <- sum(r * z)
  iterations <- 0L; reason <- "iteration_budget"
  for (k in seq_len(max_iter)) {
    if (sqrt(sum(r^2)) <= target) {
      # The residual is updated by recurrence, one operator product per
      # iteration. Convergence is accepted only on the recomputed residual;
      # if the two have drifted apart, CG restarts from the true residual.
      r <- rhs - op(sol)
      if (sqrt(sum(r^2)) <= target) { reason <- "residual_tolerance"; break }
      z <- r / diagonal; direction <- z; rz <- sum(r * z)
    }
    Ad <- op(direction); curvature <- sum(direction * Ad)
    if (!is.finite(curvature) || curvature <= 0) {
      reason <- "nonpositive_curvature"; break
    }
    step <- rz / curvature
    sol <- sol + step * direction
    r <- r - step * Ad
    iterations <- k
    zn <- r / diagonal; rz_new <- sum(r * zn)
    if (!is.finite(rz_new)) { reason <- "nonfinite_residual"; break }
    direction <- zn + (rz_new / rz) * direction
    rz <- rz_new
  }
  residual <- sqrt(sum((rhs - op(sol))^2))
  list(solution = sol, iterations = iterations, residual = residual,
    converged = residual <= target,
    reason = if (residual <= target) "residual_tolerance" else reason)
}

.robust_penalty_dual <- function(X, D, beta, score, lambda, maxit = 5000L) {
  u <- as.numeric(D %*% beta)
  g <- as.numeric(Matrix::crossprod(X, score))
  target <- lambda * sum(abs(u)); cscale <- 1 + sum(u^2)
  if (lambda == 0) return(list(z = numeric(nrow(D)), convergence = 0L,
    counts = c(functions = 0L, gradients = 0L)))
  fn <- function(z) {
    a <- as.numeric(Matrix::crossprod(D, z)) - g
    b <- sum(u * z) - target
    0.5 * sum(a^2) + 0.5 * b^2 / cscale
  }
  gr <- function(z) as.numeric(D %*% (Matrix::crossprod(D, z) - g)) +
    u * (sum(u * z) - target) / cscale
  opt <- stats::optim(numeric(nrow(D)), fn, gr, method = "L-BFGS-B",
    lower = rep(-lambda, nrow(D)), upper = rep(lambda, nrow(D)),
    control = list(maxit = maxit, factr = 1, pgtol = 1e-11, lmm = 10L))
  list(z = opt$par, convergence = opt$convergence, counts = opt$counts,
    message = opt$message, objective = opt$value)
}

.robust_dual_point <- function(X, D, y, weights, delta, lambda, score, z,
                               max_iter = 1000L) {
  if (lambda == 0) {
    # With a zero penalty coefficient, the generalized-lasso dual block is
    # fixed at zero. Project only the Huber score into null(X') and scale it
    # into its boxes; including D in a joint projection can create a nonzero
    # z that forces the common scale to zero.
    eq <- as.numeric(Matrix::crossprod(X, score))
    op <- function(v) as.numeric(Matrix::crossprod(X, X %*% v))
    diag <- as.numeric(Matrix::colSums(.robust_square(X)))
    cg <- .robust_cg_projection(op, eq, diag, max_iter = max_iter)
    s <- score - as.numeric(X %*% cg$solution)
    boxes <- weights * delta
    scale <- min(1, 1 / max(c(1, abs(s) / boxes)))
    s <- scale * s
    equality <- max(abs(Matrix::crossprod(X, s)))
    box_residual <- max(c(0, abs(s) - boxes))
    return(list(value = sum(y * s) - 0.5 * sum(s^2 / weights),
      score = s, z = numeric(nrow(D)), equality_residual = equality,
      box_residual = box_residual, scale = scale,
      projection_converged = cg$converged,
      projection_iterations = cg$iterations, projection_residual = cg$residual,
      projection_reason = cg$reason))
  }
  eq <- as.numeric(Matrix::crossprod(X, score) - Matrix::crossprod(D, z))
  op <- function(v) as.numeric(Matrix::crossprod(X, X %*% v) +
                                  Matrix::crossprod(D, D %*% v))
  diag <- as.numeric(Matrix::colSums(.robust_square(X)) + Matrix::colSums(.robust_square(D)))
  cg <- .robust_cg_projection(op, eq, diag, max_iter = max_iter)
  s <- score - as.numeric(X %*% cg$solution)
  zz <- z + as.numeric(D %*% cg$solution)
  boxes <- c(weights * delta, rep(lambda, length(z)))
  v <- c(s, zz)
  if (any(boxes == 0 & abs(v) > 1e-14)) {
    v[] <- 0; scale <- 0
  } else {
    scale <- min(1, 1 / max(c(1, abs(v[boxes > 0]) / boxes[boxes > 0])))
    v <- scale * v; v[boxes == 0] <- 0
  }
  s <- v[seq_along(y)]; zz <- v[length(y) + seq_along(z)]
  eq_final <- as.numeric(Matrix::crossprod(X, s) - Matrix::crossprod(D, zz))
  list(value = sum(y * s) - 0.5 * sum(s^2 / weights), score = s, z = zz,
    equality_residual = max(abs(eq_final)),
    box_residual = max(c(0, abs(v) - boxes)), scale = scale,
    projection_converged = cg$converged,
    projection_iterations = cg$iterations, projection_residual = cg$residual,
    projection_reason = cg$reason)
}

# X with each entry squared. For a compressed sparse matrix only the stored
# values change; the generic X * X dispatch was most of the audit's time on tall
# designs (4 ms against 0.05 ms at 16000 x 51).
.robust_square <- function(X) {
  if (!methods::is(X, "dgCMatrix")) return(X * X)
  X@x <- X@x * X@x
  X
}

# Rows of X with positive weight; X itself when every weight is positive.
.robust_keep_rows <- function(X, keep) if (all(keep)) X else X[keep, , drop = FALSE]

# Weighted root-mean-square of each column of X over rows with positive weight.
# The audit divides each coefficient's stationarity residual by its column
# scale, so rescaling a predictor (with the coefficient rescaled inversely, an
# exact reparametrization when its penalty is zero) leaves the audit unchanged.
# Columns that are identically zero, and the intercept, have scale 1.
# A large compressed sparse X is squared over blocks of about 2^22 stored
# values (32 MB) rather than as one copy (229 MB at n = 30000, p = 1000); each
# column's weighted sum is computed by the same product either way.
.robust_column_scale <- function(X, weights) {
  keep <- weights > 0
  Xk <- .robust_keep_rows(X, keep); wk <- weights[keep]
  ss <- if (methods::is(Xk, "dgCMatrix") && length(Xk@x) > 2^22) {
    per <- max(1L, as.integer(2^22 / max(1, length(Xk@x) / ncol(Xk))))
    blocks <- split(seq_len(ncol(Xk)), (seq_len(ncol(Xk)) - 1L) %/% per)
    unlist(lapply(blocks, function(j) as.numeric(Matrix::crossprod(
      .robust_square(Xk[, j, drop = FALSE]), wk))), use.names = FALSE)
  } else as.numeric(Matrix::crossprod(.robust_square(Xk), wk))
  cs <- sqrt(ss / sum(wk))
  cs[!is.finite(cs) | cs <= 0] <- 1
  cs
}

.robust_audit <- function(X, y, D, beta, outlier, weights, lambda, delta,
                          audit_tol = 1e-6, dual_maxit = 5000L,
                          projection_maxit = 1000L) {
  t0 <- proc.time()[3]
  keep <- weights > 0
  r <- y - as.numeric(X %*% beta)
  score <- weights * pmax(-delta, pmin(delta, r))
  pd <- .robust_penalty_dual(X, D, beta, score, lambda, dual_maxit)
  u <- as.numeric(D %*% beta)
  g <- as.numeric(Matrix::crossprod(X, score))
  cs <- .robust_column_scale(X, weights)
  out <- .robust_audit_dual(pd$z, X, y, D, beta, outlier, weights, lambda, delta,
    audit_tol, projection_maxit, keep, r, score, u, g, cs)
  out$penalty_dual_candidate <- "bounded_least_squares"
  if (!isTRUE(out$valid) && lambda > 0) {
    # The bounded least-squares dual can stop slightly inside +-lambda on rows
    # with D beta != 0, and complementarity weights that shortfall by |D beta|.
    # The face dual sets those rows to lambda * sign(D beta) exactly and solves
    # the stationarity equations on the remaining rows. It replaces the first
    # candidate only if every unchanged check passes with it.
    face <- .robust_face_dual(D, u, g, lambda, projection_maxit)
    if (!is.null(face)) {
      alt <- .robust_audit_dual(face, X, y, D, beta, outlier, weights, lambda,
        delta, audit_tol, projection_maxit, keep, r, score, u, g, cs)
      if (isTRUE(alt$valid)) {
        out <- alt; out$penalty_dual_candidate <- "face"
      }
    }
  }
  out$penalty_dual_convergence <- pd$convergence
  out$penalty_dual_counts <- pd$counts
  out$audit_seconds <- unname(proc.time()[3] - t0)
  out$audit_storage_contract <- "sparse X,D plus vectors and limited-memory optimizer; no dense matrix or SVD"
  out$audit_tolerance <- audit_tol; out$dual_maxit <- dual_maxit
  out$projection_maxit <- projection_maxit
  out
}

# Penalty dual from the face of beta: rows with D beta != 0 at lambda * sign,
# remaining rows the minimum-norm solution of D_Z' z_Z = g - D_N' z_N, found by
# conjugate gradients on D_Z D_Z' from zero (iterates stay in range(D_Z)).
.robust_face_dual <- function(D, u, g, lambda, max_iter) {
  nonzero <- abs(u) > 1e-9 * max(1, max(abs(u)))
  z <- numeric(length(u)); z[nonzero] <- lambda * sign(u[nonzero])
  if (all(nonzero)) return(z)
  DN <- D[nonzero, , drop = FALSE]; DZ <- D[!nonzero, , drop = FALSE]
  rhs <- g - as.numeric(Matrix::crossprod(DN, z[nonzero]))
  op <- function(v) as.numeric(DZ %*% Matrix::crossprod(DZ, v))
  cg <- .robust_cg_projection(op, as.numeric(DZ %*% rhs), Matrix::rowSums(DZ * DZ),
    max_iter = max_iter)
  if (!all(is.finite(cg$solution))) return(NULL)
  z[!nonzero] <- cg$solution
  z
}

.robust_audit_dual <- function(z, X, y, D, beta, outlier, weights, lambda, delta,
                               audit_tol, projection_maxit, keep, r, score, u, g, cs) {
  residual <- abs(g - as.numeric(Matrix::crossprod(D, z)))
  stationarity <- max(residual)
  stationarity_scaled <- max(residual / cs)
  face <- max(abs(z - pmax(-lambda, pmin(lambda, z + u))))
  box <- max(c(0, abs(z) - lambda))
  pen <- lambda * sum(abs(u))
  complementarity <- max(0, pen - sum(z * u))
  objective <- .robust_huber_objective(beta, X, y, D, lambda, delta, weights)
  augmented <- 0.5 * sum(weights * (r - outlier)^2) +
    delta * sum(weights * abs(outlier)) + pen
  identity_gap <- augmented - objective
  outlier_residual <- max(abs(outlier[keep] -
    .robust_soft_threshold(r[keep], delta)))
  dual <- .robust_dual_point(.robust_keep_rows(X, keep), D, y[keep], weights[keep],
    delta, lambda, score[keep], z, max_iter = projection_maxit)
  gap <- objective - dual$value
  kkt <- max(stationarity_scaled / (1 + max(abs(g) / cs)),
    face / (1 + max(abs(u)) + lambda), box / (1 + lambda),
    complementarity / (1 + abs(objective)))
  valid <- all(is.finite(c(kkt, gap, identity_gap, outlier_residual))) &&
    kkt <= audit_tol && abs(gap) / (1 + abs(objective)) <= audit_tol &&
    abs(identity_gap) / (1 + abs(objective)) <= audit_tol &&
    outlier_residual / (1 + max(abs(r[keep]))) <= audit_tol &&
    dual$equality_residual <= audit_tol && dual$box_residual <= audit_tol &&
    dual$projection_converged
  list(valid = valid, kkt = kkt, stationarity = stationarity,
    stationarity_scaled = stationarity_scaled, face = face,
    box = box, complementarity = complementarity, objective = objective,
    augmented_objective = augmented, augmentation_identity_gap = identity_gap,
    outlier_soft_threshold_residual = outlier_residual, dual_value = dual$value,
    numerical_dual_gap = gap, relative_dual_gap = gap / (1 + abs(objective)),
    dual_equality_residual = dual$equality_residual,
    dual_box_residual = dual$box_residual, dual_scale = dual$scale,
    projection_converged = dual$projection_converged,
    projection_iterations = dual$projection_iterations,
    projection_residual = dual$projection_residual,
    projection_reason = dual$projection_reason,
    penalty_dual = z, score = score, numerical_dual_score = dual$score)
}

.robust_validate_solver_input <- function(x, y, D, lambda, delta, weights,
                                          intercept) {
  if (!(is.matrix(x) || inherits(x, "Matrix")) || length(dim(x)) != 2L ||
      !is.numeric(y) || is.complex(y))
    stop("x must be a numeric matrix or Matrix and y must be numeric", call. = FALSE)
  if (ncol(x) < 1L || nrow(x) < 1L || length(y) != nrow(x))
    stop("x must have positive dimensions and one row per response", call. = FALSE)
  if (length(weights) != length(y) || anyNA(weights) || any(!is.finite(weights)) ||
      any(weights < 0) || !any(weights > 0))
    stop("weights must be finite, nonnegative, and have positive total", call. = FALSE)
  if (length(lambda) != 1L || !is.finite(lambda) || lambda < 0)
    stop("lambda must be one finite nonnegative raw-sum penalty", call. = FALSE)
  if (length(delta) != 1L || !is.finite(delta) || delta <= 0)
    stop("delta must be one finite positive response-scale threshold", call. = FALSE)
  if (length(intercept) != 1L || !is.logical(intercept) || is.na(intercept))
    stop("intercept must be TRUE or FALSE", call. = FALSE)
  # A base matrix x is checked and returned as it is; .robust_design_csc
  # converts it once with the intercept column. Its sparse copy here was a
  # second full copy of x (12 bytes per entry) held while that design was built.
  xx <- if (is.matrix(x)) x else .robust_as_csc(x); dd <- .robust_as_csc(D)
  if (!.robust_all_finite(if (is.matrix(xx)) xx else xx@x) || any(!is.finite(y)) ||
      nrow(dd) < 1L || ncol(dd) != ncol(xx) || any(!is.finite(dd@x)))
    stop("x, y, and D must be finite and dimensionally compatible", call. = FALSE)
  list(x = xx, y = as.numeric(y), D = dd, weights = as.numeric(weights))
}

# The design [1, x] (or x without an intercept) in compressed sparse column
# storage. A base matrix is converted once, through the dense [1, x];
# converting x and then binding the sparse intercept column held two sparse
# copies at once. Both give the identical matrix, dimnames included (checked
# with identical() over row and column names, intercept and square shapes);
# a result that is not a general sparse matrix (a symmetric [1, x]) takes the
# original construction.
.robust_design_csc <- function(x, intercept) {
  if (is.matrix(x)) {
    X <- .robust_as_csc(if (intercept) cbind(1, x) else x)
    if (methods::is(X, "dgCMatrix")) return(X)
  }
  x <- .robust_as_csc(x)
  .robust_as_csc(if (intercept) cbind(Matrix::Matrix(1, nrow(x), 1, sparse = TRUE), x) else x)
}

.robust_build_augmentation <- function(x, y, D, lambda, delta, weights,
                                      intercept) {
  t0 <- proc.time()[3]
  checked <- .robust_validate_solver_input(x, y, D, lambda, delta, weights, intercept)
  D <- checked$D; y <- checked$y; weights <- checked$weights
  X <- .robust_design_csc(checked$x, intercept); rm(checked, x)
  DF <- if (intercept) cbind(Matrix::Matrix(0, nrow(D), 1, sparse = TRUE), D) else D
  DF <- .robust_as_csc(DF)
  keep <- weights > 0; n <- sum(keep); p <- ncol(X)
  # Outlier coordinates. With o_i the outlier of row i, the weighted rows give
  # it the column sqrt(w_i) e_i and the penalty delta w_i |o_i|; when the
  # weights span orders of magnitude (TWIN stage rows: 3 to 7e4) these columns
  # differ in scale by the square root of that spread and the augmented solve
  # can run to its budget without converging. The solver therefore works in
  # o~_i = sqrt(w_i) o_i: unit columns and penalty delta sqrt(w_i) |o~_i|, the
  # same objective. outlier_scale maps o~ back to o (o = outlier_scale * o~);
  # the dual of every row is unchanged. Starting points and returned outliers
  # are in the original units. options(sparsenal.robust_outlier_scaled = FALSE)
  # keeps the unscaled coordinates.
  sw <- sqrt(weights[keep])
  scaled <- !isFALSE(getOption("sparsenal.robust_outlier_scaled", TRUE))
  outlier_penalty <- delta * if (scaled) sw else weights[keep]
  E <- if (lambda == 0) {
    .robust_as_csc(cbind(Matrix::Matrix(0, n, ncol(X), sparse = TRUE),
      Matrix::Diagonal(x = outlier_penalty)))
  } else .robust_as_csc(Matrix::bdiag(lambda * DF, Matrix::Diagonal(x = outlier_penalty)))
  b <- sw * y[keep]
  # The augmented design A = [diag(sw) X_keep, I] is built on first use
  # (.robust_augmentation_A), through aug$A. Only the augmented engine, the
  # separable route and the scalar polish use it; the direct route and the
  # audit use X. On a Huber lasso path at n = 10000, p = 1000 (dense x 76 MB)
  # every point took the direct route, and A (115 MB, plus 80 MB of
  # temporaries to build it) was never used. lazy is shared by the copies of this list
  # (the points of a path or CV workspace), so what is built there once is
  # kept for the later points.
  lazy <- new.env(parent = emptyenv())
  lazy$sw <- sw; lazy$scaled <- scaled
  design_nnz <- (if (all(keep)) length(X@x) else sum(keep[X@i + 1L])) + n
  structure(list(E = E, b = b, X = X, DF = DF, keep = keep, p = p, n = n,
    outlier_scale = if (scaled) 1 / sw else rep(1, n), outlier_penalty = outlier_penalty,
    weights_keep = weights[keep], lazy = lazy,
    metrics = list(construction_seconds = unname(proc.time()[3] - t0),
      design_bytes = NA_real_, operator_bytes = as.numeric(utils::object.size(E)),
      total_retained_bytes = as.numeric(utils::object.size(list(E = E, b = b,
        X = X, DF = DF))), design_nnz = design_nnz, operator_nnz = length(E@x),
      design_built = FALSE,
      hypothetical_dense_design_bytes = 8 * n * (p + n),
      hypothetical_dense_operator_bytes = 8 * nrow(E) * ncol(E),
      dimensions = c(n = n, coefficients = p + n, penalty_rows = nrow(E)))),
    class = "sparsenal_robust_augmentation")
}

# The augmented design A of an augmentation, built once and kept in its lazy
# environment. Augmentations given as plain lists (test fixtures) carry A.
.robust_augmentation_A <- function(aug) {
  A <- .subset2(aug, "A")
  if (!is.null(A)) return(A)
  lazy <- .subset2(aug, "lazy")
  if (is.null(lazy$A)) {
    X <- .subset2(aug, "X"); n <- .subset2(aug, "n")
    lazy$A <- .robust_as_csc(cbind(Matrix::Diagonal(x = lazy$sw) %*%
        .robust_keep_rows(X, .subset2(aug, "keep")),
      if (lazy$scaled) Matrix::Diagonal(n) else Matrix::Diagonal(x = lazy$sw)))
  }
  lazy$A
}

# aug$A builds the augmented design on first use (see .robust_build_augmentation);
# every other element is the list's own.
#' @export
#' @noRd
`$.sparsenal_robust_augmentation` <- function(x, name) {
  if (identical(name, "A")) return(.robust_augmentation_A(x))
  .subset2(x, name, exact = FALSE)
}

# Columns of the augmented design, p + n, without building it.
.robust_augmentation_columns <- function(aug) {
  A <- .subset2(aug, "A")
  if (!is.null(A)) ncol(A) else .subset2(aug, "p") + .subset2(aug, "n")
}

# Storage metrics of an augmentation, with the augmented design's size once
# it has been built.
.robust_augmentation_storage <- function(aug) {
  metrics <- aug$metrics
  lazy <- .subset2(aug, "lazy")
  if (is.environment(lazy) && !is.null(lazy$A)) {
    metrics$design_bytes <- as.numeric(utils::object.size(lazy$A))
    metrics$total_retained_bytes <- metrics$total_retained_bytes + metrics$design_bytes
    metrics$design_built <- TRUE
  }
  metrics
}

# Column scale of the augmentation's design for the audit
# (.robust_column_scale), computed once per observation weights and kept in
# the lazy environment: every audit of a fit and of the later points of a path
# uses the same X and weights, and each computation squared a copy of X.
.robust_augmentation_column_scale <- function(aug, weights) {
  weights <- as.numeric(weights)
  lazy <- .subset2(aug, "lazy")
  if (is.environment(lazy) && identical(lazy$cs_weights, weights)) return(lazy$cs)
  cs <- .robust_column_scale(aug$X, weights)
  if (is.environment(lazy)) { lazy$cs <- cs; lazy$cs_weights <- weights }
  cs
}

# Outlier coordinate scale of an augmentation (see .robust_build_augmentation);
# augmentations without one use the original coordinates.
.robust_outlier_scale <- function(aug) {
  if (is.null(aug$outlier_scale)) rep(1, aug$n) else aug$outlier_scale
}

.robust_solve <- function(x, y, D, lambda, delta, weights = rep(1, length(y)),
                          intercept = TRUE, solver_tol = 1e-9,
                          audit_tol = 1e-6, max_outer = 1000L,
                          max_inner = 300L, dual_maxit = 5000L,
                          projection_maxit = 1000L, workspace = NULL, start = NULL) {
  # Each scalar absolute-value penalty is a unit-weight singleton block.
  # Reuse the sparse augmented solve and its original-Huber audit. The public
  # scalar penalty specification and Gaussian scale pilot remain unchanged.
  spec <- list(id = seq_len(nrow(D)), group.weights = rep(1, nrow(D)))
  fit <- .robust_group_solve(x, y, D, lambda, delta, weights, intercept,
    solver_tol, audit_tol, max_outer, max_inner, dual_maxit, projection_maxit,
    group_spec = spec, scalar_polish = TRUE, workspace = workspace, start = start)
  fit <- .robust_scalar_polish(fit, x, y, D, lambda, delta, weights, intercept,
    solver_tol, audit_tol, max_outer, max_inner, dual_maxit, projection_maxit)
  .robust_exact_support(fit, x, y, D, lambda, delta, weights, intercept, spec,
    audit_tol, projection_maxit, workspace = workspace)
}

.robust_scalar_polish <- function(fit, x, y, D, lambda, delta, weights,
                                  intercept, solver_tol, audit_tol, max_outer,
                                  max_inner, dual_maxit, projection_maxit,
                                  augmentation = NULL) {
  fit$solver_algorithms[fit$solver_algorithms == "ssnal_groupfused"] <-
    "ssnal_groupfused_singletons"
  if (is.null(fit$audit$penalty_dual_counts))
    fit$audit$penalty_dual_counts <- c(functions = 0L, gradients = 0L)
  fit$configuration$penalty_representation <- "unit-weight singleton analysis blocks"
  fit$configuration$polish_attempted <- isTRUE(fit$configuration$polish_attempted)
  fit$configuration$polish_accepted <- isTRUE(fit$configuration$polish_accepted)
  remaining <- max_outer - sum(fit$solver_attempts$outer_iterations)
  if (!isTRUE(fit$audit$valid) && remaining > 0L) {
    # The same correction can be attempted before costly retries and after
    # them. Neither attempt changes the objective or original audit tolerance.
    # It uses no SSNAL outer iterations and retains its native basis-size cap.
    # A failed original-Huber audit warrants repair even if the augmented
    # Gaussian certificate passed, so request the repair form explicitly.
    fit$configuration$polish_attempted <- TRUE
    t0 <- proc.time()[3]
    pol <- tryCatch({
      aug <- if (is.null(augmentation))
        .robust_build_augmentation(x, y, D, lambda, delta, weights, intercept) else
        augmentation
      theta <- c(fit$beta_full, fit$outlier[aug$keep] / .robust_outlier_scale(aug))
      .genlasso_polish(matrix(theta, ncol = 1), 0, Inf, 1,
        .robust_augmentation_A(aug), aug$b, aug$E, 0, solver_tol)
    }, error = function(e) e)
    elapsed <- unname(proc.time()[3] - t0)
    fit$solver_seconds <- fit$solver_seconds + elapsed
    certified <- !inherits(pol, "error") && isTRUE(pol$polished[1L])
    audit <- NULL
    audit_error <- NULL
    audit_elapsed <- 0
    if (certified) {
      beta <- as.numeric(pol$beta[seq_len(aug$p), 1])
      outlier <- numeric(length(y))
      outlier[aug$keep] <- pol$beta[aug$p + seq_len(aug$n), 1] * .robust_outlier_scale(aug)
      fit$configuration$dual_maxit_used <- TRUE
      audit_t0 <- proc.time()[3]
      candidate_audit <- tryCatch(.robust_audit(aug$X, y, aug$DF, beta, outlier,
        as.numeric(weights), lambda, delta, audit_tol, dual_maxit, projection_maxit),
        error = function(e) e)
      audit_elapsed <- unname(proc.time()[3] - audit_t0)
      if (inherits(candidate_audit, "error")) {
        audit_error <- conditionMessage(candidate_audit)
      } else {
        audit <- candidate_audit
        audit$penalty_dual_source <- "bounded scalar dual reconstruction after active-set polish"
      }
    }
    incumbent_objective <- fit$audit$objective
    accepted <- isTRUE(certified) && !is.null(audit) && isTRUE(audit$valid) &&
      length(incumbent_objective) == 1L && is.finite(incumbent_objective) &&
      length(audit$objective) == 1L && is.finite(audit$objective) &&
      isTRUE(audit$objective <= incumbent_objective +
        64 * .Machine$double.eps * (1 + abs(incumbent_objective)))
    seconds_audit <- if (is.null(audit)) audit_elapsed else audit$audit_seconds
    fit$solver_attempts <- rbind(fit$solver_attempts, .robust_attempt(
      attempt = nrow(fit$solver_attempts) + 1L, solver_tol = solver_tol,
      outer_budget = remaining, outer_iterations = 0L, reported_outer_iterations = 0L,
      stabilization = "active_set_polish", solver_seconds = elapsed,
      audit_seconds = seconds_audit, subsolver_certified = certified,
      objective = if (is.null(audit)) NA_real_ else audit$objective,
      huber_kkt = if (is.null(audit)) NA_real_ else audit$kkt,
      relative_dual_gap = if (is.null(audit)) NA_real_ else audit$relative_dual_gap,
      huber_audit_passed = isTRUE(audit$valid)))
    total_audit <- fit$audit$audit_seconds + seconds_audit
    fit$configuration$polish_accepted <- accepted
    if (inherits(pol, "error")) fit$configuration$polish_error <- conditionMessage(pol)
    if (!is.null(audit_error)) fit$configuration$polish_audit_error <- audit_error
    if (accepted) {
      fit$beta_full <- beta
      fit$beta <- if (intercept) beta[-1L] else beta
      fit$intercept <- if (intercept) beta[1L] else 0
      fit$outlier <- outlier; fit$fitted <- as.numeric(aug$X %*% beta)
      fit$residual <- y - fit$fitted; fit$status <- "validated_numerically"
      audit$final_audit_seconds <- audit$audit_seconds
      fit$audit <- audit
      fit$gaussian_subsolver_certified <- TRUE
      fit$gaussian_subsolver_kkt <- pol$kkt[1L]
      fit$gaussian_subsolver_objective <- audit$augmented_objective
      fit$solver_algorithms <- c(fit$solver_algorithms, "genlasso_active_set_polish")
      fit$configuration$effective_solver_tol <- solver_tol
    }
    fit$audit$audit_seconds <- total_audit
  }
  fit

}

.robust_integer <- function(x, name, lower = 1L) {
  if (!is.numeric(x) || length(x) != 1L || is.complex(x) || !is.finite(x) ||
      x != floor(x) || x < lower || x > .Machine$integer.max)
    stop(name, " must be an integer >= ", lower, call. = FALSE)
  as.integer(x)
}

.robust_scalar <- function(x, name, lower = -Inf, strict = FALSE) {
  ok <- is.numeric(x) && length(x) == 1L && !is.complex(x) && is.finite(x)
  ok <- ok && if (strict) x > lower else x >= lower
  if (!ok) stop(name, " must be one finite scalar ",
    if (strict) "greater than " else "at least ", lower, call. = FALSE)
  as.numeric(x)
}

# keep_dense = TRUE returns a base matrix x as it is, for callers that convert
# it where needed (fit_robust); otherwise x is returned in sparse storage.
.robust_validate_x_y <- function(x, y, keep_dense = FALSE) {
  if (!(is.matrix(x) || inherits(x, "Matrix")) || length(dim(x)) != 2L ||
      !(if (is.matrix(x)) is.numeric(x) && !is.complex(x) else
        is.numeric(x@x) && !is.complex(x@x)))
    stop("x must be a real numeric matrix or Matrix", call. = FALSE)
  if (nrow(x) < 1L || ncol(x) < 1L || !.robust_all_finite(if (is.matrix(x)) x else x@x))
    stop("x must have positive dimensions and finite entries", call. = FALSE)
  if (!is.null(colnames(x)) && (anyNA(colnames(x)) || any(!nzchar(colnames(x))) ||
      anyDuplicated(colnames(x))))
    stop("x column names must be nonempty and unique when supplied", call. = FALSE)
  if (!is.numeric(y) || is.complex(y) || !is.null(dim(y)) ||
      length(y) != nrow(x) || anyNA(y) || any(!is.finite(y)))
    stop("y must be a finite real numeric vector with one value per row of x", call. = FALSE)
  if (!(keep_dense && is.matrix(x))) x <- .robust_as_csc(x)
  list(x = x, y = as.numeric(y), x_names = colnames(x))
}

.robust_validate_D <- function(x, penalty, D) {
  p <- ncol(x)
  if (penalty == "lasso") {
    if (!is.null(D)) stop("D is supplied only with penalty = 'genlasso'; lasso uses D = I", call. = FALSE)
    D <- Matrix::Diagonal(p)
  } else {
    if (is.null(D)) stop("D is required when penalty = 'genlasso'", call. = FALSE)
  }
  if (!(is.matrix(D) || inherits(D, "Matrix")) || length(dim(D)) != 2L ||
      !is.numeric(if (is.matrix(D)) D else D@x) || is.complex(if (is.matrix(D)) D else D@x))
    stop("D must be a real numeric matrix or Matrix", call. = FALSE)
  D <- .robust_as_csc(D)
  if (nrow(D) < 1L || ncol(D) != p || any(!is.finite(D@x)))
    stop("D must be finite, have at least one row, and one column per predictor", call. = FALSE)
  D
}

.robust_seed_run <- function(seed, f) {
  had_seed <- exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)
  if (had_seed) old_seed <- get(".Random.seed", envir = .GlobalEnv)
  on.exit(if (had_seed) assign(".Random.seed", old_seed, envir = .GlobalEnv) else
    if (exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE))
      rm(".Random.seed", envir = .GlobalEnv), add = TRUE)
  set.seed(seed); f()
}

.robust_make_split <- function(training, seed, pilot_fraction, min_calibration) {
  if (length(training) < 3L + min_calibration)
    stop("training sample is too small for pilot/calibration minimums", call. = FALSE)
  n_cal <- max(min_calibration, floor(length(training) * (1 - pilot_fraction)))
  n_cal <- min(n_cal, length(training) - 3L)
  n_pilot <- length(training) - n_cal
  ord <- .robust_seed_run(seed, function() sample(training, length(training)))
  list(pilot = ord[seq_len(n_pilot)],
    calibration = ord[n_pilot + seq_len(n_cal)], seed = seed,
    pilot_fraction = pilot_fraction)
}

# LAD scale pilot. At the true coefficients the LAD score is X' sign(e), whose law
# given X does not depend on the error scale when the errors have conditional median
# zero (Belloni and Chernozhukov 2011, Sec. 2.3; Wang 2013, Sec. 1); one-sided
# contamination independent of X only moves that median, which the intercept absorbs.
# The pivotal level is 1.1 times the 0.9 quantile, over Rademacher draws s, of the
# penalty's dual norm of X' (I - P_U) s, where U spans the intercept and the
# unpenalized directions X null(D_pen). Because one level underfits at pilot sizes,
# the pilot follows a path of fractions of that level and the scale is the smallest
# calibration residual MAD along it (the MAD has a 50% breakdown point). Each LAD fit
# is the Huber fit with delta0 = 1e-2 MAD(y_pilot) and lambda = delta0 * level, since
# H_delta(r) = delta |r| - delta^2 / 2 for |r| > delta.
.robust_lad_path_fractions <- function() exp(seq(log(1), log(0.003), length.out = 15L))

.robust_lad_pivotal_level <- function(x, D, intercept, group_spec, seed, draws = 200L) {
  n <- nrow(x)
  if (is.null(group_spec)) { id <- seq_len(nrow(D)); w <- rep(1, nrow(D)) } else {
    id <- group_spec$id; w <- as.numeric(group_spec$group.weights) }
  pen <- which(w[id] > 0)
  if (!length(pen)) stop("the LAD scale pilot needs at least one penalized row", call. = FALSE)
  Dp <- D[pen, , drop = FALSE]
  identity <- .robust_identity_D(D) && length(pen) == nrow(D)
  N <- if (identity) NULL else .sparse_null_basis(Dp)
  if (!identity && is.null(N))
    stop("the LAD scale pilot could not verify a basis of the unpenalized directions", call. = FALSE)
  U <- cbind(if (intercept) rep(1, n), if (!is.null(N) && ncol(N)) as.matrix(x %*% N))
  if (!is.null(U) && ncol(U) >= n - 1L)
    stop("the LAD scale pilot has too few rows for its unpenalized directions", call. = FALSE)
  Q <- if (is.null(U)) NULL else qr.Q(qr(U))
  ids <- id[pen]; ugroups <- sort(unique(ids))
  # One row-space solver for the head certificates of all draws (same D),
  # built on first use from the null basis N held here.
  head_cache <- new.env(parent = emptyenv()); head_cache$N <- N
  # With D of full row rank, D'z = g has at most one solution, z = B'g, and the
  # dual norm is a maximum over its rows or groups.
  reduce <- !identity && !startsWith(Sys.getenv("SSNAL_ROBUST_REDUCED", ""), "0")
  chain <- if (reduce && ncol(Dp) <= 2001L) .robust_chain_map(Dp)
  B <- if (reduce && is.null(chain)) .robust_right_inverse(Dp)
  full_rank <- !is.null(chain) || !is.null(B)
  # Differences over the edges of a graph: the dual norm is a maximum over cuts,
  # computed exactly by maximum flows (src/utilities.cpp).
  graph <- if (reduce && !full_rank && is.null(group_spec)) .graph_incidence(.robust_as_csc(Dp))
  dual <- function(g) {
    if (!is.null(graph)) {
      v <- graph_head_lambda_max_cpp(graph$from, graph$to, graph$w, g)
      if (is.finite(v)) return(v)
    }
    if (full_rank) {
      z <- if (!is.null(chain)) chain$dual(g) else as.numeric(crossprod(B, g))
      if (is.null(group_spec)) max(abs(z)) else
        max(sqrt(rowsum(z^2, ids)[, 1L]) / w[ugroups])
    } else if (is.null(group_spec)) {
      if (identity) max(abs(g)) else
        as.numeric(.genlasso_rankdef_lambda_max(g, Dp, rel_tol = 1e-3, solver_cache = head_cache))
    } else if (identity) {
      max(sqrt(rowsum(g^2, id)[, 1L])[ugroups] / w[ugroups])
    } else .groupfused_rankdef_lambda_max(g, Dp, match(ids, ugroups) - 1L, w[ugroups])
  }
  gradients <- .robust_seed_run(seed, function() vapply(seq_len(draws), function(b) {
    s <- sample(c(-1, 1), n, replace = TRUE)
    if (!is.null(Q)) s <- s - drop(Q %*% crossprod(Q, s))
    as.numeric(crossprod(x, s))
  }, numeric(ncol(x))))
  gradients <- matrix(gradients, ncol = draws)
  # Only the largest draws enter the 0.9 quantile. For a graph penalty bounds
  # on the dual norm show which draws cannot be among them (their entries stay
  # at zero), and the others are computed as before.
  todo <- seq_len(draws)
  comp <- if (reduce && !full_rank)
    .robust_incidence_components(Dp, seq_len(nrow(Dp)))
  if (!is.null(comp)) {
    top <- draws - floor(0.9 * (draws - 1))
    screen <- tryCatch(graph_head_screen_cpp(.robust_as_csc(Dp), match(ids, ugroups) - 1L,
      w[ugroups], gradients, as.integer(duplicated(comp)), as.integer(top), 30L),
      error = function(e) NULL)
    if (length(screen$keep) >= top) todo <- screen$keep
  }
  vals <- numeric(draws)
  vals[todo] <- vapply(todo, function(b) dual(gradients[, b]), numeric(1))
  level <- 1.1 * unname(stats::quantile(vals, 0.9, type = 7))
  if (!is.finite(level) || level <= 0)
    stop("the LAD scale pilot level is not positive and finite", call. = FALSE)
  level
}

.robust_lad_pilot <- function(x, y, D, split, intercept, group_spec, recover = NULL) {
  P <- split$pilot; C <- split$calibration
  level <- .robust_lad_pivotal_level(x[P, , drop = FALSE], D, intercept, group_spec,
    split$seed + 7919L)
  delta0 <- 1e-2 * stats::mad(y[P], constant = 1 / stats::qnorm(0.75))
  if (!is.finite(delta0) || delta0 <= 0)
    stop("the LAD scale pilot needs a positive pilot response MAD", call. = FALSE)
  fractions <- .robust_lad_path_fractions()
  solve <- if (is.null(group_spec)) .robust_solve else function(...)
    .robust_group_solve_exact(..., group_spec = group_spec)
  # The fractions decrease, so the fits form one penalty path, each started
  # from the last fit that passed its audit (R/robust-path.R); a start changes
  # where the solver begins, not the fit it must reach or the audit.
  # The fits normally take the reduced route (R/robust-reduced.R). The
  # following concerns the routes behind it. With delta0 = 1e-2 MAD(y_pilot)
  # nearly every row lies in the linear part of the Huber loss, so the direct proximal Newton route, whose curvature
  # comes only from rows with |r| <= delta, has a nearly singular Hessian and
  # fails after its step budget. When the separable route is available it is
  # used instead (option sparsenal.robust_direct = FALSE for these fits only).
  # Measured (November 2026, lasso with 10% shifted outliers, 800 pilot rows,
  # p = 500): 15 cold fits took 327 s, 12 to 34 s each, mostly in failed direct
  # attempts; the separable path took 16 s, with objectives equal to 2e-15.
  xP <- x[P, , drop = FALSE]
  if (!is.null(.robust_selection_D(D))) {
    old <- options(sparsenal.robust_direct = FALSE)
    on.exit(options(old), add = TRUE)
  }
  workspace <- tryCatch(.robust_cv_workspace(xP, y[P], D, delta0, intercept),
    error = function(e) NULL)
  fits <- .robust_convex_path(solve, xP, y[P], D, delta0 * fractions * level, delta0,
    rep(1, length(P)), intercept, list(), workspace)
  path <- lapply(fits, function(f) {
    if (inherits(f, "error") || !identical(f$status, "validated_numerically"))
      return(list(mad = NA_real_, beta = NULL))
    b <- c(if (intercept) f$intercept, as.numeric(f$beta))
    if (!is.null(recover)) {
      ans <- recover(b)
      b <- ans$beta
      r <- ans$residual
    } else r <- y[C] - (if (intercept) f$intercept else 0) - as.numeric(x[C, , drop = FALSE] %*% f$beta)
    list(mad = stats::mad(r, constant = 1 / stats::qnorm(0.75)), beta = b, residual = r)
  })
  mads <- vapply(path, `[[`, numeric(1), "mad")
  if (!any(is.finite(mads)))
    stop("no LAD scale pilot fit passed its original-Huber audit", call. = FALSE)
  k <- which.min(ifelse(is.finite(mads), mads, Inf))
  list(beta = path[[k]]$beta, residual = path[[k]]$residual, scale = mads[k],
    level = level, delta0 = delta0, fractions = fractions, path_mad = mads,
    selected_fraction = fractions[k])
}

.robust_scale_contract <- function(x, y, D, training, split, pilot_lambda,
                                   alpha, kappa, min_calibration,
                                   relative_floor, intercept, group_spec = NULL,
                                   pilot = "lad") {
  if (length(training) < 3L + min_calibration ||
      length(split$calibration) < min_calibration || length(split$pilot) < 3L ||
      length(intersect(split$pilot, split$calibration)) ||
      !setequal(c(split$pilot, split$calibration), training))
    stop("pilot and calibration rows must partition training and meet minimum sizes", call. = FALSE)
  pilot <- match.arg(pilot, c("lad", "gaussian"))
  # Estimate the change of basis from the pilot subset alone. Each
  # candidate is mapped back before computing its calibration residuals.
  recover <- NULL
  if (!is.null(group_spec) || !.robust_identity_D(D)) {
    pp <- split$pilot
    m <- .robust_free_map(x[pp, , drop = FALSE], D, group_spec, intercept, NULL)
    if (!is.null(m)) {
      xc <- x[split$calibration, , drop = FALSE]
      x <- .free_apply(m, x)
      recover <- function(b) {
        rec <- .free_back(m, matrix(if (intercept) b[-1L] else b, ncol = 1L),
                          if (intercept) b[1L] else 0)
        list(beta = c(if (intercept) rec$a0, as.numeric(rec$beta)),
             residual = y[split$calibration] -
               as.numeric(.free_predict(xc, rec$beta, rec$a0)))
      }
    }
  }
  if (pilot == "lad") {
    lad <- .robust_lad_pilot(x, y, D, split, intercept, group_spec, recover)
    scale <- lad$scale
    y_reference <- max(abs(y[training] - stats::median(y[training])))
    if (!is.finite(scale) || scale <= 0 || scale <= relative_floor * y_reference)
      stop("residual MAD is zero or too small relative to training response variation", call. = FALSE)
    return(list(scale = scale, delta = kappa * scale,
      lambda = length(training) * scale * alpha, pilot_beta = lad$beta,
      pilot_lambda = NULL, alpha = alpha, kappa = kappa,
      training = training, pilot = split$pilot, calibration = split$calibration,
      split_seed = split$seed, pilot_fraction = split$pilot_fraction,
      min_calibration = min_calibration, relative_floor = relative_floor,
      residual_median = stats::median(lad$residual), residual_mad_constant = 1 / stats::qnorm(0.75),
      scale_pilot = "lad", pivotal_level = lad$level, lad_delta = lad$delta0,
      path_fractions = lad$fractions, path_mad = lad$path_mad,
      selected_fraction = lad$selected_fraction,
      scale_method = if (is.null(group_spec)) "training-only split-pilot LAD path, smallest calibration residual MAD" else
        "training-only split-pilot grouped LAD path, smallest calibration residual MAD",
      scale_claim = "calibration heuristic; not a consistent noise-scale guarantee under arbitrary pilot bias or contamination",
      scale_weights = "unit weights only",
      normalized_objective = if (is.null(group_spec))
        "mean H_kappa((y-a0-x'beta)/scale) + alpha ||D beta/scale||_1" else
        "mean H_kappa((y-a0-x'beta)/scale) + alpha sum_g q_g ||(D beta/scale)_g||_2"))
  }
  XF <- if (intercept) cbind(Matrix::Matrix(1, nrow(x), 1, sparse = TRUE), x) else x
  DF <- if (intercept) cbind(Matrix::Matrix(0, nrow(D), 1, sparse = TRUE), D) else D
  # With D = I the pilot is a lasso in XF with an unpenalized intercept column,
  # solved by the lasso engine (R/robust-separable.R); the generalized-lasso
  # form below took 70 s on a 500 x 5000 pilot against 1.7 s. An uncertified
  # or oversized lasso pilot falls back to that form.
  pilot <- if (is.null(group_spec) && .robust_identity_D(D))
    .robust_separable_pilot(XF[split$pilot, , drop = FALSE], y[split$pilot],
      pilot_lambda, intercept) else NULL
  if (!is.null(pilot) && !isTRUE(pilot$certified[1L])) pilot <- NULL
  if (is.null(pilot)) pilot <- if (is.null(group_spec)) .sparsenal_fit(.robust_as_csc(XF[split$pilot, , drop = FALSE]),
    y[split$pilot], penalty = "genlasso", D = .robust_as_csc(DF), gamma = 0,
    lambda = pilot_lambda, standardize = FALSE, sieve = FALSE, tol = 1e-9,
    fdev = 0, devmax = 2, dfmax = -1, pmax = -1) else {
      fit <- .robust_group_native(XF[split$pilot, , drop = FALSE], y[split$pilot],
        DF, group_spec$id, group_spec$group.weights, pilot_lambda,
        tol = 1e-9, max_outer = 1000L, max_inner = 300L)
      fit$certified <- is.finite(fit$kkt) & fit$kkt <= 1e-9
      fit
    }
  if (!isTRUE(pilot$certified[1L]))
    stop("Gaussian scale pilot failed its own numerical certificate", call. = FALSE)
  b <- as.numeric(pilot$beta[, 1L])
  if (!is.null(recover)) {
    ans <- recover(b)
    b <- ans$beta
    residual <- ans$residual
  } else residual <- y[split$calibration] - as.numeric(XF[split$calibration, , drop = FALSE] %*% b)
  scale <- stats::mad(residual, constant = 1 / stats::qnorm(0.75))
  y_reference <- max(abs(y[training] - stats::median(y[training])))
  if (!is.finite(scale) || scale <= 0 || scale <= relative_floor * y_reference)
    stop("residual MAD is zero or too small relative to training response variation", call. = FALSE)
  list(scale = scale, delta = kappa * scale,
    lambda = length(training) * scale * alpha, pilot_beta = b,
    pilot_lambda = pilot_lambda, alpha = alpha, kappa = kappa,
    training = training, pilot = split$pilot, calibration = split$calibration,
    split_seed = split$seed, pilot_fraction = split$pilot_fraction,
    min_calibration = min_calibration, relative_floor = relative_floor,
    residual_median = stats::median(residual), residual_mad_constant = 1 / stats::qnorm(0.75),
    scale_pilot = "gaussian",
    scale_method = if (is.null(group_spec)) "training-only split-pilot Gaussian genlasso residual MAD" else
      "training-only split-pilot Gaussian grouped-analysis residual MAD",
    scale_claim = "calibration heuristic; not a consistent noise-scale guarantee under arbitrary pilot bias or contamination",
    scale_weights = "unit weights only",
    normalized_objective = if (is.null(group_spec))
      "mean H_kappa((y-a0-x'beta)/scale) + alpha ||D beta/scale||_1" else
      "mean H_kappa((y-a0-x'beta)/scale) + alpha sum_g q_g ||(D beta/scale)_g||_2")
}

.robust_diagnostics <- function(object, folds = FALSE) {
  if (!is.logical(folds) || length(folds) != 1L || is.na(folds))
    stop("folds must be TRUE or FALSE", call. = FALSE)
  if (inherits(object, "sparsenal_robust_path")) {
    # One row per path point, each that point's single-fit diagnostics.
    out <- do.call(rbind, lapply(seq_along(object$fits), function(k)
      cbind(lambda = object$lambda[k], .robust_diagnostics(object$fits[[k]]))))
    if (!is.null(object$alpha)) out <- cbind(alpha = object$alpha, out)
    attr(out, "audit_limits") <- object$audit_limits
    attr(out, "inference_supported") <- FALSE
    return(out)
  }
  if (inherits(object, "sparsenal_robust_fit")) {
    a <- object$audit
    if (is.null(a)) a <- list()
    get_a <- function(name, default = NA) {
      value <- a[[name]]
      if (is.null(value)) default else value
    }
    out <- data.frame(sample = "full", status = object$status,
      objective = object$nonconvex$objective %||% get_a("objective"), huber_kkt = get_a("kkt"),
      relative_dual_gap = get_a("relative_dual_gap"),
      augmentation_identity_gap = get_a("augmentation_identity_gap"),
      outlier_soft_threshold_residual = get_a("outlier_soft_threshold_residual"),
      dual_equality_residual = get_a("dual_equality_residual"),
      dual_box_residual = get_a("dual_box_residual"),
      projection_converged = get_a("projection_converged"),
      projection_reason = get_a("projection_reason", "unavailable"),
      gaussian_subsolver_certified = object$gaussian_subsolver_certified,
      error = object$error %||% if (identical(object$status, "numerical_failure"))
        "original-Huber audit did not pass" else "",
      stringsAsFactors = FALSE)
    attr(out, "audit_limits") <- object$audit_limits
    attr(out, "inference_supported") <- FALSE
    return(out)
  }
  if (!inherits(object, "sparsenal_robust_cv"))
    stop("object must be a robust fit or cross-validation result", call. = FALSE)
  out <- object$ledger
  if (nrow(out)) {
    out$sample <- paste0("fold-", out$fold)
    out$objective <- NA_real_
    out$huber_kkt <- NA_real_
    out$relative_dual_gap <- NA_real_
    out$augmentation_identity_gap <- NA_real_
    out$outlier_soft_threshold_residual <- NA_real_
    out$dual_equality_residual <- NA_real_
    out$dual_box_residual <- NA_real_
    out$projection_converged <- NA
    out$projection_reason <- "not_recorded"
    out$gaussian_subsolver_certified <- NA
    for (k in seq_along(object$fold_fits)) for (j in seq_along(object$alpha)) {
      f <- object$fold_fits[[k]][[j]]
      i <- which(out$fold == object$folds[k] & out$alpha == object$alpha[j])
      if (length(i) && !is.null(f$audit)) {
        out$objective[i] <- f$nonconvex$objective %||% f$audit$objective
        out$huber_kkt[i] <- f$audit$kkt
        out$relative_dual_gap[i] <- f$audit$relative_dual_gap
        out$augmentation_identity_gap[i] <- f$audit$augmentation_identity_gap
        out$outlier_soft_threshold_residual[i] <- f$audit$outlier_soft_threshold_residual
        out$dual_equality_residual[i] <- f$audit$dual_equality_residual
        out$dual_box_residual[i] <- f$audit$dual_box_residual
        out$projection_converged[i] <- f$audit$projection_converged
        out$projection_reason[i] <- f$audit$projection_reason
        out$gaussian_subsolver_certified[i] <- f$gaussian_subsolver_certified
      }
    }
  }
  final <- if (is.null(object$final_fit)) {
    data.frame(sample = "full", fold = NA_integer_, alpha = object$selected_alpha,
      scale = if (is.null(object$final_scale_contract)) NA_real_ else object$final_scale_contract$scale,
      delta = if (is.null(object$final_scale_contract)) NA_real_ else object$final_scale_contract$delta,
      lambda = if (is.null(object$final_scale_contract)) NA_real_ else object$final_scale_contract$lambda,
      n_validation = NA_integer_, validation_score = NA_real_,
      status = if (nzchar(object$final_error)) "final_fit_failure" else object$status,
      huber_audit_passed = FALSE, error = object$final_error,
      objective = NA_real_, huber_kkt = NA_real_, relative_dual_gap = NA_real_,
      augmentation_identity_gap = NA_real_, outlier_soft_threshold_residual = NA_real_,
      dual_equality_residual = NA_real_, dual_box_residual = NA_real_,
      projection_converged = NA, projection_reason = "unavailable",
      gaussian_subsolver_certified = NA, stringsAsFactors = FALSE)
  } else .robust_diagnostics(object$final_fit)
  if (!folds) out <- final else {
    if (!"fold" %in% names(final)) final$fold <- NA_integer_
    if (!"alpha" %in% names(final)) final$alpha <- object$selected_alpha
    if (!"scale" %in% names(final)) final$scale <- object$final_scale_contract$scale
    if (!"delta" %in% names(final)) final$delta <- object$final_scale_contract$delta
    if (!"lambda" %in% names(final)) final$lambda <- object$final_scale_contract$lambda
    final$n_validation <- NA_integer_; final$validation_score <- NA_real_
    final$huber_audit_passed <- identical(object$final_fit$status, "validated_numerically")
    if (!is.null(object$final_fit) && !"error" %in% names(final)) final$error <- ""
    out <- out[, names(final), drop = FALSE]
    out <- rbind(final, out)
    rownames(out) <- NULL
  }
  attr(out, "inference_supported") <- FALSE
  attr(out, "final_error") <- object$final_error
  out
}
