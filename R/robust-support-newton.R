# Newton steps between the convex stages of the MCP and TWIN fits
# (inst/include/huber_support_newton.h). With the zero groups of D beta held at
# zero the nonconvex objective is differentiable and is minimized over the
# remaining freedom of beta: the nonzero coefficients when D selects
# coefficients (mcp, twin, groupmcp, grouptwin), otherwise beta = N c with N a
# basis of the null space of the zero rows of D (for a graph, one value per set
# of fused vertices). The next stage then only has to change the set of nonzero
# groups, and an audited stage certifies the point as before. The objective
# never rises. SSNAL_ROBUST_SUPPORT_NEWTON=0 turns the steps off.
# The steps begin after the fifth stage. From the first stage on they settle at
# the nearest local solution, whose objective was often higher (random fits:
# up to 7 percent on average for groupmcp); from the fifth on the objectives
# show no systematic difference from stages alone.
.robust_support_newton_stage <- 5L

.robust_support_newton_eligible <- function(lambda) {
  !startsWith(Sys.getenv("SSNAL_ROBUST_SUPPORT_NEWTON", ""), "0") && lambda > 0
}

# Basis of the coefficients whose rows `zero` of D vanish, or NULL.
.robust_face_basis <- function(D, zero) {
  p <- ncol(D)
  if (!length(zero)) return(Matrix::sparseMatrix(i = seq_len(p), j = seq_len(p), x = 1, dims = c(p, p)))
  comp <- .robust_incidence_components(D, zero)
  if (!is.null(comp)) return(Matrix::sparseMatrix(i = seq_len(p), j = comp, x = 1, dims = c(p, max(comp))))
  .sparse_null_basis(D[zero, , drop = FALSE])
}

# theta = (intercept, beta). kind 0: MCP with par the curvature of each group
# divided by gamma; 1 and 2: twin.a and twin.b with par = tau. Returns the new
# theta with its outliers, or NULL when no step was taken.
.robust_support_newton <- function(x, y, D, lambda, delta, weights, intercept, spec,
                                   kind, par, theta, tol = 1e-10, max_steps = 200L) {
  q <- as.numeric(spec$group.weights); id <- spec$id; sel <- .robust_selection_D(D)
  b <- if (intercept) theta[-1L] else theta
  t <- .robust_group_norms(as.numeric(D %*% b), id, length(q))
  use <- which(t > 0 & q > 0); rows <- which(id %in% use); rows <- rows[order(id[rows])]
  if (!length(rows)) return(NULL)
  coord <- !is.null(sel)
  if (coord) {
    # Coefficients of the zero groups are left out; the others are free.
    cols <- setdiff(seq_along(b), sel[id %in% which(t == 0 & q > 0)])
    N <- NULL; start <- b[cols]; k <- length(cols)
  } else {
    N <- .robust_face_basis(D, which(id %in% which(t == 0 & q > 0)))
    if (is.null(N)) return(NULL)
    k <- ncol(N)
    start <- as.numeric(Matrix::solve(Matrix::crossprod(N), Matrix::crossprod(N, b)))
    if (max(abs(as.numeric(N %*% start) - b)) > 1e-9 * (1 + max(abs(b)))) return(NULL)
  }
  if (k + intercept > nrow(x)) return(NULL)
  keep <- weights > 0; sw <- sqrt(weights[keep])
  X <- as.matrix(if (coord) x[keep, cols, drop = FALSE] else x[keep, , drop = FALSE] %*% N)
  B <- if (coord) D[rows, cols, drop = FALSE] else D[rows, , drop = FALSE] %*% N
  if (intercept) { X <- cbind(1, X); B <- cbind(Matrix::Matrix(0, length(rows), 1, sparse = TRUE), B) }
  dimnames(X) <- NULL
  if (any(sw != 1)) X <- X * sw
  size <- tabulate(match(id[rows], use), length(use))
  fit <- .robust_support_newton_cpp(X, y[keep] * sw, delta * sw, .robust_as_csc(B),
    as.integer(c(0L, cumsum(size))), lambda * q[use], par[use], kind, coord,
    c(if (intercept) theta[1L], start), tol, max_steps)
  if (!fit$steps || !all(is.finite(fit$beta))) return(NULL)
  fb <- if (intercept) fit$beta[-1L] else fit$beta; b0 <- if (intercept) fit$beta[1L] else 0
  if (coord) b[cols] <- fb else b <- as.numeric(N %*% fb)
  r <- y - b0 - as.numeric(x %*% b)
  list(theta = c(if (intercept) b0, b), intercept = b0, beta = b,
    outlier = ifelse(keep, .robust_soft_threshold(r, delta), 0),
    # Penalty dual when D selects coefficients: the loss gradient there.
    z = if (coord) { g <- as.numeric(Matrix::crossprod(x, weights * pmax(-delta, pmin(delta, r))))[sel]; g[q[id] <= 0] <- 0; g },
    steps = fit$steps, converged = fit$converged)
}
