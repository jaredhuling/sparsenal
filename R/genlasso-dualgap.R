#' Duality gap for a Gaussian generalized-lasso fit
#'
#' Computes, at every lambda of a `penalty = "genlasso"` Gaussian fit, the
#' primal objective, a feasible dual objective and their difference. The gap
#' bounds the objective error from above, `P(beta) - P* <= gap`, which the
#' relative KKT certificate does not do when `D` is badly conditioned (for
#' example second differences, where `cond(D D')` grows like `p^4`). Fits
#' have their own, tighter bound in `fit$gap` (also `relative_gap` in
#' [sparsenal_diagnostics()]), which certification requires; this function
#' computes the bound described below from the coefficients alone.
#'
#' The primal is `1/2 ||y - X beta||^2 + lambda ||D beta||_1` (`gamma = 0`, no
#' intercept). Its Fenchel dual is `max -y'u - 1/2 ||u||^2` subject to
#' `-X'u = D'z`, `|z| <= lambda`. The dual point starts from `u = X beta - y`,
#' is projected so that `X'u` is orthogonal to the null space of `D`, `z` then
#' solves `D'z = -X'u`, and `(u, z)` is scaled into the box. Scaling keeps the
#' point feasible because the feasible set is convex and contains zero, so the
#' bound is valid for any fit.
#'
#' The bound is tight when the objective error is large relative to the
#' tolerance. It can be loose by orders of magnitude when `D D'` is badly
#' conditioned and the fit is already accurate: `z` is determined by `u`
#' through `(D D')^{-1}`, so a small error in `u` can push `z` slightly outside
#' the box, and the scaling then costs a fraction of `||u||^2`. On a
#' second-difference problem with `p = 6144`, an accurate fit (true relative
#' error 2e-6) reported a relative gap of 4e-3. A small gap certifies the
#' objective; a large one does not by itself show that the fit is inaccurate.
#'
#' @param fit a Gaussian `sparsenal` fit with `penalty = "genlasso"` and
#'   `gamma = 0`. Fits with `gamma > 0` and GLM families are not yet supported.
#' @param x,y the design (`NULL` for the signal approximator `X = I`) and
#'   response used for the fit. Weights and offsets are not supported.
#' @return a data frame with `lambda`, `primal`, `dual`, `gap`, `relative_gap`
#'   (`gap / (1 + |primal|)`), `scale` (the box scaling, 1 when the dual point
#'   needed none) and `residual` (relative equality residual of the dual point,
#'   which should be at rounding level).
#' @examples
#' set.seed(1)
#' x <- matrix(rnorm(60 * 30), 60, 30)
#' y <- drop(x %*% rep(c(0, 1, -1), each = 10)) + rnorm(60)
#' D <- fusion_matrix_1d(30)
#' fit <- sparsenal(x, y, penalty = "genlasso", D = D, nlambda = 10)
#' genlasso_dual_gap(fit, x, y)
#' @export
genlasso_dual_gap <- function(fit, x, y) {
  if (!identical(fit$penalty, "genlasso"))
    stop("genlasso_dual_gap() needs a fit with penalty = \"genlasso\".")
  fam <- fit$family
  if (!is.null(fam) && !identical(if (is.character(fam)) fam else fam$family, "gaussian"))
    stop("genlasso_dual_gap() currently supports the Gaussian family only.")
  spec <- fit$fit_spec
  if (!is.null(spec$weights) || !is.null(spec$offset))
    stop("genlasso_dual_gap() does not support weights or offsets.")
  D <- methods::as(fit$D, "CsparseMatrix")
  y <- as.numeric(y); p <- ncol(D); m <- nrow(D)
  if (is.null(x)) x <- Matrix::Diagonal(p)
  gamma <- if (is.null(fit$gamma)) 0 else fit$gamma
  if (gamma != 0) stop("genlasso_dual_gap() currently supports gamma = 0 only.")
  B <- as.matrix(fit$beta); lambda <- fit$lambda
  stopifnot(nrow(B) == p, length(y) == nrow(x))
  geom <- .genlasso_dual_geometry(D)
  XN <- if (ncol(geom$N)) as.matrix(x %*% geom$N) else NULL
  rows <- lapply(seq_along(lambda), function(j) {
    lam2 <- lambda[j]
    beta <- B[, j]
    u <- as.numeric(x %*% beta) - y
    primal <- 0.5 * sum(u^2) + lam2 * sum(abs(D %*% beta))
    if (!is.null(XN)) u <- u - as.numeric(XN %*% qr.solve(XN, u))
    r <- -as.numeric(Matrix::crossprod(x, u))               # want D'z = r
    z <- geom$solve(r)
    residual <- max(abs(r - as.numeric(Matrix::crossprod(D, z)))) / (1 + max(abs(r)))
    scale <- if (any(z != 0)) min(1, lam2 / max(abs(z))) else 1
    u <- scale * u
    dual <- -sum(y * u) - 0.5 * sum(u^2)
    data.frame(lambda = lam2, primal = primal, dual = dual, gap = primal - dual,
               relative_gap = (primal - dual) / (1 + abs(primal)), scale = scale,
               residual = residual)
  })
  do.call(rbind, rows)
}

# Null-space basis of D and a solver for D'z = r (r in range(D')).
# Triangular route: when the trailing m columns of D form a triangular block
# with a nonzero diagonal (fusion_matrix_1d, trendfilter_matrix), the null space
# is [I_k; -D2^{-1} D1] and z solves the triangular system D2'z = r[tail], which
# is backward stable even when D D' is badly conditioned. Otherwise a dense SVD
# for p <= 3000.
.genlasso_dual_geometry <- function(D) {
  p <- ncol(D); m <- nrow(D); k <- p - m
  if (m <= p && m > 0) {
    D2 <- D[, (k + 1):p, drop = FALSE]
    dg <- Matrix::diag(D2)
    lower <- all(Matrix::triu(D2, 1) == 0); upper <- all(Matrix::tril(D2, -1) == 0)
    if (all(dg != 0) && (lower || upper)) {
      T2 <- D2; T2t <- Matrix::t(D2)  # sparse LU solves; backward stable on a triangular block
      N <- if (k > 0) {
        D1 <- D[, seq_len(k), drop = FALSE]
        rbind(diag(k), -as.matrix(Matrix::solve(T2, D1)))
      } else matrix(0, p, 0)
      if (k > 0) N <- qr.Q(qr(N))
      return(list(N = N, solve = function(r) as.numeric(Matrix::solve(T2t, r[(k + 1):p]))))
    }
  }
  if (p > 3000) stop("genlasso_dual_gap(): this D has no triangular trailing block and p > 3000.")
  Dd <- as.matrix(D); s <- svd(Dd, nu = nrow(Dd), nv = p)
  tolr <- max(dim(Dd)) * max(s$d) * .Machine$double.eps; rk <- sum(s$d > tolr)
  N <- s$v[, seq_len(p) > rk, drop = FALSE]
  list(N = N, solve = function(r) {
    z <- s$u[, seq_len(rk), drop = FALSE] %*% (crossprod(s$v[, seq_len(rk), drop = FALSE], r) / s$d[seq_len(rk)])
    as.numeric(z) })
}
