#' Duality gap for a Gaussian generalized-lasso fit
#'
#' For Gaussian regression with the identity link and `penalty = "genlasso"`,
#' computes the primal objective, a feasible dual objective and their
#' difference at each value of lambda. The gap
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
#' point feasible because the feasible set is convex and contains zero. The
#' projection uses the full QR basis for the unpenalized directions. When
#' nearly dependent columns cancel, small rounding errors can change this
#' space appreciably. For selections and pairwise differences the function
#' can reconstruct the directions by compensated summation on the original
#' design. It uses the conservative dual value zero if it cannot resolve a
#' suspect projection or if the number of directions reaches the sample size.
#' As with the primal objective, the reported bound is subject to rounding.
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
#' @param fit a Gaussian `sparsenal` fit with the identity link, no intercept,
#'   `penalty = "genlasso"` and `gamma = 0`.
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
  spec <- fit$fit_spec
  fam <- fit$family %||% spec$family
  link <- fit[["link"]]
  if (is.list(fam)) {
    link <- link %||% fam$link
    fam <- fam$family
  }
  if (is.list(spec$family)) link <- link %||% spec$family$link
  if ((!is.null(fam) && !identical(fam, "gaussian")) ||
      (!is.null(link) && !identical(link, "identity")) || isTRUE(spec$intercept))
    stop("genlasso_dual_gap() requires a Gaussian fit with the identity link and no intercept.")
  if (!is.null(spec$weights) || !is.null(spec$offset))
    stop("genlasso_dual_gap() does not support weights or offsets.")
  D <- methods::as(fit$D, "CsparseMatrix")
  y <- as.numeric(y); p <- ncol(D)
  signal <- is.null(x)
  if (signal) x <- Matrix::Diagonal(p)
  gamma <- fit$gamma %||% spec$gamma %||% 0
  if (gamma != 0) stop("genlasso_dual_gap() currently supports gamma = 0 only.")
  B <- as.matrix(fit$beta); lambda <- fit$lambda
  stopifnot(nrow(B) == p, ncol(x) == p, length(y) == nrow(x), ncol(B) == length(lambda))
  geom <- .genlasso_dual_geometry(D)
  # A backward stable QR of a rounded X N need not span the actual
  # free directions. In particular, orthogonalizing N before forming
  # X N can contaminate a small column with error from a large one.
  k <- min(nrow(x), ncol(geom$N))
  qXN <- if (k && k < nrow(x)) qr(as.matrix(x %*% geom$N), LAPACK = TRUE)
  careful <- isTRUE(spec$free_recovery)
  if (!signal && !is.null(qXN)) {
    d <- abs(diag(qXN$qr))
    careful <- careful || min(d) <= 1e-5 * max(d, sqrt(nrow(x)), Matrix::norm(x, "M"))
    if (careful) {
      map <- .free_design(x, "genlasso", D, 0, NULL, NULL, NULL, NULL, 0,
                          FALSE, NULL, NULL, trend_ok = TRUE)
      if (is.null(map) || ncol(map$N) != k) {
        k <- nrow(x)  # zero is always dual feasible
      } else {
        k <- length(map$keep)
        cols <- length(map$L) + seq_len(k)
        qXN <- qr(map$design[, cols, drop = FALSE], LAPACK = TRUE)
      }
    }
  }
  # The gap concerns the returned coefficients. Evaluate both parts
  # of the primal at these values, even if the projection fell back.
  careful <- careful || max(abs(B)) > 1e5
  eta <- if (careful && !signal) .free_predict(x, B, numeric())
  Db <- if (careful) .free_contrasts(D, B)
  rows <- lapply(seq_along(lambda), function(j) {
    lam2 <- lambda[j]
    beta <- B[, j]
    u <- if (is.null(eta)) as.numeric(x %*% beta) - y else eta[, j] - y
    contrast <- if (is.null(Db)) D %*% beta else Db[, j]
    primal <- 0.5 * sum(u^2) + lam2 * sum(abs(contrast))
    if (k == length(u)) u[] <- 0 else if (k > 0L) {
      v <- qr.qty(qXN, u)
      v[seq_len(k)] <- 0
      u <- as.numeric(qr.qy(qXN, v))
    }
    r <- -as.numeric(Matrix::crossprod(x, u))               # want D'z = r
    z <- geom$solve(r)
    residual <- max(abs(r - as.numeric(Matrix::crossprod(D, z)))) / (1 + max(abs(r)))
    if (!is.finite(residual) || residual > 1e-8) {
      u[] <- 0
      z[] <- 0
      residual <- 0
    }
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
  # Only the first rank(D) left singular vectors enter the dual solve.
  Dd <- as.matrix(D); s <- svd(Dd, nu = min(m, p), nv = p)
  tolr <- max(dim(Dd)) * max(s$d) * .Machine$double.eps; rk <- sum(s$d > tolr)
  N <- s$v[, seq_len(p) > rk, drop = FALSE]
  list(N = N, solve = function(r) {
    z <- s$u[, seq_len(rk), drop = FALSE] %*% (crossprod(s$v[, seq_len(rk), drop = FALSE], r) / s$d[seq_len(rk)])
    as.numeric(z) })
}
