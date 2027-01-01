# For a signed and scaled permutation S, z = S beta is a bijection.
# In the sparse group case D also has a singleton penalty on each
# coefficient with the same scale up to sign.
# Keep coefficients in column order. Map each row group to the corresponding
# columns and divide each column by the signed entry in its row. The group
# solver minimizes the objective divided by n. The scores, multipliers and
# KKT residuals below use the original design and the summed loss.
.group_selection_path <- function(x, y, D, id, w, lambda, tol, spec = NULL,
                                  weights = NULL, offset = NULL, base = NULL) {
  n <- nrow(x)
  p <- ncol(x)
  nl <- length(lambda)
  gauss <- is.null(spec)
  # The method stores the rescaled design and a path of scores. Bound
  # these allocations and the sizes of the within group factorizations.
  m <- nrow(D)
  sparse_group <- m == 2 * p
  if ((!sparse_group && m != p) || p < 128L || length(w) == p || any(w <= 0) ||
      !nl || any(!is.finite(lambda) | lambda <= 0) ||
      n * as.double(p) > 3e7 || nl * (as.double(n) + m) > 4e6 ||
      max(tabulate(id + 1L)) > 128L ||
      identical(Sys.getenv("SPARSENAL_GROUP_SELECTION"), "0")) return(NULL)
  # In a short Gaussian path with strong penalties the existing solver
  # can finish before the additional pass over the design pays for itself.
  if (gauss && (nl < 3L || n >= 5 * p || min(lambda) > 0.2 * lambda[1L]))
    return(NULL)
  j <- .selection_columns(D)
  if (is.null(j)) return(NULL)
  v <- .selection_entries(D)
  if (any(!is.finite(v) | abs(v) < 1e-7 | abs(v) > 1e7)) return(NULL)
  alpha <- 0
  group_id <- id
  group_w <- w
  scale_lambda <- 1
  if (sparse_group) {
    # Each column must appear in exactly one group with two or more
    # members and exactly one singleton. All singletons must have the
    # same weight. The two entries can differ in sign.
    one <- tabulate(id + 1L) == 1L
    small <- which(one[id + 1L])
    large <- which(!one[id + 1L])
    if (length(small) != p || anyDuplicated(j[small]) || anyDuplicated(j[large]))
      return(NULL)
    single <- small[order(j[small])]
    back <- large[order(j[large])]
    a <- w[id[single[1L]] + 1L]
    if (any(w[one] != a) || any(abs(v[single]) != abs(v[back]))) return(NULL)
    group_id <- cumsum(!one)[id + 1L] - 1L
    group_w <- w[!one]
    scale_lambda <- 1 + a
    alpha <- a / scale_lambda
    if (!is.finite(alpha) || alpha < 1e-7 || alpha > 1 - 1e-7 ||
        any(!is.finite(lambda * scale_lambda))) return(NULL)
  } else {
    if (anyDuplicated(j)) return(NULL)
    back <- order(j)
  }
  s <- v[back]
  scale <- if (gauss) s * sqrt(n) else s
  A <- if (all(scale == 1)) x else .sweep_cols(x, scale, "/")
  if (any(!is.finite(A)) || any(lambda / n <= 0)) return(NULL)
  # The intercept score for a GLM must be small on the summed scale.
  # Ask for a tighter mean score, then check the actual sum below.
  target <- if (gauss) tol / 20 else tol / max(10, n / 10)
  fit <- .solver_call(group_newton_path_cpp, list(), A, if (gauss) y / sqrt(n) else y,
    if (gauss) rep(as.double(n), n) else weights,
    if (gauss) numeric(n) else offset, if (gauss) 0L else spec$code,
    lambda * scale_lambda / n, group_id[back], group_w, alpha, if (gauss) 0 else base$a, target,
    intercept = !gauss)
  if (!isTRUE(fit$solved == nl) || any(!is.finite(fit$a0))) return(NULL)
  beta <- fit$beta / s
  if (any(!is.finite(beta))) return(NULL)
  eta <- .dense_mult(x, beta)
  if (any(!is.finite(eta))) return(NULL)
  if (gauss) {
    r <- y - eta
  } else {
    eta <- sweep(eta + offset, 2L, fit$a0, "+")
    if (any(!is.finite(eta))) return(NULL)
    mu <- matrix(spec$family$linkinv(as.numeric(eta)), n)
    r <- weights * (y - mu)
  }
  if (any(!is.finite(r))) return(NULL)
  score <- .dense_crossprod(x, r)[j, , drop = FALSE]
  if (any(!is.finite(score))) return(NULL)
  # At a zero block take the projection of the score in z coordinates.
  # On a nonzero block the subgradient fixes the multiplier.
  g <- id + 1L
  block_norm <- function(a) sqrt(rowsum(a^2, g, reorder = TRUE))
  largest <- function(a) apply(abs(a), 2L, max)
  radius <- tcrossprod(w, lambda)
  project <- function(a) {
    shrink <- pmin(radius / pmax(block_norm(a), .Machine$double.xmin), 1)
    a * shrink[g, , drop = FALSE]
  }
  u <- v * beta[j, , drop = FALSE]
  un <- block_norm(u)
  if (any(!is.finite(un)) || any(!is.finite(radius) | radius <= 0)) return(NULL)
  q <- score / v
  if (sparse_group) {
    # The zero group condition in Simon et al. (2013), expressed
    # on the original rows of D. First project the scores onto their
    # singleton intervals. The remainder belongs to the group ball.
    limit <- radius[g[single], , drop = FALSE]
    portion <- pmin(limit, pmax(-limit, q[single, , drop = FALSE]))
    q[back, ] <- q[back, , drop = FALSE] - (v[single] / s) * portion
  }
  dual <- project(q)
  row_norm <- un[g, , drop = FALSE]
  nz <- row_norm > 0
  dual[nz] <- radius[g, , drop = FALSE][nz] * (u[nz] / row_norm[nz])
  residual <- score - v * dual
  if (sparse_group)
    residual <- residual[back, , drop = FALSE] - v[single] * dual[single, , drop = FALSE]
  station <- largest(residual)
  if (gauss) {
    score0 <- max(abs(.dense_crossprod(x, y)))
    if (!is.finite(score0)) return(NULL)
    station <- station / (1 + largest(beta) + score0)
    normal <- largest(block_norm(dual - project(dual + u)) / (1 + un))
    feasible <- largest(pmax(block_norm(dual) - radius, 0) / (1 + radius))
  } else {
    if (!is.finite(base$scale)) return(NULL)
    station <- pmax(abs(colSums(r)), station / base$scale)
    normal <- largest(dual - project(dual + u))
    feasible <- largest(dual - project(dual))
  }
  kkt <- pmax(station, normal, feasible)
  if (!all(is.finite(kkt) & kkt <= tol)) return(NULL)
  fit$diagnostics$algorithms <- if (sparse_group) "sparse-group-selection-newton" else "group-selection-newton"
  fit$engine_gap <- fit$engine_rss <- NULL
  fit$beta <- beta
  fit$dual <- dual
  fit$kkt <- kkt
  if (gauss) {
    # The outer driver computes the Gaussian gap and checks exact zeros.
    fit$kkt_stationarity <- station
    fit$kkt_complementarity <- normal
    fit$kkt_feasibility <- feasible
    return(fit)
  }
  grp <- list(id = g, w = w)
  gap <- .genlasso_glm_gap(x, y, D, 0, lambda, beta, fit$a0, dual, spec,
                           weights, offset, tol = tol, kkt = kkt, grp = grp)$gap
  if (length(gap) != nl || any(!is.finite(gap) | gap < 0 | gap > tol)) return(NULL)
  f <- if (spec$family$family == "binomial")
    pmax(eta, 0) - y * eta + log1p(exp(-abs(eta))) else exp(eta) - y * eta
  fit$objective <- colSums(weights * f) + colSums(radius * un)
  if (any(!is.finite(fit$objective))) return(NULL)
  fit$steps <- fit$iter
  .groupfused_glm_result(fit, gap, lambda, tol, seq_len(nl), NULL, FALSE, x, y,
                         D, spec, weights, offset, grp, fit$diagnostics)
}
