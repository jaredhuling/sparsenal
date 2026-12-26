# Terms with a direction (R/terms.R): the penalty on D b of a group fused model
# with the constraints (D b)_g >= 0 for some blocks of one row. The solver
# (inst/include/cox_structured.h) replaces the constraint by the penalty
# M max(-u, 0). For M at least as large as the multipliers of the constraints
# the solutions agree, and M is increased until no difference is negative.
#
# `family`: 0 Gaussian without an intercept, 1 binomial, 2 Poisson, 3 Cox with
# y = c(times, status). `w` and `dir` have one entry for each block, `id` is
# 0-based. `start` satisfies D b = 0 and `score` is the gradient of the loss
# there; `gamma` is 0 for the lasso.
.directed_path <- function(x, y, D, id, w, dir, family, weights, offset, strata, N, start, score, lambda, nlambda, ratio,
                           gamma, curvature, tol, stop_rule, max_steps = 200L, efron = FALSE) {
  none <- c(.Machine$integer.max, .Machine$integer.max, 0, 2)
  one <- rep(1, length(w))
  # The column of the other part of each coefficient with two parts, or -1.
  pair <- as.integer((attr(dir, "pair") %||% integer(ncol(x))) - 1L)
  dir <- as.logical(dir)
  bound <- 4 * lambda_max_groupfused(NULL, -score, D, id, one)
  run <- function(lambda, gamma, stop_rule, from = start) {
    for (k in 1:8) {
      res <- directed_path_cpp(x, as.double(y), as.double(weights), as.double(offset), family, strata, D, N, id, as.double(w),
                               ifelse(dir, bound / 2, 0), gamma, curvature, as.double(lambda), from, tol, max_steps,
                               as.double(stop_rule), 1e-4, pair, efron)
      if (all(res$reversal <= 1e-9)) break
      bound <<- 10 * bound
    }
    res
  }
  lmax <- NA_real_
  auto <- is.null(lambda)
  if (auto) {
    free <- w <= 0                      # constraints without a penalty
    open <- function(b) colSums(abs(as.matrix(D %*% b))[!free[id + 1L], , drop = FALSE] > 1e-9 * (1 + max(abs(b)))) > 0
    if (any(free)) {
      # The other blocks are zero for a large lambda. The score there, less the
      # multipliers of these constraints, gives a bound on the first value.
      top <- bound / min(w[!free])
      head <- run(top, 0, none)
      start <- head$beta[, 1L]
      z <- head$dual[, 1L] - ifelse(dir, bound / 2, 0)[id + 1L]
      z[free[id + 1L]] <- 0             # score + D'(all duals) = 0
      at <- !free[id + 1L]
      lmax <- lambda_max_groupfused(NULL, as.numeric(Matrix::crossprod(D[at, , drop = FALSE], z[at])), D[at, , drop = FALSE],
                                    match(id[at], sort(unique(id[at]))) - 1L, w[!free])
    } else lmax <- lambda_max_groupfused(NULL, -score, D, id, w)
    lmax <- as.numeric(lmax)
    if (!is.finite(lmax) || lmax <= 0) stop("the data contain no information about the penalized coefficients (lambda_max = 0)", call. = FALSE)
    # This value ignores the directions. The path starts where the first block
    # becomes positive, found on finer and finer grids.
    high <- lmax; low <- lmax * ratio; step <- (low / high)^(1 / 40)
    for (level in 1:3) {
      grid <- high * step^(0:40); hit <- NA
      for (s in seq(1L, 41L, by = 5L)) {
        g <- grid[s:min(s + 4L, 41L)]
        on <- open(run(g, 0, none)$beta)
        if (any(on)) { hit <- s - 1L + which(on)[1L]; break }
      }
      if (is.na(hit) || hit == 1L) break
      high <- grid[hit - 1L]; step <- (grid[hit] / high)^(1 / 40)
    }
    lmax <- high
    lambda <- make_lambda_path_genlasso(lmax, nlambda, ratio)
  } else lambda <- sort(as.numeric(lambda), decreasing = TRUE)
  res <- run(lambda, gamma, stop_rule)
  # The MCP does not penalize large coefficients, and the loss can then fall
  # without end. A default path stops there.
  k <- length(res$kkt)
  if (auto && (end <- match(TRUE, res$unbounded, k + 1L) - 1L) > 0L && end < k) {
    message(sprintf("The path ends at lambda = %.3g after %d values: below it no finite minimizer was found, because the MCP does not penalize large coefficients.",
                    lambda[end], end))
    res[c("beta", "dual")] <- lapply(res[c("beta", "dual")], function(v) v[, seq_len(end), drop = FALSE])
    each <- setdiff(names(res), c("beta", "dual", "nulldev"))
    res[each] <- lapply(res[each], `[`, seq_len(end))
    k <- end
  }
  res$lambda <- lambda[seq_len(k)]
  res$lambda_max <- lmax
  res$certified <- res$kkt <= tol & is.finite(res$gap) & res$gap <= tol & res$reversal <= 1e-9
  res$diagnostics <- data.frame(point = seq_len(k), algorithms = "directed-newton", steps = res$steps,
                                hessians = res$hessians, general_solves = res$general)
  res
}

# The Gaussian, binomial and Poisson models. The Gaussian response and design
# are already centered, weighted and free of the offset.
.directed_fit <- function(x, y, D, id, w, dir, family, weights, offset, lambda, nlambda, ratio, gamma, tol, stop_rule) {
  code <- match(family, c("gaussian", "binomial", "poisson")) - 1L
  if (code == 0L) { weights <- rep(1, length(y)); offset <- numeric(length(y)) }
  N <- .sparse_null_basis(D)
  start <- numeric(ncol(x)); a <- 0
  Z <- as.matrix(x %*% N)
  if (code == 0L) {
    if (ncol(N) > 0L) { f <- qr(Z); b <- qr.coef(f, y); b[is.na(b)] <- 0; start <- as.numeric(N %*% b) }
    score <- as.numeric(crossprod(x, as.numeric(x %*% start) - y))
  } else {
    f <- stats::glm.fit(cbind(1, Z), y, weights = weights, offset = offset,
                        family = if (code == 1L) stats::quasibinomial() else stats::poisson(),
                        control = stats::glm.control(epsilon = 1e-11, maxit = 80L))
    b <- f$coefficients; b[is.na(b)] <- 0
    if (!f$converged || f$boundary) stop("the model without the penalized coefficients has no stable fit", call. = FALSE)
    start <- as.numeric(N %*% b[-1L])
    score <- as.numeric(crossprod(x, weights * (f$fitted.values - y)))
  }
  curvature <- if (gamma > 0 && code == 0L) .mcp_mean_curvature(x, rep(1, nrow(x)), intercept = FALSE, p = ncol(x)) else 1
  .directed_path(x, y, D, id, w, dir, code, weights, offset, integer(length(y)), methods::as(N, "CsparseMatrix"), start, score,
                 lambda, nlambda, ratio, gamma, curvature, tol, stop_rule)
}
