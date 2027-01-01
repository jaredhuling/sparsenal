# Gaussian paths use the scaled response. GLM paths use the deviance
# and the family-specific gradient. Each fit can use a latent column map.

.fit_sgl_gaussian <- function(x, y, gid, gw, alpha, lambda, nlambda,
                              lambda_min_ratio, standardize, sigma_max,
                              tol, sieve_auto, sieve, warm_beta,
                              colmap = NULL, lmax, control = list(), rw = NULL) {
  n <- nrow(x); p <- ncol(x)
  if (is.null(lambda_min_ratio)) lambda_min_ratio <- if (n < p) 1e-2 else 1e-4
  if (is.null(sigma_max)) sigma_max <- if (p > n) 1e3 else 1e6

  sparse <- methods::is(x, "sparseMatrix")
  s <- .gaussian_standardize(x, y, standardize, rw, sparse, design = TRUE)
  A <- if (sparse) x else s$A; b <- s$yc / sqrt(n)
  s$A <- NULL

  if (is.null(lambda)) {
    # lmax may be a function of the engine design (A, b), evaluated only
    # when the default grid is needed.
    if (is.function(lmax)) lmax <- lmax(A, b)
    lambda <- make_lambda_path(.sgl_path_start(lmax), lambda_min_ratio, nlambda)
  } else {
    lambda <- sort(as.numeric(lambda), decreasing = TRUE)
  }
  nl <- length(lambda)

  # Adaptive Sieving routing (atom = group / latent group for overlap):
  # "auto" -> AS when p > 2n (using the relevant design's dimensions); an
  # explicit sieve = TRUE/FALSE overrides. The cpp `as_n` for the routing is the
  # number of grouping atoms: non-overlap p (= ncol of the standardized design),
  # overlap m$P (= number of latent columns, == nrow of the gid-indexed design).
  as_p <- length(gid)                  # #atoms == length(group_id) == p or P
  use_as <- if (sieve_auto) (as_p > 2 * n) else isTRUE(sieve)
  # warm_beta (original-space) -> engine space via beta_std = beta * scale (same
  # convention as the Gaussian lasso). Overlap callers pass warm_beta = NULL.
  # Group lasso (alpha = 0) on a dense design: exact
  # block coordinate descent with strong-rule screening, certified by the
  # engine's KKT measure and finished by SSNAL where needed
  # (gaussian_group_bcd.h). SSNAL_SGL_BCD=0 keeps the SSNAL / sieve routes.
  # The latent (overlapping) group lasso takes the same route on the implicit
  # expanded design: the engine reads physical columns through colmap and keeps
  # the physical Gram, A'b and residual, so the latent design is never formed.
  # SSNAL_LATENT_BCD=0 keeps the latent fits on SSNAL / sieve (A/B only).
  # The implicit latent gap requires positive weights. An unpenalized
  # latent group stays on SSNAL with the free-space projection.
  latent_bcd <- !is.null(colmap) && all(gw > 0) &&
    !identical(Sys.getenv("SSNAL_LATENT_BCD"), "0")
  # One column of warm_beta continues an earlier path from its last point.
  start <- .path_start(warm_beta, nl, s, a0 = FALSE)
  use_bcd <- alpha == 0 && !sparse && (is.null(colmap) || latent_bcd) &&
    (is.null(warm_beta) || !is.null(start)) &&
    (is.null(colmap) || !is.unsorted(gid)) && !identical(Sys.getenv("SSNAL_SGL_BCD"), "0")
  block_path <- function(grid, initial, target) {
    # The engine needs the columns of a group to be adjacent, so they are
    # permuted when they are not (interleaved groups, or labels such as "g2"
    # and "g10" that sort in another order than the columns).
    ord <- if (is.null(colmap) && is.unsorted(gid)) order(gid)
    res <- if (is.null(colmap))
      .design_solver_call(sgl_bcd_path_cpp, control, if (is.null(ord)) A else A[, ord, drop = FALSE],
                          s, b, grid, group_id = if (is.null(ord)) gid else gid[ord],
                          weights = gw, tol = target, max_outer = 200L, max_inner = 100L,
                          sigma_max = sigma_max,
                          x_init = if (is.null(ord)) initial else initial[ord]) else
      .design_solver_call(sgl_bcd_path_cpp, control, A, s, b, grid, group_id = gid,
                          weights = gw, tol = target, max_outer = 200L, max_inner = 100L,
                          sigma_max = sigma_max, colmap_r = colmap)
    if (!is.null(ord)) {
      back <- order(ord)
      res$beta <- as.matrix(res$beta)[back, , drop = FALSE]
      if (!is.null(res$gram)) { res$gram <- res$gram[back, back, drop = FALSE]; res$Atb <- res$Atb[back] }
    }
    res
  }

  # The Newton solver of glm_group_newton.h, when it solves every point. For the
  # group lasso on a small design with clearly more rows than columns, block
  # coordinate descent on the Gram matrix is faster.
  res <- NULL
  if (!sparse && (alpha > 0 || !.gram_descent(n, p)) && alpha < 1 && (is.null(warm_beta) || !is.null(start)) && sieve_auto) {
    gram_tail <- if (use_bcd && is.null(colmap)) .group_gram_tail(n, p, lambda) else 0L
    if (gram_tail > 0L) {
      # Block descent divides the largest proximal residual by
      # 1 + max(abs(beta)) + max(abs(A'b)). Newton omits the last term
      # and uses the Euclidean norm on each zero group. A standardized
      # column has norm at most one, so max(abs(A'b)) <= norm(b).
      # Tighten the internal target to cover both differences. Stay
      # with Newton if this would require near machine precision.
      score <- if (standardize) sqrt(sum(b^2)) else max(abs(crossprod(A, b)))
      target <- tol / ((1 + score) * sqrt(max(tabulate(gid + 1L))))
      if (!is.finite(target) || target < 1e-12) gram_tail <- 0L
    }
    newton_path <- function(tail) {
      .solver_call(group_newton_path_cpp, control, A = A, y = as.double(b),
                   weights = rep(as.double(n), n), offset = numeric(n), code = 0L,
                   lambda = lambda, group_id = gid, weights_grp = as.double(gw),
                   alpha = alpha, a0_init = 0, tol = tol, intercept = FALSE,
                   colmap_r = colmap, x_init = start$beta, gram_tail = tail)
    }
    res <- newton_path(gram_tail)
    if (isTRUE(res$continue_gram)) {
      k <- res$solved
      take <- seq.int(k + 1L, nl)
      rest <- block_path(lambda[take], res$beta[, k], target)
      # Nearly proportional columns in different groups can change
      # which group is selected even when the objectives agree. Keep
      # the Newton path in this case or if the tighter target was missed.
      if (isTRUE(rest$cross_group_alias) || !all(is.finite(rest$kkt) & rest$kkt <= target))
        res <- newton_path(0L)
    }
    if (isTRUE(res$continue_gram)) {
      res$beta[, take] <- rest$beta
      res$iter[take] <- rest$iter
      res$kkt[take] <- rest$kkt
      res$diagnostics[take, ] <- rest$diagnostics
      res$diagnostics$point <- seq_len(nl)
      if (!is.null(res$engine_gap)) {
        # Keep the certificates of the completed points. Missing gaps
        # are evaluated from the cross products or the design.
        res$engine_gap[take] <- res$engine_rss[take] <- NA_real_
      }
      res$gram <- rest$gram
      res$Atb <- rest$Atb
      res$bb <- rest$bb
      # Keep the first call as the entry point and report controls used
      # by the continuation as well. The public tolerance is unchanged.
      for (key in c("solver_controls", "solver_control_usage")) {
        both <- attr(rest, key)
        first <- attr(res, key)
        both[names(first)] <- first
        attr(res, key) <- both
      }
      res$continue_gram <- NULL
      res$solved <- nl
    }
    if (!length(res) || res$solved < nl) res <- NULL
  }
  if (!is.null(res)) {
    res$a0 <- NULL
  } else if (use_bcd) {
    res <- block_path(lambda, start$beta, tol)
  } else if (use_as) {
    wb <- if (!is.null(warm_beta)) as.matrix(warm_beta) * s$scale else NULL
    res <- .design_solver_call(ssnal_sgl_sieve_path_cpp, control, A, s, b, lambda, group_id = gid, weights = gw,
                                    alpha = alpha, sigma0 = 1, tol = tol,
                                    max_outer = 200L, max_inner = 100L,
                                    sigma_max = sigma_max, warm_beta = wb,
                                    colmap_r = colmap)
    # AS now reports the TRUE full-problem relative-KKT per lambda.
  } else {
    res <- .design_solver_call(ssnal_sgl_path_cpp, control, A, s, b, lambda, group_id = gid, weights = gw,
                              alpha = alpha, sigma0 = 1, tol = tol,
                              max_outer = 200L, max_inner = 100L,
                              sigma_max = sigma_max, colmap_r = colmap)
  }
  list(res = res, s = s, lambda = lambda, A = A)
}

# Designs for which block coordinate descent on the Gram matrix is faster than
# Newton steps on the nonzero groups: forming the matrix takes n p^2 products.
.gram_descent <- function(n, p) p <= 0.7 * n && as.double(n) * p^2 <= 5e8

# On a long Gaussian path with many observations, forming the Gram matrix
# can pay for itself once enough groups have entered. The Newton solver
# decides using the actual number of active columns. Keep at least this
# many points for block descent, or stay with Newton to the end.
.group_gram_tail <- function(n, p, lambda) {
  nl <- length(lambda)
  if (n < 4 * p || p > 1600 || as.double(n) * p > 3e7 || nl < 30L ||
      lambda[nl] <= 0 || lambda[nl] > 0.025 * lambda[1] ||
      identical(Sys.getenv("SPARSENAL_GROUP_GRAM"), "0")) return(0L)
  max(8L, as.integer(ceiling(p / 100)))
}

# Group MCP path of a GLM by the active-set Newton solver (glm_group_newton.h),
# in the form glm_group_mcp_path_cpp returns, or NULL when a point is not solved.
.group_mcp_newton <- function(control, A, y, weights, offset, code, lambda, gid, gw, gamma, a0, tol, path_stop,
                              intercept = TRUE) {
  res <- .solver_call(group_newton_path_cpp, control, A = A, y = as.double(y), weights = as.double(weights),
    offset = as.double(offset), code = code, lambda = lambda, group_id = gid, weights_grp = as.double(gw), alpha = 0,
    a0_init = a0, tol = tol, intercept = intercept, gamma = gamma, path_stop = path_stop)
  if (!length(res) || (res$solved < length(lambda) && !res$stopped)) return(NULL)
  k <- seq_len(res$solved)
  list(beta = res$beta[, k, drop = FALSE], a0 = res$a0[k], kkt = res$kkt[k], dev = res$dev[k], iter = res$iter[k],
       nfit = res$solved, diagnostics = res$diagnostics[k, , drop = FALSE])
}

# The first k points of one path followed by a path fitted from there.
.sgl_join_paths <- function(head, rest, k) {
  at <- seq_len(k)
  diagnostics <- head$diagnostics
  if (is.data.frame(diagnostics)) diagnostics[-at, ] <- rest$diagnostics
  list(beta = cbind(head$beta[, at, drop = FALSE], rest$beta), a0 = c(head$a0[at], rest$a0),
       iter = c(head$iter[at], rest$iter), kkt = c(head$kkt[at], rest$kkt), diagnostics = diagnostics)
}

.fit_sgl_glm <- function(x, y, spec, weights, offset, gid, gw, alpha, lambda,
                         nlambda, lambda_min_ratio, tol, sieve_auto, sieve,
                         warm_beta, colmap = NULL, lmax, sgl_inner_code = 1L,
                         standardize = TRUE, control = list()) {
  n <- nrow(x); p <- ncol(x)
  if (is.null(lambda_min_ratio)) lambda_min_ratio <- if (n < p) 1e-2 else 1e-4

  sparse <- methods::is(x, "sparseMatrix")
  s <- if (sparse) .sparse_standardize_inputs(x, y, standardize, weights) else
    standardize_inputs(x, y, standardize, weights)
  A <- if (sparse) x else s$Xs                            # standardized design; NO /sqrt(n)

  if (is.null(lambda)) {
    lambda <- make_lambda_path(.sgl_path_start(lmax), lambda_min_ratio, nlambda)
  } else {
    lambda <- sort(as.numeric(lambda), decreasing = TRUE)
  }
  nl <- length(lambda)
  # Start the solver at a valid intercept for the given weights
  # and offset. When a group has weight zero, the automatic grid
  # conditions on its predictors and the solver also fits their slopes.
  a0_init <- .glm_null_intercept(y, spec, weights, offset)
  # One column of warm_beta continues an earlier path from its last point.
  start <- .path_start(warm_beta, nl, s)
  if (!is.null(start$a0)) a0_init <- start$a0

  # Dense designs with a logistic model, or a Poisson or Gamma model with the
  # log link: Newton steps on the nonzero groups (glm_group_newton.h). The
  # routes below continue from the first point it does not solve.
  if (!sparse && spec$code %in% c(3L, 7L, 10L) && (is.null(warm_beta) || !is.null(start)) &&
      sieve_auto && sgl_inner_code == 1L) {
    head <- .solver_call(group_newton_path_cpp, control, A = A, y = as.double(y), weights = as.double(weights),
      offset = as.double(offset), code = spec$code, lambda = lambda, group_id = gid, weights_grp = as.double(gw), alpha = alpha,
      a0_init = a0_init, tol = tol, colmap_r = colmap, x_init = start$beta)
    k <- if (length(head)) head$solved else 0L
    if (length(head) && k == nl)
      return(list(res = head[c("beta", "a0", "iter", "kkt", "diagnostics")], s = s, lambda = lambda))
    if (k > 0L) {
      rest <- .solver_call(glm_sgl_path_cpp, control, A, y, weights, offset, code = spec$code, theta = spec$theta,
        var_power = spec$var_power, lambda = lambda[-seq_len(k)], group_id = gid, weights_grp = gw, alpha = alpha,
        sigma0 = 1, tol = tol, max_irls = 200L, max_outer = 200L, max_inner = 100L, colmap_r = colmap,
        sgl_inner = sgl_inner_code, a0_init = head$a0[k], x_init = head$beta[, k])
      return(list(res = .sgl_join_paths(head, rest, k), s = s, lambda = lambda))
    }
  }

  # Adaptive Sieving routing (atom = group / latent group for overlap):
  # "auto" -> AS when #atoms > 2n; explicit sieve overrides.
  as_p <- length(gid)                  # #atoms == p (non-overlap) or P (overlap)
  use_as <- if (sieve_auto) (as_p > 2 * n) else isTRUE(sieve)
  # warm_beta is in standardized-design coords (row j scaled by scale[j]).
  # Overlap callers pass warm_beta = NULL.
  if (use_as) {
    wb <- if (!is.null(warm_beta)) as.matrix(warm_beta) * s$scale else NULL
    res <- .design_solver_call(glm_sgl_sieve_path_cpp, control, A, s, y, weights, offset, code = spec$code,
                          theta = spec$theta, var_power = spec$var_power,
                          lambda = lambda, group_id = gid, weights_grp = gw,
                          alpha = alpha, sigma0 = 1, tol = tol,
                          max_irls = 200L, max_outer = 200L, max_inner = 100L,
                          warm_beta = wb, colmap_r = colmap,
                          sgl_inner = sgl_inner_code, a0_init = a0_init)
    # AS now reports the TRUE full-problem relative-KKT per lambda.
  } else {
    res <- .design_solver_call(glm_sgl_path_cpp, control, A, s, y, weights, offset, code = spec$code,
                          theta = spec$theta, var_power = spec$var_power,
                          lambda = lambda, group_id = gid, weights_grp = gw,
                          alpha = alpha, sigma0 = 1, tol = tol,
                          max_irls = 200L, max_outer = 200L, max_inner = 100L,
                          colmap_r = colmap, sgl_inner = sgl_inner_code,
                          a0_init = a0_init, x_init = start$beta)
  }
  list(res = res, s = s, lambda = lambda)
}
