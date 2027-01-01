# Dense canonical GLMs with grouped contrasts.
# Raw coefficient scale, unpenalized intercept and summed loss. Positive
# group weights make null(D) the entire unpenalized coefficient space.
.groupfused_glm <- function(x, y, D, id, family, lambda = NULL, nlambda = 20L,
                            ratio = .05, w = NULL, weights = rep(1, length(y)),
                            offset = rep(0, length(y)), tol = 1e-6, max_irls = 30L,
                            max_outer = 500L, max_inner = 500L, selection = TRUE) {
  if (!is.null(lambda) && (!length(lambda) || any(!is.finite(lambda) | lambda <= 0)))
    stop("Group-fused GLMs require finite, positive lambda values.")
  stopifnot(is.matrix(x), is.numeric(x), nrow(x) == length(y), ncol(x) == ncol(D),
            length(id) == nrow(D), !anyNA(id), length(weights) == length(y),
            length(offset) == length(y), all(is.finite(c(x, y, weights, offset))),
            all(weights >= 0), any(weights > 0), family %in% c("binomial", "poisson"), max_irls >= 1,
            length(tol) == 1, length(family) == 1,
            length(max_irls) == 1, is.finite(max_irls), is.finite(tol), tol > 0)
  bin <- family == "binomial"
  stopifnot(if (bin) all(y %in% 0:1) else all(y >= 0))
  spec <- glm_family_spec(family)
  D <- .as_dgC_matrix(D)
  id <- as.integer(factor(id))
  if (is.null(w)) w <- sqrt(tabulate(id))
  stopifnot(length(w) == max(id), all(is.finite(w)), all(w >= 0))
  if (!any(w > 0)) stop("Group fusion requires at least one positive group weight.", call. = FALSE)
  if (any(weights == 0) || any(w == 0)) {
    # The loss is a sum with the supplied weights. Removing zero terms
    # changes neither its scale nor lambda. Only positive groups restrict
    # the null space used to compute the first point on the path.
    obs <- weights > 0
    rows <- w[id] > 0
    fit <- .groupfused_glm(x[obs, , drop = FALSE], y[obs], D[rows, , drop = FALSE],
                           id[rows], family, lambda, nlambda, ratio, w[w > 0],
                           weights[obs], offset[obs], tol, max_irls, max_outer, max_inner, selection)
    if (!all(rows)) {
      dual <- matrix(0, nrow(D), length(fit$lambda))
      dual[rows, ] <- fit$dual
      fit$dual <- dual
    }
    return(fit)
  }
  grp <- list(id = id, w = w)
  st <- list(grp = grp)
  base <- .groupfused_glm_head(x, y, D, id, w, weights, offset, family, lambda, nlambda, ratio)
  a <- base$a; b <- base$b; N <- base$N; scale <- base$scale; lambda <- base$lambda
  predict0 <- function(a, b) as.numeric(a + x %*% b) + offset
  score <- function(eta) weights * (spec$family$linkinv(eta) - y)
  grad <- function(e) as.numeric(crossprod(x, e))
  stopifnot(length(lambda) > 0, all(is.finite(lambda)), all(lambda > 0))
  lambda <- sort(lambda, decreasing = TRUE)
  if (selection && max_irls == 30L && max_outer == 500L && max_inner == 500L) {
    fit <- .group_selection_path(x, y, D, id - 1L, w, lambda, tol, spec, weights, offset, base)
    if (length(fit)) return(fit)
  }
  rank_def <- nrow(D) > ncol(D) - ncol(N)
  loss <- function(eta) {
    if (!all(is.finite(eta))) return(Inf)
    if (bin) sum(weights * (pmax(eta, 0) - y*eta + log1p(exp(-abs(eta)))))
    else sum(weights * (exp(eta) - y*eta))
  }
  nl <- length(lambda)
  beta <- matrix(0, ncol(x), nl)
  dual <- matrix(0, nrow(D), nl)
  a0 <- kkt <- objective <- numeric(nl)
  steps <- partitions <- faces <- integer(nl)
  # A working regression has just one lambda. Carry the decision to
  # abandon a cyclic partition across subsequent quadratic solves.
  try_partition <- TRUE
  previous <- NULL
  reused <- integer(nl)
  # Overlapping groups of coefficients: the compiled solver for the whole path.
  col <- .selection_columns(D)
  overlap_path <- function(grid, target = tol)
    overlap_glm_path_cpp(x, as.double(y), as.double(weights), as.double(offset), bin, seq_len(ncol(x)) - 1L,
                         col - 1L, .selection_entries(D), id - 1L, as.double(w), grid, base$a, target)
  whole <- if (!is.null(col) && max_outer == 500L && max_inner == 500L)
    overlap_path(lambda)
  else if (max_outer == 500L && max_inner == 500L && max_irls == 30L && ncol(x) <= 3000L &&
           !nzchar(Sys.getenv("SSNAL_NO_GF_FACE")) && !nzchar(Sys.getenv("SSNAL_NO_GF_GLM_NEWTON")))
    .groupfused_glm_newton(x, y, D, id, w, weights, offset, bin, lambda, base, tol)
  if (length(whole) && whole$solved == nl) {
    # The structured Newton path already checks the full score and a
    # dual bound on the profiled likelihood. A completed path needs
    # only one valid bound per point. The overlap solver returns only
    # KKT residuals and always requires the independent calculation.
    if (is.null(col) && length(whole$gap) == nl &&
        all(is.finite(whole$gap) & whole$gap >= 0 & whole$gap <= tol) &&
        all(is.finite(whole$kkt) & whole$kkt <= tol) &&
        !nzchar(Sys.getenv("SSNAL_NO_GF_GLM_GAP_REUSE")))
      return(.groupfused_glm_result(whole, whole$gap, lambda, tol, seq_len(nl), overlap_path,
                                    FALSE, x, y, D, spec, weights, offset, grp))
    g <- .genlasso_glm_gap(x, y, D, 0, lambda, whole$beta, whole$a0, whole$dual, spec, weights,
                           offset, tol = tol, kkt = whole$kkt, grp = grp)
    # Both bounds hold for the same objective, so the smaller one is reported.
    if (length(whole$gap) == nl) g$gap <- pmin(g$gap, whole$gap)
    return(.groupfused_glm_result(whole, g$gap, lambda, tol, seq_len(nl), overlap_path,
                                  !is.null(col), x, y, D, spec, weights, offset, grp))
  }
  eligible <- max_outer == 500L && max_inner == 500L && ncol(x) <= 3000L &&
    !nzchar(Sys.getenv("SSNAL_NO_GF_REUSE"))
  # Points that solver finished; the loop below continues from the last one.
  done <- seq_len(if (length(whole)) whole$solved else 0L)
  if (length(done)) {
    beta[, done] <- whole$beta[, done]
    dual[, done] <- whole$dual[, done]
    a0[done] <- whole$a0[done]
    kkt[done] <- whole$kkt[done]
    objective[done] <- whole$objective[done]
    steps[done] <- whole$steps[done]
    a <- a0[length(done)]
    b <- beta[, length(done)]
  }
  for (j in setdiff(seq_len(nl), done)) {
    l <- lambda[j]
    penalty <- function(b) .gl_pen2(st, as.numeric(D %*% b), l)
    for (it in seq_len(max_irls)) {
      # Profile the intercept in the quadratic approximation. Multiplying
      # the working response by sqrt(W) first avoids division by W.
      eta <- predict0(a, b)
      mu <- spec$family$linkinv(eta)
      W <- weights * pmax(if (bin) mu * (1-mu) else mu, 1e-10)
      sw <- sqrt(W)
      mx <- as.numeric(crossprod(x, W)) / sum(W)
      e <- weights * (mu - y)
      target <- sw * (eta - offset) - e / sw
      my <- sum(sw * target) / sum(W)
      Xw <- sw * sweep(x, 2L, mx, "-")
      # Tighten the quadratic solves when the score has yet to converge.
      inner_tol <- min(if (it > 3L) 1e-12 else 1e-9, tol * .001)
      # Rebuild the weighted system. A previous solution supplies only
      # a candidate partition and starting values for the new problem.
      yw <- target - sw * my
      inner <- if (!is.null(previous)) .gf_reweight_cpp(Xw, yw, D, id-1L, w, l,
        inner_tol, previous$beta[, 1L], previous$dual[, 1L], try_partition)
      if (!is.null(inner)) reused[j] <- reused[j] + 1L
      if (is.null(inner)) inner <- ssnal_groupfused_path_cpp(Xw, yw, D, id-1L, w, l,
        1, inner_tol, max_outer, max_inner, return_dual = TRUE,
        rank_deficient = rank_def, allow_nested = try_partition)
      reduced <- inner$diagnostics$algorithms == "groupfused-partition"
      previous <- if (eligible && isTRUE(inner$kkt <= inner_tol)) inner
      if (rank_def && !reduced && inner$diagnostics$algorithms != "groupfused-face") try_partition <- FALSE
      partitions[j] <- partitions[j] + as.integer(reduced)
      face <- inner$diagnostics$algorithms == "groupfused-face"
      faces[j] <- faces[j] + as.integer(face)
      db <- inner$beta[, 1L] - b
      da <- my - sum(mx * inner$beta[, 1L]) - a
      old <- loss(eta) + penalty(b)
      slope <- sum(e * (da + x %*% db)) + penalty(b + db) - penalty(b)
      step <- 1
      repeat {
        bn <- b + step * db
        an <- a + step * da
        next_eta <- predict0(an, bn)
        val <- loss(next_eta) + penalty(bn)
        if (is.finite(val) && val <= old + 1e-4 * step * min(0, slope) +
            1e-13 * (1 + abs(old))) break
        step <- step / 2
        if (step < 2^-30) break
      }
      if (step >= 2^-30) {
        a <- an
        b <- bn
      }
      # The dual of the working problem is a candidate for the current
      # likelihood even if the primal step was shortened. A short step
      # need not imply a small multiplier.
      z <- inner$dual[, 1L]
      # Check the score of the original likelihood, including the
      # intercept. z = Proj(z + Db) tests the block subgradient equation.
      e <- score(predict0(a, b))
      Db <- as.numeric(D %*% b)
      r <- grad(e) + as.numeric(Matrix::crossprod(D, z))
      kkt[j] <- max(abs(sum(e)), max(abs(r)) / scale,
                    max(abs(z - .gl_proj2(st, z + Db, l))),
                    max(abs(z - .gl_proj2(st, z, l))))
      if (kkt[j] <= tol * .05 || step < 2^-30) break
    }
    steps[j] <- it
    beta[, j] <- b
    a0[j] <- a
    dual[, j] <- z
    objective[j] <- loss(predict0(a, b)) + penalty(b)
  }
  g <- .genlasso_glm_gap(x, y, D, 0, lambda, beta, a0, dual, spec, weights,
                         offset, tol = tol, kkt = kkt, grp = grp)
  trace <- data.frame(point = seq_len(nl), algorithms = ifelse(faces == steps, "irls+groupfused-face",
    ifelse(partitions > 0, "irls+groupfused-partition", "irls+groupfused")), glm_outer = steps,
    groupfused_reused = reused, groupfused_reduced = partitions)
  trace$algorithms[done] <- "active-newton"
  res <- list(beta = beta, a0 = a0, dual = dual, kkt = kkt, objective = objective, steps = steps)
  .groupfused_glm_result(res, g$gap, lambda, tol, done, overlap_path, !is.null(col),
                         x, y, D, spec, weights, offset, grp, trace, partitions, reused, max_irls)
}

# The overlap Newton path stops on the score and the block subgradient
# equations. With ill-conditioned trend bases this can leave a large gap.
# A cold start can reach the same stopping condition. If the gap still
# fails, tighten the internal solve as for Gaussian group fusion. A first
# or single point already started cold. Keep the original tolerance for
# both certificate checks and leave the IRLS continuation alone.
.groupfused_glm_result <- function(res, gap, lambda, tol, done, restart, overlap,
                                   x, y, D, spec, weights, offset, grp,
                                   trace = NULL, partitions = integer(length(lambda)),
                                   reused = integer(length(lambda)), max_irls = 30L) {
  nl <- length(lambda)
  if (is.null(trace))
    trace <- data.frame(point = seq_len(nl), algorithms = "active-newton", glm_outer = res$steps,
                        groupfused_reused = 0L, groupfused_reduced = 0L)
  if (overlap && length(done)) {
    bad <- done[!is.finite(gap[done]) | gap[done] > tol]
    for (j in bad) for (target in c(if (j > 1L) tol, tol / 100)) {
      cold <- tryCatch(restart(lambda[j], target), error = function(e) NULL)
      trace$algorithms[j] <- "active-newton+retry"
      if (!isTRUE(cold$solved == 1L)) next
      res$steps[j] <- res$steps[j] + cold$steps
      trace$glm_outer[j] <- res$steps[j]
      old <- res$objective[j]
      if (!is.finite(cold$kkt) || cold$kkt > tol ||
          !all(is.finite(c(cold$beta, cold$a0, cold$dual, cold$objective, old))) ||
          cold$objective > old + 64 * .Machine$double.eps * max(1, abs(old))) next
      g <- tryCatch(.genlasso_glm_gap(x, y, D, 0, lambda[j], cold$beta, cold$a0, cold$dual,
                             spec, weights, offset, tol = tol, kkt = cold$kkt, grp = grp)$gap,
                    error = function(e) NULL)
      if (length(g) != 1L || !is.finite(g) || g > tol) next
      res$beta[, j] <- cold$beta[, 1L]
      res$dual[, j] <- cold$dual[, 1L]
      res$a0[j] <- cold$a0
      res$objective[j] <- cold$objective
      res$kkt[j] <- cold$kkt
      gap[j] <- g
      break
    }
  }
  ok <- is.finite(res$kkt) & res$kkt <= tol
  list(beta = res$beta, a0 = res$a0, lambda = lambda, dual = res$dual, kkt = res$kkt,
       diagnostics = trace, solver_converged = ok,
       solver_termination_reason = ifelse(!ok & res$steps >= max_irls, "iteration_limit", NA_character_),
       objective = res$objective, gap = gap, steps = res$steps, partitions = partitions, reused = reused,
       certified = ok & is.finite(gap) & gap <= tol)
}

# The fit with D beta = 0, from which the path starts: an intercept `a`,
# coefficients `b`, a basis N of null(D), the scale of the score and, unless
# lambda is given, the penalty values.
.groupfused_glm_head <- function(x, y, D, id, w, weights, offset, family, lambda, nlambda, ratio) {
  bin <- family == "binomial"
  spec <- glm_family_spec(family)
  N <- .sparse_null_basis(D)
  if (is.null(N)) stop("Cannot compute the unpenalized subspace.")
  design <- cbind(1, as.matrix(x %*% N))
  base <- stats::glm.fit(design, y, weights = weights,
                         offset = offset, family = if (bin) stats::quasibinomial() else spec$family,
                         control = stats::glm.control(epsilon = 1e-11, maxit = 80L))
  if (!base$converged || base$boundary) stop("The constrained GLM has no stable fit.")
  u <- base$coefficients
  u[is.na(u)] <- 0
  # An unpenalized separating direction makes the likelihood infimum
  # unattainable for every lambda. Check the direction without the offset.
  if (bin) {
    margin <- (2*y - 1) * as.numeric(design %*% u)
    if (all(margin > 0))
      stop("The unpenalized directions separate the two classes. No finite group-fused GLM fit exists.")
  }
  b <- as.numeric(N %*% u[-1])
  a <- u[1L]
  mu <- spec$family$linkinv(as.numeric(a + x %*% b) + offset)
  initial <- as.numeric(crossprod(x, weights * (mu - y)))
  scale <- 1 + max(abs(initial))
  if (is.null(lambda)) {
    # This score is orthogonal to N. The identity-design calculation
    # removes its rounding residual along N before finding the dual.
    head <- lambda_max_groupfused(NULL, -initial, D, id-1L, w)
    if (!is.finite(head) || head <= 0)
      stop("The constrained GLM has no positive path head. Supply positive lambda values.")
    lambda <- make_lambda_path_genlasso(head, nlambda, ratio)
  }
  list(a = a, b = b, N = N, scale = scale, lambda = lambda)
}

# The path by the Newton steps of src/structured_paths.cpp, which also fit the
# MCP below. `solved` counts the leading points that pass both certificates.
.groupfused_glm_newton <- function(x, y, D, id, w, weights, offset, binomial, lambda, head, tol) {
  res <- glm_structured_path_cpp(x, as.double(y), as.double(weights), as.double(offset), binomial, D,
                                 methods::as(head$N, "CsparseMatrix"), id - 1L, as.double(w), 0, 0, lambda, head$b,
                                 tol, 200L, c(.Machine$integer.max, .Machine$integer.max, 0, 2))
  # Its loss is half the deviance, less by a constant than the loss used here.
  if (!binomial) res$objective <- res$objective + sum(weights * ifelse(y > 0, y - y * log(y), 0))
  passed <- res$kkt <= tol & is.finite(res$gap) & res$gap <= tol
  res$solved <- sum(cumprod(passed))
  res
}

# Group MCP of D beta for the same models: Newton steps on the loss with the
# intercept minimized out (src/structured_paths.cpp). `stop_rule`: dfmax, pmax,
# fdev, devmax.
.groupfused_mcp_glm <- function(x, y, D, id, family, gamma, lambda, nlambda, ratio, w, weights, offset, tol,
                                stop_rule, max_steps = 200L) {
  if (any(weights <= 0)) stop("Group fused MCP for a GLM requires positive observation weights.", call. = FALSE)
  if (any(w <= 0)) stop("Group fused MCP for a GLM requires positive group weights.", call. = FALSE)
  if (family == "binomial" && !all(y %in% 0:1))
    stop("Group fused MCP for a binomial model requires a response of zeros and ones.", call. = FALSE)
  h <- .groupfused_glm_head(x, y, D, id, w, weights, offset, family, lambda, nlambda, ratio)
  lambda <- sort(as.numeric(h$lambda), decreasing = TRUE)
  res <- glm_structured_path_cpp(x, as.double(y), as.double(weights), as.double(offset), family == "binomial", D,
                                 methods::as(h$N, "CsparseMatrix"), id - 1L, as.double(w), 0, gamma, lambda, h$b, tol,
                                 max_steps, as.double(stop_rule))
  res$lambda <- lambda[seq_along(res$kkt)]
  res$certified <- res$kkt <= tol & is.finite(res$gap) & res$gap <= tol
  res$diagnostics <- data.frame(point = seq_along(res$kkt), algorithms = "structured-newton", steps = res$steps,
                                hessians = res$hessians, general_solves = res$general)
  res
}

# Group fused MCP for the Gaussian model with a dense design, by Newton steps
# on the objective (cox_structured.h). Returns an empty list for the problems left to
# groupfused_mcp_path_cpp: groups without a penalty, a null space of D that x
# does not identify, and paths with an uncertified point.
.groupfused_mcp_gauss <- function(x, y, D, id, gamma, lambda, w, curvature, tol, stop_rule, max_steps = 200L) {
  if (any(w <= 0) || !(curvature > 0)) return(list())
  N <- .sparse_null_basis(D)
  start <- numeric(ncol(x))
  if (ncol(N) > 0L) {
    XN <- qr(as.matrix(x %*% N))
    if (XN$rank < ncol(N)) return(list())
    start <- as.numeric(N %*% qr.coef(XN, y))
  }
  res <- gaussian_structured_path_cpp(x, as.double(y), rep(1, length(y)), D, methods::as(N, "CsparseMatrix"),
                                      id, as.double(w), 0, gamma, curvature, lambda, start, tol, max_steps,
                                      as.double(stop_rule))
  if (!all(is.finite(res$kkt) & res$kkt <= tol)) return(list())
  k <- length(res$kkt)
  res$nfit <- k
  res$lla_stages <- res$steps
  res$cold_restarts <- integer(k)
  res$diagnostics <- data.frame(point = seq_len(k), algorithms = "structured-newton", steps = res$steps,
                                hessians = res$hessians, general_solves = res$general)
  res
}
