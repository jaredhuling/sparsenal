# Huber MCP penalties: penalty = "mcp", "genmcp", "groupmcp", "groupfusedmcp".
#
# Objective, with u = D beta partitioned into groups g (singletons for mcp and
# genmcp, D = I for mcp and groupmcp):
#   F(b0, beta) = sum_i w_i H_delta(y_i - b0 - x_i' beta) + sum_g P_g(||u_g||),
#   P_g(t) = lambda q_g t - c_g t^2 / (2 gamma)   for t < kappa_g = gamma lambda q_g / c_g,
#          = gamma (lambda q_g)^2 / (2 c_g)        for t >= kappa_g.
# The slope at zero is lambda q_g, as for the convex penalty with the same
# lambda, so one alpha grid has one meaning across convex and MCP fits. For
# mcp, c_j = sum_i w_i (x_ij - xbar_j)^2 (centered when there is an
# intercept), the Gaussian curvature of coordinate j, so the knot and gamma
# have the meaning they have for MCP on standardized columns. The slope at
# zero stays lambda on the raw coefficient, as in the convex Huber lasso, so
# the fit is not invariant to rescaling a column. For the penalties on
# D beta (genmcp, groupfusedmcp) every group has the same
# c_g = n_X = (1/p) sum_j c_j, the mean of those column curvatures. In the quadratic zone of the Huber loss
# (H_delta(r) = r^2 / 2) the loss is the weighted least-squares loss, so n_X
# is the curvature of the loss per coefficient, as for sparsenal's genmcp and
# groupfusedmcp (there without centering when there is no intercept): with an
# identity design and no intercept n_X = mean(w), the knot is gamma lambda q_g
# for unit weights. Rows in the linear zone contribute no curvature; n_X counts
# every row, as c_j does for "mcp". Before November 2026 c_g was sum_i w_i,
# which put the knot at gamma lambda q_g / n for an identity design. For
# groupmcp (D = I) c_g is the mean of c_j over the columns of group g, so
# gamma refers to standardized coefficients as for mcp, and singleton groups
# reproduce mcp; before November 2026 it was sum_i w_i.
#
# Algorithm: local linear approximation (LLA) stages. For t >= 0, P_g is
# concave, so its tangent at t0 bounds it above:
#   P_g(t) <= P_g(t0) + lambda q_g (1 - t0 / kappa_g)_+ (t - t0).
# Each stage is the convex Huber problem with group weights
# q_g (1 - t0 / kappa_g)_+ (zero, an unpenalized group, past the knot), solved
# and audited by the convex Huber solver. The surrogate lies above F and
# touches it at the current point, so an exactly solved stage does not raise F.
# The stages stop when the coefficients change by at most stage_tol
# (relative); the returned point then solves, to the audit tolerance, the
# convex problem whose weights are computed from a point within stage_tol of
# it, which is the stationarity certificate. It is not a global-optimality
# claim.
# From the fifth stage on, Newton steps on F with the zero groups held at zero
# follow each stage (R/robust-support-newton.R); they lower F, so the stages keep
# their descent property, and the certificate is unchanged.
#
# Path: the stationary point reached depends on the start. A fit at alpha
# follows the fixed grid .robust_mcp_alpha_grid() from 0.1 (or alpha, if
# larger) down to alpha, each point starting from the previous one and the top
# from zero (where the first stage is the convex fit). cv_robust follows the
# same grid in each fold, so a fit does not depend on whether it is computed
# alone or inside cross-validation. With explicit lambda the path is
# lambda * (100, 30, 10, 3, 1), the same ratios.

.robust_mcp_base <- c(mcp = "lasso", genmcp = "genlasso", groupmcp = "group",
  groupfusedmcp = "groupfused")

.robust_mcp_alpha_grid <- function() sort(c(10^-(1:8), 3 * 10^-(2:9)), decreasing = TRUE)

# Alphas of the path that ends at alpha, largest first.
.robust_mcp_path_alphas <- function(alpha) {
  g <- .robust_mcp_alpha_grid()
  c(g[g > alpha * (1 + 1e-12) & g <= max(0.1, alpha)], alpha)
}

.robust_mcp_curvature <- function(x, weights, intercept, spec, plain, structured = FALSE) {
  ng <- length(spec$group.weights)
  keep <- weights > 0; w <- weights[keep]
  X <- .robust_keep_rows(.robust_as_csc(x), keep)
  ss <- as.numeric(Matrix::crossprod(.robust_square(X), w))
  if (intercept) ss <- ss - as.numeric(Matrix::crossprod(X, w))^2 / sum(w)
  if (structured) {
    # genmcp and groupfusedmcp: one scale, the mean column curvature n_X (header).
    nx <- mean(pmax(ss, 0))
    return(rep(if (is.finite(nx) && nx > 0) nx else sum(weights), ng))
  }
  ss[!(ss > 0)] <- sum(weights)
  if (plain) return(ss)
  # groupmcp (D = I): c_g is the mean of c_j over the columns of group g, so
  # singleton groups reproduce "mcp".
  as.numeric(tapply(ss, factor(spec$id, levels = seq_len(ng)), mean))
}

.robust_mcp_value <- function(t, lambda, q, c, gamma) {
  if (!(lambda > 0)) return(numeric(length(t)))
  knot <- gamma * lambda * q / c
  ifelse(t < knot, lambda * q * t - c * t^2 / (2 * gamma), gamma * (lambda * q)^2 / (2 * c))
}

# Stage weights: the LLA slope divided by lambda.
.robust_mcp_slope <- function(t, lambda, q, c, gamma) {
  if (!(lambda > 0)) return(q)
  ifelse(q > 0, q * pmax(0, 1 - c * t / (gamma * lambda * q)), 0)
}

.robust_mcp_objective <- function(b0, beta, x, y, D, weights, lambda, delta, spec, curvature, gamma) {
  r <- y - b0 - as.numeric(x %*% beta)
  t <- .robust_group_norms(as.numeric(D %*% beta), spec$id, length(spec$group.weights))
  sum(weights * .robust_huber_loss(r, delta)) +
    sum(.robust_mcp_value(t, lambda, as.numeric(spec$group.weights), curvature, gamma))
}

# A grouped specification for every MCP penalty (singleton groups for mcp and
# genmcp), as the stage solves use group weights.
.robust_mcp_spec <- function(spec) {
  if (isTRUE(spec$grouped)) return(spec)
  m <- nrow(spec$D)
  utils::modifyList(spec, list(grouped = TRUE, id = seq_len(m), sizes = rep(1L, m),
    group.weights = rep(1, m)))
}

# Relative MCP stationarity residual at u = D beta with penalty dual z (the
# stage's, which satisfies Xbar' score = D' z): z_g must equal
# lambda w_g(t) u_g / t on a nonzero group, w_g the LLA slope at t = ||u_g||,
# and have norm at most lambda q_g on a zero group. Norms below the threshold of
# .robust_face_clean count as zero: u_g / t is only rounding there.
.robust_mcp_stationarity <- function(u, z, lambda, spec, curvature, gamma) {
  q <- as.numeric(spec$group.weights); id <- spec$id; ng <- length(q)
  t <- .robust_group_norms(u, id, ng)
  w <- .robust_mcp_slope(t, lambda, q, curvature, gamma)
  nz <- t > 1e-7 * (1 + max(t))
  dir <- ifelse(nz[id], u / ifelse(nz, t, 1)[id], 0)
  res <- .robust_group_norms(z - lambda * w[id] * dir, id, ng)
  res[!nz] <- pmax(0, .robust_group_norms(z, id, ng)[!nz] - lambda * q[!nz])
  max(res) / (1 + lambda * max(q))
}

# Exact stationary point of plain Huber MCP (D = I) on the cell of (b0, beta):
# the inlier set S = {|r_i| < delta}, the signs, and the MCP region of each
# coefficient (zero, concave 0 < |b_j| < knot_j, flat |b_j| >= knot_j) held
# fixed. On a cell the stationarity equations are linear,
#   (Xbar_S' W_S Xbar_S - diag(c_j / gamma on the concave set)) theta_F
#     = Xbar_S' W_S y_S + Xbar_O' W_O delta sgn(r_O) - lambda q_j sgn(b_j) (concave set),
# with F the intercept and the nonzero coefficients and O the other kept rows.
# Returns NULL unless the reduced matrix is positive definite and the solution
# lies in the same cell with every zero coefficient satisfying |g_j| <= lambda q_j;
# the solution is then the cell's unique stationary point, which the LLA
# stages approach while they stay in the cell.
.robust_mcp_cell_newton <- function(x, y, weights, intercept, lambda, delta, q, curvature,
                                    gamma, b0, beta) {
  X <- as.matrix(x); keep <- weights > 0
  r <- y - b0 - as.numeric(X %*% beta)
  S <- keep & abs(r) < delta; O <- keep & !S
  knot <- ifelse(q > 0, gamma * lambda * q / curvature, 0)
  zero <- beta == 0; flat <- !zero & (q == 0 | abs(beta) >= knot); conc <- !zero & !flat
  Xb <- if (intercept) cbind(1, X[, !zero, drop = FALSE]) else X[, !zero, drop = FALSE]
  off <- as.integer(intercept)
  H <- crossprod(Xb[S, , drop = FALSE], Xb[S, , drop = FALSE] * weights[S])
  idx <- off + which(conc[!zero])
  H[cbind(idx, idx)] <- H[cbind(idx, idx)] - curvature[conc] / gamma
  rhs <- as.numeric(crossprod(Xb[S, , drop = FALSE], weights[S] * y[S]) +
    crossprod(Xb[O, , drop = FALSE], weights[O] * delta * sign(r[O])))
  rhs[idx] <- rhs[idx] - lambda * q[conc] * sign(beta[conc])
  R <- tryCatch(chol(H), error = function(e) NULL)
  if (is.null(R)) return(NULL)
  sol <- backsolve(R, forwardsolve(t(R), rhs))
  nb <- numeric(length(beta)); nb[!zero] <- sol[off + seq_len(sum(!zero))]
  n0 <- if (intercept) sol[1L] else 0
  nr <- y - n0 - as.numeric(X %*% nb)
  g <- as.numeric(crossprod(X, weights * pmax(-delta, pmin(delta, nr))))
  same <- identical(keep & abs(nr) < delta, S) && all(sign(nb[!zero]) == sign(beta[!zero])) &&
    all(abs(nb[conc]) < knot[conc]) && all(abs(nb[flat]) >= knot[flat]) &&
    all(abs(g[zero]) <= lambda * q[zero])
  if (!same) return(NULL)
  list(intercept = n0, beta = nb, outlier = ifelse(keep, .robust_soft_threshold(nr, delta), 0))
}

# Direct active-set Newton for plain Huber MCP (D = I) at one lambda from
# (b0, beta). Each iteration guesses the cell from z_j = beta_j + d_j / c_j,
# d = Xbar' W psi(r) (zero when c_j |z_j| <= lambda q_j, flat when
# |z_j| >= knot_j, otherwise concave) and the inlier set from the current
# residuals, and solves the cell's linear stationarity equations (see
# .robust_mcp_cell_newton). An indefinite reduced matrix (many concave
# coordinates at once) gets a diagonal shift, which makes the step a damped
# one. A step is halved until the objective does not rise; if none is found,
# one proximal-gradient step with the MCP firm threshold (step 1/L,
# L >= ||W^{1/2} Xbar||^2), which cannot raise it, is taken instead. The
# iteration stops when an undamped full step leaves the cell unchanged and the
# stationarity residual is at most tol. The point reached is a stationary
# point, but on wide designs not in general the one the LLA stages reach from
# the same start (development check, 100 x 300: objectives -4 to +3 percent).
.robust_mcp_direct <- function(x, y, weights, intercept, lambda, delta, q, curvature, gamma,
                               b0, beta, tol, max_iter = 500L) {
  X <- as.matrix(x); keep <- weights > 0; p <- ncol(X)
  Xb <- if (intercept) cbind(1, X) else X; off <- as.integer(intercept)
  pen <- c(if (intercept) 0, lambda * q); kap <- c(if (intercept) 0, curvature / gamma)
  knot <- ifelse(pen > 0, pen / pmax(kap, .Machine$double.xmin), 0)
  value <- function(th) {
    r <- y - as.numeric(Xb %*% th); t <- abs(th)
    sum(weights * .robust_huber_loss(r, delta)) +
      sum(ifelse(pen > 0, ifelse(t < knot, pen * t - kap * t^2 / 2, pen * knot / 2), 0))
  }
  score <- function(th) as.numeric(crossprod(Xb, weights * pmax(-delta, pmin(delta,
    y - as.numeric(Xb %*% th)))))
  residual <- function(th) {
    g <- score(th); slope <- ifelse(pen > 0, pmax(0, pen - kap * abs(th)), 0)
    v <- ifelse(th != 0 | pen == 0, abs(g - sign(th) * slope), pmax(0, abs(g) - pen))
    max(v) / (1 + lambda * max(q))
  }
  # Power iteration for L (an upper estimate after the final 1.01 factor).
  v <- rep(1, ncol(Xb)) / sqrt(ncol(Xb)); L <- 0
  for (i in 1:50) {
    u <- as.numeric(crossprod(Xb, weights * as.numeric(Xb %*% v)))
    Ln <- sqrt(sum(u^2)); v <- u / Ln
    if (abs(Ln - L) <= 1e-6 * Ln) break
    L <- Ln
  }
  L <- 1.01 * max(Ln, max(colSums(weights * Xb^2)))
  cc <- c(if (intercept) 1, curvature)
  th <- c(if (intercept) b0, beta); f <- value(th); last <- NULL
  newton <- fallbacks <- 0L
  for (it in seq_len(max_iter)) {
    r <- y - as.numeric(Xb %*% th); S <- keep & abs(r) < delta; O <- keep & !S
    d <- as.numeric(crossprod(Xb, weights * pmax(-delta, pmin(delta, r))))
    z <- th + d / cc
    zero <- pen > 0 & cc * abs(z) <= pen
    flat <- !zero & (pen == 0 | abs(z) >= knot); conc <- !zero & !flat
    key <- c(S, zero, flat, sign(z[conc]))
    Fs <- !zero
    XF <- Xb[, Fs, drop = FALSE]
    H <- .robust_weighted_gram_cpp(XF, which(S), weights[S])
    ci <- which(conc[Fs]); H[cbind(ci, ci)] <- H[cbind(ci, ci)] - kap[conc]
    rhs <- as.numeric(crossprod(XF[S, , drop = FALSE], weights[S] * y[S]) +
      crossprod(XF[O, , drop = FALSE], weights[O] * delta * sign(r[O])))
    rhs[ci] <- rhs[ci] - pen[conc] * sign(z[conc])
    rho <- 0; R <- tryCatch(.robust_chol_upper_cpp(H), error = function(e) NULL)
    while (is.null(R)) {
      rho <- if (rho == 0) 1e-3 * mean(abs(diag(H))) + .Machine$double.eps else 10 * rho
      if (rho > 1e8 * (1 + mean(abs(diag(H))))) break
      R <- tryCatch(.robust_chol_upper_cpp(H + diag(rho, nrow(H))), error = function(e) NULL)
    }
    step_ok <- FALSE
    if (!is.null(R)) {
      new <- numeric(length(th))
      new[Fs] <- backsolve(R, backsolve(R, rhs + rho * th[Fs], transpose = TRUE))
      dir <- new - th; s <- 1; fn <- value(new)
      while (fn > f + 1e-12 * abs(f) && s > 1e-6) { s <- s / 2; fn <- value(th + s * dir) }
      step_ok <- fn <= f + 1e-12 * abs(f)
    }
    if (step_ok) {
      th <- th + s * dir; f <- fn; newton <- newton + 1L
      if (rho == 0 && s == 1 && identical(key, last) && residual(th) <= tol) {
        return(list(ok = TRUE, intercept = if (intercept) th[1L] else 0,
          beta = th[off + seq_len(p)], iterations = it, newton_steps = newton,
          fallback_steps = fallbacks, stationarity = residual(th)))
      }
      last <- key
    } else {
      w <- th + d / L; tt <- pen / L; sl <- 1 / (1 - kap / L); aw <- abs(w)
      th <- ifelse(pen == 0, w, ifelse(aw <= tt, 0, ifelse(aw <= knot,
        sign(w) * (aw - tt) * sl, w)))
      f <- value(th); fallbacks <- fallbacks + 1L; last <- NULL
    }
  }
  list(ok = FALSE, intercept = if (intercept) th[1L] else 0, beta = th[off + seq_len(p)],
    iterations = max_iter, newton_steps = newton, fallback_steps = fallbacks,
    stationarity = residual(th))
}

# LLA stages at one lambda from beta0 (NULL: zero).
.robust_mcp_solve <- function(x, y, D, lambda, delta, weights, intercept, solver_tol,
                              audit_tol, max_outer, max_inner, dual_maxit, projection_maxit,
                              spec, curvature, gamma, start = NULL,
                              max_stages = 200L, stage_tol = 1e-8) {
  q <- as.numeric(spec$group.weights); ng <- length(q)
  beta <- if (is.null(start)) numeric(ncol(x)) else start$beta
  objective <- function(f) .robust_mcp_objective(f$intercept, f$beta, x, y, D, weights,
    lambda, delta, spec, curvature, gamma)
  trace <- numeric(); fit <- NULL; converged <- FALSE; warm <- NULL
  stationarity <- Inf
  # Intermediate stages skip the original-Huber audit when their subsolver
  # certifies convergence (status "stage_unaudited"); once the stopping test
  # holds, the stages continue audited until it holds at an audited stage,
  # which is the point returned. The audit was 40 to 70 percent of a small
  # plain MCP fit.
  audited <- !isTRUE(getOption("sparsenal.robust_stage_audit_skip", TRUE))
  t0 <- proc.time()[3]
  # The augmented problem depends on lambda and the data only, not on the
  # stage weights, so it is built once for all stages at this lambda.
  workspace <- .robust_cv_workspace(x, y, D, delta, intercept, weights)
  # Plain MCP: once two successive stages share the inlier set, signs and MCP
  # regions, the cell's stationary point (.robust_mcp_cell_newton) replaces the
  # remaining stages; the next stage, audited, starts from it and certifies it.
  plain <- .robust_identity_D(D) && ng == ncol(x) &&
    !isFALSE(getOption("sparsenal.robust_mcp_cell_newton", TRUE))
  cell <- function(f) {
    r <- y - f$intercept - as.numeric(x %*% f$beta)
    knot <- ifelse(q > 0, gamma * lambda * q / curvature, 0)
    c(weights > 0 & abs(r) < delta, sign(f$beta), f$beta != 0 & abs(f$beta) >= knot)
  }
  previous_cell <- NULL; jumps <- 0L
  # With the Newton steps between the stages off (R/robust-support-newton.R),
  # plain MCP is solved by direct Newton first; its point starts the LLA loop,
  # whose first (audited) stage certifies it as an LLA fixed point. A failed
  # direct solve leaves the start unchanged.
  direct <- NULL
  newton <- .robust_support_newton_eligible(lambda); newton_steps <- 0L
  if (!newton && plain && isTRUE(getOption("sparsenal.robust_mcp_direct", TRUE)) &&
      8 * as.numeric(nrow(x)) * as.numeric(ncol(x) + 1) <= .robust_separable_max_bytes) {
    direct <- tryCatch(.robust_mcp_direct(x, y, weights, intercept, lambda, delta, q,
      curvature, gamma, if (is.null(start)) 0 else start$intercept, beta, tol = 0.01 * audit_tol),
      error = function(e) list(ok = FALSE, error = conditionMessage(e)))
    if (isTRUE(direct$ok)) {
      beta <- direct$beta; audited <- TRUE
      r <- y - direct$intercept - as.numeric(x %*% beta); keep0 <- weights > 0
      warm <- list(primal = c(if (intercept) direct$intercept, beta,
        .robust_soft_threshold(r[keep0], delta)))
    }
  }
  for (k in seq_len(max_stages)) {
    t <- .robust_group_norms(as.numeric(D %*% beta), spec$id, ng)
    stage_spec <- spec
    stage_spec$group.weights <- stats::setNames(.robust_mcp_slope(t, lambda, q, curvature, gamma),
      names(spec$group.weights))
    fit <- .robust_group_solve_exact(x, y, D, lambda, delta, weights, intercept, solver_tol,
      audit_tol, max_outer, max_inner, dual_maxit, projection_maxit,
      group_spec = stage_spec, start = warm, audit_stage = audited, workspace = workspace)
    unaudited <- identical(fit$status, "stage_unaudited")
    if (!unaudited && !isTRUE(fit$audit$valid)) break
    trace <- c(trace, objective(fit))
    change <- max(abs(fit$beta - beta)) / (1 + max(abs(fit$beta)))
    beta <- fit$beta
    keep <- weights > 0
    warm <- list(primal = c(fit$beta_full, fit$outlier[keep]))
    stationarity <- .robust_mcp_stationarity(as.numeric(D %*% beta),
      as.numeric(fit$audit$penalty_dual), lambda, spec, curvature, gamma)
    # As for TWIN, the stages can creep: on a 200 x 100 plain MCP fit the
    # coefficients still moved by more than stage_tol after 200 stages with
    # the residual at 1.4e-7.
    flat <- length(trace) > 1L && trace[length(trace) - 1L] - trace[length(trace)] <=
      1e-12 * (1 + abs(trace[length(trace)]))
    if (change <= stage_tol || stationarity <= 0.01 * audit_tol ||
        (flat && stationarity <= audit_tol)) {
      if (!unaudited) { converged <- TRUE; break }
      audited <- TRUE
    } else if (newton && newton_steps > 0L && flat) {
      # Once the objective no longer falls, the steps can only move groups at
      # rounding level back and forth against the stages, so they end.
      newton <- FALSE
    } else if (newton && k >= .robust_support_newton_stage) {
      step <- .robust_support_newton(x, y, D, lambda, delta, weights, intercept, spec,
        0L, curvature / gamma, c(if (intercept) fit$intercept, fit$beta))
      if (!is.null(step)) {
        beta <- step$beta; newton_steps <- newton_steps + step$steps
        warm <- list(primal = c(step$theta, step$outlier[keep]))
        audited <- audited || (!is.null(step$z) &&
          .robust_mcp_stationarity(as.numeric(D %*% beta), step$z, lambda, spec, curvature,
            gamma) <= 0.01 * audit_tol)
      }
    } else if (plain && unaudited) {
      current_cell <- cell(fit)
      if (identical(current_cell, previous_cell)) {
        jump <- .robust_mcp_cell_newton(x, y, weights, intercept, lambda, delta, q,
          curvature, gamma, fit$intercept, fit$beta)
        if (!is.null(jump)) {
          beta <- jump$beta; jumps <- jumps + 1L; audited <- TRUE
          warm <- list(primal = c(if (intercept) jump$intercept, jump$beta, jump$outlier[keep]))
        }
      }
      previous_cell <- current_cell
    }
  }
  if (is.null(fit)) stop("no MCP stage was solved", call. = FALSE)
  increase <- if (length(trace) > 1L) max(diff(trace)) else 0
  fit$status <- if (converged && isTRUE(fit$audit$valid)) "validated_numerically" else
    "numerical_failure"
  fit$nonconvex <- list(penalty = "mcp", gamma = gamma, curvature = curvature,
    objective = if (length(trace)) trace[length(trace)] else NA_real_,
    stages = length(trace), converged = converged, stage_tol = stage_tol,
    stationarity = stationarity, cell_newton_jumps = jumps, support_newton_steps = newton_steps,
    direct = if (is.null(direct)) NULL else direct[setdiff(names(direct), c("beta", "intercept"))],
    objective_trace = trace, max_objective_increase = increase,
    stage_weights = stage_spec$group.weights, seconds = unname(proc.time()[3] - t0),
    certificate = paste("convex stage at weights from a point within stage_tol",
      "passed the original-Huber audit; stationarity, not global optimality"))
  fit$solver_algorithms <- unique(c(if (isTRUE(direct$ok)) "huber_mcp_direct_newton",
    "huber_mcp_lla", fit$solver_algorithms))
  fit
}

# Path of nonconvex fits over the given lambdas (largest first), reusing and
# filling a cache environment keyed by the path labels; returns the last fit.
# solver is .robust_mcp_solve or .robust_twin_solve with its penalty arguments
# in solver_args; each point starts from the previous point's fit.
.robust_nonconvex_path <- function(x, y, D, lambdas, labels, delta, weights, intercept,
                                   controls, solver, solver_args, cache = new.env()) {
  previous <- NULL
  for (i in seq_along(lambdas)) {
    key <- labels[i]
    fit <- cache[[key]]
    if (is.null(fit)) {
      start <- if (!is.null(previous) && identical(previous$status, "validated_numerically"))
        previous else NULL
      fit <- tryCatch(do.call(solver, c(list(x, y, D, lambdas[i], delta, weights,
        intercept), controls, solver_args, list(start = start))), error = function(e) e)
      assign(key, fit, envir = cache)
    }
    if (inherits(fit, "error")) return(fit)
    previous <- fit
  }
  fit$nonconvex$path_lambda <- lambdas
  fit
}

# Stage solver and penalty arguments for a nonconvex penalty, from the base
# (convex) specification.
.robust_nonconvex_setup <- function(penalty, x, weights, intercept, group_spec, gamma, tau) {
  mspec <- .robust_mcp_spec(group_spec)
  if (penalty %in% names(.robust_mcp_base)) {
    return(list(solver = .robust_mcp_solve, args = list(spec = mspec,
      curvature = .robust_mcp_curvature(x, weights, intercept, mspec, plain = penalty == "mcp",
                                        structured = penalty %in% c("genmcp", "groupfusedmcp")),
      gamma = gamma)))
  }
  plain <- penalty %in% c("twin.a", "twin.b")
  list(solver = .robust_twin_solve, args = list(spec = mspec,
    tau = .robust_twin_tau(x, weights, intercept, mspec, plain, tau),
    variant = .robust_twin_variant(penalty)))
}

.robust_nonconvex_penalties <- function() c(names(.robust_mcp_base), names(.robust_twin_base))

.robust_nonconvex_base <- function(penalty)
  c(.robust_mcp_base, .robust_twin_base)[[penalty]]

# tau for the TWIN penalties: 0.15 by default on standardized coefficients for
# twin.a and twin.b; required (raw units of D beta) for the structured forms.
.robust_check_tau <- function(penalty, tau, allow_grid = FALSE) {
  if (!penalty %in% names(.robust_twin_base)) return(NULL)
  if (is.null(tau)) {
    if (penalty %in% c("twin.a", "twin.b")) return(0.15)
    stop("tau is required for penalty = '", penalty, "' (in the units of D %*% beta)", call. = FALSE)
  }
  if (!is.numeric(tau) || !length(tau) || anyNA(tau) || any(!is.finite(tau)) || any(tau <= 0) ||
      anyDuplicated(tau) || (!allow_grid && length(tau) != 1L))
    stop(if (allow_grid) "tau must contain distinct positive finite values" else
      "tau must be one positive finite value", call. = FALSE)
  as.numeric(tau)
}
