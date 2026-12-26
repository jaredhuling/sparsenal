# Huber TWIN penalties: "twin.a", "twin.b", "gentwin.a", "gentwin.b",
# "grouptwin.a", "grouptwin.b", "groupfusedtwin.a", "groupfusedtwin.b".
#
# Objective, with u = D beta in groups g as for the convex penalties:
#   F(b0, beta) = sum_i w_i H_delta(y_i - b0 - x_i' beta)
#                 + sum_g lambda (tau_g / 2) q_g rho(||u_g||; tau_g),
# rho the twin.a or twin.b shape of penalty_twin.h, which rises from 0 to its
# peak 1 at tau and has rho'(0+) = 2 / tau, so the slope at zero is lambda q_g,
# as for the convex penalty with the same lambda. The shapes depend on t / tau
# only: rho(t; tau) = rho(t / tau; 1). For twin.a and twin.b, tau acts on
# standardized coefficients, s_j |beta_j| with s_j^2 = c_j / sum_i w_i and c_j
# the weighted centered column sum of squares (R/robust-nonconvex.R), which in
# raw units is tau_j = tau / s_j; tau = 0.15 then has its Gaussian meaning. The
# structured penalties use tau in the raw units of D beta and require it.
#
# Algorithm: majorize-minimize stages with the per-group majorizer of
# groupfused_twin.h. At u0 = (D beta0)_g, t0 = ||u0||, n0 = u0 / t0:
#   t0 <= tau_g: the tangent line, a group-lasso term with weight
#     (tau_g / 2) q_g rho'(t0) (q_g at t0 = 0);
#   t0 > tau_g: the quadratic Q_g / 2 ||u_g - v_g||^2 plus a constant,
#     Q_g = lambda (tau_g / 2) q_g kappa_g, v_g = (t0 - rho'(t0) / kappa_g) n0,
#     kappa_g the larger of the sharp curvature at t0 and |rho'(t0)| / (64 tau_g)
#     (see .robust_twin_stage).
# Each stage is a convex Huber problem with group weights and quadratic terms.
# The quadratic terms are passed to the convex solver as extra observations:
# for each row i of D in such a group, a row s (0, D_i) with response s v_i and
# weight Q_g / s^2 has weighted squared loss Q_g (v_i - D_i beta)^2 / 2 while
# its residual stays below delta, where the Huber loss is quadratic; the
# intercept is an explicit unpenalized column, so these rows carry none. Rows
# whose residual reaches delta are detected after the solve, and the stage is
# re-solved with s reduced. The stage is therefore solved and audited by the
# unchanged convex solver.
#
# Certificate: with z the stage's penalty dual and z_g + Q_g (u_g - v_g) on
# quadratic groups, the stage's stationarity gives Xbar' score = D' z. The
# point is TWIN-stationary when, for each group, u_g is a fixed point of the
# proximal map of tc_g lambda (tau_g / 2) q_g rho at u_g + tc_g z_g, with
# tc_g = tau_g / (2 lambda q_g), at which that proximal problem is strongly
# convex (sup rho'' <= 2 / tau^2). The relative residual is reported in
# nonconvex$stationarity and must be at most audit_tol. Stages stop when the
# coefficients change by at most stage_tol. The path rule is the MCP one.
# Newton steps between the stages are those of the MCP fits
# (R/robust-support-newton.R).

.robust_twin_base <- c(twin.a = "lasso", twin.b = "lasso", gentwin.a = "genlasso",
  gentwin.b = "genlasso", grouptwin.a = "group", grouptwin.b = "group",
  groupfusedtwin.a = "groupfused", groupfusedtwin.b = "groupfused")

.robust_twin_variant <- function(penalty) if (endsWith(penalty, ".a")) 0L else 1L

.robust_twin_tau <- function(x, weights, intercept, spec, plain, tau) {
  if (!plain) return(rep(tau, length(spec$group.weights)))
  cc <- .robust_mcp_curvature(x, weights, intercept, spec, plain = TRUE)
  tau / sqrt(cc / sum(weights))
}

# rho, rho' and the sharp curvature at t for per-group tau (scale-free shapes).
.robust_twin_shape <- function(t, tau, variant) {
  sh <- .robust_twin_shape_cpp(as.numeric(t / tau), variant, 1)
  list(rho = sh$rho, d1 = sh$d1 / tau, kappa = sh$kappa_sharp / tau^2)
}

.robust_twin_objective <- function(b0, beta, x, y, D, weights, lambda, delta, spec, tau, variant) {
  r <- y - b0 - as.numeric(x %*% beta)
  t <- .robust_group_norms(as.numeric(D %*% beta), spec$id, length(spec$group.weights))
  q <- as.numeric(spec$group.weights)
  sum(weights * .robust_huber_loss(r, delta)) +
    lambda * sum(tau / 2 * q * .robust_twin_shape(t, tau, variant)$rho)
}

# Relative proximal-form stationarity residual (see the header).
.robust_twin_stationarity <- function(u, z, lambda, spec, tau, variant) {
  q <- as.numeric(spec$group.weights); id <- spec$id; ng <- length(q)
  if (!(lambda > 0)) return(max(c(0, abs(z))))
  pen <- q > 0
  tc <- ifelse(pen, tau / (2 * lambda * ifelse(pen, q, 1)), 1)
  a <- u + tc[id] * z
  nu <- .robust_group_norms(a, id, ng)
  step <- tc * lambda * tau / 2 * q
  r <- ifelse(nu > 0 & pen, abs(tau * .robust_twin_prox_cpp(nu / tau, step / tau^2, variant, 1)), 0)
  scale <- ifelse(nu > 0, r / nu, 0)
  res <- .robust_group_norms((u - scale[id] * a) / tc[id], id, ng)
  # An unpenalized group is stationary when its dual block is zero.
  res[!pen] <- .robust_group_norms(z, id, ng)[!pen]
  max(res) / (1 + lambda * max(q))
}

# One majorize-minimize stage at beta_full = (intercept, beta) or beta.
.robust_twin_stage <- function(x, y, D, lambda, delta, weights, intercept, controls,
                               spec, tau, variant, beta_full, warm = NULL, audit_stage = TRUE) {
  q <- as.numeric(spec$group.weights); id <- spec$id; ng <- length(q)
  b <- if (intercept) beta_full[-1L] else beta_full
  u0 <- as.numeric(D %*% b); t0 <- .robust_group_norms(u0, id, ng)
  sh <- .robust_twin_shape(t0, tau, variant)
  quad <- t0 > tau & q > 0
  # Any curvature at least the sharp one gives a majorizer. Just past tau on
  # twin.b the sharp curvature can be nearly zero, which puts the target v_g
  # about |rho'| / kappa away (about 1000 on a 50 x 90 fit) and forces the
  # squared-loss rows to weights near 1e6; the floor bounds |v_g - u0| by
  # 64 tau_g. It shortens those groups' steps and does not change which points
  # are stationary. (A floor at 4 tau_g slowed a 50 x 90 group fused fit past
  # 500 stages.)
  kap <- pmax(sh$kappa, abs(sh$d1) / (64 * tau))
  a <- ifelse(quad, 0, tau / 2 * q * sh$d1)
  Q <- ifelse(quad, lambda * tau / 2 * q * kap, 0)
  rows <- which(quad[id])
  v <- numeric(nrow(D))
  if (length(rows)) {
    g <- id[rows]
    v[rows] <- (t0[g] - sh$d1[g] / kap[g]) * u0[rows] / t0[g]
  }
  X1 <- if (intercept) cbind(Matrix::Matrix(1, nrow(x), 1, sparse = TRUE), .robust_as_csc(x)) else .robust_as_csc(x)
  D1 <- if (intercept) cbind(Matrix::Matrix(0, nrow(D), 1, sparse = TRUE), D) else D
  stage_spec <- spec
  stage_spec$group.weights <- stats::setNames(a, names(spec$group.weights))
  gap <- if (length(rows)) max(abs(v[rows] - u0[rows]), abs(v[rows])) else 0
  s <- if (gap > 0) delta / (4 * gap) else 1
  for (attempt in seq_len(12L)) {
    XQ <- s * D1[rows, , drop = FALSE]
    Xs <- .robust_as_csc(rbind(X1, XQ)); ys <- c(y, s * v[rows])
    ws <- c(weights, Q[id[rows]] / s^2)
    # The previous stage's point in this stage's augmentation: coefficients,
    # outliers of the observations, and zero outliers on the quadratic rows.
    start <- if (is.null(warm)) NULL else
      list(primal = c(warm$theta, warm$outlier[weights > 0], numeric(length(rows))))
    fit <- do.call(.robust_group_solve_exact, c(list(Xs, ys, D1, lambda, delta, ws, FALSE),
      controls, list(group_spec = stage_spec, start = start, audit_stage = audit_stage)))
    if (!length(rows)) break
    rq <- ys[nrow(x) + seq_along(rows)] - as.numeric(XQ %*% fit$beta_full)
    if (all(abs(rq) < delta * (1 - 1e-9))) break
    s <- s / 4
  }
  clipped <- length(rows) && any(abs(rq) >= delta * (1 - 1e-9))
  theta <- fit$beta_full
  u <- as.numeric(D1 %*% theta)
  z <- as.numeric(fit$audit$penalty_dual)
  if (length(rows)) z[rows] <- z[rows] + Q[id[rows]] * (u[rows] - v[rows])
  list(fit = fit, theta = theta, outlier = fit$outlier[seq_len(nrow(x))], u = u, z = z,
    clipped = clipped, quadratic_groups = sum(quad), row_scale = s,
    weights = stage_spec$group.weights)
}

# Unbounded descent of twin.a. The twin.a shape decays to zero as a group
# norm grows (rho' < 0 beyond tau), so along a direction v with Xbar v = 0
# (Xbar the design with its intercept column) the loss is constant while the
# penalty of every group that v moves outward beyond tau falls toward zero:
# the infimum is not attained (see the existence argument in the structured
# TWIN note). When the stages follow such a direction, the coefficients grow
# without bound and the stationarity residual still shrinks, because rho' -> 0;
# it then reflects the vanishing slope, not a solution.
# The check takes the step v since the anchor and projects it onto the
# directions that leave Xbar theta and every penalized group with norm at most
# tau unchanged (rows of D in those groups). If the projection keeps at least
# 90% of the step and each group it moves is beyond tau and moving outward
# (u_g' w_g >= 0, w = D v), every moved group norm increases along theta + s v,
# so the objective decreases strictly in s > 0 toward the limit F(theta) minus
# the moved groups' penalty. The check reports when that drop exceeds
# sqrt(eps) (1 + |F|). twin.b reaches a plateau at a finite distance, so it is
# not checked.
.robust_twin_recession <- function(theta, anchor, xb, D, intercept, spec, tau, lambda, objective) {
  v <- theta - anchor
  nv <- sqrt(sum(v^2))
  if (!(nv > 0)) return(NULL)
  id <- spec$id; q <- as.numeric(spec$group.weights); ng <- length(q)
  tg <- rep_len(tau, ng)
  b <- if (intercept) theta[-1L] else theta
  u <- as.numeric(D %*% b)
  t <- .robust_group_norms(u, id, ng)
  inside <- q > 0 & t <= tg
  D1 <- if (intercept) cbind(Matrix::Matrix(0, nrow(D), 1, sparse = TRUE), D) else D
  C <- rbind(xb, as.matrix(D1[inside[id], , drop = FALSE]))
  qc <- qr(t(C))
  rs <- qr.Q(qc)[, seq_len(qc$rank), drop = FALSE]
  vn <- v - as.numeric(rs %*% crossprod(rs, v))
  frac <- sqrt(sum(vn^2)) / nv
  if (!(frac >= 0.9)) return(NULL)
  w <- as.numeric(D1 %*% vn)
  wn <- .robust_group_norms(w, id, ng)
  moved <- q > 0 & wn > 1e-10 * max(wn)
  if (!any(moved)) return(NULL)
  dot <- as.numeric(rowsum(u * w, id, reorder = TRUE)[, 1L])[seq_len(ng)]
  if (any(dot[moved] < 0)) return(NULL)
  f0 <- objective(theta)
  drop <- lambda * sum((tg / 2 * q * .robust_twin_shape(t, tg, 0L)$rho)[moved])
  if (!(drop > sqrt(.Machine$double.eps) * (1 + abs(f0)))) return(NULL)
  list(null_fraction = frac, moved_groups = sum(moved), objective = f0, objective_limit = f0 - drop)
}

.robust_twin_solve <- function(x, y, D, lambda, delta, weights, intercept, solver_tol,
                               audit_tol, max_outer, max_inner, dual_maxit, projection_maxit,
                               spec, tau, variant, start = NULL,
                               max_stages = 500L, stage_tol = 1e-8) {
  controls <- list(solver_tol = solver_tol, audit_tol = audit_tol, max_outer = max_outer,
    max_inner = max_inner, dual_maxit = dual_maxit, projection_maxit = projection_maxit)
  p <- ncol(x)
  theta <- if (!is.null(start) && !is.null(start$beta_full)) start$beta_full else
    numeric(p + intercept)
  trace <- numeric(); converged <- FALSE; st <- NULL; warm <- NULL
  stationarity <- Inf; reason <- "stage_limit"
  t0 <- proc.time()[3]
  # Stages stop when the TWIN stationarity residual is well inside the audit
  # tolerance, or when the coefficients or the objective stop moving with the
  # residual inside it. Majorize-minimize can creep: on a 50 x 90 group fused
  # fit the residual was 1.6e-8 while the coefficients still changed by more
  # than 1e-8 after 500 stages.
  # As for MCP (R/robust-nonconvex.R), intermediate stages skip the
  # original-Huber audit when their subsolver certifies convergence, and the
  # stages continue audited once the stopping test holds.
  audited <- !isTRUE(getOption("sparsenal.robust_stage_audit_skip", TRUE))
  # The unbounded-descent check applies to twin.a when the columns of Xbar are
  # linearly dependent.
  newton <- .robust_support_newton_eligible(lambda); newton_steps <- 0L
  xb <- NULL; recession <- NULL; anchor <- anchor_prev <- theta
  if (variant == 0L) {
    xb <- as.matrix(if (intercept) cbind(1, x) else x)
    if (qr(xb)$rank == ncol(xb)) xb <- NULL
  }
  twin_objective <- function(th) .robust_twin_objective(if (intercept) th[1L] else 0,
    if (intercept) th[-1L] else th, x, y, D, weights, lambda, delta, spec, tau, variant)
  check_recession <- function() if (is.null(xb)) NULL else
    .robust_twin_recession(theta, anchor, xb, D, intercept, spec, tau, lambda, twin_objective)
  for (k in seq_len(max_stages)) {
    st <- .robust_twin_stage(x, y, D, lambda, delta, weights, intercept, controls,
      spec, tau, variant, theta, warm, audit_stage = audited)
    unaudited <- identical(st$fit$status, "stage_unaudited")
    if (!unaudited && !isTRUE(st$fit$audit$valid)) { reason <- "stage_audit_failed"; break }
    if (st$clipped) { reason <- "quadratic_rows_clipped"; break }
    bnew <- st$theta
    trace <- c(trace, .robust_twin_objective(if (intercept) bnew[1L] else 0,
      if (intercept) bnew[-1L] else bnew, x, y, D, weights, lambda, delta, spec, tau, variant))
    change <- max(abs(bnew - theta)) / (1 + max(abs(bnew)))
    theta <- bnew
    warm <- list(theta = theta, outlier = st$outlier)
    stationarity <- .robust_twin_stationarity(st$u, st$z, lambda, spec, tau, variant)
    flat <- length(trace) > 1L && trace[length(trace) - 1L] - trace[length(trace)] <=
      1e-12 * (1 + abs(trace[length(trace)]))
    if (!is.null(xb) && k %% 25L == 0L) {
      recession <- check_recession()
      if (!is.null(recession)) { reason <- "unbounded_descent"; break }
      anchor_prev <- anchor; anchor <- theta
    }
    if (stationarity <= 0.01 * audit_tol ||
        ((change <= stage_tol || flat) && stationarity <= audit_tol)) {
      if (unaudited) { audited <- TRUE; next }
      if (!is.null(xb)) {
        if (identical(anchor, theta)) anchor <- anchor_prev
        recession <- check_recession()
        if (!is.null(recession)) { reason <- "unbounded_descent"; break }
      }
      converged <- TRUE; reason <- "stationary"; break
    }
    if (change <= stage_tol) {
      if (unaudited) { audited <- TRUE; next }
      reason <- "stalled"; break
    }
    if (newton_steps > 0L && flat) newton <- FALSE   # see R/robust-nonconvex.R
    if (newton && k >= .robust_support_newton_stage) {
      step <- .robust_support_newton(x, y, D, lambda, delta, weights, intercept, spec,
        variant + 1L, tau, theta)
      if (!is.null(step)) {
        theta <- step$theta; newton_steps <- newton_steps + step$steps
        warm <- list(theta = theta, outlier = step$outlier)
        audited <- audited || (!is.null(step$z) &&
          .robust_twin_stationarity(as.numeric(D %*% step$beta), step$z, lambda, spec, tau,
            variant) <= 0.01 * audit_tol)
      }
    }
  }
  if (is.null(st)) stop("no TWIN stage was solved", call. = FALSE)
  if (identical(reason, "stage_limit") && !is.null(xb)) {
    recession <- check_recession()
    if (!is.null(recession)) reason <- "unbounded_descent"
  }
  fit <- st$fit
  ok <- converged && isTRUE(fit$audit$valid) && !st$clipped && stationarity <= audit_tol
  beta <- if (intercept) theta[-1L] else theta
  fitted <- (if (intercept) theta[1L] else 0) + as.numeric(x %*% beta)
  increase <- if (length(trace) > 1L) max(diff(trace)) else 0
  list(beta = beta, intercept = if (intercept) theta[1L] else 0, beta_full = theta,
    outlier = st$outlier, fitted = fitted, residual = y - fitted,
    status = if (ok) "validated_numerically" else "numerical_failure",
    audit = fit$audit, storage = fit$storage, solver_seconds = unname(proc.time()[3] - t0),
    gaussian_subsolver_certified = fit$gaussian_subsolver_certified,
    solver_attempts = fit$solver_attempts, gaussian_subsolver_kkt = fit$gaussian_subsolver_kkt,
    gaussian_subsolver_objective = fit$gaussian_subsolver_objective,
    solver_algorithms = unique(c("huber_twin_mm", fit$solver_algorithms)),
    configuration = fit$configuration,
    nonconvex = list(penalty = "twin", variant = c("twin.a", "twin.b")[variant + 1L],
      tau = tau, objective = if (length(trace)) trace[length(trace)] else NA_real_,
      stages = length(trace), support_newton_steps = newton_steps, converged = converged, stop_reason = reason, stage_tol = stage_tol,
      objective_trace = trace, max_objective_increase = increase,
      stationarity = stationarity, unbounded_descent = recession,
      quadratic_groups = st$quadratic_groups,
      clipped_rows = st$clipped, stage_weights = st$weights,
      seconds = unname(proc.time()[3] - t0),
      certificate = paste("convex stage passed the original-Huber audit and the TWIN",
        "proximal stationarity residual is at most audit_tol; stationarity, not global optimality")))
}
