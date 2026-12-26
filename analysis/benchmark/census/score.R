# Benchmark census: objective and KKT scoring of any solver's coefficients on
# sparsenal's objective (functions only).
#
# Objective: sparsenal's own evaluator (.fit_objectives in R/diagnostics.R),
# applied to a template fit at the same lambda grid with the coefficients
# replaced. This is the objective documented in ?sparsenal for every penalty,
# family and route, so no per-penalty objective is re-implemented here.
#
# KKT residual: the definitions of analysis/benchmark/helpers.R where they
# exist (Gaussian lasso, group lasso, MCP, SSL; binomial lasso and MCP; first
# difference fused lasso; Huber lasso), extended here to the other GLM
# families and links (score (mu - y) mu.eta / V(mu)) and to the sparse group
# lasso and group MCP proximal maps. Where no residual is defined (general D,
# group fusion, TWIN, generalized MCP), the cell uses the objective-gap
# criterion only and says so (crit = "gap").

obj_eval <- function(template, x, y, beta, a0) {
  f <- unclass(template)
  f$beta <- as.matrix(beta); f$a0 <- as.numeric(a0)
  sparsenal:::.fit_objectives(f, template$fit_spec, list(x = x, y = y))$objective
}

soft <- function(v, t) sign(v) * pmax(abs(v) - t, 0)
.firm <- function(v, lam, gamma) { a <- abs(v)
  ifelse(a <= lam, 0, ifelse(a <= gamma * lam, sign(v) * (a - lam) / (1 - 1 / gamma), v)) }
.gnorm <- function(v, g) sqrt(as.numeric(rowsum(v^2, g, reorder = FALSE)))[match(g, unique(g))]
.prox_sgl <- function(v, g, lam, alpha, w) {
  u <- soft(v, lam * alpha); nr <- .gnorm(u, g); t <- (lam * (1 - alpha) * w)[match(g, unique(g))]
  u * pmax(1 - t / pmax(nr, .Machine$double.xmin), 0)
}
.prox_gmcp <- function(v, g, lam, gamma, w) {
  nr <- .gnorm(v, g); t <- (lam * w)[match(g, unique(g))]
  sc <- ifelse(nr <= t, 0, ifelse(nr <= gamma * t, (1 - t / pmax(nr, 1e-300)) / (1 - 1 / gamma), 1))
  v * sc
}

# Standardized problem for coefficient penalties (dense or sparse x).
make_std <- function(x, y) {
  xd <- if (inherits(x, "sparseMatrix")) as.matrix(x) else x
  st <- sparsenal:::standardize_inputs(xd, y)
  n <- nrow(xd)
  list(n = n, Xs = st$Xs, scale = st$scale, center = st$center, y = y,
       A = st$Xs / sqrt(n), bb = st$yc / sqrt(n),
       Atb_scale = max(abs(crossprod(st$Xs / sqrt(n), st$yc / sqrt(n)))))
}

# One point. pen: list(name, lambda, gamma, alpha, group, w, lambda1, theta, family)
kkt_point <- function(pr, a0, beta, pen) {
  b <- beta * pr$scale
  lam <- pen$lambda
  fam <- pen$family
  prox <- switch(pen$name,
    lasso = function(v) soft(v, lam),
    mcp = function(v) .firm(v, lam, pen$gamma),
    sgl = function(v) .prox_sgl(v, pen$group, lam, pen$alpha, pen$w),
    groupmcp = function(v) .prox_gmcp(v, pen$group, lam, pen$gamma, pen$w),
    NULL)
  if (fam$family == "gaussian" && fam$link == "identity") {
    r <- drop(pr$A %*% b) - pr$bb
    g <- drop(crossprod(pr$A, r))
    if (pen$name == "ssl") {
      chk <- sparsenal:::.ssl_stationarity_check(b, g, lam, pen$lambda1, pen$theta, 1 / pr$n)
      return(sqrt(sum(chk$map^2)) / (1 + sqrt(sum(b^2)) + sqrt(sum(r^2))))
    }
    if (is.null(prox)) return(NA_real_)
    m <- b - prox(b - g)
    if (pen$name %in% c("sgl", "groupmcp"))
      return(max(abs(m)) / (1 + max(abs(b)) + pr$Atb_scale))
    return(sqrt(sum(m^2)) / (1 + sqrt(sum(b^2)) + sqrt(sum(r^2))))
  }
  if (is.null(prox)) return(NA_real_)
  eta <- a0 + drop(pr$Xs %*% b) + sum(pr$center * beta)
  mu <- fam$linkinv(eta)
  score <- (mu - pr$y) * fam$mu.eta(eta) / fam$variance(mu)
  g <- drop(crossprod(pr$Xs, score)) / pr$n
  m <- b - prox(b - g)
  max(sqrt(sum(m^2)), abs(mean(score))) / (1 + sqrt(sum(b^2)) + sqrt(sum(g^2)))
}

# Scores (objective and KKT) for a whole path. cell carries the scoring
# context: template fit, x, y, the standardized problem (coefficient
# penalties) or the fused helper problem, and per-point penalty specs.
score_path_t22 <- function(ctx, cf) {
  L <- length(ctx$lambda)
  m <- ncol(cf$beta)
  if (m < L) return(cbind(objective = c(rep(NA, L)), kkt = rep(NA, L)))
  obj <- obj_eval(ctx$template, ctx$x, ctx$y, cf$beta, cf$a0)
  kkt <- rep(NA_real_, L)
  if (!is.null(ctx$kkt_fun)) for (j in seq_len(L)) kkt[j] <- ctx$kkt_fun(cf$a0[j], cf$beta[, j], j)
  cbind(objective = obj, kkt = kkt)
}

# Matched-accuracy summary. crit "gap+kkt" (benchmark rule) or "gap" (no
# residual defined for the penalty; deviation stated in the report).
summarize_t22 <- function(sc, Fref, crit, gap_tol = 1e-6, kkt_tol = 1e-6) {
  gap <- (sc[, "objective"] - Fref) / abs(Fref)
  okg <- is.finite(gap)
  max_gap <- if (all(okg)) max(gap) else Inf
  max_kkt <- if (crit == "gap") NA_real_ else if (all(is.finite(sc[, "kkt"]))) max(sc[, "kkt"]) else Inf
  q <- max_gap <= gap_tol && (crit == "gap" || max_kkt <= kkt_tol)
  # n_higher_stationary: points where the solver is stationary (KKT <= tol) at a
  # higher objective, a different local minimum for the nonconvex penalties.
  list(max_gap = max_gap, max_kkt = max_kkt, qualifies = q, n_missing = sum(!okg),
       n_lower = sum(okg & gap < -gap_tol),
       n_higher_stationary = sum(okg & gap > gap_tol & is.finite(sc[, "kkt"]) & sc[, "kkt"] <= kkt_tol),
       gap = gap, kkt = sc[, "kkt"])
}
