# Helpers for the matched-accuracy benchmark (analysis/benchmark/run.R).
# Defines functions only; no side effects at load.
#
# Conventions. For the coefficient penalties (lasso, group lasso, MCP, SSL,
# TWIN) every objective and residual is evaluated on sparsenal's standardized
# scale: Xs has centered columns with mean square one, b = beta * scale is the
# standardized coefficient vector, and the engine design is A = Xs / sqrt(n)
# with response bb = yc / sqrt(n). For the fused lasso signal approximator the
# raw scale is used (no standardization, sum loss), as in sparsenal; likewise
# for the Huber lasso (fit_robust(), sum loss, raw predictor units).

## ---------------------------------------------------------------- designs

# Correlated Gaussian design from a one-factor model: corr(x_j, x_k) = rho.
.factor_design <- function(n, p, rho) {
  z <- matrix(stats::rnorm(n * p), n, p)
  if (rho > 0) z <- sqrt(1 - rho) * z + sqrt(rho) * stats::rnorm(n)
  z
}

# Center each column and scale it to mean square one (population sd one), so
# that sparsenal's standardization leaves the design unchanged.
.exact_standardize <- function(x) {
  x <- sweep(x, 2, colMeans(x), "-")
  sweep(x, 2, sqrt(colMeans(x^2)), "/")
}

# Replace each group block by an orthonormal basis of its centered column
# space, scaled so that X_g' X_g / n = I. Columns then have mean zero and mean
# square one, and grpreg's within-group orthonormalization reduces to a
# rotation, under which the group lasso objective is invariant.
.orthonormal_groups <- function(x, group) {
  n <- nrow(x)
  x <- sweep(x, 2, colMeans(x), "-")
  for (g in unique(group)) {
    j <- which(group == g)
    x[, j] <- qr.Q(qr(x[, j, drop = FALSE])) * sqrt(n)
  }
  x
}

# Simulate one design. spec fields: n, p, k (number of nonzero coefficients),
# rho, family, group_size (group designs), structure ("factor", "standardized",
# "orthonormal_groups", "signal"). The nonzero coefficients sit at random
# positions, so that no coordinate order favors the true predictors.
make_design <- function(spec, seed) {
  set.seed(seed)
  n <- spec$n; p <- spec$p
  if (identical(spec$structure, "signal")) {
    # Piecewise constant mean with k change points at random locations.
    cps <- sort(sample(seq(20L, p - 20L), spec$k))
    levels <- stats::rnorm(spec$k + 1L, sd = 2)
    mu <- rep(levels, diff(c(0L, cps, p)))
    return(list(x = NULL, y = mu + stats::rnorm(p), truth = mu))
  }
  if (identical(spec$structure, "fused_regression")) {
    # Regression with ordered predictors whose coefficients are constant
    # between k change points (as for neighboring wavelengths of a spectrum).
    x <- .factor_design(n, p, spec$rho)
    cps <- sort(sample(seq(5L, p - 5L), spec$k))
    beta <- rep(stats::rnorm(spec$k + 1L, sd = 0.5), diff(c(0L, cps, p)))
    eta <- drop(x %*% beta)
    return(list(x = x, y = eta + stats::rnorm(n, sd = sqrt(stats::var(eta) / spec$snr)), beta = beta))
  }
  x <- .factor_design(n, p, spec$rho)
  group <- NULL
  if (identical(spec$structure, "orthonormal_groups")) {
    group <- rep(seq_len(p / spec$group_size), each = spec$group_size)
    x <- .orthonormal_groups(x, group)
  } else if (identical(spec$structure, "standardized")) {
    x <- .exact_standardize(x)
  }
  beta <- numeric(p)
  if (is.null(group)) {
    idx <- sample.int(p, spec$k)
  } else {
    gsel <- sample(unique(group), spec$k / spec$group_size)
    idx <- which(group %in% gsel)
  }
  beta[idx] <- sample(c(-1, 1), length(idx), replace = TRUE) * stats::runif(length(idx), 0.5, 1)
  eta <- drop(x %*% beta)
  if (identical(spec$family, "huber")) {
    # Gaussian noise at signal-to-noise ratio snr, with a fraction `contam` of
    # the responses (random rows) shifted up by `shift` noise standard
    # deviations. The Huber threshold is fixed by the design, delta = kappa *
    # sigma with sigma the nominal noise standard deviation; it is not
    # estimated from the realized errors.
    sigma <- sqrt(stats::var(eta) / spec$snr)
    err <- stats::rnorm(n, sd = sigma)
    out <- sample.int(n, round(spec$contam * n))
    err[out] <- err[out] + spec$shift * sigma
    return(list(x = x, y = eta + err, beta = beta, group = NULL, delta = spec$kappa * sigma))
  }
  y <- switch(spec$family,
    gaussian = eta + stats::rnorm(n, sd = sqrt(stats::var(eta) / spec$snr)),
    binomial = {
      eta <- eta * spec$eta_sd / stats::sd(eta)
      stats::rbinom(n, 1, stats::plogis(eta))
    })
  list(x = x, y = y, beta = beta, group = group)
}

## ------------------------------------------------- standardized problem

# The standardized quantities used by every objective and residual below.
make_problem <- function(d, family) {
  if (is.null(d$x)) return(list(y = d$y, p = length(d$y)))
  # Fused lasso regression is solved on the raw scale without an intercept:
  # 1/2 ||y - X beta||^2 + lambda ||D beta||_1, as in sparsenal and genlasso.
  if (identical(family, "fusedreg")) return(list(x = d$x, y = d$y, n = nrow(d$x), p = ncol(d$x)))
  # Huber lasso is solved on the raw scale (fit_robust() does not standardize):
  # sum_i rho_delta(y_i - a0 - x_i' beta) + lambda ||beta||_1. cs holds the
  # root-mean-square of each column of [1, x], the scaling of fit_robust()'s audit.
  if (identical(family, "huber"))
    return(list(x = d$x, y = d$y, n = nrow(d$x), p = ncol(d$x), delta = d$delta,
                family = "huber", cs = c(1, sqrt(colMeans(d$x^2)))))
  st <- sparsenal:::standardize_inputs(d$x, d$y)
  n <- nrow(d$x)
  pr <- list(n = n, p = ncol(d$x), scale = st$scale, center = st$center, ybar = st$ybar,
             Xs = st$Xs, y = d$y, family = family, group = d$group)
  if (family == "gaussian") {
    pr$A <- st$Xs / sqrt(n); pr$bb <- st$yc / sqrt(n)
    pr$Atb_scale <- max(abs(crossprod(pr$A, pr$bb)))
  }
  pr
}

# Coefficient matrices (original scale) from each solver, with intercepts.
# Every extractor returns list(a0 = numeric(L), beta = p x L matrix).
coefs_sparsenal <- function(f) list(a0 = as.numeric(f$a0), beta = as.matrix(f$beta))
coefs_glmnet <- function(f) list(a0 = as.numeric(f$a0), beta = as.matrix(f$beta))
coefs_ncv <- function(f) {           # ncvreg and grpreg: intercept in the first row
  b <- as.matrix(stats::coef(f))
  list(a0 = b[1, ], beta = b[-1, , drop = FALSE])
}
coefs_sslasso <- function(f) list(a0 = as.numeric(f$intercept), beta = as.matrix(f$beta))
coefs_hqreg <- function(f) {         # hqreg: intercept in the first row, original scale
  b <- as.matrix(f$beta)
  list(a0 = b[1, ], beta = b[-1, , drop = FALSE])
}

## ------------------------------------------------------------- penalties

soft <- function(v, t) sign(v) * pmax(abs(v) - t, 0)

mcp_value <- function(b, lam, gamma) {
  z <- abs(b)
  sum(ifelse(z <= gamma * lam, lam * z - z^2 / (2 * gamma), gamma * lam^2 / 2))
}
# Proximal map of the MCP with unit step (gamma > 1): the firm threshold.
mcp_prox <- function(v, lam, gamma) {
  a <- abs(v)
  ifelse(a <= lam, 0, ifelse(a <= gamma * lam, sign(v) * (a - lam) / (1 - 1 / gamma), v))
}

# SSL penalty sum_j [pen(|b_j|) - pen(0)], pen(b) = -log[(1 - theta) psi0(b) +
# theta psi1(b)], psi_k(b) = (lambda_k / 2) exp(-lambda_k b): sparsenal's value,
# which is zero at b = 0 (checked against fit$penalty_value).
ssl_value <- function(b, lambda0, lambda1, theta) {
  lmix <- function(z) {
    a0 <- log1p(-theta) + log(lambda0 / 2) - lambda0 * z
    a1 <- log(theta) + log(lambda1 / 2) - lambda1 * z
    m <- pmax(a0, a1)
    m + log(exp(a0 - m) + exp(a1 - m))
  }
  sum(lmix(0) - lmix(abs(b)))
}

group_norms <- function(b, group) sqrt(as.numeric(rowsum(b^2, group, reorder = FALSE)))

## ----------------------------------------------- objective and residual

# Objective and sparsenal's relative KKT (stationarity) residual of one
# coefficient vector at one lambda. `cf` holds the original-scale intercept
# a0 and coefficients beta. `pen` describes the penalty: name, lambda, and
# its shape parameters. The residual definitions mirror the C++ checks:
#   lasso, MCP, SSL (Gaussian): ||b - prox(b - g)|| / (1 + ||b|| + ||Ab - bb||)
#   group lasso (Gaussian):     max|b - prox(b - g)| / (1 + max|b| + max|A'bb|)
#   lasso (binomial):           max(||b - prox(b - g)||, |mean(score)|) / (1 + ||b|| + ||g||)
#   fused lasso (denoising):    sparsenal's generalized lasso certificate, with
#                               the dual determined by stationarity.
#   Huber lasso (raw scale):    fit_robust()'s audit KKT; see score_huber().
score_point <- function(pr, a0, beta, pen) {
  lam <- pen$lambda
  if (pen$name == "fused") return(score_fused(pr, beta, lam))
  if (pen$name == "huber_lasso") return(score_huber(pr, a0, beta, lam))
  if (pen$name == "fusedreg") {
    r <- drop(pr$x %*% beta) - pr$y
    # The residual compares the dual with the coefficients, so it is computed
    # with the loss and lambda divided by n, as for the other penalties; on the
    # raw scale the rounding error of the dual grows with n.
    n <- pr$n; pr$Atb_scale <- pr$Atb_scale / n
    s <- score_fused(pr, beta, lam / n, grad = drop(crossprod(pr$x, r)) / n, loss = 0.5 * sum(r^2) / n)
    s[["objective"]] <- n * s[["objective"]]
    return(s)
  }
  b <- beta * pr$scale
  if (pr$family == "gaussian") {
    r <- drop(pr$A %*% b) - pr$bb
    g <- drop(crossprod(pr$A, r))
    loss <- 0.5 * sum(r^2)
    if (pen$name == "lasso") {
      obj <- loss + lam * sum(abs(b))
      kkt <- sqrt(sum((b - soft(b - g, lam))^2)) / (1 + sqrt(sum(b^2)) + sqrt(sum(r^2)))
    } else if (pen$name == "group") {
      w <- sqrt(tabulate(match(pr$group, unique(pr$group))))   # sqrt(|g|), groups in order
      obj <- loss + lam * sum(w * group_norms(b, pr$group))
      tg <- (lam * w)[match(pr$group, unique(pr$group))]
      kkt <- max(abs(b - .group_prox_w(b - g, pr$group, tg))) / (1 + max(abs(b)) + pr$Atb_scale)
    } else if (pen$name == "mcp") {
      obj <- loss + mcp_value(b, lam, pen$gamma)
      kkt <- sqrt(sum((b - mcp_prox(b - g, lam, pen$gamma))^2)) /
        (1 + sqrt(sum(b^2)) + sqrt(sum(r^2)))
    } else if (pen$name == "ssl") {
      # sparsenal's SSL objective is (1/n)[1/2 RSS + pen_SSL(b)] = loss + pen / n.
      obj <- loss + ssl_value(b, lam, pen$lambda1, pen$theta) / pr$n
      chk <- sparsenal:::.ssl_stationarity_check(b, g, lam, pen$lambda1, pen$theta, 1 / pr$n)
      kkt <- sqrt(sum(chk$map^2)) / (1 + sqrt(sum(b^2)) + sqrt(sum(r^2)))
    } else stop("unknown penalty ", pen$name)
  } else {
    # binomial, logit link: loss (1/n) sum [log(1 + e^eta) - y eta]
    eta <- a0 + drop(pr$Xs %*% b) + sum(pr$center * beta)
    mu <- stats::plogis(eta)
    loss <- mean(pmax(eta, 0) + log1p(exp(-abs(eta))) - pr$y * eta)
    score <- mu - pr$y
    g <- drop(crossprod(pr$Xs, score)) / pr$n
    if (pen$name == "lasso") {
      obj <- loss + lam * sum(abs(b))
      map <- b - soft(b - g, lam)
    } else if (pen$name == "mcp") {
      obj <- loss + mcp_value(b, lam, pen$gamma)
      map <- b - mcp_prox(b - g, lam, pen$gamma)
    } else stop("unknown penalty ", pen$name)
    kkt <- max(sqrt(sum(map^2)), abs(mean(score))) / (1 + sqrt(sum(b^2)) + sqrt(sum(g^2)))
  }
  c(objective = obj, kkt = kkt)
}

.group_prox_w <- function(v, group, tvec) {
  nrm <- group_norms(v, group)[match(group, unique(group))]
  v * pmax(1 - tvec / pmax(nrm, .Machine$double.xmin), 0)
}

# A separate objective bound for the reference problem with X = I.
# For forward first differences D, u with |u| <= lambda is dual feasible.
# If r = y - b, the gap equals ||r - D'u||^2 / 2 + lambda ||Db||_1 - u'Db.
# This form avoids subtracting two nearly equal objective values.
signal_reference_bound <- function(y, beta, lambda) {
  stopifnot(length(y) == nrow(beta), length(lambda) == ncol(beta),
            length(y) > 1L, all(is.finite(lambda)), all(lambda >= 0))
  vapply(seq_along(lambda), function(i) {
    b <- as.numeric(beta[, i])
    r <- y - b
    z <- -cumsum(r - mean(r))[-length(y)]
    u <- pmax(-lambda[i], pmin(z, lambda[i]))
    dt <- c(-u[1], -diff(u), u[length(u)])
    db <- diff(b)
    objective <- sum(r^2) / 2 + lambda[i] * sum(abs(db))
    gap <- sum((r - dt)^2) / 2 + sum(abs(db) * pmax(0, lambda[i] - sign(db) * u))
    if (objective > 0) gap / objective else if (gap == 0) 0 else Inf
  }, numeric(1L))
}

# Fused lasso signal approximator (and, with grad = X'(X beta - y) and the
# matching loss, fused lasso regression), objective 1/2 ||y - beta||^2 + lambda
# ||D beta||_1 with D the first differences, (D beta)_i = beta_{i+1} - beta_i.
# Stationarity beta - y + D'z = 0 determines the dual uniquely (D has full row
# rank). Because (D'z)_j = z_{j-1} - z_j and the row space of D is the
# complement of the constant vector, the dual is the cumulative sum of the
# centered residual, z = -cumsum(r - mean(r))[-n] with r = y - beta, and the
# stationarity residual is mean(r). This replaces an earlier solve with D D',
# whose condition number grows like n^2 and inflated the residual by two to
# three orders of magnitude from n = 10,000 (2026-11-08). The residual is
# sparsenal's generalized lasso certificate (inst/include/genlasso_certificate.h)
# at that dual, including its complementarity gap term.
score_fused <- function(pr, beta, lam, grad = NULL, loss = NULL) {
  y <- pr$y
  if (is.null(pr$D)) stop("fused problem needs D")
  Db <- as.numeric(pr$D %*% beta)
  # g = gradient of the loss; for the signal approximator g = beta - y. The
  # dual solves D'z = -g in the least-squares sense.
  g <- if (is.null(grad)) beta - y else grad
  r <- -g; r <- r - mean(r)
  z <- -cumsum(r)[-length(r)]
  station <- g + as.numeric(Matrix::crossprod(pr$D, z))
  bscale <- max(abs(beta))
  res <- max(abs(station)) / (1 + bscale + pr$Atb_scale)
  dscale <- max(abs(Db))
  res <- max(res, max(abs(Db - soft(Db + z, lam))) / (1 + dscale),
             max(pmax(abs(z) - lam, 0)) / (1 + lam))
  if (is.null(loss)) loss <- 0.5 * sum((y - beta)^2)
  pen <- lam * sum(abs(Db))
  zc <- pmin(pmax(z, -lam), lam)
  C <- sum(lam * abs(Db) - zc * Db)
  res <- max(res, max(0, C) / (1 + pen + loss))
  c(objective = loss + pen, kkt = res)
}

# Huber lasso, objective sum_i rho_delta(r_i) + lambda ||beta||_1 with
# r = y - a0 - x beta and rho_delta(t) = t^2 / 2 for |t| <= delta, delta |t| -
# delta^2 / 2 otherwise (fit_robust()'s explicit mode). The residual is
# fit_robust()'s original-Huber audit KKT (R/robust-group.R,
# .robust_group_audit, singleton groups), with the score s = psi_delta(r),
# g = [1, x]' s (intercept first, cs its column root-mean-squares) and the
# penalty dual z = clip(g_beta, -lambda, lambda), the dual that minimizes the
# stationarity residual (the audit uses the solver's own dual instead):
#   max( max_j |g_j - (0, z)_j| / cs_j / (1 + max_j |g_j| / cs_j),
#        max |z - clip(z + beta)| / (1 + max|beta| + lambda),
#        max(0, lambda ||beta||_1 - z'beta) / (1 + |F|) ).
# The intercept row is the condition sum_i psi_delta(r_i) = 0.
score_huber <- function(pr, a0, beta, lam) {
  r <- pr$y - a0 - drop(pr$x %*% beta)
  d <- pr$delta
  ar <- abs(r)
  obj <- sum(ifelse(ar <= d, 0.5 * r^2, d * ar - 0.5 * d^2)) + lam * sum(abs(beta))
  s <- pmax(-d, pmin(d, r))
  g <- c(sum(s), drop(crossprod(pr$x, s)))
  z <- pmax(-lam, pmin(lam, g[-1]))
  stat <- abs(g - c(0, z)) / pr$cs
  face <- max(abs(z - pmax(-lam, pmin(lam, z + beta))))
  comp <- max(0, lam * sum(abs(beta)) - sum(z * beta))
  kkt <- max(max(stat) / (1 + max(abs(g) / pr$cs)), face / (1 + max(abs(beta)) + lam),
             comp / (1 + abs(obj)))
  c(objective = obj, kkt = kkt)
}

# Huber location estimate (intercept of the zero-coefficient Huber fit):
# the root of sum_i psi_delta(y_i - a), which is monotone in a.
huber_location <- function(y, delta)
  stats::uniroot(function(a) sum(pmax(-delta, pmin(delta, y - a))), range(y),
                 tol = 1e-14 * max(1, max(abs(y))))$root

# Score every point of a path. pens is a list of per-point penalty specs.
score_path <- function(pr, cf, pens) {
  L <- length(pens)
  m <- ncol(cf$beta)
  out <- matrix(NA_real_, L, 2, dimnames = list(NULL, c("objective", "kkt")))
  for (j in seq_len(min(L, m))) out[j, ] <- score_point(pr, cf$a0[j], cf$beta[, j], pens[[j]])
  out
}

# Path summary against the reference objectives. A missing point (a truncated
# path) or a non-finite score counts as not reached. The gap is signed: a
# negative value means a lower objective than the reference.
summarize_path <- function(sc, Fref, gap_tol = 1e-6, kkt_tol = 1e-6) {
  gap <- (sc[, "objective"] - Fref) / abs(Fref)
  ok <- is.finite(gap) & is.finite(sc[, "kkt"])
  list(max_gap = if (all(ok)) max(gap) else Inf,
       max_kkt = if (all(ok)) max(sc[, "kkt"]) else Inf,
       min_gap = if (any(ok)) min(gap[ok]) else NA_real_,
       n_lower = sum(ok & gap < -gap_tol),
       n_higher_stationary = sum(ok & gap > gap_tol & sc[, "kkt"] <= kkt_tol),
       n_missing = sum(!ok),
       gap = gap, kkt = sc[, "kkt"])
}

## ------------------------------------------------------------------ timing

elapsed <- function(f) {
  gc(FALSE)
  t0 <- proc.time()[["elapsed"]]
  out <- f()
  list(seconds = proc.time()[["elapsed"]] - t0, value = out)
}

# Number of other R processes using CPU, recorded beside each timing so that
# contention from jobs outside this benchmark is visible.
other_r_load <- function() {
  ps <- tryCatch(system("ps -axo pid=,pcpu=,comm=", intern = TRUE), error = function(e) character())
  ps <- ps[grepl("/R$|exec/R$|Rscript$", ps)]
  if (!length(ps)) return(0)
  v <- strsplit(trimws(ps), "\\s+")
  pid <- as.integer(vapply(v, `[`, "", 1)); cpu <- as.numeric(vapply(v, `[`, "", 2))
  sum(cpu[pid != Sys.getpid()] > 50)
}

## ----------------------------------------------------------- ladder runner

# Run one solver over its ladder of settings. `fit_fun(setting)` returns the
# fitted object; `score_fun(fit)` returns its per-lambda objective and KKT
# residual (a matrix with those two columns). The first run of each
# setting is scored; the setting is then timed `reps` times in total and the
# median reported. A setting whose first run exceeds `cap` seconds without
# qualifying ends the ladder (tighter settings take longer).
# retime = "every" (the 2026-11-08 scaling protocol) times every setting reps
# times (those within the cap); retime = "qualifying" (the census protocol) runs
# each setting once and times only the qualifying setting reps times.
# retime = "targets" repeats the defaults and the first setting to meet
# each of the reported criteria, including the secondary tolerance.
# guards = TRUE (off by default, so earlier stages are
# unchanged) adds two rules, both shared with census.R (ladder_guard_*):
#   stall rule  a setting that lowers neither the largest KKT residual nor the
#               largest objective excess by at least a factor stall_factor
#               against the previous setting ends the ladder: the package has
#               reached an accuracy floor (for example biglasso's and ncvreg's
#               binomial fixed point, which sets the fitted probability to 0 or
#               1 when |eta| > 10). The previous setting, the first at the floor,
#               is then timed reps times; it is returned as `floor`, and the
#               package is reported at that setting, "not reached: accuracy
#               floor at <kkt>".
#   predicted cap  before a setting is run, its time is predicted as the
#               previous setting's time times the growth factor between the
#               last two settings run (from the third setting on); a
#               prediction above LADDER_SKIP_MULTIPLE (4) times the cap ends the
#               ladder without running it, with a row "skipped: predicted over
#               4x cap" .
#   A path that ends early (missing lambdas: the saturation rule of ncvreg and
#   biglasso) at two consecutive settings with the same number missing also
#   counts as a floor: tightening the tolerance does not recover those lambdas.
ladder_guard_stalled <- function(prev, cur, factor = 2) {
  if (is.null(prev)) return(FALSE)
  nm <- c(prev[["n_missing"]] %||% NA, cur[["n_missing"]] %||% NA)
  if (all(is.finite(nm)) && nm[1] > 0 && nm[1] == nm[2]) return(TRUE)
  acc <- c(prev[c("max_kkt", "max_gap")], cur[c("max_kkt", "max_gap")])
  if (!all(is.finite(acc))) return(FALSE)
  pos <- function(v) pmax(v, 1e-16)
  pos(prev[["max_kkt"]]) / pos(cur[["max_kkt"]]) < factor && pos(prev[["max_gap"]]) / pos(cur[["max_gap"]]) < factor
}
LADDER_SKIP_MULTIPLE <- 4   # predicted-cap skip threshold, as a multiple of the cap
ladder_guard_predict <- function(times) {
  times <- times[is.finite(times) & times > 0]
  if (length(times) < 2) return(NA_real_)
  k <- length(times)
  times[k] * max(times[k] / times[k - 1], 1)
}
run_ladder <- function(solver, settings, fit_fun, score_fun, Fref, reps,
                       cap = 300, stop_after_qualify = FALSE, log = cat, retime = "every",
                       guards = FALSE, stall_factor = 2, stationary_only = FALSE) {
  retime <- match.arg(retime, c("every", "qualifying", "targets"))
  seen <- rep(FALSE, 4L)
  rows <- list(); paths <- list(); floor <- NULL; first_times <- numeric(); prev <- NULL
  for (i in seq_along(settings)) {
    s <- settings[[i]]
    pred <- if (guards) ladder_guard_predict(first_times) else NA_real_
    if (is.finite(pred) && pred > LADDER_SKIP_MULTIPLE * cap) {
      log(sprintf("  %-10s %-34s skipped: predicted over %gx cap (%.0f s > %g s); ladder ended\n", solver, s$label,
                  LADDER_SKIP_MULTIPLE, pred, LADDER_SKIP_MULTIPLE * cap))
      rows[[i]] <- data.frame(solver = solver, setting = s$label, order = i, max_gap = Inf,
        max_kkt = Inf, min_gap = NA, n_lower = NA, n_higher_stationary = NA, n_missing = NA,
        seconds = NA, runs = 0L, qualifies = FALSE, other_r = other_r_load(),
        error = sprintf("skipped: predicted over %gx cap (%.0f s)", LADDER_SKIP_MULTIPLE, pred), stringsAsFactors = FALSE)
      break
    }
    first <- tryCatch(elapsed(function() fit_fun(s)), error = function(e) e)
    if (!inherits(first, "error")) {
      sm <- tryCatch(summarize_path(score_fun(first$value), Fref), error = function(e) e)
      if (inherits(sm, "error")) first <- sm
    }
    if (inherits(first, "error")) {
      log(sprintf("  %-10s %-34s ERROR %s\n", solver, s$label, conditionMessage(first)))
      rows[[i]] <- data.frame(solver = solver, setting = s$label, order = i, max_gap = Inf,
        max_kkt = Inf, min_gap = NA, n_lower = NA, n_higher_stationary = NA, n_missing = NA,
        seconds = NA, runs = 0L, qualifies = FALSE, other_r = other_r_load(),
        error = conditionMessage(first), stringsAsFactors = FALSE)
      next
    }
    first_times <- c(first_times, first$seconds)
    q <- sm$max_gap <= 1e-6 && sm$max_kkt <= 1e-6
    times <- first$seconds
    load <- other_r_load()
    # The first success for each reported measure is timed in full. The
    # first comparator setting is its default. sparsenal's default may occur
    # later in the sequence and is also timed separately in defaults.R.
    meets <- c(q, sm$max_gap <= 1e-6, sm$max_kkt <= 1e-6,
               (stationary_only || sm$max_gap <= 1e-4) && sm$max_kkt <= 1e-4)
    default <- if (solver == "sparsenal") {
      # The two tolerances can differ. Repeat either when it occurs.
      s$tol %in% c(eval(formals(sparsenal::sparsenal)$tol),
                   eval(formals(sparsenal::fit_robust)$solver_tol))
    } else i == 1L
    repeat_target <- retime == "targets" && (any(meets & !seen) || default)
    seen <- seen | meets
    if ((retime == "every" && first$seconds <= cap) || q || repeat_target) {
      for (r in seq_len(reps - 1L)) {
        times <- c(times, elapsed(function() fit_fun(s))$seconds)
        load <- max(load, other_r_load())
      }
    }
    rows[[i]] <- data.frame(solver = solver, setting = s$label, order = i,
      max_gap = sm$max_gap, max_kkt = sm$max_kkt, min_gap = sm$min_gap, n_lower = sm$n_lower,
      n_higher_stationary = sm$n_higher_stationary, n_missing = sm$n_missing,
      seconds = stats::median(times), runs = length(times), qualifies = q, other_r = load,
      error = NA_character_, stringsAsFactors = FALSE)
    paths[[s$label]] <- list(gap = sm$gap, kkt = sm$kkt)
    log(sprintf("  %-10s %-34s gap %9.2e  kkt %9.2e  %8.3f s (%d runs)%s\n", solver, s$label,
                sm$max_gap, sm$max_kkt, stats::median(times), length(times), if (q) "  qualifies" else ""))
    if (q && stop_after_qualify) break
    cur <- c(max_kkt = sm$max_kkt, max_gap = sm$max_gap, n_missing = sm$n_missing)
    if (guards && !q && !isTRUE(s$no_stall_check) && ladder_guard_stalled(prev$acc, cur, stall_factor)) {
      # the previous setting is the first at the floor: time it reps times in all
      j <- prev$i; ps <- settings[[j]]
      t2 <- rows[[j]]$seconds
      if (retime == "qualifying" && rows[[j]]$runs < reps)
        for (r in seq_len(reps - rows[[j]]$runs)) t2 <- c(t2, elapsed(function() fit_fun(ps))$seconds)
      rows[[j]]$seconds <- stats::median(t2); rows[[j]]$runs <- length(t2)
      floor <- list(setting = ps$label, order = j, max_kkt = rows[[j]]$max_kkt, max_gap = rows[[j]]$max_gap,
                    seconds = rows[[j]]$seconds,
                    note = if (is.finite(rows[[j]]$max_kkt)) sprintf("not reached: accuracy floor at %.1e", rows[[j]]$max_kkt) else
                      sprintf("not reached: path ends early at every setting (%d lambda%s missing)", as.integer(rows[[j]]$n_missing), if (rows[[j]]$n_missing == 1) "" else "s"))
      log(sprintf("  %-10s %s (settings %s and %s); ladder ended\n", solver, floor$note, ps$label, s$label))
      break
    }
    prev <- list(i = i, acc = cur)
    if (first$seconds > cap && !q) {
      log(sprintf("  %-10s first run above %g s without qualifying; ladder ended\n", solver, cap))
      break
    }
  }
  list(ladder = do.call(rbind, rows), paths = paths, floor = floor)
}

# ncvreg's coordinate update for MCP with curvature v (Breheny and Huang 2011,
# and src/ncvreg_init.c): the fixed point it reaches at a GLM solution is the
# rescaled MCP(gamma / v_j) condition, not textbook MCP stationarity.
ncv_mcp_update <- function(z, l1, gamma, v) {
  s <- sign(z); a <- abs(z)
  ifelse(a <= l1, 0, ifelse(a <= gamma * l1, s * (a - l1) / (v * (1 - 1 / gamma)), z / v))
}

# Fixed-point residual of ncvreg's own binomial MCP update at a solution, on
# ncvreg's standardized scale (mean zero, mean square one, which equals
# sparsenal's), with IRLS weights w = mu (1 - mu) at the solution.
ncv_fixed_point_residual <- function(pr, a0, beta, lam, gamma) {
  b <- beta * pr$scale
  eta <- a0 + drop(pr$Xs %*% b) + sum(pr$center * beta)
  mu <- stats::plogis(eta)
  w <- mu * (1 - mu)
  v <- as.numeric(crossprod(pr$Xs^2, w)) / pr$n
  z <- v * b + as.numeric(crossprod(pr$Xs, pr$y - mu)) / pr$n
  max(abs(b - ncv_mcp_update(z, lam, gamma, v))) / (1 + max(abs(b)))
}
