# Certified points of the sparse group lasso must be within tol (relative) of
# the minimum, and certified points of the nonconvex coefficient penalties
# must not be improvable by more than tol (relative) by a majorize-minimize
# step. Before October 2026 these certificates were the normalized
# stationarity residuals alone; on near-collinear designs they passed group
# and sparse group lasso points up to 11 percent above the minimum, and MCP
# and group TWIN points that one majorize-minimize step lowered by up to 17
# percent (synthetic "spectra" design below).
# The certificates now also require the relative gap of a convex local model
# (inst/include/coef_certificate.h), and failing points are refined.

coef_spectra <- function(n = 60, p = 40, noise = 1e-4, seed = 20261101) {
  set.seed(seed)
  tt <- seq(0, 1, length.out = p)
  basis <- sapply(1:5, function(k) exp(-((tt - k / 6)^2) / 0.02))
  a <- matrix(rexp(n * 5), n, 5)
  x <- a %*% t(basis) + noise * matrix(rnorm(n * p), n, p)
  eta <- drop(a %*% c(1, -2, 0.5, 1.5, -1))
  list(x = x, y = eta + 0.1 * rnorm(n), eta = eta)
}
coef_groups <- rep(1:10, each = 4)

coef_scaled <- function(x, y) {
  n <- nrow(x)
  s <- sqrt(colMeans(sweep(x, 2, colMeans(x))^2))
  list(A = scale(x, center = TRUE, scale = s) / sqrt(n), b = (y - mean(y)) / sqrt(n), s = s)
}

coef_gnorm <- function(v, grp) as.numeric(tapply(v, grp, function(u) sqrt(sum(u^2))))

coef_rho <- function(u, tt, v) if (v == "a")
  ifelse(u <= 0, 0, ifelse(u <= 4 * tt / 3, 1 - ((u - tt) / tt)^2, (32 * tt / 27) / u)) else
  ifelse(u <= 0, 0, ifelse(u < 1.5 * tt, 1 - ((u - tt) / tt)^2, ifelse(u <= 2 * tt, ((u - 2 * tt) / tt)^2 + .5, .5)))
coef_drho <- function(u, tt, v) if (v == "a")
  ifelse(u <= 4 * tt / 3, -2 * (u - tt) / tt^2, -(32 * tt / 27) / u^2) else
  ifelse(u < 1.5 * tt, -2 * (u - tt) / tt^2, ifelse(u <= 2 * tt, 2 * (u - 2 * tt) / tt^2, 0))
# Sharp quadratic majorizer curvature on fine grids (including the mountain),
# inflated by 2 percent.
coef_kappa <- function(t0, tt, v) {
  s <- unique(c(seq(0, max(t0, 2 * tt) + 8 * tt, length.out = 20001), seq(0, 2.5 * tt, length.out = 5001)))
  d <- s - t0; k <- abs(d) > 1e-4 * max(tt, t0)
  1.02 * max(0, 2 * (coef_rho(s[k], tt, v) - coef_rho(t0, tt, v) - coef_drho(t0, tt, v) * d[k]) / d[k]^2)
}

# Penalty (scaled coordinates) of the fit's objective.
coef_penalty <- function(x, P) with(P, switch(type,
  sgl = lam * (alpha * sum(abs(x)) + (1 - alpha) * sum(w * coef_gnorm(x, grp))),
  mcp = { u <- abs(x); sum(ifelse(u <= 3 * lam, lam * u - u^2 / 6, 1.5 * lam^2)) },
  groupmcp = { t <- coef_gnorm(x, grp); mu <- lam * w; sum(ifelse(t <= 3 * mu, mu * t - t^2 / 6, 1.5 * mu^2)) },
  ssl = { u <- abs(x); ls <- log(theta) + log(lam1) - lam1 * u; lp <- log1p(-theta) + log(lam) - lam * u
    m <- pmax(ls, lp); sum(log(theta * lam1 + (1 - theta) * lam) - m - log(exp(ls - m) + exp(lp - m))) / n },
  grouptwin = lam * sum(w * coef_rho(coef_gnorm(x, grp), tau, var))))

# CVXR expression of the convex local model's penalty at xh (the penalty
# itself for the sparse group lasso).
coef_model_expr <- function(bv, xh, P) with(P, {
  if (!type %in% c("mcp", "ssl")) { G <- sort(unique(grp)); idx <- lapply(G, function(g) which(grp == g)) }
  switch(type,
    sgl = alpha * lam * CVXR::p_norm(bv, 1) +
      (1 - alpha) * lam * Reduce(`+`, lapply(seq_along(G), function(k) w[k] * CVXR::p_norm(bv[idx[[k]]], 2))),
    mcp = CVXR::sum_entries(pmax(lam - abs(xh) / 3, 0) * abs(bv)),
    ssl = { u <- abs(xh); ls <- log(theta) + log(lam1) - lam1 * u; lp <- log1p(-theta) + log(lam) - lam * u
      ps <- 1 / (1 + exp(lp - ls)); CVXR::sum_entries((lam1 * ps + lam * (1 - ps)) / n * abs(bv)) },
    groupmcp = { cg <- pmax(lam * w - coef_gnorm(xh, grp) / 3, 0)
      Reduce(`+`, lapply(seq_along(G), function(k) cg[k] * CVXR::p_norm(bv[idx[[k]]], 2))) },
    grouptwin = { t <- coef_gnorm(xh, grp)
      Reduce(`+`, lapply(seq_along(G), function(k) {
        if (t[k] <= tau) lam * w[k] * (if (t[k] == 0) 2 / tau else coef_drho(t[k], tau, var)) * CVXR::p_norm(bv[idx[[k]]], 2)
        else lam * w[k] * (coef_drho(t[k], tau, var) * sum(xh[idx[[k]]] / t[k] * bv[idx[[k]]]) +
                           coef_kappa(t[k], tau, var) / 2 * CVXR::sum_squares(bv[idx[[k]]] - xh[idx[[k]]])) })) })
})

coef_solve <- function(A, b, xh, P) {
  bv <- CVXR::Variable(ncol(A))
  pr <- CVXR::Problem(CVXR::Minimize(CVXR::sum_squares(b - A %*% bv) / 2 + coef_model_expr(bv, xh, P)))
  suppressWarnings(CVXR::psolve(pr, solver = "CLARABEL", tol_gap_abs = 1e-12, tol_gap_rel = 1e-12, tol_feas = 1e-12))
  as.numeric(CVXR::value(bv))
}
coef_F <- function(A, b, x, P) sum((A %*% x - b)^2) / 2 + coef_penalty(x, P)

# Relative decrease of F over `steps` exact majorize-minimize steps from xh.
coef_mm_decrease <- function(A, b, xh, P, steps = 1) {
  F0 <- coef_F(A, b, xh, P); x <- xh; Fc <- F0
  for (s in seq_len(steps)) {
    z <- coef_solve(A, b, x, P); Fz <- coef_F(A, b, z, P)
    if (!(Fz < Fc)) break
    x <- z; Fc <- Fz
  }
  (F0 - Fc) / F0
}

coef_path <- function(d, ratio = 1e-6, n = 30, ...) {
  lmax <- max(suppressWarnings(do.call(sparsenal, exported_args(list(d$x, d$y, nlambda = 2, ...))))$lambda)
  suppressWarnings(do.call(sparsenal, exported_args(list(d$x, d$y, lambda = lmax * exp(seq(0, log(ratio), length.out = n)), ...))))
}

test_that("certified group and sparse group lasso points match an exact solver", {
  skip_on_cran()
  skip_if_not_installed("CVXR")
  d <- coef_spectra(); sp <- coef_scaled(d$x, d$y)
  for (alpha in c(0, 0.5)) {
    fit <- coef_path(d, penalty = "sgl", groups = coef_groups, alpha = alpha)
    expect_true(sum(fit$certified) >= 25)
    expect_true(all(fit$gap[fit$certified] <= 1e-6))
    expect_identical(fit$diagnostics$relative_gap, fit$gap)
    expect_type(fit$polished, "logical")
    P <- list(type = "sgl", alpha = alpha, w = fit$group.weights, grp = coef_groups)
    excess <- vapply(which(fit$certified), function(k) {
      P$lam <- fit$lambda[k]; xh <- fit$beta[, k] * sp$s
      Fr <- coef_F(sp$A, sp$b, coef_solve(sp$A, sp$b, xh, P), P)
      (coef_F(sp$A, sp$b, xh, P) - Fr) / Fr
    }, numeric(1))
    expect_true(all(excess <= 1e-6), info = sprintf("alpha %g: worst %.2e", alpha, max(excess)))
    expect_equal(fit$objective, vapply(seq_along(fit$lambda), function(k) {
      P$lam <- fit$lambda[k]; coef_F(sp$A, sp$b, fit$beta[, k] * sp$s, P) }, numeric(1)), tolerance = 1e-9)
  }
})

test_that("the sparse group lasso gap is the same on sparse storage", {
  d <- coef_spectra()
  fit <- coef_path(d, penalty = "sgl", groups = coef_groups, alpha = 0.5)
  fs <- suppressWarnings(sparsenal(methods::as(d$x, "CsparseMatrix"), d$y, penalty = "sgl",
                                   groups = coef_groups, alpha = 0.5, lambda = fit$lambda))
  expect_true(all(fs$gap[fs$certified] <= 1e-6))
  both <- fit$certified & fs$certified
  expect_true(sum(both) >= 25)
  expect_equal(fs$objective[both], fit$objective[both], tolerance = 2e-6)
})

test_that("certified MCP and group TWIN points pass a majorize-minimize descent check", {
  skip_on_cran()
  skip_if_not_installed("CVXR")
  d <- coef_spectra(); sp <- coef_scaled(d$x, d$y)
  # MCP: the certificate bounds one majorize-minimize (local linear
  # approximation) step. (A stationary point can still be a saddle, from
  # which a perturbed descent escapes; that is not checked here.)
  fit <- coef_path(d, penalty = "mcp", gamma = 3)
  expect_true(sum(fit$certified) >= 25)
  expect_true(all(fit$local_gap[fit$certified] <= 1e-6))
  expect_identical(fit$diagnostics$relative_local_gap, fit$local_gap)
  dec <- vapply(which(fit$certified), function(k) coef_mm_decrease(sp$A, sp$b, fit$beta[, k] * sp$s,
    list(type = "mcp", lam = fit$lambda[k])), numeric(1))
  expect_true(all(dec <= 1e-6), info = sprintf("MCP: worst %.2e", max(dec)))
  # group TWIN (twin.b): three steps, which the Newton finish of the
  # refinement covers as well
  fit <- coef_path(d, penalty = "grouptwin.b", groups = coef_groups)
  expect_true(sum(fit$certified) >= 20)
  expect_true(all(fit$local_gap[fit$certified] <= 1e-6))
  dec <- vapply(which(fit$certified), function(k) coef_mm_decrease(sp$A, sp$b, fit$beta[, k] * sp$s,
    list(type = "grouptwin", lam = fit$lambda[k], tau = fit$tau, var = "b", w = fit$group.weights,
         grp = coef_groups), steps = 3), numeric(1))
  expect_true(all(dec <= 1e-6), info = sprintf("group TWIN: worst %.2e", max(dec)))
})

test_that("the other nonconvex coefficient penalties report and require the local gap", {
  skip_on_cran()
  d <- coef_spectra()
  for (pen in c("ssl", "twin.a", "twin.b", "groupmcp", "grouptwin.a")) {
    fit <- if (pen == "ssl") suppressWarnings(sparsenal(d$x, d$y, penalty = "ssl", nlambda = 30)) else
      coef_path(d, penalty = pen, groups = if (grepl("^group", pen)) coef_groups)
    expect_true(sum(fit$certified) >= 20, info = pen)
    expect_true(all(fit$local_gap[fit$certified] <= 1e-6), info = pen)
    expect_true(all(fit$kkt[fit$certified] <= 1e-6), info = pen)
    expect_null(fit$gap)
  }
  # MCP on sparse storage: the same certificate
  fs <- suppressWarnings(sparsenal(methods::as(d$x, "CsparseMatrix"), d$y, penalty = "mcp", gamma = 3,
                                   lambda = coef_path(d, penalty = "mcp", gamma = 3)$lambda))
  expect_true(all(fs$local_gap[fs$certified] <= 1e-6))
})

test_that("certified group MCP and SSL points pass a majorize-minimize descent check", {
  skip_on_cran()
  skip_if_not_installed("CVXR")
  d <- coef_spectra(); sp <- coef_scaled(d$x, d$y); n <- nrow(d$x)
  fit <- coef_path(d, penalty = "groupmcp", groups = coef_groups, gamma = 3)
  ks <- which(fit$certified)[seq(1, sum(fit$certified), length.out = 8)]
  dec <- vapply(ks, function(k) coef_mm_decrease(sp$A, sp$b, fit$beta[, k] * sp$s,
    list(type = "groupmcp", lam = fit$lambda[k], w = fit$group.weights, grp = coef_groups)), numeric(1))
  expect_true(all(dec <= 1e-6), info = sprintf("group MCP: worst %.2e", max(dec)))
  fit <- suppressWarnings(sparsenal(d$x, d$y, penalty = "ssl", nlambda = 30))
  ks <- which(fit$certified)[seq(1, sum(fit$certified), length.out = 8)]
  dec <- vapply(ks, function(k) coef_mm_decrease(sp$A, sp$b, fit$beta[, k] * sp$s,
    list(type = "ssl", lam = fit$lambda[k], lam1 = fit$lambda1, theta = fit$theta[k], n = n)), numeric(1))
  expect_true(all(dec <= 1e-6), info = sprintf("SSL: worst %.2e", max(dec)))
})

coef_binomial <- function(seed = 20261103) {
  set.seed(seed); n <- 80; p <- 40; tt <- seq(0, 1, length.out = p)
  basis <- sapply(1:5, function(k) exp(-((tt - k / 6)^2) / 0.02))
  a <- matrix(rexp(n * 5), n, 5)
  x <- a %*% t(basis) + 1e-4 * matrix(rnorm(n * p), n, p)
  eta <- drop(scale(a %*% c(1, -2, 0.5, 1.5, -1)))
  list(x = x, y = rbinom(n, 1, plogis(1.5 * eta)))
}

test_that("binomial group lasso and MCP certified points match exact references", {
  skip_on_cran()
  skip_if_not_installed("CVXR")
  d <- coef_binomial(); n <- nrow(d$x)
  s <- sparsenal:::standardize_inputs(d$x, d$y, TRUE)
  Fb <- function(x, a0, P) { eta <- a0 + drop(s$Xs %*% x)
    mean(log1p(exp(-abs(eta))) + pmax(eta, 0) - d$y * eta) + coef_penalty(x, P) }
  solve_b <- function(xh, P) {
    bv <- CVXR::Variable(ncol(s$Xs)); a <- CVXR::Variable(1); eta <- a + s$Xs %*% bv
    pr <- CVXR::Problem(CVXR::Minimize(CVXR::sum_entries(CVXR::logistic(eta) - d$y * eta) / n +
                                         coef_model_expr(bv, xh, P)))
    suppressWarnings(CVXR::psolve(pr, solver = "CLARABEL", tol_gap_abs = 1e-10, tol_gap_rel = 1e-10, tol_feas = 1e-10))
    list(x = as.numeric(CVXR::value(bv)), a0 = as.numeric(CVXR::value(a)),
         exact = identical(CVXR::status(pr), "optimal"))
  }
  # the end of the default lambda sequence, where the old certificate failed
  # (the whole sequence: the deviance rules can end the path earlier). The
  # last MCP points nearly separate the classes, with coefficients in the
  # thousands, and the reference solver is inaccurate there, so MCP uses points
  # along the whole path and only accurate references. The helpers have the
  # textbook gamma = 3.
  for (pen in c("group", "mcp")) {
    model <- if (pen == "group") list(penalty = "sgl", groups = coef_groups) else
      list(penalty = "mcp", gamma = 3, gamma_scale = "none")
    fit <- suppressWarnings(do.call(sparsenal, exported_args(c(list(d$x, d$y, family = binomial(), lambda_min_ratio = 1e-4, fdev = 0, devmax = 2), model))))
    g <- if (pen == "group") fit$gap else fit$local_gap
    expect_true(all(g[fit$certified] <= 1e-6), info = pen)
    ks <- intersect(which(fit$certified), if (pen == "group") 90:100 else seq(8, 100, by = 4))
    expect_true(length(ks) >= 8, info = pen)
    dec <- vapply(ks, function(k) {
      P <- list(type = if (pen == "group") "sgl" else "mcp", lam = fit$lambda[k], alpha = 0,
                w = fit$group.weights, grp = coef_groups)
      xh <- fit$beta[, k] * s$scale; ah <- fit$a0[k] + sum(s$center * fit$beta[, k])
      z <- solve_b(xh, P); Fz <- Fb(z$x, z$a0, P)
      if (!z$exact) return(NA_real_)
      (Fb(xh, ah, P) - Fz) / Fz
    }, numeric(1))
    dec <- dec[!is.na(dec)]
    expect_gte(length(dec), 8)
    expect_true(all(dec <= 1e-6), info = sprintf("%s: worst %.2e", pen, max(dec)))
  }
})

test_that("the TWIN majorizer curvature is at least the supremum it bounds, also at the knots", {
  skip_on_cran()
  # r(t) = 2 (rho(t) - rho(t0) - rho'(t0)(t - t0)) / (t - t0)^2 in the form
  # 2 / (t - t0)^2 * integral_{t0}^{t} (t - s) rho''(s) ds, in closed form per
  # piece and free of cancellation; rho'' is piecewise constant, and 2K/s^3 on twin.a's tail.
  tau <- 0.15
  r_exact <- function(t, t0, v) {
    brk <- if (v == "a") c(0, 4 * tau / 3, Inf) else c(0, 1.5 * tau, 2 * tau, Inf)
    lo <- min(t, t0); hi <- max(t, t0); tot <- 0
    for (i in seq_len(length(brk) - 1)) {
      a <- max(lo, brk[i]); b <- min(hi, brk[i + 1]); if (!(b > a)) next
      # integral_a^b (t - s) rho''(s) ds with (t - a), (t - b) of one sign:
      # constant c: c (b - a) ((t - a) + (t - b)) / 2; tail 2K/s^3:
      # 2K (b - a) (a (t - b) + b (t - a)) / (2 a^2 b^2)
      tot <- tot + if (v == "a" && i == 2) {
        K <- 32 * tau / 27
        2 * K * (b - a) * (a * (t - b) + b * (t - a)) / (2 * a^2 * b^2)
      } else {
        cc <- if (v == "a") -2 / tau^2 else c(-2 / tau^2, 2 / tau^2, 0)[i]
        cc * (b - a) * ((t - a) + (t - b)) / 2
      }
    }
    if (t < t0) tot <- -tot
    2 * tot / (t - t0)^2
  }
  for (v in c("a", "b")) {
    knots <- if (v == "a") 4 * tau / 3 else c(1.5 * tau, 2 * tau)
    # t0 > tau only (below, the certificate uses the linear model); tau itself
    # is where it switches, the other knots are the pieces of rho
    t0s <- c(tau * c(1 + c(1e-13, 1e-11, 1e-7), 1.01, 1.2, 3, 10, 100, 1e4), outer(knots, c(-1e-13, -1e-11, -1e-7, 0, 1e-13, 1e-11, 1e-7), function(k, e) k * (1 + e)))
    kap <- sparsenal:::twin_kappa_majorant_cpp(t0s, if (v == "a") 0L else 1L, tau)
    sup <- vapply(t0s, function(t0) {
      ts <- c(seq(0, 3 * tau, length.out = 3001), t0 * (1 + c(-1, 1) %o% 10^seq(-13, -1, by = 0.5)),
              as.vector(outer(knots, c(-1, 1) %o% 10^seq(-13, -1, by = 0.5), function(k, e) k * (1 + e))), seq(t0, t0 + 50 * tau, length.out = 2001),
              t0 + tau * 10^seq(-3, 7, length.out = 4001))
      ts <- ts[ts >= 0 & ts != t0]
      max(0, vapply(ts, r_exact, numeric(1), t0 = t0, v = v))
    }, numeric(1))
    expect_true(all(kap >= sup * (1 - 1e-9)), info = sprintf("twin.%s: min ratio %.6f", v, min(kap / sup)))
  }
})
