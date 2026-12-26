# Follow-ups to the objective-scale certificates (November 2026): the sharp
# quadratic curvature of the structured and Huber TWIN stages, the
# Fenchel-Young term of the GLM gap for non-canonical links, and the speed
# paths (native MCP re-solve from x_init, the group engine's Gram matrix).

test_that("the TWIN stage curvature is never below the supremum it bounds, also far past the mountain", {
  skip_on_cran()
  # Before November 2026 twin_kappa_sharp took the supremum on a 400-point
  # grid that stepped over the mountain near tau once t0 exceeded about
  # 84 tau (twin.b) or 110 tau (twin.a); at t0 = 1e3 tau (twin.b) it was 1e6
  # times too small. Exact supremum: r(t) = 2/(t - t0)^2 * int_{t0}^{t} (t - s)
  # rho''(s) ds in closed form per piece (no cancellation).
  r_exact <- function(t, t0, v, tau) {
    brk <- if (v == "a") c(0, 4 * tau / 3, Inf) else c(0, 1.5 * tau, 2 * tau, Inf)
    lo <- min(t, t0); hi <- max(t, t0); tot <- 0
    for (i in seq_len(length(brk) - 1)) {
      a <- max(lo, brk[i]); b <- min(hi, brk[i + 1]); if (!(b > a)) next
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
  for (tau in c(1, 0.15)) for (v in c("a", "b")) {
    knots <- if (v == "a") 4 * tau / 3 else c(1.5 * tau, 2 * tau)
    t0s <- c(tau * c(1 + 1e-7, 1.2, 3, 10, 50, 84, 86, 100, 110, 112, 150, 1e3, 1e4, 1e6),
             outer(knots, c(-1e-11, 0, 1e-11), function(k, e) k * (1 + e)))
    kap <- sparsenal:::.robust_twin_shape_cpp(t0s, if (v == "a") 0L else 1L, tau)$kappa_sharp
    sup <- vapply(t0s, function(t0) {
      ts <- c(seq(0, 3 * tau, length.out = 3001),
              as.vector(outer(knots, c(-1, 1) %o% 10^seq(-12, -1, by = 0.5), function(k, e) k * (1 + e))),
              t0 * (1 + c(-1, 1) %o% 10^seq(-6, -1, by = 0.5)), t0 + tau * 10^seq(-3, 8, length.out = 2001))
      ts <- ts[ts >= 0 & ts != t0]
      max(0, vapply(ts, r_exact, numeric(1), t0 = t0, v = v, tau = tau))
    }, numeric(1))
    expect_true(all(kap >= sup * (1 - 1e-9)), info = sprintf("twin.%s, tau %g: min ratio %.6f", v, tau, min(kap / sup)))
    # the same routine as the local-model certificate
    expect_equal(kap, sparsenal:::twin_kappa_majorant_cpp(t0s, if (v == "a") 0L else 1L, tau), tolerance = 1e-14)
  }
})

test_that("Gamma-log sparse group lasso points at the minimum are certified (Fenchel-Young term)", {
  # Before November 2026 the per-observation conjugate of the non-canonical
  # Gamma log loss was found by Newton steps with the Fisher curvature, which
  # converge only linearly there; an observation with y about 2 mu did not
  # reach its tolerance in 200 steps, and the gap fell back to (1 - theta) L,
  # leaving 27 of 100 exact points of this path uncertified.
  set.seed(20261107); n <- 80; p <- 40; tt <- seq(0, 1, length.out = p)
  basis <- sapply(1:5, function(k) exp(-((tt - k / 6)^2) / 0.02)); a <- matrix(rexp(n * 5), n, 5)
  x <- a %*% t(basis) + 1e-4 * matrix(rnorm(n * p), n, p); eta0 <- drop(scale(a %*% c(1, -2, 0.5, 1.5, -1)))
  yb <- rbinom(n, 1, plogis(1.5 * eta0)); y <- rgamma(n, shape = 5, rate = 5 / exp(0.5 * eta0))
  grp <- rep(1:10, each = 4); alpha <- 0.5
  fit <- sparsenal(x, y, family = Gamma(link = "log"), penalty = "sgl", groups = grp, alpha = alpha,
                   lambda.min.ratio = 1e-4, control = list(fdev = 0, devmax = 2))   # the whole sequence (points 62 to 100)
  expect_true(all(fit$certified))
  # the reported gap against the gap with the closed-form conjugate of
  # phi_i(t) = (t - log y_i + y_i e^{-t} - 1) / n, at the intercept refit
  s <- sparsenal:::standardize_inputs(x, y, TRUE); A <- s$Xs; w <- fit$group.weights
  soft <- function(z, c) sign(z) * pmax(abs(z) - c, 0)
  loss <- function(e) mean(e - log(y) + y * exp(-e) - 1)
  for (k in c(62, 80, 100)) {
    lam <- fit$lambda[k]; xh <- fit$beta[, k] * s$scale; ah <- fit$a0[k] + sum(s$center * fit$beta[, k])
    e0 <- ah + drop(A %*% xh)
    F0 <- loss(e0) + lam * (alpha * sum(abs(xh)) + (1 - alpha) * sum(w * tapply(xh, grp, function(u) sqrt(sum(u^2)))))
    er <- log(mean(y * exp(-drop(A %*% xh)))) + drop(A %*% xh)
    u <- (1 - y * exp(-er)) / n; g <- drop(crossprod(A, u)); c1 <- alpha * lam; th <- 1
    for (G in unique(grp)) {
      j <- grp == G; c2 <- (1 - alpha) * lam * w[G]
      f <- function(t) sqrt(sum(soft(t * g[j], c1)^2)) - c2
      if (f(1) > 0) th <- min(th, stats::uniroot(f, c(0, 1), tol = 1e-15)$root)
    }
    lin <- sum(vapply(unique(grp), function(G) { j <- grp == G
      max(0, c1 * sum(abs(xh[j])) + (1 - alpha) * lam * w[G] * sqrt(sum(xh[j]^2)) + th * sum(xh[j] * g[j])) }, 0))
    v <- th * u; sv <- log(y / (1 - n * v))
    fy <- sum((er - log(y) + y * exp(-er) - 1) / n + v * sv - (sv - log(y) + y * exp(-sv) - 1) / n - v * er)
    gapR <- (loss(e0) - loss(er) + fy + lin) / F0
    expect_lt(abs(fit$gap[k] - gapR), 1e-9 + 1e-6 * gapR)
  }
})

test_that("the Gaussian MCP entry restarts from x_init, and wide paths certify without refinement", {
  set.seed(20261115); n <- 100; p <- 600
  x <- matrix(rnorm(n * p), n, p); y <- drop(x[, 1:10] %*% rep(c(1, -1), 5)) + rnorm(n)
  fit <- sparsenal(x, y, penalty = "mcp", gamma = 3, control = list(fdev = 0, devmax = 2))   # the whole sequence
  expect_true(all(fit$certified))
  expect_true(all(fit$local_gap <= fit$tol))
  s <- sparsenal:::.gaussian_standardize(x, y, TRUE, NULL)
  A <- s$Xs / sqrt(n); b <- s$yc / sqrt(n); k <- length(fit$lambda) - 5L
  xk <- fit$beta[, k] * s$scale
  r <- sparsenal:::ssnal_mcp_path_cpp(A, b, fit$lambda[k], gamma = 3, sigma_init = 1, solver_code = 0L,
                                      tol = 1e-9, x_init = xk)
  expect_lte(r$kkt[1], 1e-9)
  expect_lt(max(abs(r$beta[, 1] - xk)), 1e-4 * (1 + max(abs(xk))))
})

test_that("the group engine hands its Gram matrix to the certificate", {
  set.seed(20261116); n <- 300; p <- 40
  x <- matrix(rnorm(n * p), n, p); y <- drop(x[, 1:8] %*% rep(c(1, -1), 4)) + rnorm(n)
  grp <- rep(1:10, each = 4)
  s <- sparsenal:::.gaussian_standardize(x, y, TRUE, NULL)
  A <- s$Xs / sqrt(n); b <- s$yc / sqrt(n)
  r <- sparsenal:::group_mcp_bcd_path_cpp(A, b, c(0.2, 0.1), group_id = as.integer(grp - 1L),
                                          weights = sqrt(rep(4, 10)), gamma = 3, tol = 1e-6)
  expect_equal(r$gram, crossprod(A), tolerance = 1e-12)
  expect_equal(as.numeric(r$Atb), as.numeric(crossprod(A, b)), tolerance = 1e-12)
  gram <- list(gram = crossprod(A), Atb = as.numeric(crossprod(A, b)), bb = sum(b^2))
  for (pen in c("groupmcp", "grouptwin.b")) {
    fit <- sparsenal(x, y, penalty = pen, groups = grp)
    expect_null(fit$gram)
    expect_gt(sum(fit$certified), 0.9 * length(fit$lambda))
    # the gap in Gram arithmetic agrees with the gap computed with A itself
    cargs <- sparsenal:::.coef_args(pen, p, as.integer(grp - 1L), fit$group.weights, gamma = 3, tau = 0.15)
    bs <- fit$beta * s$scale
    g_gram <- sparsenal:::.coef_certify_gaussian(A, s, b, fit$lambda, bs, fit$kkt, cargs, fit$tol,
                                                 polish = FALSE, gram = gram)$gap
    g_A <- sparsenal:::.coef_certify_gaussian(A, s, b, fit$lambda, bs, fit$kkt, cargs, fit$tol,
                                              polish = FALSE)$gap
    expect_true(all(is.finite(g_A) & is.finite(g_gram)), info = pen)
    expect_lt(max(abs(g_gram - g_A)), 1e-9, label = pen)
    expect_true(all(abs(fit$local_gap - g_A)[!fit$polished] < 1e-9), info = pen)
  }
})
