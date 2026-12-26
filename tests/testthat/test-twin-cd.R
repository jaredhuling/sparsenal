twin_rho <- function(pen, tau) switch(pen,
  twin.a = function(b) { b <- abs(b); ifelse(b == 0, 0, ifelse(b <= 4 * tau / 3, 1 - ((b - tau) / tau)^2, 32 * tau / (27 * b))) },
  twin.b = function(b) { b <- abs(b); ifelse(b == 0, 0, ifelse(b < 1.5 * tau, 1 - ((b - tau) / tau)^2,
                         ifelse(b <= 2 * tau, ((b - 2 * tau) / tau)^2 + 0.5, 0.5))) })

# Largest decrease of the true objective available by moving ONE standardized
# coefficient (grid search, intercept re-optimized for GLMs). Zero at a
# coordinate-wise optimum.
twin_best_coordinate_gain <- function(fit, x, y, family, pen, tau, grid = seq(-3, 3, length.out = 301)) {
  m <- colMeans(x); s <- sqrt(colMeans(sweep(x, 2, m)^2)); n <- nrow(x)
  xs <- sweep(sweep(x, 2, m), 2, s, "/"); rho <- twin_rho(pen, tau)
  loss <- switch(family,
    gaussian = function(e) mean((y - e)^2) / 2,
    binomial = function(e) mean(log1p(exp(-abs(e))) + pmax(e, 0) - y * e),
    poisson  = function(e) mean(exp(e) - y * e))
  vapply(seq_along(fit$lambda), function(j) {
    b <- fit$beta[, j] * s; a0 <- fit$a0[j] + sum(fit$beta[, j] * m); lam <- fit$lambda[j]
    e0 <- a0 + drop(xs %*% b)
    best_loss <- function(e) optimize(function(d) loss(e + d), c(-3, 3), tol = 1e-12)$objective
    F0 <- best_loss(e0) + lam * sum(rho(b))
    gain <- 0
    for (k in seq_along(b)) for (v in c(0, grid)) {
      Fv <- best_loss(e0 + xs[, k] * (v - b[k])) + lam * (sum(rho(b)) - rho(b[k]) + rho(v))
      gain <- max(gain, F0 - Fv)
    }
    gain
  }, numeric(1))
}

test_that("Gaussian TWIN coordinate descent certifies coordinate-wise optima", {
  skip_on_cran()
  set.seed(20261015)
  for (shape in list(c(150, 20), c(60, 120))) {
    n <- shape[1]; p <- shape[2]
    x <- matrix(rnorm(n * p), n, p); y <- drop(x[, 1:3] %*% c(1, -0.8, 0.6)) + rnorm(n)
    for (pen in c("twin.a", "twin.b")) {
      fit <- sparsenal(x, y, penalty = pen, tau = 0.15, nlambda = 8, tol = 1e-7)
      expect_true(all(fit$certified), info = paste(pen, n, p))
      expect_gt(sum(fit$diagnostics$cd_sweeps), 0)
      if (p <= 20) expect_lt(max(twin_best_coordinate_gain(fit, x, y, "gaussian", pen, 0.15)), 1e-8)
    }
  }
})

test_that("GLM TWIN coordinate descent certifies true coordinate-wise optima", {
  skip_on_cran()
  set.seed(20261016)
  n <- 200; p <- 15
  x <- matrix(rnorm(n * p), n, p); eta <- drop(x[, 1:3] %*% c(0.8, -0.6, 0.5))
  ys <- list(binomial = rbinom(n, 1, plogis(eta)), poisson = rpois(n, exp(0.5 + 0.5 * eta)))
  for (fam in names(ys)) for (pen in c("twin.a", "twin.b")) {
    fit <- suppressWarnings(sparsenal(x, ys[[fam]], family = fam, penalty = pen, tau = 0.15,
                                      nlambda = 6, tol = 1e-6))
    expect_true(all(fit$certified), info = paste(fam, pen))
    expect_gt(sum(fit$diagnostics$cd_sweeps), 0)
    expect_lt(max(twin_best_coordinate_gain(fit, x, ys[[fam]], fam, pen, 0.15,
                                            grid = seq(-3, 3, length.out = 121))), 1e-6)
  }
  # glm_method = "direct" keeps the previous route.
  fd <- suppressWarnings(sparsenal(x, ys$binomial, family = "binomial", penalty = "twin.a",
                                   tau = 0.15, nlambda = 4, control = list(glm_method = "direct")))
  expect_true(all(is.finite(fd$kkt)))
})

test_that("cross-validation folds resolve the same default GLM route as the full fit", {
  set.seed(20261017)
  n <- 150; p <- 12
  x <- matrix(rnorm(n * p), n, p); y <- rbinom(n, 1, plogis(drop(x[, 1:2] %*% c(1, -1))))
  for (pen in c("mcp", "twin.a")) {
    cv <- suppressWarnings(cv.sparsenal(x, y, family = "binomial", penalty = pen, nlambda = 6,
                                        nfolds = 3, parallel = FALSE))
    expect_false(cv$sparsenal.fit$fit_spec$glm_method_supplied)
    for (s in cv$fold_diagnostics$specifications) expect_false(s$glm_method_supplied)
    for (d in cv$fold_diagnostics$paths) expect_gt(sum(d$cd_sweeps), 0)
  }
})

test_that("internal exp-shape scalar prox is a stable, monotone global minimizer at large t", {
  # With t large the root bracket starts near t / (8 tau); a one-sided Newton
  # convergence once returned the bracket midpoint, flipping the prox to 0.
  tau <- log(2) * 0.05
  rho <- function(b) { u <- exp(-abs(b) / tau); u * (1 - u) }
  for (t in c(1e-2, 1, 1e6, 1e10, 2.3e12)) {
    z <- seq(0.05, 3, length.out = 400)
    pr <- sparsenal:::.twin_prox_check(z, 2L, tau, t)$prox
    expect_true(all(diff(pr) >= -1e-12), info = paste("monotone, t =", t))
    for (k in seq(1, 400, by = 37)) {
      grid <- c(0, seq(1e-6, z[k] + 5, length.out = 20001))
      best <- min(0.5 * (grid - z[k])^2 + t * rho(grid))
      expect_lte(0.5 * (pr[k] - z[k])^2 + t * rho(pr[k]), best + 1e-9 * (1 + best))
    }
    zz <- z[200] + (0:5) * 1e-13
    expect_lt(diff(range(sparsenal:::.twin_prox_check(zz, 2L, tau, t)$prox)), 1e-9)
  }
})

test_that("TWIN binomial paths on separable data do not carry saturated points up the path", {
  # p > n binomial data are separable; twin.a's penalty vanishes as |b| -> inf,
  # so the objective has no minimizer and a diverging separating point has the
  # lowest objective at every lambda. The backward pass once spread such a point
  # to the top of the path.
  set.seed(20261019)
  n <- 80; p <- 300
  x <- matrix(rnorm(n * p), n, p); y <- rbinom(n, 1, plogis(drop(x[, 1:3] %*% c(1, -1, 0.8))))
  fit <- suppressWarnings(sparsenal(x, y, family = "binomial", penalty = "twin.a", tau = 0.15,
                                    nlambda = 30, tol = 1e-6))
  dr <- 1 - fit$deviance / fit$nulldev
  expect_true(all(fit$beta[, 1] == 0))
  expect_true(all(dr[-length(dr)] <= 0.999))   # only the last kept point may be saturated
  # explicit grid (devmax off): unsaturated rungs stay unsaturated and bounded
  fe <- suppressWarnings(sparsenal(x, y, family = "binomial", penalty = "twin.a", tau = 0.15,
                                   lambda = fit$lambda, tol = 1e-6))
  dre <- 1 - fe$deviance / fe$nulldev
  expect_equal(dre[1:3], dr[1:3], tolerance = 1e-6)
  expect_lt(max(abs(as.matrix(fe$beta)[, dre <= 0.999])), 50)
})

test_that("TWIN GLM paths start at the true-loss zero threshold", {
  skip_on_cran()
  set.seed(20261020)
  n <- 80; p <- 200
  x <- matrix(rnorm(n * p), n, p); y <- rpois(n, exp(0.5 * drop(x[, 1:3] %*% c(0.8, -0.6, 0.5))))
  for (pen in c("twin.a", "twin.b")) {
    fit <- sparsenal(x, y, family = "poisson", penalty = pen, tau = 0.15, nlambda = 20, tol = 1e-6)
    expect_true(all(fit$beta[, 1] == 0))
    expect_true(all(fit$certified))
    expect_gt(max(colSums(as.matrix(fit$beta) != 0)), 0)
    # the first point is a coordinate-wise optimum of the true objective
    expect_lt(twin_best_coordinate_gain(fit, x, y, "poisson", pen, 0.15,
                                        grid = seq(-3, 3, length.out = 121))[1], 1e-8)
  }
  # the exp shape is no longer offered
  expect_error(sparsenal(x, y, family = "poisson", penalty = "twin.exp"))
})

test_that("internal (h, w) TWIN shape: prox is a global argmin and h = 2, w = 1 is twin.b", {
  tau <- 0.15
  old <- sparsenal:::.twin_set_shape(2, 1)
  on.exit(sparsenal:::.twin_set_shape(old[1], old[2]), add = TRUE)
  z <- seq(0.01, 1.2, length.out = 300)
  for (t in c(0.002, 0.02, 0.2)) {
    expect_equal(sparsenal:::.twin_prox_check(z, 3L, tau, t)$prox,
                 sparsenal:::.twin_prox_check(z, 1L, tau, t)$prox, tolerance = 1e-12)
  }
  for (hw in list(c(1, 1), c(1.5, 0.5), c(3, 2), c(5, 1))) {
    sparsenal:::.twin_set_shape(hw[1], hw[2])
    h <- hw[1]; w <- hw[2]; e <- tau * (1 + w); m <- tau * (1 + w / 2); cc <- 2 * (h - 1) / h / (w * tau)^2
    rho <- function(b) ifelse(b == 0, 0, ifelse(b <= tau, 1 - ((b - tau) / tau)^2,
      ifelse(b <= m, 1 - cc * (b - tau)^2, ifelse(b <= e, 1 / h + cc * (e - b)^2, 1 / h))))
    for (t in c(0.002, 0.02, 0.2)) {
      pr <- sparsenal:::.twin_prox_check(z, 3L, tau, t)$prox
      expect_true(all(diff(pr) >= -1e-12), info = paste(hw, t))
      grid <- c(0, seq(1e-6, 2, length.out = 20001))
      for (k in seq(1, 300, by = 23)) {
        best <- min(0.5 * (grid - z[k])^2 + t * rho(grid))
        expect_lte(0.5 * (pr[k] - z[k])^2 + t * rho(pr[k]), best + 1e-9, label = paste(hw, t, k))
      }
    }
  }
})
