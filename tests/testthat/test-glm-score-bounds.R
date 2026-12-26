# Score bounds and single-precision products in the GLM lasso path
# (glm_active_newton.h) and in its certificate (glm_paths.cpp). They
# change which inner products are computed, not the solution or the checks.
.sb_data <- function(n, p, family, seed, rho = 0) {
  set.seed(seed)
  x <- sqrt(rho) * rnorm(n) + sqrt(1 - rho) * matrix(rnorm(n * p), n, p)
  eta <- drop(x[, 1:6] %*% rep(c(0.6, -0.5), 3))
  y <- switch(family, binomial = rbinom(n, 1, plogis(eta)), poisson = rpois(n, exp(eta / 2)),
              Gamma = rgamma(n, 2, 2 / exp(eta / 2)))
  list(x = x, y = y, w = runif(n, 0.5, 2))
}
.sb_family <- function(f) switch(f, binomial = binomial(), poisson = poisson(), Gamma = Gamma("log"))
.sb_plain <- function(...) withr::with_envvar(
  c(SSNAL_GLM_SCORE_BOUNDS = "0", SSNAL_GLM_SINGLE = "0"), sparsenal(...))

# Optimality residual from all scores, for the standardized coefficients.
.sb_kkt <- function(fit, x, y, w, family) {
  w <- w * length(y) / sum(w)
  m <- colSums(w * x) / sum(w)
  s <- sqrt(colSums(w * sweep(x, 2, m)^2) / sum(w))
  z <- sweep(sweep(x, 2, m), 2, s, "/")
  b <- as.matrix(fit$beta) * s
  mu <- family$linkinv(sweep(x %*% as.matrix(fit$beta), 2, fit$a0, "+"))
  r <- w * (mu - y) * family$mu.eta(family$linkfun(mu)) / family$variance(mu)
  g <- crossprod(z, r) / length(y)
  vapply(seq_along(fit$lambda), function(k) {
    v <- b[, k] - g[, k]
    d <- b[, k] - sign(v) * pmax(abs(v) - fit$lambda[k], 0)
    max(sqrt(sum(d^2)), abs(mean(r[, k]))) / (1 + sqrt(sum(b[, k]^2)) + sqrt(sum(g[, k]^2)))
  }, 0)
}

test_that("GLM lasso paths agree with a check of every score in double precision", {
  for (fam in c("binomial", "poisson", "Gamma")) for (d in list(c(120, 700), c(300, 260))) {
    z <- .sb_data(d[1], d[2], fam, 2701 + d[1])
    on <- sparsenal(z$x, z$y, family = .sb_family(fam), weights = z$w)
    off <- .sb_plain(z$x, z$y, family = .sb_family(fam), weights = z$w, lambda = on$lambda)
    expect_true(all(on$certified))
    k <- seq_along(off$lambda)
    expect_lt(max(abs(on$objective[k] - off$objective[k]) / abs(off$objective[k])), 1e-9)
  }
})

test_that("the reported residual is not below the residual from all scores", {
  z <- .sb_data(150, 900, "binomial", 2703)
  fit <- sparsenal(z$x, z$y, family = binomial(), weights = z$w)
  full <- .sb_kkt(fit, z$x, z$y, z$w, binomial())
  expect_true(all(full <= 1e-6))
  expect_true(all(fit$kkt >= full - 1e-9))
})

test_that("correlated and unscaled designs keep their certificates", {
  z <- .sb_data(200, 600, "binomial", 2704, rho = 0.9)
  fit <- sparsenal(z$x, z$y, family = binomial())
  expect_true(all(fit$certified))
  # Columns of very different size, without standardization.
  x <- sweep(z$x, 2, 10^rep(c(-3, 0, 3), length.out = 600), "*")
  on <- sparsenal(x, z$y, family = binomial(), standardize = FALSE, nlambda = 20)
  off <- .sb_plain(x, z$y, family = binomial(), standardize = FALSE, lambda = on$lambda)
  expect_equal(on$certified, off$certified)
  expect_lt(max(abs(on$objective - off$objective) / abs(off$objective)), 1e-6)
  # Values outside the range of single precision.
  big <- z$x; big[, 7] <- big[, 7] * 1e45
  f <- suppressWarnings(   # not certified at this scale
    sparsenal(big, z$y, family = binomial(), standardize = FALSE, lambda = c(0.2, 0.1)))
  expect_true(all(is.finite(f$objective)))
})

test_that("certificates of wide paths equal those from all scores", {
  z <- .sb_data(100, 2600, "binomial", 2705)
  fit <- sparsenal(z$x, z$y, family = binomial(), nlambda = 40)
  expect_true(all(fit$certified))
  # One point per call is certified from all scores.
  one <- vapply(seq(2, length(fit$lambda), 6), function(k)
    sparsenal(z$x, z$y, family = binomial(), lambda = fit$lambda[k])$objective, 0)
  expect_lt(max(abs(one / fit$objective[seq(2, length(fit$lambda), 6)] - 1)), 1e-6)
})
