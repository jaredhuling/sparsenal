# Weight freezing in direct mode (n > p): route equivalence must survive frozen
# curvature (exact gradient + same KKT stop), including offset/prior weights
# and a separable case (line-search/refresh interplay).

test_that("direct (frozen) matches irls with offset and prior weights", {
  withr::local_envvar(c(SSNAL_GLM_ACTIVE_NEWTON = "0"))   # the coordinate-descent engine
  set.seed(8)
  n <- 250; p <- 30
  x <- matrix(rnorm(n * p), n, p)
  off <- runif(n, -0.5, 0.5)
  pw <- runif(n, 0.5, 2)
  y <- rbinom(n, 1, binomial()$linkinv(0.2 + x[, 1] + off))
  f0 <- sparsenal(x, y, family = "binomial", offset = off, weights = pw)
  lam <- f0$lambda[seq_len(min(20, length(f0$lambda)))]
  fi <- sparsenal(x, y, family = "binomial", control = list(glm_method = "irls"),
                  lambda = lam, offset = off, weights = pw, tol = 1e-9)
  fd <- sparsenal(x, y, family = "binomial", control = list(glm_method = "direct"),
                  lambda = lam, offset = off, weights = pw, tol = 1e-9)
  k <- floor(length(lam) * 0.6)
  expect_lt(max(abs(fd$beta[, k] - fi$beta[, k])), 1e-6)
})

test_that("direct (frozen) survives a separable design", {
  withr::local_envvar(c(SSNAL_GLM_ACTIVE_NEWTON = "0"))   # the coordinate-descent engine
  set.seed(9)
  n <- 80; p <- 12
  x <- matrix(rnorm(n * p), n, p)
  y <- as.numeric(x[, 1] > 0)            # perfectly separable in x1
  f <- sparsenal(x, y, family = "binomial", control = list(glm_method = "direct"))
  expect_true(all(is.finite(f$beta)))
  expect_true(all(is.finite(f$a0)))
})
