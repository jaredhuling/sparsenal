# Poisson/log end-to-end: external oracle = glmnet (family = "poisson").

test_that("poisson matches glmnet on both glm_methods", {
  skip_if_not_installed("glmnet")
  set.seed(11)
  n <- 400; p <- 50
  x <- matrix(rnorm(n * p), n, p)
  y <- rpois(n, exp(0.2 + 0.5 * x[, 1] - 0.3 * x[, 2]))
  g <- glmnet::glmnet(x, y, family = "poisson", standardize = TRUE, thresh = 1e-10)
  k <- floor(length(g$lambda) * 0.6)
  for (m in c("irls", "direct")) {
    f <- sparsenal(x, y, family = "poisson", control = list(glm_method = m),
                   lambda = g$lambda, tol = 1e-9)
    expect_lt(max(abs(c(f$a0[k], f$beta[, k]) - as.numeric(coef(g)[, k]))),
              1.5e-4)
  }
})

test_that("poisson with log-exposure offset matches glmnet", {
  skip_if_not_installed("glmnet")
  set.seed(12)
  n <- 300; p <- 30
  x <- matrix(rnorm(n * p), n, p)
  expo <- runif(n, 0.5, 3)
  y <- rpois(n, expo * exp(0.1 + 0.6 * x[, 1]))
  g <- glmnet::glmnet(x, y, family = "poisson", offset = log(expo),
                      standardize = TRUE, thresh = 1e-10)
  f <- sparsenal(x, y, family = "poisson", control = list(glm_method = "direct"),
                 lambda = g$lambda, offset = log(expo), tol = 1e-9)
  k <- floor(length(g$lambda) * 0.6)
  expect_lt(max(abs(c(f$a0[k], f$beta[, k]) - as.numeric(coef(g)[, k]))),
            1.5e-4)
})

test_that("poisson handles many zero counts", {
  set.seed(13)
  n <- 300; p <- 25
  x <- matrix(rnorm(n * p), n, p)
  y <- rpois(n, exp(-1.5 + 0.4 * x[, 1]))      # mean ~0.22: mostly zeros
  expect_gt(mean(y == 0), 0.6)
  f <- sparsenal(x, y, family = "poisson", control = list(glm_method = "direct"))
  expect_true(all(is.finite(f$beta)))
  fi <- sparsenal(x, y, family = "poisson", control = list(glm_method = "irls"),
                  lambda = f$lambda[1:15], tol = 1e-9)
  fd <- sparsenal(x, y, family = "poisson", control = list(glm_method = "direct"),
                  lambda = f$lambda[1:15], tol = 1e-9)
  expect_lt(max(abs(fd$beta[, 10] - fi$beta[, 10])), 1e-6)
})

test_that("poisson lambda->0 limit matches glm()", {
  set.seed(14)
  n <- 200; p <- 5
  x <- matrix(rnorm(n * p), n, p)
  y <- rpois(n, exp(0.3 + 0.5 * x[, 1] - 0.4 * x[, 2]))
  f <- sparsenal(x, y, family = "poisson", control = list(glm_method = "direct"),
                 lambda = 1e-7, tol = 1e-10)
  fit0 <- glm(y ~ x, family = poisson())
  expect_lt(max(abs(c(f$a0[1], f$beta[, 1]) - as.numeric(coef(fit0)))), 1e-4)
})

test_that("poisson prior weights: route equivalence", {
  set.seed(15)
  n <- 250; p <- 20
  x <- matrix(rnorm(n * p), n, p)
  pw <- runif(n, 0.5, 2)
  y <- rpois(n, exp(0.2 + 0.5 * x[, 1]))
  f0 <- sparsenal(x, y, family = "poisson", weights = pw)
  lam <- f0$lambda[seq_len(min(15, length(f0$lambda)))]
  fi <- sparsenal(x, y, family = "poisson", control = list(glm_method = "irls"),
                  lambda = lam, weights = pw, tol = 1e-9)
  fd <- sparsenal(x, y, family = "poisson", control = list(glm_method = "direct"),
                  lambda = lam, weights = pw, tol = 1e-9)
  k <- floor(length(lam) * 0.6)
  expect_lt(max(abs(fd$beta[, k] - fi$beta[, k])), 1e-6)
})
