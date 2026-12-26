test_that("irls and direct modes agree on a logistic path (route-equivalence)", {
  set.seed(1); n <- 400; p <- 80
  x <- matrix(rnorm(n * p), n, p)
  y <- rbinom(n, 1, plogis(0.3 + x[, 1] - x[, 2]))
  fi <- sparsenal(x, y, family = "binomial", control = list(glm_method = "irls"),   tol = 1e-10)
  fd <- sparsenal(x, y, family = "binomial", control = list(glm_method = "direct"), tol = 1e-10,
                  lambda = fi$lambda)
  k <- floor(length(fi$lambda) * 0.6)
  expect_lt(max(abs(c(fi$a0[k], fi$beta[, k]) - c(fd$a0[k], fd$beta[, k]))), 1e-5)
})

test_that("direct mode matches glmnet on a logistic path (n>p and wide)", {
  skip_if_not_installed("glmnet")
  for (dim in list(c(600, 80), c(150, 400))) {
    n <- dim[1]; p <- dim[2]
    set.seed(2)
    x <- matrix(rnorm(n * p), n, p)
    y <- rbinom(n, 1, plogis(0.3 + x[, 1] - x[, 2]))
    g <- glmnet::glmnet(x, y, family = "binomial", standardize = TRUE, thresh = 1e-12)
    fd <- sparsenal(x, y, family = "binomial", control = list(glm_method = "direct"),
                    lambda = g$lambda, tol = 1e-10)
    k <- floor(length(g$lambda) * 0.6)
    err <- max(abs(c(fd$a0[k], fd$beta[, k]) - as.numeric(coef(g)[, k])))
    expect_lt(err, 5e-3)
  }
})

test_that("direct mode satisfies GLM-KKT (standardized per-column threshold)", {
  set.seed(3); n <- 500; p <- 120
  x <- matrix(rnorm(n * p), n, p)
  y <- rbinom(n, 1, plogis(0.3 + x[, 1] - x[, 2]))
  fd <- sparsenal(x, y, family = "binomial", control = list(glm_method = "direct"), tol = 1e-10)
  k <- floor(length(fd$lambda) * 0.6)
  ctr <- colMeans(x); sc <- sqrt(colMeans(sweep(x, 2, ctr)^2))
  beta <- fd$beta[, k]; eta <- fd$a0[k] + as.numeric(x %*% beta)
  mu <- plogis(eta); gg <- as.numeric(crossprod(x, mu - y)) / n
  nz <- beta != 0
  r <- max(if (any(nz)) max(abs(gg[nz] + fd$lambda[k] * sc[nz] * sign(beta[nz]))) else 0,
           if (any(!nz)) max(pmax(abs(gg[!nz]) - fd$lambda[k] * sc[!nz], 0)) else 0)
  expect_lt(r, 1e-5)
})

test_that("direct mode handles offset, prior weights, and separable data", {
  set.seed(4); n <- 400; p <- 60
  x <- matrix(rnorm(n * p), n, p)
  y <- rbinom(n, 1, plogis(0.3 + x[, 1] - x[, 2]))
  off <- rnorm(n, 0, 0.3); wts <- runif(n, 0.5, 2)
  expect_silent(sparsenal(x, y, family = "binomial", control = list(glm_method = "direct"),
                          offset = off, weights = wts, tol = 1e-9))
  # separable: perfectly predictable y must not NaN (step-halving engages)
  ys <- as.numeric(x[, 1] > 0)
  fs <- sparsenal(x, ys, family = "binomial", control = list(glm_method = "direct"), tol = 1e-8)
  expect_true(all(is.finite(fs$beta)))
  expect_true(all(is.finite(fs$a0)))
})
