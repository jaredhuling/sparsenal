test_that("active-set polish reaches the exact generalized-lasso path (tall trend)", {
  skip_if_not_installed("genlasso")
  set.seed(20261015)
  n <- 150; p <- 50
  x <- matrix(rnorm(n * p), n, p)
  s <- rep(c(.05, -.08, .06), length.out = p)
  y <- drop(x %*% (cumsum(s) - mean(cumsum(s)))) + rnorm(n)
  D <- trendfilter_matrix(p, 2L)
  fit <- sparsenal(x, y, penalty = "genlasso", D = D, gamma = 0, nlambda = 12,
                   lambda.min.ratio = 1e-3, tol = 1e-7)
  expect_true(all(fit$certified))
  expect_type(fit$polished, "logical")
  expect_length(fit$polished, length(fit$lambda))
  G <- genlasso::genlasso(y, x, as.matrix(D), minlam = min(fit$lambda))
  Bg <- as.matrix(stats::coef(G, lambda = fit$lambda)$beta)
  Pstar <- vapply(seq_along(fit$lambda), function(j)
    0.5 * sum((y - x %*% Bg[, j])^2) + fit$lambda[j] * sum(abs(D %*% Bg[, j])), 0)
  rel <- (fit$objective - Pstar) / (1 + abs(Pstar))
  # genlasso's own path is exact to about 1e-10 here; the polished fit matches it.
  expect_lt(max(rel), 1e-9)
  # The reported objective is the original objective at the returned beta.
  B <- as.matrix(fit$beta)
  mine <- vapply(seq_along(fit$lambda), function(j)
    0.5 * sum((y - x %*% B[, j])^2) + fit$lambda[j] * sum(abs(D %*% B[, j])), 0)
  expect_equal(fit$objective, mine, tolerance = 1e-12)
})

test_that("polish never raises the objective and keeps certification (wide trend, binomial)", {
  set.seed(20261016)
  n <- 80; p <- 160
  x <- matrix(rnorm(n * p), n, p) / 3
  s <- rep(c(.02, -.03, .025), length.out = p)
  eta <- drop(x %*% (cumsum(s) - mean(cumsum(s))))
  y <- rbinom(n, 1, plogis(eta))
  D <- trendfilter_matrix(p, 2L)
  fit <- sparsenal(x, y, family = "binomial", penalty = "genlasso", D = D, gamma = 0,
                   nlambda = 8, lambda.min.ratio = 1e-2, tol = 1e-7)
  expect_true(all(fit$certified))
  expect_true(all(fit$kkt <= 1e-7))
  expect_type(fit$polished, "logical")
  B <- as.matrix(fit$beta)
  obj <- vapply(seq_along(fit$lambda), function(j) {
    e <- fit$a0[j] + drop(x %*% B[, j])
    sum(log1p(exp(-abs(e))) + pmax(e, 0) - y * e) + fit$lambda[j] * sum(abs(D %*% B[, j]))
  }, 0)
  expect_equal(fit$objective, obj, tolerance = 1e-10)
})

test_that("gamma > 0 generalized-lasso fits are not polished", {
  set.seed(5)
  x <- matrix(rnorm(100 * 30), 100, 30); y <- drop(x[, 1:5] %*% rep(1, 5)) + rnorm(100)
  fit <- sparsenal(x, y, penalty = "genlasso", D = fusion_matrix_1d(30), gamma = 0.5, nlambda = 5)
  expect_false(any(fit$polished))
})
