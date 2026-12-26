# standardize = TRUE in fit_robust() and cv_robust(): the default.
# The option is set within each test, because the test files share one session.

units_data <- function(seed, n = 160) {
  set.seed(seed)
  x <- cbind(year = 1900 + 100 * runif(n), area = rlnorm(n, 7, 0.4), garage = rbinom(n, 1, 0.7), room = rpois(n, 6),
             a = rnorm(n), b = 1e-3 * rnorm(n))
  y <- 0.02 * (x[, "year"] - 1950) + 0.001 * x[, "area"] + 0.5 * x[, "garage"] + rnorm(n, 0, 0.4)
  y[1:8] <- y[1:8] + 8
  list(x = x, y = y, groups = c(1, 1, 2, 2, 3, 3))
}
deviation <- function(x) sqrt(colMeans(sweep(x, 2, colMeans(x))^2))

test_that("the default equals a fit to standardized columns, on the scale of x", {
  withr::local_options(sparsenal.robust_standardize = NULL)
  d <- units_data(82811)
  s <- deviation(d$x); m <- colMeans(d$x)
  z <- sweep(sweep(d$x, 2, m), 2, s, "/")
  for (penalty in c("lasso", "mcp", "twin.b", "group", "groupmcp")) {
    g <- if (startsWith(penalty, "group")) d$groups
    a <- fit_robust(d$x, d$y, penalty = penalty, groups = g, level = 0.05)
    b <- fit_robust(z, d$y, penalty = penalty, groups = g, level = 0.05, standardize = FALSE)
    expect_equal(coef(a)[-1], coef(b)[-1] / s, tolerance = 1e-6)
    expect_equal(coef(a)[[1]], coef(b)[[1]] - sum(m * coef(b)[-1] / s), tolerance = 1e-6)
    expect_equal(predict(a, d$x), predict(b, z), tolerance = 1e-6)
    expect_equal(predict(a, d$x), as.numeric(a$fitted), tolerance = 1e-8)
    expect_true(a$standardize); expect_false(b$standardize)
  }
})

test_that("the fit does not depend on the units of the columns", {
  withr::local_options(sparsenal.robust_standardize = NULL)
  d <- units_data(82822)
  u <- c(1000, 0.01, 1, 3, 1e-4, 1e5)
  a <- cv_robust(d$x, d$y, nfolds = 3)
  b <- cv_robust(sweep(d$x, 2, u, "*"), d$y, nfolds = 3)
  expect_equal(a$selected_alpha, b$selected_alpha)
  expect_equal(coef(a)[-1], coef(b)[-1] * u, tolerance = 1e-5)
  expect_equal(predict(a, d$x[1:9, ]), predict(b, sweep(d$x[1:9, ], 2, u, "*")), tolerance = 1e-6)
})

test_that("cross-validation returns each fit on the scale of x", {
  withr::local_options(sparsenal.robust_standardize = NULL)
  d <- units_data(82833)
  f <- cv_robust(d$x, d$y, nfolds = 3, level = c(0.1, 0.03))
  k <- 2L; j <- 1L
  z <- f$fold_fits[[k]][[j]]; held <- which(f$foldid == f$folds[k])
  expect_equal(f$predictions[held, j], as.numeric(z$intercept + d$x[held, ] %*% z$beta), tolerance = 1e-8)
  expect_equal(unname(z$beta_full), unname(c(z$intercept, z$beta)))
  tau <- cv_robust(d$x, d$y, penalty = "twin.b", tau = c(0.1, 0.3), nfolds = 3, level = c(0.1, 0.03))
  expect_equal(coef(tau), coef(tau$tau_runs[[which(tau$tau_table$selected)]]))
})

test_that("paths, weights, sparse x, constant columns and no intercept work", {
  withr::local_options(sparsenal.robust_standardize = NULL)
  d <- units_data(82844); s <- deviation(d$x)
  path <- fit_robust(d$x, d$y, lambda = c(20, 5), delta = 0.6)
  one <- fit_robust(d$x, d$y, lambda = 5, delta = 0.6)
  expect_equal(as.numeric(path$beta[, 2]), as.numeric(one$beta), tolerance = 1e-6)
  expect_equal(as.numeric(predict(path, d$x, s = 5)), predict(one, d$x), tolerance = 1e-6)
  sparse <- fit_robust(Matrix::Matrix(d$x, sparse = TRUE), d$y, lambda = 5, delta = 0.6)
  expect_equal(coef(sparse), coef(one), tolerance = 1e-5)
  w <- rep(1:2, length.out = nrow(d$x))
  expect_equal(coef(fit_robust(d$x, d$y, lambda = 5, delta = 0.6, weights = w)),
               coef(fit_robust(d$x[rep(seq_along(w), w), ], rep(d$y, w), lambda = 5, delta = 0.6)), tolerance = 1e-5)
  constant <- fit_robust(cbind(d$x, k = 7), d$y, lambda = 5, delta = 0.6)
  expect_equal(constant$beta[["k"]], 0)
  expect_equal(coef(constant)[1:7], coef(one), tolerance = 1e-6)
  r <- sqrt(colMeans(d$x^2))
  none <- fit_robust(d$x, d$y, lambda = 5, delta = 0.6, intercept = FALSE)
  same <- fit_robust(sweep(d$x, 2, r, "/"), d$y, lambda = 5, delta = 0.6, intercept = FALSE, standardize = FALSE)
  expect_equal(as.numeric(none$beta), as.numeric(same$beta / r), tolerance = 1e-6)
})

test_that("a penalty on D uses the original scale, and standardize is checked", {
  withr::local_options(sparsenal.robust_standardize = NULL)
  d <- units_data(82855); x <- scale(d$x)[, ]
  D <- diff(diag(ncol(x)))
  a <- fit_robust(x, d$y, penalty = "genlasso", D = D, lambda = 5, delta = 0.6)
  b <- fit_robust(x, d$y, penalty = "genlasso", D = D, lambda = 5, delta = 0.6, standardize = FALSE)
  expect_identical(a$beta, b$beta); expect_false(a$standardize)
  expect_error(fit_robust(x, d$y, standardize = NA), "standardize must be TRUE or FALSE")
  expect_error(fit_robust(x[, 1], d$y), "matrix")
})

test_that("columns in very different units are fitted quickly", {
  withr::local_options(sparsenal.robust_standardize = NULL)
  skip_on_cran()
  set.seed(82866); n <- 1500
  x <- cbind(1900 + 100 * matrix(runif(n * 5), n), matrix(rlnorm(n * 20, 6), n), matrix(rbinom(n * 60, 1, 0.1), n))
  y <- 0.01 * x[, 1] + 0.001 * x[, 6] + x[, 26] + rt(n, 2)
  expect_lt(system.time(f <- fit_robust(x, y))[["elapsed"]], 20)
  expect_identical(f$status, "validated_numerically")
})
