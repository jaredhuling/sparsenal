test_that("Gaussian identity spellings use identical lasso arithmetic", {
  set.seed(1801)
  x <- matrix(rnorm(120 * 15), 120, 15)
  y <- x[, 1] - 0.5 * x[, 2] + rnorm(120)
  lambda <- c(0.2, 0.08, 0.03)

  fits <- list(
    sparsenal(x, y, family = "gaussian", lambda = lambda),
    sparsenal(x, y, family = gaussian(), lambda = lambda),
    sparsenal(x, y, family = gaussian, lambda = lambda)
  )
  for (fit in fits[-1]) {
    expect_identical(fit$family, "gaussian")
    expect_equal(fit$beta, fits[[1]]$beta, tolerance = 0)
    expect_equal(fit$a0, fits[[1]]$a0, tolerance = 0)
    expect_equal(fit$kkt, fits[[1]]$kkt, tolerance = 0)
  }
})

test_that("Gaussian identity spellings agree for structured penalties", {
  set.seed(1802)
  n <- 80
  p <- 10
  x <- matrix(rnorm(n * p), n, p)
  y <- x[, 1] + rnorm(n)
  D <- fusion_matrix_1d(p)
  lambda <- c(1, 0.4)

  for (penalty in c("genlasso", "groupfused")) {
    extra <- if (penalty == "groupfused")
      list(d.groups = seq_len(nrow(D)) - 1L) else list()
    a <- do.call(sparsenal, c(list(x, y, family = "gaussian",
                                   penalty = penalty, D = D, lambda = lambda),
                              extra))
    b <- do.call(sparsenal, c(list(x, y, family = gaussian(),
                                   penalty = penalty, D = D, lambda = lambda),
                              extra))
    expect_identical(b$family, "gaussian")
    expect_equal(b$beta, a$beta, tolerance = 0)
    expect_equal(b$kkt, a$kkt, tolerance = 0)
  }
})

test_that("non-identity Gaussian links remain on the GLM route", {
  set.seed(1803)
  x <- matrix(rnorm(100 * 8), 100, 8)
  y <- exp(0.2 + 0.15 * x[, 1] + rnorm(100, sd = 0.1))
  fit <- sparsenal(x, y, family = gaussian("log"),
                   lambda = c(0.05, 0.02))

  expect_identical(fit$family, "gaussian")
  expect_identical(fit$link, "log")
  expect_length(fit$converged, 2)
  expect_true(all(is.finite(fit$beta)))
})
