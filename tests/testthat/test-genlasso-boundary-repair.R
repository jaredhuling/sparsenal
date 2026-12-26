test_that("Gaussian active-face repair stops at coefficient sign boundaries", {
  # Three almost identical columns have a known lasso solution. A spread-out
  # seed has the wrong face: its unrestricted quadratic minimizer reverses
  # both neighboring signs. The residual below gives an exact KKT witness.
  set.seed(94103)
  Q <- qr.Q(qr(cbind(1, matrix(rnorm(80 * 4), 80, 4))))
  u <- Q[, 2]; v <- Q[, 3]; w <- Q[, 4]
  eps <- 0.02
  X <- cbind(1, u + eps * v + eps^2 * w, u,
    u - eps * v + eps^2 * w)
  D <- cbind(0, Matrix::Diagonal(3))
  truth <- c(2, 0, -3, 0)
  residual <- u - w
  y <- as.numeric(X %*% truth - residual)
  seed <- c(2, -0.5, -2, -0.5)
  objective <- function(b) sum((y - X %*% b)^2) / 2 + sum(abs(D %*% b))
  for (design in list(X, Matrix::Matrix(X, sparse = TRUE))) {
    out <- sparsenal:::.genlasso_polish(matrix(seed, ncol = 1), 0, Inf, 1,
      design, y, D, 0, 1e-9)
    expect_true(out$polished[1])
    expect_lte(out$kkt[1], 1e-9)
    expect_equal(as.numeric(out$beta), truth, tolerance = 1e-7)
    expect_lte(objective(out$beta), objective(seed))
    fit <- suppressWarnings(sparsenal(design, y, penalty = "genlasso",
      D = D, gamma = 0, lambda = 1, tol = 1e-9, control = list(sieve = FALSE, fdev = 0, devmax = 2),
      standardize = FALSE))
    expect_true(fit$certified[1])
    expect_equal(as.numeric(fit$beta), truth, tolerance = 1e-6)
  }
})
