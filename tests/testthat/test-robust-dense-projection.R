test_that("dense projection solve handles a singular consistent system", {
  set.seed(20261027)
  X <- matrix(rnorm(20 * 60), 20, 60)            # p > n, so X'X is singular
  D <- diff(diag(60))[1:15, ]
  H <- crossprod(X) + crossprod(D)
  rhs <- as.numeric(H %*% rnorm(60))             # in range(H)
  diag_h <- diag(H)
  fit <- sparsenal:::.robust_dense_psd_solve(H, rhs, diag_h)
  expect_identical(fit$reason, "dense_pivoted_cholesky")
  expect_true(fit$converged)
  expect_lt(sqrt(sum((rhs - H %*% fit$solution)^2)), 1e-12 * (1 + sqrt(sum(rhs^2))))
  # The projected point depends on the solution only through X v and D v.
  cg <- sparsenal:::.robust_cg_projection(function(v) as.numeric(H %*% v), rhs, diag_h,
    max_iter = 5000L)
  expect_equal(as.numeric(X %*% fit$solution), as.numeric(X %*% cg$solution), tolerance = 1e-8)
  expect_equal(as.numeric(D %*% fit$solution), as.numeric(D %*% cg$solution), tolerance = 1e-8)
})

test_that("dense projection solve falls back to CG for a zero operator", {
  H <- matrix(0, 4, 4)
  fit <- sparsenal:::.robust_dense_psd_solve(H, numeric(4), rep(0, 4))
  expect_true(fit$converged)
  expect_equal(fit$solution, numeric(4))
})

test_that("Huber projection factors follow the design and the positive penalty rows", {
  set.seed(20261230)
  X <- matrix(rnorm(15 * 8), 15)
  D <- fusion_matrix_1d(8)
  old <- .robust_memo_begin(list(X = X))
  on.exit(.robust_memo_end(old), add = TRUE)
  count <- 0L
  factorize <- .robust_projection_factor
  local_mocked_bindings(.robust_projection_factor = function(H) {
    count <<- count + 1L
    factorize(H)
  }, .package = "sparsenal")
  check <- function(x, d) {
    system <- .robust_projection_system(x, d)
    H <- crossprod(x) + as.matrix(Matrix::crossprod(d))
    rhs <- as.numeric(H %*% rnorm(ncol(x)))
    fit <- .robust_dense_psd_solve(system$H, rhs, system$diagonal, ch = system$ch)
    expect_true(fit$converged)
    expect_equal(as.numeric(H %*% fit$solution), rhs, tolerance = 1e-10)
  }
  check(X, D)
  check(X, D)
  expect_equal(count, 1L)
  check(X, D[-1L, ])
  check(X, D[-2L, ])
  check(X[-1L, ], D[-2L, ])
  check(X[-2L, ], D[-2L, ])
  expect_equal(count, 5L)
})

test_that("each weighted Huber graph certificate agrees with a separate fit", {
  set.seed(20261231)
  x <- matrix(rnorm(90 * 16), 90)
  y <- rowSums(x[, 1:4]) + rt(90, 4)
  w <- rep(c(0, .5, 1, 2), length.out = length(y))
  D <- graph_diff_matrix(cbind(1:16, c(2:16, 1)), 16)
  fit <- function(lambda) fit_robust(x, y, penalty = "genlasso", D = D,
    lambda = lambda, delta = 1.3, weights = w)
  path <- fit(c(18, 9, 3))
  for (j in seq_along(path$lambda)) {
    cold <- fit(path$lambda[j])
    expect_true(path$audit[[j]]$valid && cold$audit$valid)
    expect_equal(path$objective[j], cold$audit$objective, tolerance = 1e-7)
    expect_equal(as.numeric(predict(path, x)[, j]), as.numeric(predict(cold, x)), tolerance = 1e-6)
  }
})
