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
