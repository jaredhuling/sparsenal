test_that("direct and cg solve (I + sigma AJ AJ^T) d = rhs identically", {
  set.seed(21)
  m <- 12; k <- 4; sigma <- 1.3
  AJ <- matrix(rnorm(m * k), m, k)
  rhs <- rnorm(m)
  V <- diag(m) + sigma * (AJ %*% t(AJ))
  d_true <- solve(V, rhs)
  d_direct <- newton_solve_direct(AJ, sigma, rhs)
  d_cg     <- newton_solve_cg(AJ, sigma, rhs, tol = 1e-12, maxit = 100)
  expect_equal(d_direct, d_true, tolerance = 1e-9)
  expect_equal(d_cg,     d_true, tolerance = 1e-7)
})

test_that("empty active set gives d = rhs (V = I)", {
  rhs <- rnorm(5)
  AJ <- matrix(numeric(0), nrow = 5, ncol = 0)
  expect_equal(newton_solve_direct(AJ, 1, rhs), rhs)
  expect_equal(newton_solve_auto(AJ, 1, rhs), rhs)
})

test_that("auto matches direct", {
  set.seed(22)
  m <- 10; k <- 3; sigma <- 0.7
  AJ <- matrix(rnorm(m * k), m, k); rhs <- rnorm(m)
  expect_equal(newton_solve_auto(AJ, sigma, rhs),
               newton_solve_direct(AJ, sigma, rhs), tolerance = 1e-9)
})
