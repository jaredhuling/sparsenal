test_that("fusion_matrix_1d builds the chain difference operator", {
  D <- as.matrix(sparsenal::fusion_matrix_1d(4))
  expect_equal(dim(D), c(3, 4))
  expect_equal(D[1, ], c(-1, 1, 0, 0))
  expect_equal(D %*% c(5,5,5,5), matrix(0, 3, 1))   # constant -> 0
})

test_that("trendfilter_matrix(k=2) is the 2nd difference", {
  D <- as.matrix(sparsenal::trendfilter_matrix(5, k = 2))
  expect_equal(dim(D), c(3, 5))
  expect_equal(D[1, ], c(1, -2, 1, 0, 0))
})

test_that("graph_diff_matrix builds one row per edge", {
  D <- as.matrix(sparsenal::graph_diff_matrix(rbind(c(1,2), c(2,3)), p = 3))
  expect_equal(dim(D), c(2, 3))
  expect_equal(D[1, ], c(-1, 1, 0))
})

test_that("D-builders validate degenerate arguments", {
  expect_error(sparsenal::trendfilter_matrix(5, k = 0))
  expect_error(sparsenal::graph_diff_matrix(rbind(c(1, 4)), p = 3))   # vertex > p
  expect_error(sparsenal::graph_diff_matrix(rbind(c(1, 2, 3)), p = 3)) # not 2 cols
})

test_that("D-builders hit minimum dimensions", {
  D <- as.matrix(sparsenal::trendfilter_matrix(3, k = 2))  # p = k+1
  expect_equal(dim(D), c(1, 3))
  expect_equal(D[1, ], c(1, -2, 1))
})

test_that("sparsenal genlasso path matches genlasso across lambda", {
  skip_if_not_installed("genlasso")
  set.seed(7); n <- 50; p <- 15
  X <- matrix(rnorm(n*p), n, p)
  y <- as.numeric(X %*% c(rep(1,5),rep(0,5),rep(-1,5)) + 0.1*rnorm(n))
  D <- sparsenal::fusion_matrix_1d(p)
  # Truncation off: this test pins the path length and then indexes fixed
  # positions (5, 12, 18) to compare against genlasso::genlasso at those
  # lambdas. The comparison is about coefficient agreement, not about where the
  # path stops.
  fit <- sparsenal(X, y, penalty = "genlasso", D = D, gamma = 0,
                   control = list(engine = "r", fdev = 0, devmax = 2), nlambda = 20,
                   dfmax = -1L, pmax = -1L)
  expect_equal(length(fit$lambda), 20)
  go <- genlasso::genlasso(y, X, as.matrix(D))
  for (j in c(5, 12, 18)) {
    bg <- as.numeric(genlasso::coef.genlasso(go, lambda = fit$lambda[j])$beta)
    expect_lt(max(abs(bg - fit$beta[, j])), 1e-4)
  }
})

test_that("genlasso fit surfaces a kkt residual per lambda", {
  set.seed(2); n <- 40; p <- 10
  X <- matrix(rnorm(n*p), n, p); y <- as.numeric(X %*% rnorm(p) + 0.1*rnorm(n))
  D <- sparsenal::fusion_matrix_1d(p)
  # Truncation off: the assertion is that one kkt residual is surfaced per
  # lambda, which is checked by pinning the count at 8.
  fit <- sparsenal(X, y, penalty="genlasso", D=D, control = list(engine="r", fdev = 0, devmax = 2), nlambda=8,
                   dfmax = -1L, pmax = -1L)
  expect_equal(length(fit$kkt), 8)
  expect_true(all(fit$kkt < 1e-6))
})

test_that("genlasso surface validates D dimensions", {
  set.seed(1); X <- matrix(rnorm(40*6), 40, 6); y <- rnorm(40)
  expect_error(sparsenal(X, y, penalty = "genlasso",
                         D = sparsenal::fusion_matrix_1d(5)),  # wrong ncol
               "ncol\\(D\\)")
})
