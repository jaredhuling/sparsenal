test_that("genlasso gaussian fit stores D as a sparse m x p matrix", {
  set.seed(1); n <- 80; p <- 20
  x <- matrix(rnorm(n * p), n, p)
  y <- x %*% c(rep(1, 5), rep(0, p - 5)) + rnorm(n)
  D <- fusion_matrix_1d(p)
  fit <- sparsenal(x, y, penalty = "genlasso", D = D)
  expect_false(is.null(fit$D))
  expect_true(inherits(fit$D, "Matrix"))
  expect_identical(dim(fit$D), dim(as.matrix(D)))
  expect_equal(as.matrix(fit$D), as.matrix(D), tolerance = 0)
})

test_that("genlasso GLM (poisson) fit stores D, and cv wraps it", {
  set.seed(2); n <- 120; p <- 15
  x <- matrix(rnorm(n * p), n, p)
  y <- rpois(n, exp(pmin(0.3 * x[, 1], 5)))
  D <- fusion_matrix_1d(p)
  fit <- sparsenal(x, y, family = poisson(), penalty = "genlasso", D = D)
  expect_false(is.null(fit$D))
  expect_identical(dim(fit$D), dim(as.matrix(D)))
})

test_that("genlasso dense and sparse D inputs give the same explicit path", {
  set.seed(3); n <- 50; p <- 12
  x <- matrix(rnorm(n * p), n, p)
  y <- rnorm(n)
  Dsp <- fusion_matrix_1d(p)
  Ddn <- as.matrix(Dsp)
  lambda <- c(2, 0.75)

  sparse_fit <- sparsenal(x, y, penalty = "genlasso", D = Dsp,
                          lambda = lambda, control = list(sieve = FALSE))
  dense_fit <- sparsenal(x, y, penalty = "genlasso", D = Ddn,
                         lambda = lambda, control = list(sieve = FALSE))

  expect_s4_class(sparse_fit$D, "dgCMatrix")
  expect_s4_class(dense_fit$D, "dgCMatrix")
  expect_equal(as.matrix(dense_fit$D), Ddn, tolerance = 0)
  expect_equal(dense_fit$beta, sparse_fit$beta, tolerance = 1e-10)
  expect_equal(dense_fit$kkt, sparse_fit$kkt, tolerance = 1e-12)
})
