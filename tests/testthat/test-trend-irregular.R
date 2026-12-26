test_that("irregular trend operators equal differences of physical slopes", {
  x <- c(0, 1, 4, 5, 9)
  beta <- 2 + 3 * x + 2 * pmax(x - 4, 0)
  D <- trendfilter_matrix_irregular(x, 2)
  expect_s4_class(D, "dgCMatrix")
  expect_equal(dim(D), c(3L, 5L))
  expect_equal(as.numeric(D %*% beta), c(0, 2, 0))
  expect_equal(as.numeric(D %*% beta), diff(diff(beta) / diff(x)))
  expect_equal(as.numeric(D %*% (2 + 3 * x)), rep(0, 3))
  expect_equal(trendfilter_matrix_irregular(x), fusion_matrix_1d(5))
  z <- structure_summary(beta, D = D)
  expect_equal(z$kind, "contrasts")
  expect_null(z$components)
  expect_equal(z$contrasts$contrast, c(0, 2, 0))
})

test_that("irregular operators match independent divided-difference weights", {
  # Barycentric formula, independent of the constructor's sparse recursion:
  # D_k[i, j] = (k-1)! (x[i+k]-x[i]) / prod_{ell != j}(x[j]-x[ell]).
  set.seed(151021)
  for (trial in seq_len(8L)) {
    x <- cumsum(runif(9, 0.4, 2))
    for (k in seq_len(5L)) {
      ref <- matrix(0, length(x) - k, length(x))
      for (i in seq_len(nrow(ref))) {
        support <- i:(i + k)
        for (j in support)
          ref[i, j] <- factorial(k - 1L) * (x[i + k] - x[i]) /
            prod(x[j] - x[setdiff(support, j)])
      }
      D <- trendfilter_matrix_irregular(x, k)
      expect_equal(as.matrix(D), ref, tolerance = 1e-11)
      expect_equal(qr(as.matrix(D))$rank, length(x) - k)
      # Center and scale the polynomial basis to keep this test conditioned.
      u <- (x - mean(x)) / diff(range(x))
      basis <- outer(u, seq.int(0L, k - 1L), `^`)
      expect_lt(max(abs(D %*% basis)), 1e-10)
    }
  }
})

test_that("coordinate units and translation have the documented effects", {
  x <- c(0, 1, 4, 7, 8, 10, 12)
  for (k in seq_len(5L)) {
    expect_equal(trendfilter_matrix_irregular(seq_len(7), k),
                 trendfilter_matrix(7, k))
    D <- trendfilter_matrix_irregular(x, k)
    expect_equal(trendfilter_matrix_irregular(x + 100, k), D)
    expect_equal(trendfilter_matrix_irregular(10 + 2 * x, k), D / 2^(k - 1L))
    expect_equal(trendfilter_matrix_irregular(10 + 2 * seq_len(7), k),
                 trendfilter_matrix(7, k) / 2^(k - 1L))
  }
  expect_equal(trendfilter_matrix_irregular(c(-2000000000L, 0L, 2000000000L), 2),
               trendfilter_matrix(3, 2) / 2e9)
})

test_that("irregular coordinates and orders reject ambiguous or impossible inputs", {
  invalid <- list(NULL, numeric(), 1, TRUE, c("0", "1"), c(0, NA),
                  c(0, NaN), c(0, Inf), c(-Inf, 0), c(0+0i, 1+0i),
                  matrix(1:4), list(0, 1))
  for (x in invalid) expect_error(trendfilter_matrix_irregular(x), "x must")
  for (x in list(c(0, 0, 1), c(0, 2, 1), c(2, 1, 0)))
    expect_error(trendfilter_matrix_irregular(x), "strictly increasing")
  for (k in list(0, -1, 1.5, NA, Inf, c(1, 2), TRUE, "2", matrix(2)))
    expect_error(trendfilter_matrix_irregular(1:4, k), "k must")
  expect_error(trendfilter_matrix_irregular(1:4, 4), "smaller than length")
  expect_error(trendfilter_matrix_irregular(c(-1e308, 1e308), 1), "spacings")
  expect_error(trendfilter_matrix_irregular(c(0, 1e-310, 1), 2), "inverse spacings")
  expect_error(trendfilter_matrix_irregular(seq(0, 4) * 1e-200, 3), "overflowed")
  expect_error(trendfilter_matrix_irregular(seq(0, 4) * 1e200, 3), "underflowed")
})

test_that("irregular construction uses band storage on a long sequence", {
  n <- 100000L
  x <- cumsum(rep(c(1, 2), length.out = n))
  D <- trendfilter_matrix_irregular(x, 2)
  expect_equal(dim(D), c(n - 2L, n))
  expect_equal(Matrix::nnzero(D), 3 * (n - 2L))
  expect_lt(as.numeric(object.size(D)), 4.1e6)
  expect_lt(max(abs(D %*% x)), 1e-9)
})

test_that("irregular Gaussian fits preserve the objective under a change of units", {
  x <- c(0, 1, 4, 5, 9)
  y <- c(1, 1.5, 2.9, 4.1, 6.2)
  D <- trendfilter_matrix_irregular(x, 2)
  args <- list(x = diag(5), y = y, penalty = "genlasso", gamma = 0,
               tol = 1e-9, fdev = 0, devmax = 2)
  fit <- do.call(sparsenal, exported_args(c(args, list(D = D, lambda = c(0.5, 0.1)))))
  unitfit <- do.call(sparsenal, exported_args(c(args, list(
    D = trendfilter_matrix_irregular(24 * x, 2), lambda = 24 * c(0.5, 0.1)))))
  expect_equal(as.matrix(fit$beta), as.matrix(unitfit$beta), tolerance = 1e-6)
  expect_true(all(fit$certified))
  expect_true(all(unitfit$certified))
  # Separate reference: a weighted lasso in the two unpenalized linear terms
  # and three hinge functions. Both formulations penalize slope changes.
  skip_if_not_installed("glmnet")
  H <- cbind(x, outer(x, x[2:4], function(a, b) pmax(a - b, 0)))
  # glmnet averages the loss and rescales these factors to sum to four.
  ref <- glmnet::glmnet(H, y, lambda = fit$lambda / length(y) * 3 / 4,
    penalty.factor = c(0, 1, 1, 1), standardize = FALSE, thresh = 1e-14)
  expect_equal(unname(as.matrix(fit$beta)), unname(as.matrix(stats::predict(ref, H))),
               tolerance = 1e-5)
})

test_that("irregular operators agree with genlasso's polynomial-order convention", {
  skip_if_not_installed("genlasso")
  x <- c(0, 0.7, 1.8, 2, 5, 6, 10)
  for (k in 1:4) {
    reference <- genlasso::getDtfPosSparse(length(x), ord = k - 1L, pos = x)
    # Incidence orientation may differ; the penalty is rowwise absolute.
    expect_equal(abs(as.matrix(trendfilter_matrix_irregular(x, k))),
                 abs(as.matrix(reference)), tolerance = 1e-11)
  }
})
