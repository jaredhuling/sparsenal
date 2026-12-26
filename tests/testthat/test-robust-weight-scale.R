test_that("scaled outlier coordinates give the same weighted Huber fit", {
  set.seed(20261028)
  n <- 50; p <- 30
  x <- matrix(rnorm(n * p), n, p)
  y <- 0.5 + drop(x %*% rep(c(0, 1, -1), each = 10)) + rt(n, 3)
  y[1:5] <- y[1:5] + 12
  w <- exp(rnorm(n, 0, 2))                      # weights spanning about 1e3 to 1e4
  D <- fusion_matrix_1d(p)
  fits <- lapply(c(FALSE, TRUE), function(scaled) {
    old <- options(sparsenal.robust_outlier_scaled = scaled); on.exit(options(old))
    fit_robust(x, y, penalty = "genlasso", D = D, lambda = 2, delta = 1.2, weights = w)
  })
  expect_identical(fits[[2]]$status, "validated_numerically")
  if (identical(fits[[1]]$status, "validated_numerically"))
    expect_equal(fits[[2]]$audit$objective, fits[[1]]$audit$objective,
      tolerance = 1e-9)
  # Outliers are returned in the original units: the soft threshold of the residuals.
  r <- y - fits[[2]]$intercept - drop(x %*% fits[[2]]$beta)
  expect_equal(fits[[2]]$outlier, sign(r) * pmax(abs(r) - 1.2, 0), tolerance = 1e-6)
})

test_that("augmentations without an outlier scale use original coordinates", {
  expect_equal(sparsenal:::.robust_outlier_scale(list(n = 3L)), rep(1, 3))
})
