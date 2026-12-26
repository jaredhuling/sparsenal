test_that("noncontiguous fold labels are equivalent to contiguous labels", {
  set.seed(1701)
  n <- 90
  x <- matrix(rnorm(n * 8), n, 8)
  y <- x[, 1] - 0.5 * x[, 2] + rnorm(n)
  contiguous <- rep(1:3, each = 30)
  labelled <- c(2, 4, 9)[contiguous]
  lambda <- c(0.2, 0.08, 0.03)

  a <- cv.sparsenal(x, y, foldid = contiguous, lambda = lambda,
                    parallel = FALSE)
  b <- cv.sparsenal(x, y, foldid = labelled, lambda = lambda,
                    parallel = FALSE)
  expect_equal(b$cvm, a$cvm, tolerance = 1e-12)
  expect_equal(b$cvsd, a$cvsd, tolerance = 1e-12)
  expect_equal(b$lambda.min, a$lambda.min)
})

test_that("unequal folds aggregate by held-out observation mass", {
  set.seed(1702)
  n <- 60
  x <- matrix(rnorm(n * 6), n, 6)
  y <- x[, 1] + rnorm(n)
  foldid <- rep(1:3, c(5, 15, 40))
  lambda <- c(0.15, 0.05)

  cv <- cv.sparsenal(x, y, foldid = foldid, lambda = lambda,
                     parallel = FALSE)
  fold_loss <- vapply(1:3, function(k) {
    train <- foldid != k
    fit <- sparsenal(x[train, , drop = FALSE], y[train], lambda = lambda)
    colMeans((y[!train] - predict(fit, x[!train, , drop = FALSE]))^2)
  }, numeric(length(lambda)))
  expected <- as.numeric(fold_loss %*% c(5, 15, 40) / n)

  expect_equal(cv$cvm, expected, tolerance = 1e-12)
  expect_gt(max(abs(cv$cvm - rowMeans(fold_loss))), 1e-4)
})

test_that("fold definitions are validated before dispatch", {
  set.seed(1703)
  x <- matrix(rnorm(100), 20, 5)
  y <- rnorm(20)
  expect_error(cv.sparsenal(x, y, foldid = rep(1:2, 9)), "length n")
  expect_error(cv.sparsenal(x, y, foldid = rep(1, 20)), "at least two")
  expect_error(cv.sparsenal(x, y, nfolds = 1), "between 2")
  expect_error(cv.sparsenal(x, y, nfolds = 21), "between 2")
})

test_that("fold paths remain complete when truncation controls are supplied", {
  set.seed(1704)
  n <- 100
  x <- matrix(rnorm(n * 10), n, 10)
  y <- x[, 1] + rnorm(n)
  foldid <- rep(1:5, each = 20)
  cv <- cv.sparsenal(x, y, foldid = foldid, nlambda = 20,
                     control = list(fdev = 0.2), parallel = FALSE)

  expect_length(cv$cvm, length(cv$lambda))
  expect_true(all(is.finite(cv$cvm)))
  expect_true(all(is.finite(cv$cvsd)))
})
