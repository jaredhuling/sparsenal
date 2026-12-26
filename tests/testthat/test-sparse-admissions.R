test_that("early sparse admissions retain the full weighted optimality checks", {
  withr::local_envvar(SSNAL_LASSO_DESIGN = "0")   # the engine under test, not the working-set lasso path
  set.seed(8171)
  n <- 400L
  p <- 1100L
  x <- Matrix::rsparsematrix(n, p, .06)
  x[, 8] <- 0
  x[, 9] <- 1
  w <- runif(n, .1, 2)
  w[1:5] <- 0
  off <- rnorm(n)
  y <- as.numeric(x[, 1] - 2 * x[, 3]) + off + rnorm(n)
  run <- function(early, pack, ...) withr::with_envvar(
    c(SSNAL_EARLY_ADMIT = early, SSNAL_CSC_PACK = pack,
      SSNAL_GAUSS_SPARSE_CD = "1", SSNAL_GAUSS_CHECK_REUSE = "1"),
    sparsenal(x, y, weights = w, offset = off, nlambda = 32,
              lambda.min.ratio = .08, control = list(fdev = 0, devmax = 2), ...))
  ref <- run("0", "0")
  fast <- run("1", "1")
  unpacked <- run("1", "0")
  expect_identical(fast$lambda, ref$lambda)
  expect_true(all(fast$certified & ref$certified))
  expect_lt(max(abs(fast$objective - ref$objective)), 1e-8)
  expect_lt(max(abs(fast$objective - unpacked$objective)), 1e-10)
  expect_gt(sum(fast$diagnostics$cd_gradient_reused), 0)
  expect_false(identical(fast$diagnostics$cd_sweeps, ref$diagnostics$cd_sweeps))
  b <- as.matrix(fast$beta)
  r <- sweep(as.matrix(x %*% b), 2, fast$a0, "+") + off - y
  g <- as.matrix(Matrix::crossprod(x, w * r)) / sum(w) / fast$fit_spec$scale
  expect_lt(max(abs(colSums(w * r) / sum(w))), 1e-7)
  expect_lt(max(sweep(abs(g), 2, fast$lambda)), 1e-5)
  active <- b != 0
  expect_lt(max(abs((g + sweep(sign(b), 2, fast$lambda, "*"))[active])), 1e-5)
  # A large jump leaves the sequential strong threshold at zero.
  jump <- fast$lambda[c(1, 15, 28)]
  a <- run("1", "1", lambda = jump)
  z <- run("0", "0", lambda = jump)
  expect_lt(max(abs(a$objective - z$objective)), 1e-8)
})

test_that("weighted constants stay constant and near constants keep their variation", {
  set.seed(8125)
  n <- 111L
  y <- rnorm(n)
  w <- runif(n)
  w[1:4] <- 0
  x <- cbind(rep(.3, n), rep(7, n), rep(.3, n), rep(.3, n), numeric(n))
  x[1:4, 2] <- 0
  x[5, 3] <- .3 + 1e-10
  x[5, 4] <- 0
  x[1:4, 5] <- 9
  for (st in c(TRUE, FALSE)) {
    sparse <- sparsenal:::.sparse_standardize_inputs(Matrix::Matrix(x, sparse = TRUE), y, st, w)
    native <- sparsenal:::standardize_inputs(x, y, st, w)
    reference <- withr::with_envvar(c(SSNAL_NATIVE_STANDARDIZE = "0"),
      sparsenal:::standardize_inputs(x, y, st, w))
    for (s in list(native, reference, sparse)) {
      expect_equal(unname(s$center[c(1, 2, 5)]), c(.3, 7, 0), tolerance = 0)
      expect_equal(unname(s$scale[c(1, 2, 5)]), rep(1, 3), tolerance = 0)
      if (st) {
        expect_gt(s$scale[3], 0)
        expect_lt(s$scale[3], 1e-10)
        expect_gt(s$scale[4], .001)
        expect_lt(s$scale[4], .3)
      }
    }
  }
})
