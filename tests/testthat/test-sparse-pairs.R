test_that("joint sparse updates retain the original weighted lasso equations", {
  withr::local_envvar(SSNAL_LASSO_DESIGN = "0")   # the engine under test, not the working-set lasso path
  set.seed(9151)
  n <- 360L
  x <- Matrix::rsparsematrix(n, 600L, .07)
  z <- Matrix::rsparsematrix(n, 600L, .07)
  x <- cbind(x, -.95 * x + sqrt(1 - .95^2) * z)
  y <- as.numeric(scale(x[, 1:6] %*% rep(c(-1, 1), 3))) + rnorm(n)
  x <- x[, sample.int(ncol(x))]
  w <- runif(n, .2, 2)
  w[1:5] <- 0
  off <- runif(n, -.1, .1)
  run <- function(pair, reserve) withr::with_envvar(
    c(SSNAL_GAUSS_SPARSE_CD = "1", SSNAL_GAUSS_PAIRS = pair,
      SSNAL_GAUSS_RESERVE = reserve),
    sparsenal(x, y, weights = w, offset = off, nlambda = 40,
              lambda.min.ratio = .05, control = list(fdev = 0, devmax = 2)))
  ref <- run("0", "0")
  f <- run("1", "1")
  expect_gt(sum(f$diagnostics$cd_pair_updates), 0)
  expect_equal(sum(ref$diagnostics$cd_pair_updates), 0)
  expect_identical(f$lambda, ref$lambda)
  expect_true(all(f$certified & ref$certified))
  expect_lt(max(abs(f$objective - ref$objective)), 1e-7)
  expect_lte(f$solver_trial$sweeps, f$solver_trial$path_sweep_budget)
  b <- as.matrix(f$beta)
  r <- sweep(as.matrix(x %*% b), 2, f$a0, "+") + off - y
  g <- (as.matrix(Matrix::crossprod(x, w * r)) -
        outer(f$fit_spec$center, colSums(w * r))) / sum(w) / f$fit_spec$scale
  expect_lt(max(abs(colSums(w * r) / sum(w))), 1e-7)
  expect_lt(max(sweep(abs(g), 2, f$lambda)), 1e-5)
  active <- b != 0
  expect_lt(max(abs((g + sweep(sign(b), 2, f$lambda, "*"))[active])), 1e-5)
  expect_lte(max(f$gap), f$tol)
})

test_that("exact copies and zero columns do not produce singular pair solves", {
  set.seed(289)
  n <- 150L
  a <- Matrix::rsparsematrix(n, 160L, .15)
  a[, 5] <- 0
  x <- cbind(a, -a)
  y <- as.numeric(a[, 1] - a[, 2]) + rnorm(n)
  f <- sparsenal(x, y, nlambda = 15, lambda.min.ratio = .3, control = list(fdev = 0))
  expect_equal(sum(f$diagnostics$cd_pair_updates), 0)
  expect_true(all(f$certified))
  expect_true(all(is.finite(f$beta)))
})
