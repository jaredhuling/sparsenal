# The Gaussian lasso on a sparse design tries certified residual
# coordinate descent first on every shape, including the wide (p > 2 n)
# regime that previously went to sieved SSNAL, with a sweep budget that grows
# with the certified work. SSNAL_GAUSS_SPARSE_CD=0 restores the earlier route.

# Raw-scale KKT, deviance and objective check (unweighted fits), as in
# test-gaussian-cd-path.R.
t43_raw_check <- function(f, X, y) {
  u <- f$beta * f$fit_spec$scale
  r <- sweep(as.matrix(X %*% f$beta), 2, f$a0, "+") - y
  g <- (as.matrix(Matrix::crossprod(X, r)) - outer(f$fit_spec$center, colSums(r))) /
    (nrow(X) * f$fit_spec$scale)
  pf <- f$penalty.factor
  if (is.null(pf)) pf <- rep(1, ncol(X))
  v <- u - g
  prox <- sign(v) * pmax(abs(v) - outer(pf, f$lambda), 0)
  norm <- function(z) sqrt(colSums(z^2))
  residual <- norm(u - prox) / (1 + norm(u) + norm(r) / sqrt(nrow(X)))
  expect_true(all(residual <= f$tol))
  expect_lt(max(abs(f$kkt - residual)), 1e-10)
  expect_equal(f$deviance, colSums(r^2), tolerance = 1e-10)
}

wide_sparse_fixture <- function(n = 1000, p = 2500, binary = TRUE) {
  set.seed(sum(utf8ToInt("t43-wide-sparse")))
  x <- methods::as(Matrix::rsparsematrix(n, p, density = 0.01,
                                         rand.x = if (binary) function(k) rep(1, k) else stats::rnorm),
                   "CsparseMatrix")
  y <- as.numeric(x[, 1:6] %*% c(2, -2, 1.5, -1, 1, 0.8)) + rnorm(n)
  list(x = x, y = y)
}

test_that("wide sparse Gaussian lasso is certified by coordinate descent", {
  withr::local_envvar(SSNAL_LASSO_DESIGN = "0")   # the engine under test, not the working-set lasso path
  d <- wide_sparse_fixture()
  f <- sparsenal(d$x, d$y, nlambda = 30, lambda.min.ratio = 0.05)
  expect_true(all(f$certified))
  expect_true(isTRUE(f$solver_trial$accepted))
  expect_true(all(grepl("coordinate-descent", f$solver_route)))
  expect_true(all(f$kkt <= f$tol))
  t43_raw_check(f, d$x, d$y)
  base <- withr::with_envvar(c(SSNAL_GAUSS_SPARSE_CD = "0"),
    sparsenal(d$x, d$y, nlambda = 30, lambda.min.ratio = 0.05))
  expect_null(base$solver_trial)
  expect_false(any(grepl("coordinate-descent", base$solver_route)))
  expect_equal(f$lambda, base$lambda)
  k <- seq_len(min(length(f$lambda), length(base$lambda)))
  expect_equal(f$objective[k], base$objective[k], tolerance = 1e-7)
})

test_that("weights, penalty.factor and standardize keep the certificate on the wide route", {
  skip_on_cran()
  d <- wide_sparse_fixture()
  set.seed(sum(utf8ToInt("t43-wide-sparse-w")))
  w <- runif(nrow(d$x), 0.3, 2)
  pf <- rep(1, ncol(d$x)); pf[1] <- 0; pf[2] <- 2
  for (args in list(list(weights = w), list(standardize = FALSE),
                    list(penalty.factor = pf), list(weights = w, penalty.factor = pf))) {
    f <- do.call(sparsenal, exported_args(c(list(x = d$x, y = d$y, nlambda = 20, lambda_min_ratio = 0.05), args)))
    base <- withr::with_envvar(c(SSNAL_GAUSS_SPARSE_CD = "0"),
      do.call(sparsenal, exported_args(c(list(x = d$x, y = d$y, nlambda = 20, lambda_min_ratio = 0.05), args))))
    expect_true(all(f$certified))
    k <- seq_len(min(length(f$lambda), length(base$lambda)))
    expect_equal(f$objective[k], base$objective[k], tolerance = 1e-7)
    if (is.null(args$weights)) t43_raw_check(f, d$x, d$y)
  }
})

test_that("the work-tied allowance admits a path the fixed allowance rejected", {
  skip_on_cran()
  # Isolate the budget comparison. With early admissions enabled this
  # example can now finish within the fixed allowance as well.
  withr::local_envvar(c(SSNAL_EARLY_ADMIT = "0"))
  # iid 0/1 tall design: the path needs more than p + 3 nlambda sweeps, while
  # its CD work stays far below the modeled SSNAL work.
  set.seed(sum(utf8ToInt("t43-tall-sparse-budget")))
  n <- 5000L; p <- 1000L
  x <- methods::as(Matrix::rsparsematrix(n, p, density = 0.01, rand.x = function(k) rep(1, k)),
                   "CsparseMatrix")
  y <- as.numeric(x %*% c(rnorm(20), rep(0, p - 20))) + rnorm(n)
  s <- sparsenal:::.sparse_standardize_inputs(x, y, TRUE, rep(1, n))
  lam <- withr::with_envvar(c(SSNAL_GAUSS_SPARSE_CD = "0"), sparsenal(x, y))$lambda
  a <- list(X = x, b = (y - mean(y)) / sqrt(n), lambda = lam, sigma_init = 1, solver_code = 0L,
            tol = 1e-6, center = s$center, scale = s$scale, fdev = 0, devmax = 2, dfmax = -1,
            pmax = -1, allow_cd = TRUE)
  grow <- do.call(sparsenal:::sparse_ssnal_solve_path_cpp, c(a, list(cd_budget_growth = TRUE)))
  fixed <- do.call(sparsenal:::sparse_ssnal_solve_path_cpp, c(a, list(cd_budget_growth = FALSE)))
  expect_false(fixed$cd_accepted)
  expect_lte(fixed$cd_path_sweeps, p + 3L * fixed$cd_path_points_attempted)
  expect_true(grow$cd_accepted)
  expect_gt(grow$cd_path_sweeps, p + 3L * length(lam))
  expect_identical(sum(grow$npasses), grow$cd_path_sweeps)
  # The admitted work is a small fraction of the modeled SSNAL work.
  expect_lt(grow$cd_path_work, 0.03 * grow$cd_path_fallback_work)
  expect_true(all(grow$kkt <= 1e-6)); expect_true(all(grow$gap <= 1e-6))
  k <- seq_len(min(ncol(grow$beta), ncol(fixed$beta)))
  expect_equal(grow$deviance[k], fixed$deviance[k], tolerance = 1e-6)
})

test_that("CD stops when its work would exceed the modeled SSNAL share", {
  withr::local_envvar(SSNAL_LASSO_DESIGN = "0")   # the engine under test, not the working-set lasso path
  # Nearly duplicated 0/1 columns (groups of 20): CD needs many sweeps per
  # point while the active set stays small, so a point soon exceeds its
  # allowance and SSNAL solves the rest of the path.
  set.seed(sum(utf8ToInt("t43-duplicated-columns")))
  n <- 4000L; p <- 400L
  Z <- Matrix::rsparsematrix(n, 20, density = 0.05, rand.x = function(k) rep(1, k))
  N <- Matrix::rsparsematrix(n, p, density = 0.001, rand.x = function(k) rep(1, k))
  x <- methods::as(Z[, rep_len(1:20, p)] + N, "CsparseMatrix"); x@x[] <- pmin(x@x, 1)
  y <- as.numeric(x[, 1:5] %*% c(2, -2, 1.5, -1, 1)) + rnorm(n)
  f <- sparsenal(x, y)
  base <- withr::with_envvar(c(SSNAL_GAUSS_SPARSE_CD = "0"), sparsenal(x, y))
  k <- seq_len(min(length(f$lambda), length(base$lambda)))
  expect_true(all(f$certified[k][base$certified[k]]))
  both <- k[f$certified[k] & base$certified[k]]
  expect_equal(f$objective[both], base$objective[both], tolerance = 1e-7)
  expect_false(f$solver_trial$accepted)
  # The rejected point spent no more than its allowance:
  #   max(p + 3 (K + 1) - S, 0.03 n (df + 1)^2 / (nnz of active columns + n))
  # with K certified points, S their sweeps, and df and the active columns
  # read at point K; the CD helper may add two terminal passes.
  s <- sparsenal:::.sparse_standardize_inputs(x, y, TRUE, rep(1, n))
  native <- sparsenal:::sparse_ssnal_solve_path_cpp(X = x,
    b = (y - mean(y)) / sqrt(n), lambda = f$lambda, sigma_init = 1, solver_code = 0L, tol = 1e-6,
    center = s$center, scale = s$scale, fdev = 0, devmax = 2, allow_cd = TRUE)
  K <- native$cd_points_kept
  expect_false(native$cd_accepted)
  expect_identical(K, native$cd_path_points_attempted - 1L)
  SK <- if (K > 0) sum(native$npasses[seq_len(K)]) else 0
  act <- if (K > 0) native$beta[, K] != 0 else rep(FALSE, p)
  allow <- max(p + 3 * (K + 1) - SK,
               floor(0.03 * n * (sum(act) + 1)^2 / (sum(diff(x@p)[act]) + n)))
  expect_lte(native$cd_path_sweeps - SK, allow)
  expect_true(all(native$kkt <= 1e-6))
})

test_that("a rejected CD path keeps its certified points and continues from them", {
  skip_on_cran()
  d <- wide_sparse_fixture()
  s <- sparsenal:::.sparse_standardize_inputs(d$x, d$y, TRUE, rep(1, nrow(d$x)))
  lam <- sparsenal(d$x, d$y, nlambda = 40, lambda.min.ratio = 0.02)$lambda
  a <- list(X = d$x, b = (d$y - mean(d$y)) / sqrt(nrow(d$x)), lambda = lam,
            sigma_init = 1, solver_code = 0L, tol = 1e-6, center = s$center, scale = s$scale,
            fdev = 0, devmax = 2, dfmax = -1, pmax = -1)
  sieve <- do.call(sparsenal:::sparse_ssnal_sieve_path_cpp, a)
  full <- do.call(sparsenal:::sparse_ssnal_sieve_path_cpp, c(a, list(allow_cd = TRUE)))
  expect_true(full$cd_accepted)
  # Off switch semantics: a rejection discards the CD points, bit-identical
  # to the plain sieve.
  for (cap in c(1L, 20L)) {
    rej <- do.call(sparsenal:::sparse_ssnal_sieve_path_cpp,
                   c(a, list(allow_cd = TRUE, cd_max_sweeps = cap, cd_budget_growth = FALSE)))
    expect_true(rej$cd_attempted); expect_false(rej$cd_accepted)
    expect_equal(rej$beta, sieve$beta, tolerance = 0)
    expect_equal(rej$kkt, sieve$kkt, tolerance = 0)
    expect_equal(sum(rej$attempted_diagnostics$cd_path_rejected), 1)
  }
  # Default: a mid-path rejection keeps the certified CD points unchanged and
  # the sieve solves the remaining lambdas from the last of them.
  rej <- do.call(sparsenal:::sparse_ssnal_sieve_path_cpp, c(a, list(allow_cd = TRUE, cd_max_sweeps = 20L)))
  K <- rej$cd_points_kept
  expect_false(rej$cd_accepted)
  expect_gt(K, 1L); expect_lt(K, length(lam))
  expect_identical(K, rej$cd_path_points_attempted - 1L)
  expect_equal(ncol(rej$beta), length(lam))
  expect_equal(rej$beta[, seq_len(K)], full$beta[, seq_len(K)], tolerance = 0)
  expect_equal(rej$npasses[seq_len(K)], full$npasses[seq_len(K)])
  expect_true(all(rej$kkt <= 1e-6)); expect_true(all(rej$gap <= 1e-6))
  obj <- function(f) vapply(seq_along(lam), function(j) {
    r <- as.numeric(d$x %*% (f$beta[, j] / s$scale)); r <- r - mean(r) - (d$y - mean(d$y))
    sum(r^2) / (2 * nrow(d$x)) + lam[j] * sum(abs(f$beta[, j]))
  }, 0)
  expect_equal(obj(rej), obj(sieve), tolerance = 1e-7)
  expect_equal(sum(rej$diagnostics$cd_path_rejected), 1)
  expect_gt(sum(rej$diagnostics$cd_sweeps[seq_len(K)]), 0)
  expect_gt(sum(rej$diagnostics$sieve_rounds[-seq_len(K)]), 0)
})

test_that("cross-validation on the wide sparse route matches the off switch", {
  skip_on_cran()
  # Continuous entries: 0/1 columns can coincide on a fold's training rows,
  # where the lasso coefficients (and so the held-out predictions) are not
  # unique and only the objective is comparable.
  d <- wide_sparse_fixture(binary = FALSE)
  foldid <- rep_len(1:5, nrow(d$x))
  a <- cv.sparsenal(d$x, d$y, foldid = foldid, nlambda = 20, lambda.min.ratio = 0.05, threads = 1)
  b <- withr::with_envvar(c(SSNAL_GAUSS_SPARSE_CD = "0"),
    cv.sparsenal(d$x, d$y, foldid = foldid, nlambda = 20, lambda.min.ratio = 0.05, threads = 1))
  expect_true(all(a$eligible[b$eligible]))
  both <- a$eligible & b$eligible
  expect_gt(sum(both), 5)
  # Both routes certify each point to a relative gap of tol = 1e-6, so the
  # held-out errors agree to about sqrt(tol), not to rounding.
  expect_equal(a$cvm[both], b$cvm[both], tolerance = 1e-3)
  expect_equal(a$cvsd[both], b$cvsd[both], tolerance = 1e-3)
  expect_identical(a$lambda.min, b$lambda.min)
})

test_that("wide sparse lasso continues an inexpensive path and checks the zero knot", {
  withr::local_envvar(SSNAL_LASSO_DESIGN = "0")   # the engine under test, not the working-set lasso path
  set.seed(1211 + 3000)
  n <- 1000L
  p <- 3000L
  x <- Matrix::rsparsematrix(n, p, .04)
  x@x <- rnorm(length(x@x))
  y <- as.numeric(scale(x[, round(seq(1, p, length.out = 12))] %*%
    rep(c(1, -1), 6))) + rnorm(n)
  f <- sparsenal(x, y, nlambda = 50L, lambda.min.ratio = .06, control = list(fdev = 0, devmax = 2))
  expect_true(all(f$certified))
  expect_true(f$solver_trial$accepted)
  expect_gt(f$solver_trial$sweeps, n/4 + 3*length(f$lambda))
  expect_equal(f$npasses[1], 0)
  expect_true(all(f$beta[, 1] == 0))
  expect_true(all(f$gap <= f$tol))
  t43_raw_check(f, x, y)
})

test_that("failed sparse sieve points are checked again on nearly repeated predictors", {
  withr::local_envvar(SSNAL_LASSO_DESIGN = "0")   # the engine under test, not the working-set lasso path
  set.seed(156)
  n <- 1000L
  p <- 3000L
  x <- Matrix::rsparsematrix(n, 150, .04, rand.x = function(k) rep(1, k))[, rep(1:150, 20)] +
    Matrix::rsparsematrix(n, p, .001, rand.x = function(k) rep(1, k))
  y <- as.numeric(scale(x[, 1:12] %*% rep(c(-1, 1), 6))) + rnorm(n)
  f <- sparsenal(x, y, nlambda = 50L, lambda.min.ratio = .06, control = list(fdev = 0, devmax = 2))
  expect_true(all(f$certified))
  expect_true(all(f$gap <= f$tol))
  expect_false(f$solver_trial$accepted)
  t43_raw_check(f, x, y)
})
