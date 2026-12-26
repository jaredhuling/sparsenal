# CV + approximate-LOO (ALO) for the group fused lasso.
#
# CV re-fits per fold via sparsenal(); D (and d.groups, the 0-based D-ROW block
# partition of length m = nrow(D)) thread through unchanged across folds (the
# fold split is row-based). ALO runs on the active FUSED design: the C++ export
# reparameterizes beta = N gamma over the active D-rows (genlasso_reduce) and
# ADDS the group-ball generalized Hessian on the D-dual to the reduced Gram.

test_that("cv.sparsenal runs for group fusion, parallel==serial", {
  set.seed(9); n <- 120; p <- 40
  A <- matrix(rnorm(n * p), n, p)
  b <- as.numeric(A %*% c(rep(1, 10), rep(0, 30)) + 0.2 * rnorm(n))
  D <- sparsenal:::fusion_matrix_1d(p); m <- nrow(D)
  dg <- rep(0:((m %/% 2)), length.out = m)
  set.seed(1)
  cs <- cv.sparsenal(A, b, penalty = "groupfused", D = D, d.groups = dg,
                     nlambda = 10, nfolds = 3, parallel = FALSE)
  set.seed(1)
  cp <- cv.sparsenal(A, b, penalty = "groupfused", D = D, d.groups = dg,
                     nlambda = 10, nfolds = 3, parallel = TRUE)
  expect_equal(cp$cvm, cs$cvm, tolerance = 1e-10)
  expect_equal(cp$lambda.min, cs$lambda.min)
  expect_false(anyNA(cs$cvm))
  expect_true(all(is.finite(cs$cvm)))
})

test_that("group fusion ALO runs, is finite, and never NA", {
  set.seed(21); n <- 120; p <- 40
  A <- matrix(rnorm(n * p), n, p)
  b <- as.numeric(A %*% c(rep(1.5, 8), rep(0, 32)) + 0.3 * rnorm(n))
  D <- sparsenal:::fusion_matrix_1d(p); m <- nrow(D)
  dg <- rep(0:((m %/% 2)), length.out = m)
  al <- cv.sparsenal(A, b, penalty = "groupfused", D = D, d.groups = dg,
                     method = "alo", type.measure = "mse", nlambda = 25)
  expect_s3_class(al, "cv.sparsenal")
  expect_false(anyNA(al$cvm))
  expect_true(all(is.finite(al$cvm)))
  expect_true(is.finite(al$lambda.min))
})

test_that("group fusion ALO tracks exact leave-one-out on a small problem", {
  skip_on_cran() # 60 full refits; finite ALO and exact-CV gates run above
  set.seed(31); n <- 60; p <- 20
  A <- matrix(rnorm(n * p), n, p)
  # Piecewise-constant signal so the fused structure is genuinely active.
  beta_true <- c(rep(2, 6), rep(-1, 7), rep(0.5, 7))
  b <- as.numeric(A %*% beta_true + 0.4 * rnorm(n))
  D <- sparsenal:::fusion_matrix_1d(p); m <- nrow(D)        # m = p - 1
  # Block the consecutive first-differences into groups of ~3 rows.
  dg <- rep(0:((m %/% 3)), each = 3, length.out = m)

  al <- cv.sparsenal(A, b, penalty = "groupfused", D = D, d.groups = dg,
                     method = "alo", type.measure = "mse", nlambda = 30, control = list(fdev = 0, devmax = 2))
  lam <- al$lambda

  # Brute-force exact LOO on the SAME lambda grid.
  err <- matrix(NA_real_, n, length(lam))
  for (i in seq_len(n)) {
    fi <- suppressWarnings(
      sparsenal(A[-i, , drop = FALSE], b[-i], penalty = "groupfused",
                D = D, d.groups = dg, lambda = lam))
    pred <- predict(fi, A[i, , drop = FALSE], type = "response")
    err[i, ] <- (b[i] - as.numeric(pred))^2
  }
  loo <- colMeans(err)

  # Same bar as the SGL / overlap ALO-vs-exact tests: relative agreement over the
  # informative middle of the path (the group-ball Hessian makes this loose).
  mid <- which(lam <= lam[1] * 0.5 & lam >= lam[length(lam)] * 2)
  if (length(mid) < 3) mid <- seq(round(length(lam) * 0.3), round(length(lam) * 0.7))
  expect_lt(median(abs(al$cvm[mid] - loo[mid]) / loo[mid]), 0.25)

  # Selection quality: the exact-LOO loss at ALO's chosen lambda is within a
  # small relative tolerance of exact-LOO's own minimum loss.
  loo_at_alo_min <- loo[which.min(al$cvm)]
  expect_lt((loo_at_alo_min - min(loo)) / min(loo), 0.05)
})
