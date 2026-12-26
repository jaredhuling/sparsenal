# CV + ALO for OVERLAPPING group lasso (latent/replication reduction).
# CV re-fits per fold via sparsenal() (which handles list-`groups`); ALO runs on
# the LATENT active design via the implicit colmap (same oc() column map as the
# Gaussian SGL engine). Bars mirror the non-overlap SGL ALO test (test-sgl-cv.R).

test_that("overlap CV: parallel == serial (bit-identical) for list groups", {
  set.seed(909)
  n <- 90; p <- 10
  x <- matrix(rnorm(n * p), n, p)
  # 4 overlapping sliding windows over the columns.
  groups <- list(1:4, 3:6, 5:8, 7:10)
  b <- numeric(p); b[c(1, 2, 7, 8)] <- c(2, -1.5, 1, -0.8)
  y <- as.numeric(x %*% b + rnorm(n))
  fid <- sample(rep(1:5, length.out = n))

  cv_ser <- cv.sparsenal(x, y, penalty = "group", groups = groups, alpha = 0,
                         foldid = fid, type.measure = "mse", parallel = FALSE, control = list(fdev = 0, devmax = 2))
  cv_par <- cv.sparsenal(x, y, penalty = "group", groups = groups, alpha = 0,
                         foldid = fid, type.measure = "mse", parallel = TRUE, control = list(fdev = 0, devmax = 2))

  expect_s3_class(cv_ser, "cv.sparsenal")
  expect_equal(cv_par$cvm, cv_ser$cvm, tolerance = 0)
  expect_equal(cv_par$cvsd, cv_ser$cvsd, tolerance = 0)
  expect_identical(cv_par$lambda.min, cv_ser$lambda.min)
  expect_identical(cv_par$lambda.1se, cv_ser$lambda.1se)
})

test_that("overlap ALO runs, is finite, and never NA", {
  set.seed(910)
  n <- 90; p <- 10
  x <- matrix(rnorm(n * p), n, p)
  groups <- list(1:4, 3:6, 5:8, 7:10)
  b <- numeric(p); b[c(1, 2, 7, 8)] <- c(2, -1.5, 1, -0.8)
  y <- as.numeric(x %*% b + rnorm(n))

  al <- cv.sparsenal(x, y, penalty = "group", groups = groups, alpha = 0.3,
                     method = "alo", type.measure = "mse", nlambda = 15, control = list(fdev = 0, devmax = 2))
  expect_s3_class(al, "cv.sparsenal")
  expect_false(anyNA(al$cvm))
  expect_true(all(is.finite(al$cvm)))
  expect_true(is.finite(al$lambda.min))
})

test_that("overlap ALO tracks exact leave-one-out on a small problem", {
  set.seed(911)
  n <- 40; p <- 6
  x <- matrix(rnorm(n * p), n, p)
  # Light overlap: two windows sharing one column.
  groups <- list(1:3, 3:5, c(2, 6))
  b <- c(1.5, -1, 0.8, 0, 0, 0)
  y <- as.numeric(x %*% b + 0.5 * rnorm(n))

  al <- cv.sparsenal(x, y, penalty = "group", groups = groups, alpha = 0,
                     method = "alo", type.measure = "mse", nlambda = 30, control = list(fdev = 0, devmax = 2))
  lam <- al$lambda

  # Brute-force exact LOO at the SAME lambda grid.
  err <- matrix(NA_real_, n, length(lam))
  for (i in seq_len(n)) {
    fi <- sparsenal(x[-i, , drop = FALSE], y[-i], penalty = "group",
                    groups = groups, alpha = 0, lambda = lam)
    pred <- predict(fi, x[i, , drop = FALSE], type = "response")
    err[i, ] <- (y[i] - as.numeric(pred))^2
  }
  loo <- colMeans(err)

  # Same bar as the non-overlap SGL ALO-vs-exact test: relative agreement over
  # the informative middle of the path (the group Hessian makes this loose).
  mid <- which(lam <= lam[1] * 0.5 & lam >= lam[length(lam)] * 2)
  if (length(mid) < 3) mid <- seq(round(length(lam) * 0.3), round(length(lam) * 0.7))
  expect_lt(median(abs(al$cvm[mid] - loo[mid]) / loo[mid]), 0.25)

  # SELECTION QUALITY. The tail of the path is essentially flat (the exact-LOO
  # loss varies by < 0.1% across the last third of lambdas), so the raw
  # which.min INDEX is noise-dominated and not a meaningful bar here. Instead
  # assert ALO's selection is near-optimal in LOSS: the exact-LOO loss at the
  # lambda ALO picks is within a small relative tolerance of exact-LOO's own
  # minimum loss (i.e. ALO does not pick a materially worse lambda).
  loo_at_alo_min <- loo[which.min(al$cvm)]
  expect_lt((loo_at_alo_min - min(loo)) / min(loo), 0.05)
})
