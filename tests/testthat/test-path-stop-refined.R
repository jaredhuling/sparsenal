# Path stopping rules read on the returned points. The engines
# apply fdev and devmax to their own iterates; on ill-conditioned designs an
# iterate can stall while passing its KKT test, and the polish or gap
# refinement then replaces it by a point that still gains far more than the
# fdev threshold. The default path must end where the rule fires on the
# returned points, and equal the path solved without the deviance rules up to
# there. Seeds 18141xx: task 18, letter n (the 14th), design xx.

prs_spectra <- function(seed, n = 60, p = 40, sdy = 10) {
  # smooth, nearly collinear columns of small scale (coefficients in the
  # hundreds), as near-infrared spectra
  set.seed(seed)
  tt <- seq(0, 1, length.out = p)
  basis <- sapply(1:5, function(k) exp(-((tt - k / 6) / 0.15)^2))
  x <- 1e-2 * (matrix(rnorm(n * 5), n, 5) %*% t(basis) + 1e-3 * matrix(rnorm(n * p), n, p))
  x <- sweep(x, 2, colMeans(x))
  y <- drop(x %*% rep(c(100, -100, 200, 0), each = p / 4)) + rnorm(n, sd = sdy)
  list(x = x, y = y - mean(y), D = fusion_matrix_1d(p))
}

# Deviance ratios of the returned points; the stop at k must be justified by
# them: dr[k] > devmax, or a gain below fdev * dr[k] over the last trusted point.
prs_check_stop <- function(f, f0, dr, fdev = 1e-5, devmax = 0.999, tol = 1e-6) {
  k <- length(f$lambda)
  expect_identical(f$lambda, f0$lambda[seq_len(k)])
  expect_identical(as.matrix(f$beta), as.matrix(f0$beta)[, seq_len(k), drop = FALSE])
  if (k < length(f0$lambda)) {
    tr <- which(f$kkt[seq_len(k - 1L)] <= tol)
    expect_true(length(tr) > 0L)
    jp <- max(tr)
    expect_true(dr[k] > devmax || dr[k] - dr[jp] < fdev * dr[k],
                info = sprintf("stop at %d: gain %.3e, threshold %.3e", k, dr[k] - dr[jp], fdev * dr[k]))
  }
}

test_that("generalized lasso paths stop where the rule fires on the returned points", {
  # (seed, gamma, response sd): on the old build the first three stopped where
  # the returned points still gained 6.8, 5.2 and 2 times the threshold (the
  # engine iterates had stalled); the last two check the other gammas
  for (cs in list(c(1814170, 1, 20), c(1814173, 0.01, 20), c(1814114, 1, 10), c(1814114, 0, 10),
                  c(1814114, 0.01, 10))) {
    d <- prs_spectra(cs[1], sdy = cs[3])
    nd <- sum(d$y^2)
    for (xx in list(d$x, Matrix::Matrix(d$x, sparse = TRUE))) {
      a <- list(xx, d$y, penalty = "genlasso", D = d$D, gamma = cs[2], nlambda = 60, lambda.min.ratio = 1e-9)
      f <- suppressWarnings(do.call(sparsenal, exported_args(a)))
      f0 <- suppressWarnings(do.call(sparsenal, exported_args(c(a, list(fdev = 0, devmax = 2)))))
      dr <- 1 - colSums((d$x %*% as.matrix(f0$beta) - d$y)^2) / nd
      prs_check_stop(f, f0, dr)
    }
  }
  # the sieving route (gamma = 0)
  d <- prs_spectra(1814114)
  a <- list(d$x, d$y, penalty = "genlasso", D = d$D, gamma = 0, sieve = TRUE, nlambda = 60, lambda.min.ratio = 1e-9)
  f <- suppressWarnings(do.call(sparsenal, exported_args(a)))
  f0 <- suppressWarnings(do.call(sparsenal, exported_args(c(a, list(fdev = 0, devmax = 2)))))
  prs_check_stop(f, f0, 1 - colSums((d$x %*% as.matrix(f0$beta) - d$y)^2) / sum(d$y^2))
})

test_that("GLM lasso paths stop where the rule fires on the polished points", {
  set.seed(1814131)
  n <- 80; p <- 30; tt <- seq(0, 1, length.out = p)
  basis <- sapply(1:5, function(k) exp(-((tt - k / 6) / 0.15)^2))
  x <- matrix(rnorm(n * 5), n, 5) %*% t(basis) + 1e-2 * matrix(rnorm(n * p), n, p)
  y <- rbinom(n, 1, plogis(drop(x[, 5] - x[, 20])))
  f <- suppressWarnings(sparsenal(x, y, family = "binomial", lambda.min.ratio = 1e-8))
  f0 <- suppressWarnings(sparsenal(x, y, family = "binomial", lambda.min.ratio = 1e-8, control = list(fdev = 0, devmax = 2)))
  nd <- sum(stats::binomial()$dev.resids(y, rep(mean(y), n), rep(1, n)))
  dr <- 1 - f0$deviance / nd
  k <- length(f$lambda)
  expect_identical(as.matrix(f$beta), as.matrix(f0$beta)[, seq_len(k), drop = FALSE])
  if (k < length(f0$lambda))
    expect_true(dr[k] > 0.999 || dr[k] - dr[k - 1L] < 1e-5 * dr[k])
  # the coordinate-descent iterates stall at points 40 and 41 (identical
  # deviance) while the polished points still gain about 1e-2
  expect_gt(k, 45L)
})

test_that(".refined_path_stop keeps the engine's dfmax stop and asks for a second pass only when refuted", {
  rps <- sparsenal:::.refined_path_stop
  dev <- 100 * c(1, 0.5, 0.3, 0.2, 0.15, 0.12, 0.11, 0.105)
  b <- matrix(0, 3, 8)
  # no rule fires on the returned points, engine stopped at 8 of 20: second pass
  r <- rps(20, b, b, dev, NULL, -1, -1, 1e-5, 0.999, 100)
  expect_identical(r$k, 8L); expect_true(r$refit)
  # the full path: no second pass
  expect_false(rps(8, b, b, dev, NULL, -1, -1, 1e-5, 0.999, 100)$refit)
  # fdev fires at 5 on the returned points (gain 0.05 < 0.5 * 0.85)
  r <- rps(20, b, b, dev, NULL, -1, -1, 0.5, 0.999, 100)
  expect_identical(r$k, 5L); expect_false(r$refit)
  # dfmax read on the engine's iterates: three nonzeros from point 7
  be <- b; be[, 7:8] <- 1
  r <- rps(20, be, b, dev, NULL, 2, -1, 1e-5, 0.999, 100)
  expect_identical(r$k, 7L); expect_false(r$refit)
  # untrusted points neither fire a rule nor become the baseline
  r <- rps(20, b, b, c(dev[1:5], 0.01, dev[7:8]), c(rep(TRUE, 5), FALSE, TRUE, TRUE), -1, -1, 1e-5, 0.999, 100)
  expect_true(r$refit)
  # a non-finite null deviance turns the deviance rules off (as PathStop does)
  r <- rps(20, b, b, dev, NULL, -1, -1, 0.5, 0.5, NaN)
  expect_identical(r$k, 8L); expect_true(r$refit)
})
