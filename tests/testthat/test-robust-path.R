# Penalty paths of fit_robust() (R/robust-path.R) and the CV folds that use them.

.robust_path_data <- function(n = 200, p = 60, seed = 20261108) {
  set.seed(seed)
  x <- matrix(rnorm(n * p), n, p, dimnames = list(NULL, paste0("x", seq_len(p))))
  y <- drop(x[, 1:5] %*% c(2, -1.5, 1, 0.8, -0.6)) + rnorm(n)
  bad <- sample(n, n / 10); y[bad] <- y[bad] + 10
  list(x = x, y = y)
}

.robust_path_lambda <- function(x, y, delta, L = 12, low = 0.02) {
  a0 <- median(y)
  for (it in 1:100) a0 <- a0 + mean(pmin(pmax(y - a0, -delta), delta))
  lmax <- max(abs(crossprod(x, pmin(pmax(y - a0, -delta), delta))))
  lmax * exp(seq(log(0.99), log(low), length.out = L))
}

test_that("a vector lambda gives the cold fits' objectives at every point", {
  d <- .robust_path_data()
  lam <- .robust_path_lambda(d$x, d$y, 1.345)
  path <- fit_robust(d$x, d$y, lambda = lam, delta = 1.345)
  expect_s3_class(path, "sparsenal_robust_path")
  expect_equal(dim(path$beta), c(ncol(d$x), length(lam)))
  expect_length(path$intercept, length(lam))
  expect_identical(path$lambda, lam)
  expect_null(path$alpha)
  expect_true(all(path$status == "validated_numerically"))
  for (k in seq_along(lam)) {
    cold <- fit_robust(d$x, d$y, lambda = lam[k], delta = 1.345)
    expect_identical(cold$status, "validated_numerically")
    expect_lte(abs(path$objective[k] - cold$audit$objective) / abs(cold$audit$objective), 1e-9)
    expect_s3_class(path$fits[[k]], "sparsenal_robust_fit")
    expect_identical(path$fits[[k]]$audit, path$audit[[k]])
  }
})

test_that("the wide separable route warm-starts and keeps cold objectives", {
  withr::local_envvar(SSNAL_ROBUST_REDUCED = "0")  # the routes behind the reduced one
  d <- .robust_path_data(n = 80, p = 200, seed = 20261109)
  lam <- .robust_path_lambda(d$x, d$y, 1.345, L = 8, low = 0.1)
  path <- fit_robust(d$x, d$y, lambda = lam, delta = 1.345)
  expect_true(all(path$status == "validated_numerically"))
  algs <- vapply(path$fits, function(f) f$solver_algorithms[1L], character(1))
  expect_true(all(algs == "huber_separable_ssnal"))
  for (k in c(1L, 4L, 8L)) {
    cold <- fit_robust(d$x, d$y, lambda = lam[k], delta = 1.345)
    expect_lte(abs(path$objective[k] - cold$audit$objective) / abs(cold$audit$objective), 1e-9)
  }
  gl <- fit_robust(d$x, d$y, penalty = "group", groups = rep(1:40, each = 5),
    lambda = lam[c(2, 4, 6)], delta = 1.345)
  expect_true(all(gl$status == "validated_numerically"))
  cold <- fit_robust(d$x, d$y, penalty = "group", groups = rep(1:40, each = 5),
    lambda = lam[6], delta = 1.345)
  expect_lte(abs(gl$objective[3] - cold$audit$objective) / abs(cold$audit$objective), 1e-9)
})

test_that("a scalar lambda or alpha returns a single fit as before", {
  d <- .robust_path_data(n = 100, p = 20)
  fit <- fit_robust(d$x, d$y, lambda = 5, delta = 1.345)
  expect_s3_class(fit, "sparsenal_robust_fit")
  expect_false(inherits(fit, "sparsenal_robust_path"))
  expect_true(is.null(dim(fit$beta)))
  expect_length(coef(fit), ncol(d$x) + 1L)
  fa <- fit_robust(d$x, d$y, level = 0.01)
  expect_s3_class(fa, "sparsenal_robust_fit")
  expect_equal(fa$alpha, 0.01)
})

test_that("coef and predict select path points by fitted lambda", {
  d <- .robust_path_data(n = 120, p = 30)
  lam <- .robust_path_lambda(d$x, d$y, 1.345, L = 6)
  path <- fit_robust(d$x, d$y, lambda = lam, delta = 1.345)
  all <- coef(path)
  expect_equal(dim(all), c(ncol(d$x) + 1L, length(lam)))
  expect_identical(rownames(all), c("(Intercept)", colnames(d$x)))
  two <- coef(path, s = lam[c(4, 2)])
  expect_equal(unname(two[, 1]), unname(coef(path$fits[[4]])))
  expect_equal(unname(two[, 2]), unname(all[, 2]))
  pr <- predict(path, d$x[1:5, ], s = lam[3])
  expect_equal(dim(pr), c(5L, 1L))
  expect_equal(as.numeric(pr), predict(path$fits[[3]], d$x[1:5, ]))
  expect_equal(dim(predict(path, d$x[1:5, ])), c(5L, length(lam)))
  expect_warning(off <- coef(path, s = lam[2] * (1 + 1e-3)), "nearest fitted lambda")
  expect_equal(off, coef(path, s = lam[2]))
  expect_warning(pr_lo <- predict(path, d$x, s = 0.5 * min(lam)), "not on the fitted path")
  expect_equal(pr_lo, predict(path, d$x, s = min(lam)))
  expect_no_warning(coef(path, s = lam[5] * (1 + 1e-10)))
  expect_error(coef(path, s = -1), "nonnegative")
  expect_error(plot(path), "needs s")
  expect_output(print(path), "penalty path")
  expect_equal(nrow(summary(path)$table), length(lam))
  diag <- sparsenal_diagnostics(path)
  expect_equal(nrow(diag), length(lam))
  expect_equal(diag$lambda, lam)
  expect_error(vcov(path), "inference is unavailable")
})

test_that("a vector lambda must be strictly decreasing", {
  d <- .robust_path_data(n = 60, p = 10)
  expect_error(fit_robust(d$x, d$y, lambda = c(1, 2), delta = 1), "strictly decreasing")
  expect_error(fit_robust(d$x, d$y, lambda = c(2, 2, 1), delta = 1), "strictly decreasing")
  expect_error(fit_robust(d$x, d$y, level = c(0.01, 0.1)), "strictly decreasing")
  expect_error(fit_robust(d$x, d$y, lambda = c(2, -1), delta = 1), "nonnegative")
})

test_that("an alpha vector estimates one scale and shares it", {
  d <- .robust_path_data(n = 150, p = 20)
  alpha <- c(0.1, 0.03, 0.01, 0.003)
  path <- fit_robust(d$x, d$y, level = alpha)
  expect_s3_class(path, "sparsenal_robust_path")
  expect_identical(path$alpha, alpha)
  sc <- path$scale_contract$scale
  expect_equal(path$lambda, length(d$y) * sc * alpha)
  expect_equal(path$delta, 1.345 * sc)
  for (k in c(1L, 3L)) {
    single <- fit_robust(d$x, d$y, level = alpha[k])
    expect_equal(single$scale_contract$scale, sc)
    expect_equal(single$lambda, path$lambda[k])
    expect_equal(path$fits[[k]]$alpha, alpha[k])
    expect_lte(abs(path$objective[k] - single$audit$objective) / abs(single$audit$objective), 1e-9)
  }
})

test_that("a nonconvex path starts at the single fit and stays certified", {
  d <- .robust_path_data(n = 120, p = 20)
  lam <- .robust_path_lambda(d$x, d$y, 1.345, L = 5, low = 0.05)
  path <- fit_robust(d$x, d$y, penalty = "mcp", lambda = lam, delta = 1.345)
  expect_true(all(path$status == "validated_numerically"))
  single <- fit_robust(d$x, d$y, penalty = "mcp", lambda = lam[1], delta = 1.345)
  expect_equal(path$fits[[1]]$nonconvex$objective, single$nonconvex$objective, tolerance = 1e-9)
  expect_equal(path$fits[[1]]$nonconvex$path_lambda, lam[1] * c(100, 30, 10, 3, 1))
  expect_equal(path$fits[[3]]$nonconvex$path_lambda, c(lam[1] * c(100, 30, 10, 3, 1), lam[2:3]))
})

test_that("cross-validation selects the same alpha as before the path change", {
  # Reference values from the build before the change (the repository at
  # 2026-11-08): the folds now fit their alpha grid as one decreasing path.
  set.seed(20261120)
  n <- 150; p <- 40
  x <- matrix(rnorm(n * p), n, p)
  y <- drop(x[, 1:4] %*% c(2, -1.5, 1, 0.8)) + rnorm(n)
  y[1:12] <- y[1:12] + 12
  cv <- cv_robust(x, y, penalty = "lasso", nfolds = 3, seed = 3L,
    level = c(0.003, 0.01, 0.03, 0.1, 0.3, 1))
  expect_equal(cv$selected_alpha, 0.1)
  expect_equal(cv$cv_table$mean_normalized_huber, c(1.47698879216927, 1.4358856111084, 1.36178122210805,
    1.3206971406484, 1.69131942550537, 2.40705479224604), tolerance = 1e-7)
  expect_equal(unname(coef(cv)), c(0.194652747539, 1.80132794439, -1.27541535277, 0.619297695625, 0.753293884114, 0, 0, 0, -0.0118085433384, 0, 0, 0, 0.0335754458484, 0, 0, 0, 0, 0, 0, 0.101572953509, 0, -0.0637318988983, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0724774163529, 0, 0, 0, 0, 0, 0, -0.0943086128831), tolerance = 1e-6)
  cvg <- cv_robust(x, y, penalty = "group", groups = rep(1:10, each = 4), nfolds = 3, seed = 3L,
    level = c(0.003, 0.01, 0.03, 0.1, 0.3, 1))
  expect_equal(cvg$selected_alpha, 0.1)
  # Group lasso values re-pinned after the LAD scale pilot became a warm-started
  # path (2026-11-08): its near-LAD fits (delta = 1e-2 MAD) have a nearly flat
  # objective, so two fits passing the 1e-6 audit can give residual MADs that
  # differ by up to 3e-6; the scores moved by 5e-7 and the selection did not.
  expect_equal(cvg$cv_table$mean_normalized_huber, c(1.67580077137990, 1.62097102737828, 1.53778837958628,
    1.49457630319558, 1.83672032960086, 2.80788595059413), tolerance = 1e-7)
})
