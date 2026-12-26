.robust_kappa_case <- function(n = 120, p = 30, seed = 20261026) {
  set.seed(seed)
  x <- matrix(rnorm(n * p), n, p)
  b <- c(rep(c(1.5, -1), 3), numeric(p - 6))
  y <- 0.5 + as.numeric(x %*% b) + rt(n, 3)
  bad <- sample(n, n %/% 5); y[bad] <- y[bad] + 15
  list(x = x, y = y)
}

test_that("cv_robust selects kappa and alpha by held-out absolute error", {
  d <- .robust_kappa_case()
  cv <- cv_robust(d$x, d$y, kappa = c(0.25, 1.345), level = c(0.01, 0.03, 0.1),
    nfolds = 3L, seed = 9L)
  expect_identical(nrow(cv$kappa_table), 2L)
  expect_true(cv$selected_kappa %in% c(0.25, 1.345))
  expect_identical(cv$measure, "absolute")
  expect_identical(cv$final_fit$status, "validated_numerically")
  k <- which(cv$kappa_table$selected)
  expect_equal(cv$kappa_table$mean_absolute_error[k], min(cv$kappa_table$mean_absolute_error))
  # Each run selects alpha by the same criterion.
  for (r in cv$kappa_runs) {
    ok <- r$cv_table$eligible
    expect_equal(r$selected_alpha, r$cv_table$alpha[ok][which.min(r$cv_table$mean_absolute_error[ok])])
  }
  # The mean absolute error recomputed from the out-of-fold predictions.
  r <- cv$kappa_runs[[k]]; j <- match(r$selected_alpha, r$cv_table$alpha)
  expect_equal(r$cv_table$mean_absolute_error[j], mean(abs(d$y - r$predictions[, j])))
})

test_that("a kappa grid requires the absolute measure; one kappa keeps the Huber score", {
  d <- .robust_kappa_case(80, 10)
  expect_error(cv_robust(d$x, d$y, kappa = c(0.5, 1), measure = "huber"), "measure")
  cv <- cv_robust(d$x, d$y, level = c(0.01, 0.1), nfolds = 3L, seed = 9L)
  expect_identical(cv$measure, "huber")
  expect_null(cv$kappa_table)
  expect_true(all(c("mean_normalized_huber", "mean_absolute_error") %in% names(cv$cv_table)))
})

test_that("a kappa grid computes each scale contract once and rescales delta and lambda", {
  d <- .robust_kappa_case(n = 90, p = 12)
  calls <- 0L
  real <- sparsenal:::.robust_scale_contract
  testthat::local_mocked_bindings(.robust_scale_contract = function(...) {
    calls <<- calls + 1L; real(...)
  }, .package = "sparsenal")
  cv <- cv_robust(d$x, d$y, kappa = c(0.25, 0.5, 1.345), level = c(0.01, 0.03),
    nfolds = 3L, seed = 9L)
  expect_identical(calls, 4L)                       # 3 folds plus the final fit
  expect_null(sparsenal:::.robust_scale_memo$store)
  for (k in 1:3) {
    s <- vapply(cv$kappa_runs, function(r) r$scale_contracts[[k]]$scale, numeric(1))
    dl <- vapply(cv$kappa_runs, function(r) r$scale_contracts[[k]]$delta, numeric(1))
    expect_equal(s, rep(s[1], 3))
    expect_equal(dl, c(0.25, 0.5, 1.345) * s[1])
  }
  one <- cv_robust(d$x, d$y, kappa = 0.5, level = c(0.01, 0.03), nfolds = 3L, seed = 9L,
    measure = "absolute")
  expect_equal(one$cv_table, cv$kappa_runs[[2]]$cv_table)
})
