.robust_separable_case <- function(n, p, seed = 20261026) {
  set.seed(seed)
  x <- matrix(rnorm(n * p), n, p)
  b <- c(rep(c(0, 1.5, 1.5, 0, -1), each = 4, length.out = min(p, 20)), numeric(max(0, p - 20)))
  y <- 0.5 + as.numeric(x %*% b) + rt(n, 3)
  bad <- sample(n, n %/% 10); y[bad] <- y[bad] + 12
  list(x = x, y = y)
}

.robust_separable_objective <- function(fit, x, y, lambda, delta, weights, groups = NULL) {
  r <- y - fit$intercept - as.numeric(x %*% fit$beta)
  id <- if (is.null(groups)) seq_along(fit$beta) else groups
  q <- if (is.null(groups)) rep(1, length(fit$beta)) else sqrt(tabulate(groups))
  sum(weights * sparsenal:::.robust_huber_loss(r, delta)) +
    lambda * sum(q * sqrt(as.numeric(rowsum(fit$beta^2, id))))
}

test_that("wide lasso and group lasso Huber fits use the separable route", {
  withr::local_envvar(SSNAL_ROBUST_REDUCED = "0")  # the routes behind the reduced one
  d <- .robust_separable_case(50, 120)
  w <- rep(1, 50); w[c(3, 17)] <- 0; w[5:9] <- 2.5
  for (groups in list(NULL, ceiling(seq_len(120) / 4))) for (intercept in c(TRUE, FALSE)) {
    spec <- if (is.null(groups)) list(id = seq_len(120), group.weights = rep(1, 120)) else
      list(id = groups, group.weights = sqrt(tabulate(groups)))
    lambda <- 6; delta <- 1.3
    solve <- function() sparsenal:::.robust_group_solve_exact(d$x, d$y, Matrix::Diagonal(120),
      lambda, delta, weights = w, intercept = intercept, group_spec = spec)
    fit <- solve()
    expect_identical(fit$status, "validated_numerically")
    expect_identical(fit$solver_algorithms[1L], "huber_separable_ssnal")
    expect_lte(fit$audit$kkt, 1e-6)
    expect_lte(abs(fit$audit$relative_dual_gap), 1e-6)
    if (!intercept) expect_identical(fit$intercept, 0)
    old <- options(sparsenal.robust_separable = FALSE)
    ref <- solve()
    options(old)
    expect_identical(ref$status, "validated_numerically")
    expect_false("huber_separable_ssnal" %in% ref$solver_algorithms)
    f1 <- .robust_separable_objective(fit, d$x, d$y, lambda, delta, w, groups)
    f0 <- .robust_separable_objective(ref, d$x, d$y, lambda, delta, w, groups)
    expect_lte((f1 - f0) / abs(f0), 1e-9)
    # Zero-weight rows carry no outlier term.
    expect_true(all(fit$outlier[w == 0] == 0))
  }
})

test_that("fit_robust uses the separable route on wide lasso designs", {
  withr::local_envvar(SSNAL_ROBUST_REDUCED = "0")  # the routes behind the reduced one
  d <- .robust_separable_case(60, 150)
  fit <- fit_robust(d$x, d$y, level = 0.01, seed = 11L)
  expect_identical(fit$status, "validated_numerically")
  expect_true("huber_separable_ssnal" %in% fit$solver_algorithms)
  expect_true(isTRUE(fit$configuration$separable_attempted))
  expect_identical(fit$configuration$separable_result, "accepted")
})

test_that("the separable route does not apply to other penalty matrices", {
  aug <- list(n = 10, A = matrix(0, 10, 30))
  expect_false(sparsenal:::.robust_separable_eligible(aug, fusion_matrix_1d(19), 1))
  expect_false(sparsenal:::.robust_separable_eligible(aug, 2 * Matrix::Diagonal(19), 1))
  expect_false(sparsenal:::.robust_separable_eligible(aug, Matrix::Diagonal(19), 0))
  expect_true(sparsenal:::.robust_separable_eligible(aug, Matrix::Diagonal(19), 1))
  old <- options(sparsenal.robust_separable = FALSE)
  on.exit(options(old))
  expect_false(sparsenal:::.robust_separable_eligible(aug, Matrix::Diagonal(19), 1))
})

test_that("the lasso-form scale pilot matches the generalized-lasso form", {
  d <- .robust_separable_case(80, 200)
  split <- list(pilot = 1:40, calibration = 41:80, seed = 1L, pilot_fraction = 0.5)
  contract <- function(D) sparsenal:::.robust_scale_contract(d$x, d$y, D, 1:80, split,
    pilot_lambda = 1, alpha = 0.01, kappa = 1.345, min_calibration = 10,
    relative_floor = 1e-8, intercept = TRUE)
  lasso_form <- contract(Matrix::Diagonal(200))
  # A permuted identity is not recognized as D = I but defines the same penalty.
  perm <- sample(200)
  general <- contract(Matrix::Diagonal(200)[perm, ])
  expect_equal(lasso_form$pilot_beta, general$pilot_beta, tolerance = 1e-6)
  expect_equal(lasso_form$scale, general$scale, tolerance = 1e-6)
})
