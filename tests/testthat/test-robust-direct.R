.robust_direct_case <- function(penalty, n = 400, p = 20, seed = 20261103) {
  set.seed(seed)
  x <- matrix(rnorm(n * p), n, p)
  b <- rep(c(0, 1.5, 1.5, 0, -1), each = 4, length.out = p)
  y <- 0.5 + as.numeric(x %*% b) + rt(n, 3)
  bad <- sample(n, n %/% 10); y[bad] <- y[bad] + 12
  w <- rep(c(1, 0.5, 2, 0), length.out = n)
  # Observation weights require explicit lambda and delta (no scale selection).
  args <- list(x = x, y = y, penalty = penalty, lambda = 25, delta = 1.2, weights = w)
  if (penalty %in% c("genlasso", "groupfused")) args$D <- fusion_matrix_1d(p)
  if (penalty == "groupfused") args$d.groups <- ceiling(seq_len(p - 1) / 4)
  if (penalty == "group") args$groups <- ceiling(seq_len(p) / 4)
  args
}

test_that("tall Huber fits take the direct Newton route and match the augmented solve", {
  withr::local_envvar(SSNAL_ROBUST_REDUCED = "0")  # the routes behind the reduced one
  for (penalty in c("lasso", "genlasso", "group", "groupfused")) {
    args <- .robust_direct_case(penalty)
    fit <- do.call(fit_robust, args)
    expect_identical(fit$status, "validated_numerically")
    expect_identical(fit$solver_attempts$stabilization[1], "direct_newton")
    expect_true(fit$solver_attempts$huber_audit_passed[1])
    expect_identical(fit$configuration$direct_newton_result, "accepted")
    expect_true("huber_direct_newton" %in% fit$solver_algorithms)
    expect_lte(fit$audit$kkt, 1e-6)
    withr::local_options(list(sparsenal.robust_direct = FALSE))
    ref <- do.call(fit_robust, args)
    withr::local_options(list(sparsenal.robust_direct = TRUE))
    expect_identical(ref$status, "validated_numerically")
    expect_false("direct_newton" %in% ref$solver_attempts$stabilization)
    # Same lambda and delta; the direct objective is never above the augmented one
    # beyond the audit's accuracy.
    expect_equal(fit$lambda, ref$lambda); expect_equal(fit$delta, ref$delta)
    expect_lte(fit$audit$objective, ref$audit$objective * (1 + 1e-9))
    expect_equal(fit$audit$objective, ref$audit$objective, tolerance = 1e-8)
    # Zero-weight rows carry no loss, and the outlier block is the exact
    # soft-threshold of the residuals on the weighted rows.
    keep <- args$weights > 0
    r <- args$y - fit$intercept - as.numeric(args$x %*% fit$beta)
    expect_equal(fit$outlier[keep], sign(r[keep]) * pmax(abs(r[keep]) - fit$delta, 0),
      tolerance = 1e-12)
  }
})

test_that("the direct route is not used for wide designs or zero penalties", {
  set.seed(20261104)
  n <- 30; p <- 60
  x <- matrix(rnorm(n * p), n, p); y <- as.numeric(x[, 1:3] %*% c(1, -1, 0.5)) + rnorm(n)
  fit <- fit_robust(x, y, penalty = "lasso", level = 0.05, seed = 20261105L)
  expect_false("direct_newton" %in% fit$solver_attempts$stabilization)
  aug <- sparsenal:::.robust_build_augmentation(x, y, diag(p), 1, 1, rep(1, n), TRUE)
  expect_false(sparsenal:::.robust_direct_eligible(aug, 1))
  tall <- sparsenal:::.robust_build_augmentation(x[, 1:10], y, diag(10), 1, 1, rep(1, n), TRUE)
  expect_true(sparsenal:::.robust_direct_eligible(tall, 1))
  expect_false(sparsenal:::.robust_direct_eligible(tall, 0))
  withr::local_options(list(sparsenal.robust_direct = FALSE))
  expect_false(sparsenal:::.robust_direct_eligible(tall, 1))
})

test_that("a direct route that does not converge falls back to the augmented solve", {
  withr::local_envvar(SSNAL_ROBUST_REDUCED = "0")  # the routes behind the reduced one
  args <- .robust_direct_case("groupfused")
  testthat::local_mocked_bindings(
    .robust_direct_newton = function(...) list(ok = FALSE, reason = "step_budget", steps = 50L),
    .package = "sparsenal")
  fit <- do.call(fit_robust, args)
  expect_identical(fit$status, "validated_numerically")
  expect_identical(fit$solver_attempts$stabilization[1], "direct_newton")
  expect_false(fit$solver_attempts$huber_audit_passed[1])
  expect_identical(fit$configuration$direct_newton_result, "step_budget")
  expect_true(length(fit$solver_attempts$stabilization) > 1L)
  expect_false("huber_direct_newton" %in% fit$solver_algorithms)
  expect_equal(fit$solver_seconds, sum(fit$solver_attempts$solver_seconds), tolerance = 1e-8)
})

test_that("the weighted inlier Gram equals the R crossproduct", {
  set.seed(20261106)
  x <- matrix(rnorm(300), 60, 5); rows <- c(2L, 5L, 9L, 30L, 60L); w <- c(1, 0.5, 2, 0, 3)
  g <- sparsenal:::.robust_weighted_gram_cpp(x, rows, w)
  expect_equal(g, crossprod(x[rows, ], w * x[rows, ]), tolerance = 1e-12)
  expect_true(isSymmetric(g))
  expect_error(sparsenal:::.robust_weighted_gram_cpp(x, c(0L, 2L), c(1, 1)), "invalid row")
})

test_that("a sparse design keeps the sparse Gram and matches the augmented solve", {
  withr::local_envvar(SSNAL_ROBUST_REDUCED = "0")  # the routes behind the reduced one
  set.seed(20261107)
  n <- 500; p <- 30
  x <- Matrix::rsparsematrix(n, p, density = 0.05)
  y <- 0.3 + as.numeric(x %*% rep(c(2, -2, 0), 10)) + rt(n, 3)
  y[1:40] <- y[1:40] + 10
  fit <- fit_robust(x, y, penalty = "genlasso", D = fusion_matrix_1d(p), lambda = 5, delta = 1)
  expect_identical(fit$status, "validated_numerically")
  expect_identical(fit$configuration$direct_newton_result, "accepted")
  withr::local_options(list(sparsenal.robust_direct = FALSE))
  ref <- fit_robust(x, y, penalty = "genlasso", D = fusion_matrix_1d(p), lambda = 5, delta = 1)
  expect_identical(ref$status, "validated_numerically")
  expect_equal(fit$audit$objective, ref$audit$objective, tolerance = 1e-8)
})
