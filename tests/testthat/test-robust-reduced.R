# The reduced Newton route for Huber fits (R/robust-reduced.R).

.reduced_case <- function(penalty, n, p, seed, weighted = FALSE) {
  set.seed(seed)
  x <- matrix(rnorm(n * p), n, p)
  b <- rep(c(0, 1.5, 1.5, 0, -1), each = 4, length.out = p)
  if (penalty %in% c("lasso", "group", "mcp")) b[-(1:12)] <- 0
  y <- 0.5 + as.numeric(x %*% b) + rt(n, 3)
  w <- if (weighted) rep(c(1, 0.5, 2, 0), length.out = n) else rep(1, n)
  args <- list(x = x, y = y, penalty = penalty, lambda = 15, delta = 1.2, weights = w)
  if (penalty %in% c("genlasso", "groupfused")) args$D <- fusion_matrix_1d(p)
  if (penalty == "groupfused") args$d.groups <- ceiling(seq_len(p - 1) / 4)
  if (penalty == "group") args$groups <- ceiling(seq_len(p) / 4)
  args
}

test_that("the reduced route reaches the optimum of the earlier routes", {
  skip_on_cran()
  for (penalty in c("lasso", "genlasso", "group", "groupfused")) for (dims in list(c(150, 20), c(60, 100)))
    for (weighted in c(FALSE, TRUE)) for (delta in c(1.2, 0.02)) {
      args <- .reduced_case(penalty, dims[1], dims[2], 20261222, weighted)
      args$delta <- delta; args$lambda <- 15 * delta
      fit <- do.call(fit_robust, args)
      expect_identical(fit$status, "validated_numerically")
      expect_identical(fit$solver_algorithms[1L], "huber_reduced_ssnal")
      withr::with_envvar(c(SSNAL_ROBUST_REDUCED = "0"), ref <- do.call(fit_robust, args))
      expect_false("huber_reduced_ssnal" %in% ref$solver_algorithms)
      if (identical(ref$status, "validated_numerically"))
        expect_equal(fit$audit$objective, ref$audit$objective, tolerance = 1e-6)
    }
})

test_that("second differences use the change of variables and graphs with cycles do not", {
  p <- 30
  D <- diff(diag(p), differences = 2)
  B <- .robust_right_inverse(Matrix::Matrix(D, sparse = TRUE))
  expect_equal(D %*% B, diag(p - 2), tolerance = 1e-8, ignore_attr = TRUE)
  args <- .reduced_case("genlasso", 80, p, 20261223)
  args$D <- D
  expect_identical(do.call(fit_robust, args)$solver_algorithms[1L], "huber_reduced_ssnal")
  cycle <- rbind(as.matrix(fusion_matrix_1d(p)), c(1, numeric(p - 2), -1))
  expect_null(.robust_right_inverse(Matrix::Matrix(cycle, sparse = TRUE)))
  args$D <- cycle
  fit <- do.call(fit_robust, args)
  expect_identical(fit$status, "validated_numerically")
  expect_false("huber_reduced_ssnal" %in% fit$solver_algorithms)
})

test_that("every fit of the scale step passes its audit", {
  for (penalty in c("lasso", "group", "genlasso")) {
    args <- .reduced_case(penalty, 200, 40, 20261224)
    args$lambda <- args$delta <- args$weights <- NULL
    fit <- do.call(fit_robust, args)
    expect_identical(fit$status, "validated_numerically")
    expect_true(all(is.finite(fit$scale_contract$path_mad)))
  }
})

test_that("a reduced solve that does not converge continues with the earlier routes", {
  args <- .reduced_case("lasso", 100, 20, 20261225)
  testthat::local_mocked_bindings(
    .robust_reduced_solve = function(...) list(ok = FALSE, reason = "subsolver_not_certified", steps = 1L),
    .package = "sparsenal")
  fit <- do.call(fit_robust, args)
  expect_identical(fit$status, "validated_numerically")
  expect_identical(fit$configuration$reduced_result, "subsolver_not_certified")
  expect_false("huber_reduced_ssnal" %in% fit$solver_algorithms)
})

test_that("degenerate Huber designs are solved", {
  set.seed(20261226)
  x <- matrix(sample(0:1, 80 * 12, TRUE), 80); x[, 5] <- x[, 4]; x[, 9] <- 0
  y <- round(x[, 1] * 2 + rnorm(80))
  for (delta in c(1, 0.01)) {
    fit <- fit_robust(x, y, penalty = "lasso", lambda = 5 * delta, delta = delta)
    expect_identical(fit$status, "validated_numerically")
    expect_true(all(is.finite(fit$beta)))
    top <- fit_robust(x, y, penalty = "lasso", lambda = 1e4 * delta, delta = delta)
    expect_identical(top$status, "validated_numerically")
    expect_true(all(top$beta == 0))
  }
})

test_that("a dense design above the storage bound keeps the reduced route", {
  set.seed(20261227)
  n <- 80; p <- 60; x <- matrix(rnorm(n * p), n); y <- drop(x[, 1:3] %*% c(2, -2, 1)) + rt(n, 3)
  xs <- x; xs[sample(length(xs), 0.9 * length(xs))] <- 0
  algorithm <- function(x) unique(unlist(lapply(fit_robust(x, y, penalty = "lasso", lambda = c(20, 10),
    delta = 1.5)$fits, `[[`, "solver_algorithms")))
  f <- fit_robust(x, y, penalty = "lasso", lambda = c(20, 10), delta = 1.5)
  local_mocked_bindings(.robust_separable_max_bytes = 1000, .package = "sparsenal")
  g <- fit_robust(x, y, penalty = "lasso", lambda = c(20, 10), delta = 1.5)
  expect_true("huber_reduced_ssnal" %in% algorithm(x))
  expect_false("huber_reduced_ssnal" %in% algorithm(xs))
  expect_equal(as.matrix(g$beta), as.matrix(f$beta), tolerance = 1e-10)
})
