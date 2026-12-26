# The compiled Cholesky factor and the lasso step of the direct Huber
# route, the separable route's precision refinement, and the solver_tol option.

test_that("the compiled Cholesky factor matches chol() and signals indefinite matrices", {
  set.seed(1624117)
  A <- matrix(rnorm(80 * 30), 80, 30); M <- crossprod(A)
  U <- sparsenal:::.robust_chol_upper_cpp(M)
  expect_equal(U, unname(chol(M)), tolerance = 1e-10)
  expect_equal(crossprod(U), M, tolerance = 1e-10)
  expect_true(all(U[lower.tri(U)] == 0))
  expect_null(sparsenal:::.robust_chol_upper_cpp(M - diag(2 * max(eigen(M)$values), 30)))
})

test_that("the lasso step of the direct route reaches the z-form fit", {
  withr::local_envvar(SSNAL_ROBUST_REDUCED = "0")  # the routes behind the reduced one
  set.seed(5310742)
  n <- 600; p <- 60
  x <- matrix(rnorm(n * p), n, p)
  b <- c(rep(c(1.5, -1), 4), rep(0, p - 8))
  y <- 0.3 + as.numeric(x %*% b) + rt(n, 3)
  bad <- sample(n, n %/% 10); y[bad] <- y[bad] + 15
  lam <- c(400, 150, 60, 20)
  fit <- fit_robust(x, y, lambda = lam, delta = 1.3)
  withr::local_envvar(SSNAL_ROBUST_DIRECT_LASSO = "0")
  ref <- fit_robust(x, y, lambda = lam, delta = 1.3)
  expect_true(all(fit$status == "validated_numerically"))
  expect_true(all(ref$status == "validated_numerically"))
  for (k in seq_along(lam)) {
    expect_true("huber_direct_newton" %in% fit$fits[[k]]$solver_algorithms)
    expect_lte(fit$audit[[k]]$kkt, 1e-6)
    # The nested lasso engine took every step; the z-form none.
    expect_gt(fit$fits[[k]]$configuration$direct_lasso_steps, 0L)
    expect_identical(fit$fits[[k]]$configuration$direct_zform_steps, 0L)
    expect_identical(ref$fits[[k]]$configuration$direct_lasso_steps, 0L)
  }
  expect_equal(as.numeric(fit$objective), as.numeric(ref$objective), tolerance = 1e-10)
  expect_equal(as.matrix(fit$beta), as.matrix(ref$beta), tolerance = 1e-6)
})

test_that("the default solver_tol follows the sparsenal.robust_solver_tol option", {
  set.seed(2731590)
  n <- 120; p <- 8
  x <- matrix(rnorm(n * p), n, p); y <- x[, 1] - x[, 2] + rnorm(n)
  withr::local_options(list(sparsenal.robust_solver_tol = NULL))
  base <- fit_robust(x, y, lambda = 20, delta = 1)
  expect_equal(base$configuration$solver_tol, 1e-8)
  withr::local_options(list(sparsenal.robust_solver_tol = 1e-7))
  loose <- fit_robust(x, y, lambda = 20, delta = 1)
  expect_equal(loose$configuration$solver_tol, 1e-7)
  expect_identical(loose$status, "validated_numerically")
  expect_equal(loose$audit$objective, base$audit$objective, tolerance = 1e-9)
})

test_that("a nested lasso step that is not certified falls back to the z-form", {
  withr::local_envvar(SSNAL_ROBUST_REDUCED = "0")  # the routes behind the reduced one
  set.seed(5310742)
  n <- 600; p <- 60
  x <- matrix(rnorm(n * p), n, p)
  b <- c(rep(c(1.5, -1), 4), rep(0, p - 8))
  y <- 0.3 + as.numeric(x %*% b) + rt(n, 3)
  bad <- sample(n, n %/% 10); y[bad] <- y[bad] + 15
  lam <- 400 * 0.75^(0:9)
  withr::local_options(list(sparsenal.robust_direct_lasso_passes = 1L))
  fit <- fit_robust(x, y, lambda = lam, delta = 1.3)
  withr::local_envvar(SSNAL_ROBUST_DIRECT_LASSO = "0")
  ref <- fit_robust(x, y, lambda = lam, delta = 1.3)
  expect_true(all(fit$status == "validated_numerically"))
  cf <- lapply(fit$fits, `[[`, "configuration")
  fallback <- vapply(cf, function(z) isTRUE(z$direct_lasso_fallback), logical(1))
  lasso <- vapply(cf, function(z) z$direct_lasso_steps, integer(1))
  zform <- vapply(cf, function(z) z$direct_zform_steps, integer(1))
  # A failed step is finished by the z-form.
  expect_true(fallback[1])
  expect_true(all(zform[fallback] > 0L))
  # The count of consecutive failures on the path: after 3, later points use
  # the z-form at once (no lasso step, no fallback).
  failures <- 0L; skipped <- 0L
  for (k in seq_along(lam)) {
    if (failures >= 3L) {
      expect_identical(lasso[k], 0L); expect_false(fallback[k]); skipped <- skipped + 1L
    } else if (fallback[k]) failures <- failures + 1L else if (lasso[k] > 0L) failures <- 0L
  }
  expect_gt(skipped, 0L)
  expect_equal(as.numeric(fit$objective), as.numeric(ref$objective), tolerance = 1e-10)
})

.robust_refine_case <- function(seed, grouped) {
  set.seed(seed)
  n <- 100; p <- 300
  x <- matrix(rnorm(n * p), n, p)
  y <- drop(x[, 1:5] %*% c(2, -2, 1.5, -1, 1)) + rt(n, 2)
  o <- sample.int(n, n * 0.4); y[o] <- y[o] + 4
  lmax <- max(abs(crossprod(x, pmax(-1, pmin(1, y - median(y))))))
  args <- list(x = x, y = y, lambda = lmax * c(0.5, 0.3), delta = 1)
  if (grouped) { args$penalty <- "group"; args$groups <- rep(seq_len(p / 3), each = 3) }
  args
}

test_that("the separable lasso route refines a point that misses the audit", {
  withr::local_envvar(SSNAL_ROBUST_REDUCED = "0")  # the routes behind the reduced one
  args <- .robust_refine_case(4417021L, FALSE)
  fit <- do.call(fit_robust, c(args, list(solver_tol = 1e-2)))
  ref <- do.call(fit_robust, c(args, list(solver_tol = 1e-9)))
  expect_true(all(fit$status == "validated_numerically"))
  f1 <- fit$fits[[1]]
  expect_identical(f1$configuration$separable_refined_result, "accepted")
  expect_true("precision_refinement" %in% f1$solver_algorithms)
  expect_lte(f1$audit$kkt, 1e-6)
  expect_equal(as.numeric(fit$objective), as.numeric(ref$objective), tolerance = 1e-8)
  withr::local_envvar(SSNAL_ROBUST_REFINE = "0")
  off <- do.call(fit_robust, c(args, list(solver_tol = 1e-2)))
  expect_false("precision_refinement" %in% off$fits[[1]]$solver_algorithms)
})

test_that("the separable group route runs the refinement and stays certified", {
  skip_on_cran()
  withr::local_envvar(SSNAL_ROBUST_REDUCED = "0")  # the routes behind the reduced one
  args <- .robust_refine_case(5528130L, TRUE)
  fit <- do.call(fit_robust, c(args, list(solver_tol = 1e-3)))
  ref <- do.call(fit_robust, c(args, list(solver_tol = 1e-9)))
  expect_true(all(fit$status == "validated_numerically"))
  f1 <- fit$fits[[1]]
  # The group engine (no carried sigma) runs the refinement; at this size its
  # point is finished by the group face polish inside the refined attempt.
  expect_true(isTRUE(f1$configuration$separable_refined_attempted))
  expect_true("precision_refinement" %in% f1$solver_algorithms)
  expect_lte(f1$audit$kkt, 1e-6)
  expect_equal(as.numeric(fit$objective), as.numeric(ref$objective), tolerance = 1e-8)
})
