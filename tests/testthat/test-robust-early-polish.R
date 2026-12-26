.robust_early_polish_fixture <- function(max_outer = 8L) {
  x <- matrix(c(1, 0, 0, 1, 1, 1), nrow = 3, ncol = 2)
  y <- c(0.4, -0.2, 0.1)
  D <- diag(2)
  aug <- list(A = matrix(0, 3, 5), E = matrix(0, 5, 5), b = y,
    X = x, DF = D, keep = rep(TRUE, 3), p = 2L, n = 3L, metrics = list())
  list(x = x, y = y, D = D, aug = aug, max_outer = max_outer,
    group_spec = list(id = seq_len(nrow(D)), group.weights = rep(1, nrow(D))))
}

.robust_early_polish_native_fit <- function(outer = 2L, kkt = 0.005) {
  list(diagnostics = data.frame(algorithms = "sparse-z+groupfused-z"),
    beta = matrix(c(0.1, -0.2, 0.05, 0, -0.04), ncol = 1),
    dual = matrix(c(0.01, -0.02), ncol = 1), kkt = kkt, iter = outer)
}

.robust_early_polish_group_audit <- function(valid = FALSE, objective = 1) {
  list(valid = valid, objective = objective, augmented_objective = objective,
    audit_seconds = 0.1, kkt = if (valid) 0 else 1,
    relative_dual_gap = if (valid) 0 else 1)
}

test_that("an accepted early scalar correction prevents native retries", {
  withr::local_envvar(SSNAL_ROBUST_REDUCED = "0")  # the routes behind the reduced one
  # Exercises the augmented solver's fallback sequence, which the direct
  # Newton route (R/robust-direct.R) and the separable route
  # (R/robust-separable.R) would otherwise preempt.
  withr::local_options(list(sparsenal.robust_direct = FALSE, sparsenal.robust_separable = FALSE))
  f <- .robust_early_polish_fixture()
  native_calls <- list()
  testthat::local_mocked_bindings(
    .robust_build_augmentation = function(...) f$aug,
    .robust_group_native = function(A, b, E, id, qw, alpha, tol, max_outer,
                                   max_inner, diagonal_bound, strict_inner = FALSE, ...) {
      native_calls[[length(native_calls) + 1L]] <<- c(max_outer = max_outer,
        diagonal_bound = as.numeric(diagonal_bound), strict_inner = as.numeric(strict_inner), tol = tol)
      .robust_early_polish_native_fit()
    },
    .robust_group_audit = function(...) .robust_early_polish_group_audit(),
    .genlasso_polish = function(beta, ...) {
      list(beta = matrix(c(0.1, -0.2, 0.05, 0, -0.04), ncol = 1),
        kkt = 0, polished = TRUE)
    },
    .robust_audit = function(...) list(valid = TRUE, objective = 0.9,
      augmented_objective = 0.9, audit_seconds = 0.2, kkt = 0,
      relative_dual_gap = 0, penalty_dual = c(0, 0)),
    .package = "sparsenal")

  fit <- sparsenal:::.robust_group_solve(f$x, f$y, f$D, 0.2, 0.8,
    weights = rep(1, length(f$y)), intercept = FALSE, solver_tol = 0.01,
    audit_tol = 1e-6, max_outer = f$max_outer, max_inner = 4L,
    dual_maxit = 20L, projection_maxit = 30L, group_spec = f$group_spec,
    scalar_polish = TRUE)

  expect_length(native_calls, 1L)
  expect_equal(unname(native_calls[[1]]["max_outer"]), as.numeric(f$max_outer))
  expect_true(native_calls[[1]]["diagonal_bound"] == 1)
  expect_identical(fit$status, "validated_numerically")
  expect_true(fit$configuration$polish_attempted)
  expect_true(fit$configuration$polish_accepted)
  expect_identical(tail(fit$solver_attempts$stabilization, 1), "active_set_polish")
  expect_equal(tail(fit$solver_attempts$outer_iterations, 1), 0)
  expect_lte(sum(fit$solver_attempts$outer_iterations), f$max_outer)
  expect_equal(fit$audit$objective, 0.9)
  expect_equal(fit$audit$audit_seconds,
    sum(fit$solver_attempts$audit_seconds), tolerance = 1e-12)
  expect_equal(fit$solver_seconds,
    sum(fit$solver_attempts$solver_seconds), tolerance = 1e-8)
})

test_that("a failed early correction keeps its incumbent and retry budget", {
  withr::local_envvar(SSNAL_ROBUST_REDUCED = "0")  # the routes behind the reduced one
  # Exercises the augmented solver's fallback sequence, which the direct
  # Newton route (R/robust-direct.R) and the separable route
  # (R/robust-separable.R) would otherwise preempt.
  withr::local_options(list(sparsenal.robust_direct = FALSE, sparsenal.robust_separable = FALSE))
  f <- .robust_early_polish_fixture(max_outer = 8L)
  native_calls <- list()
  testthat::local_mocked_bindings(
    .robust_build_augmentation = function(...) f$aug,
    .robust_group_native = function(A, b, E, id, qw, alpha, tol, max_outer,
                                   max_inner, diagonal_bound, strict_inner = FALSE, ...) {
      native_calls[[length(native_calls) + 1L]] <<- c(max_outer = max_outer,
        diagonal_bound = as.numeric(diagonal_bound), strict_inner = as.numeric(strict_inner), tol = tol)
      .robust_early_polish_native_fit(outer = 2L, kkt = 0.005)
    },
    .robust_group_audit = function(...) .robust_early_polish_group_audit(),
    .genlasso_polish = function(beta, ...) {
      list(beta = beta, kkt = Inf, polished = TRUE)
    },
    .robust_audit = function(...) stop("mock early correction audit failure"),
    .package = "sparsenal")

  fit <- sparsenal:::.robust_group_solve(f$x, f$y, f$D, 0.2, 0.8,
    weights = rep(1, length(f$y)), intercept = FALSE, solver_tol = 0.01,
    audit_tol = 1e-6, max_outer = f$max_outer, max_inner = 4L,
    dual_maxit = 20L, projection_maxit = 30L, group_spec = f$group_spec,
    scalar_polish = TRUE)

  expect_length(native_calls, 3L)
  expect_equal(vapply(native_calls, `[[`, numeric(1), "max_outer"), c(8, 6, 4))
  expect_equal(vapply(native_calls, `[[`, numeric(1), "diagonal_bound"), c(1, 1, 0))
  expect_equal(vapply(native_calls, `[[`, numeric(1), "strict_inner"), c(0, 0, 0))
  expect_equal(vapply(native_calls, `[[`, numeric(1), "tol"), c(0.01, 0.001, 0.001))
  expect_lte(sum(fit$solver_attempts$outer_iterations), f$max_outer)
  expect_identical(fit$status, "numerical_failure")
  expect_false(fit$audit$valid)
  expect_equal(fit$audit$objective, 1)
  expect_true(fit$configuration$polish_attempted)
  expect_false(fit$configuration$polish_accepted)
  expect_identical(fit$configuration$polish_audit_error,
    "mock early correction audit failure")
  expect_identical(fit$solver_attempts$stabilization,
    c("upper_bound", "active_set_polish", "upper_bound", "exact_diagonal"))
  expect_equal(fit$audit$audit_seconds,
    sum(fit$solver_attempts$audit_seconds), tolerance = 1e-12)
  expect_equal(fit$solver_seconds,
    sum(fit$solver_attempts$solver_seconds), tolerance = 1e-8)
  expect_equal(fit$beta_full, c(0.1, -0.2))
})

test_that("non-singleton grouped Huber solves never invoke scalar correction", {
  withr::local_envvar(SSNAL_ROBUST_REDUCED = "0")  # the routes behind the reduced one
  # Exercises the augmented solver's fallback sequence, which the direct
  # Newton route (R/robust-direct.R) and the separable route
  # (R/robust-separable.R) would otherwise preempt.
  withr::local_options(list(sparsenal.robust_direct = FALSE, sparsenal.robust_separable = FALSE))
  f <- .robust_early_polish_fixture(max_outer = 4L)
  native_calls <- 0L
  testthat::local_mocked_bindings(
    .robust_build_augmentation = function(...) f$aug,
    .robust_group_native = function(...) {
      native_calls <<- native_calls + 1L
      .robust_early_polish_native_fit(outer = 2L, kkt = 1)
    },
    .robust_group_audit = function(...) .robust_early_polish_group_audit(),
    .robust_scalar_polish = function(...) stop("scalar polish must not run"),
    .package = "sparsenal")

  fit <- sparsenal:::.robust_group_solve(f$x, f$y, f$D, 0.2, 0.8,
    weights = rep(1, length(f$y)), intercept = FALSE, solver_tol = 0.01,
    audit_tol = 1e-6, max_outer = f$max_outer, max_inner = 4L,
    dual_maxit = 20L, projection_maxit = 30L, group_spec = f$group_spec,
    scalar_polish = FALSE)

  expect_equal(native_calls, 2L)
  # The grouped face polish runs after the first failed attempt and again on
  # the final incumbent; neither run uses SSNAL outer iterations.
  expect_identical(fit$solver_attempts$stabilization,
    c("upper_bound", "group_face_polish", "exact_diagonal", "group_face_polish"))
  expect_true(fit$configuration$group_polish_attempted)
  expect_false(fit$configuration$group_polish_accepted)
  expect_false(isTRUE(fit$configuration$polish_attempted))
  expect_lte(sum(fit$solver_attempts$outer_iterations), f$max_outer)
})

test_that("an augmentation build error preserves the incumbent scalar fit", {
  x <- matrix(c(1, 0, 0, 1), nrow = 2)
  y <- c(0.5, -0.25)
  D <- diag(2)
  attempts <- data.frame(attempt = 1L, solver_tol = 1e-8,
    outer_budget = 5L, outer_iterations = 2L, reported_outer_iterations = 2L,
    stabilization = "upper_bound", solver_seconds = 0.25, audit_seconds = 0.15,
    subsolver_certified = FALSE, objective = 10, huber_kkt = 1,
    relative_dual_gap = 1, huber_audit_passed = FALSE)
  incumbent <- list(beta = c(0.4, -0.3), beta_full = c(0.4, -0.3),
    intercept = 0, outlier = c(0.1, -0.2), fitted = c(0.4, -0.3),
    residual = y - c(0.4, -0.3), status = "numerical_failure",
    audit = list(valid = FALSE, objective = 10, audit_seconds = 0.15,
      kkt = 1, relative_dual_gap = 1),
    solver_seconds = 0.25, solver_attempts = attempts,
    solver_algorithms = "ssnal_groupfused_singletons",
    configuration = list(lambda = 0.2, delta = 0.8, solver_tol = 1e-8,
      audit_tol = 1e-6, max_outer = 5L, max_inner = 2L,
      dual_maxit = 11L, projection_maxit = 20L, dual_maxit_used = FALSE,
      polish_attempted = FALSE, polish_accepted = FALSE))

  testthat::local_mocked_bindings(
    .robust_build_augmentation = function(...) {
      stop("mock augmentation build failure")
    },
    .package = "sparsenal")

  fit <- sparsenal:::.robust_scalar_polish(incumbent, x, y, D,
    lambda = 0.2, delta = 0.8, weights = c(1, 1), intercept = FALSE,
    solver_tol = 1e-8, audit_tol = 1e-6, max_outer = 5L, max_inner = 2L,
    dual_maxit = 11L, projection_maxit = 20L)

  expect_identical(fit$status, incumbent$status)
  expect_false(fit$audit$valid)
  expect_equal(fit$audit$objective, incumbent$audit$objective)
  expect_equal(fit$beta_full, incumbent$beta_full)
  expect_equal(fit$outlier, incumbent$outlier)
  expect_true(fit$configuration$polish_attempted)
  expect_false(fit$configuration$polish_accepted)
  expect_identical(fit$configuration$polish_error,
    "mock augmentation build failure")
  expect_identical(tail(fit$solver_attempts$stabilization, 1),
    "active_set_polish")
  expect_equal(tail(fit$solver_attempts$outer_iterations, 1), 0)
  expect_equal(tail(fit$solver_attempts$audit_seconds, 1), 0)
  expect_gte(tail(fit$solver_attempts$solver_seconds, 1), 0)
  expect_equal(fit$audit$audit_seconds,
    sum(fit$solver_attempts$audit_seconds), tolerance = 1e-12)
  expect_equal(fit$solver_seconds,
    sum(fit$solver_attempts$solver_seconds), tolerance = 1e-8)
})

test_that("grouped strict accuracy follows only a failed existing fallback", {
  withr::local_envvar(c(SSNAL_GF_LOOSE_INNER = "1"))
  f <- .robust_early_polish_fixture(max_outer = 10L)
  calls <- list()
  testthat::local_mocked_bindings(
    .robust_build_augmentation = function(...) f$aug,
    .robust_group_native = function(A, b, E, id, qw, alpha, tol, max_outer,
                                   max_inner, diagonal_bound, strict_inner = FALSE, ...) {
      calls[[length(calls) + 1L]] <<- c(budget = max_outer,
        bound = as.numeric(diagonal_bound), strict = as.numeric(strict_inner))
      .robust_early_polish_native_fit(outer = 2L, kkt = 0.005)
    },
    .robust_group_audit = function(...) {
      .robust_early_polish_group_audit(valid = length(calls) == 4L)
    },
    .robust_scalar_polish = function(...) stop("grouped solve must not use scalar polish"),
    .package = "sparsenal")

  fit <- sparsenal:::.robust_group_solve(f$x, f$y, f$D, 0.2, 0.8,
    intercept = FALSE, solver_tol = 0.01, max_outer = 10L,
    group_spec = f$group_spec)
  expect_identical(fit$status, "validated_numerically")
  expect_length(calls, 4L)
  expect_equal(vapply(calls, `[[`, numeric(1), "strict"), c(0, 0, 0, 1))
  expect_equal(vapply(calls, `[[`, numeric(1), "bound"), c(1, 1, 0, 0))
  expect_equal(vapply(calls, `[[`, numeric(1), "budget"), c(10, 8, 6, 4))
  expect_lte(sum(fit$solver_attempts$outer_iterations), 10L)
  expect_identical(tail(fit$solver_attempts$stabilization, 1), "exact_diagonal_strict")
  expect_true(fit$configuration$strict_inner_refinement)
  expect_equal(fit$audit$audit_seconds,
    sum(fit$solver_attempts$audit_seconds), tolerance = 1e-12)
})

test_that("a grouped retry is skipped when strict accuracy would not change", {
  for (setting in list(c(route = "groupfused-y", loose = "1"),
                       c(route = "groupfused-z", loose = "0"))) {
    local({
      withr::local_envvar(c(SSNAL_GF_LOOSE_INNER = setting[["loose"]]))
      f <- .robust_early_polish_fixture(max_outer = 10L)
      calls <- 0L
      testthat::local_mocked_bindings(
        .robust_build_augmentation = function(...) f$aug,
        .robust_group_native = function(...) {
          calls <<- calls + 1L
          z <- .robust_early_polish_native_fit()
          z$diagnostics$algorithms <- setting[["route"]]
          z
        },
        .robust_group_audit = function(...) .robust_early_polish_group_audit(),
        .package = "sparsenal")
      fit <- sparsenal:::.robust_group_solve(f$x, f$y, f$D, 0.2, 0.8,
        intercept = FALSE, solver_tol = 0.01, max_outer = 10L,
        group_spec = f$group_spec)
      expect_equal(calls, 3L)
      expect_false(fit$configuration$strict_inner_refinement)
      expect_false("exact_diagonal_strict" %in% fit$solver_attempts$stabilization)
      expect_identical(Sys.getenv("SSNAL_GF_LOOSE_INNER"), setting[["loose"]])
    })
  }
})
