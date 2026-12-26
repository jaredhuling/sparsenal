.robust_warm_correction_fixture <- function() {
  x <- matrix(c(1, 2), ncol = 1)
  y <- c(2, 4)
  D <- matrix(1, 1, 1)
  X <- cbind(1, x)
  DF <- matrix(c(0, 1), nrow = 1)
  aug <- list(A = matrix(0, 2, 4), b = y, E = matrix(0, 3, 4),
    X = X, DF = DF, keep = c(TRUE, TRUE), p = 2L, n = 2L,
    metrics = list())
  workspace <- list(augmentation = aug, native = new.env(), delta = 1)
  start <- list(primal = c(0, 1, 0, 0), dual = c(0, 0, 0),
    lambda = 0.01, objective = 2.01)
  list(x = x, y = y, D = D, aug = aug, workspace = workspace,
    start = start, group_spec = list(id = 1L, group.weights = 1))
}

.robust_warm_correction_native_fit <- function(theta = c(0, 1, 0, 0)) {
  list(beta = matrix(theta, ncol = 1), dual = matrix(c(0, 0, 0), ncol = 1),
    kkt = 0, iter = 2L, diagnostics = list(algorithms = "groupfused-z"))
}

.robust_warm_correction_audit <- function(valid = TRUE, objective = 2,
                                          audit_seconds = 0.04) {
  list(valid = valid, objective = objective, augmented_objective = objective,
    kkt = if (valid) 0 else 1, relative_dual_gap = if (valid) 0 else 1,
    audit_seconds = audit_seconds)
}

test_that("a successful previous-primal correction skips native solving", {
  withr::local_envvar(SSNAL_ROBUST_REDUCED = "0")  # the routes behind the reduced one
  # Exercises the augmented solver's fallback sequence, which the direct
  # Newton route (R/robust-direct.R) and the separable route
  # (R/robust-separable.R) would otherwise preempt.
  withr::local_options(list(sparsenal.robust_direct = FALSE, sparsenal.robust_separable = FALSE))
  f <- .robust_warm_correction_fixture()
  native_calls <- list()
  correction_audit <- .robust_warm_correction_audit(valid = TRUE,
    objective = 2.5, audit_seconds = 0.03)
  testthat::local_mocked_bindings(
    .robust_workspace_augmentation = function(workspace, lambda) f$aug,
    .genlasso_polish = function(theta, ...) {
      expect_equal(as.numeric(theta), f$start$primal)
      list(polished = TRUE, beta = matrix(f$start$primal, ncol = 1), kkt = 0)
    },
    .robust_audit = function(...) correction_audit,
    .robust_group_native = function(...) {
      native_calls[[length(native_calls) + 1L]] <<- list(...)
      stop("native solver must not run after accepted correction")
    },
    .package = "sparsenal")

  fit <- sparsenal:::.robust_group_solve(f$x, f$y, f$D,
    lambda = 1, delta = 1, weights = rep(1, 2), intercept = TRUE,
    solver_tol = 1e-8, audit_tol = 1e-6, max_outer = 10L, max_inner = 10L,
    group_spec = f$group_spec, scalar_polish = TRUE,
    workspace = f$workspace, start = f$start)

  expect_length(native_calls, 0L)
  expect_identical(fit$status, "validated_numerically")
  expect_true(fit$configuration$warm_polish_attempted)
  expect_true(fit$configuration$polish_accepted)
  expect_true(fit$configuration$warm_started)
  expect_false(fit$configuration$native_warm_started)
  expect_equal(fit$solver_attempts$outer_iterations, c(0L, 0L))
  expect_equal(fit$solver_attempts$outer_budget, c(10L, 10L))
  # The incumbent is evaluated at lambda=1: the previous solution's objective
  # at lambda=0.01 is 2.01 (Huber loss 2 plus penalty 0.01), while
  # the current objective is 3. The mocked audited correction lies between them.
  expect_equal(fit$solver_attempts$objective[1], 3, tolerance = 1e-12)
  expect_equal(fit$audit$objective, 2.5, tolerance = 1e-12)
  expect_equal(fit$solver_seconds,
    sum(fit$solver_attempts$solver_seconds), tolerance = 1e-7)
})

test_that("a rejected correction falls back cold without spending outer budget", {
  withr::local_envvar(SSNAL_ROBUST_REDUCED = "0")  # the routes behind the reduced one
  # Exercises the augmented solver's fallback sequence, which the direct
  # Newton route (R/robust-direct.R) and the separable route
  # (R/robust-separable.R) would otherwise preempt.
  withr::local_options(list(sparsenal.robust_direct = FALSE, sparsenal.robust_separable = FALSE))
  f <- .robust_warm_correction_fixture()
  native_calls <- list()
  correction_audit <- .robust_warm_correction_audit(valid = FALSE,
    objective = 0.5, audit_seconds = 0.03)
  testthat::local_mocked_bindings(
    .robust_workspace_augmentation = function(workspace, lambda) f$aug,
    .genlasso_polish = function(theta, ...) {
      list(polished = TRUE, beta = matrix(f$start$primal, ncol = 1), kkt = 0)
    },
    .robust_audit = function(...) correction_audit,
    .robust_group_native = function(A, b, E, id, qw, lambda, tol, max_outer,
                                   max_inner, diagonal_bound = FALSE,
                                   strict_inner = FALSE, workspace = NULL,
                                   start = NULL) {
      native_calls[[length(native_calls) + 1L]] <<- list(
        max_outer = max_outer, workspace = workspace, start = start)
      .robust_warm_correction_native_fit()
    },
    .robust_group_audit = function(...) .robust_warm_correction_audit(
      valid = TRUE, objective = 2, audit_seconds = 0.04),
    .package = "sparsenal")

  fit <- sparsenal:::.robust_group_solve(f$x, f$y, f$D,
    lambda = 1, delta = 1, weights = rep(1, 2), intercept = TRUE,
    solver_tol = 1e-8, audit_tol = 1e-6, max_outer = 10L, max_inner = 10L,
    group_spec = f$group_spec, scalar_polish = TRUE,
    workspace = f$workspace, start = f$start)

  expect_length(native_calls, 1L)
  expect_identical(native_calls[[1]]$max_outer, 10L)
  expect_identical(native_calls[[1]]$workspace, f$workspace)
  expect_null(native_calls[[1]]$start)
  expect_identical(fit$status, "validated_numerically")
  expect_false(fit$configuration$polish_accepted)
  expect_true(fit$configuration$warm_polish_attempted)
  expect_true(fit$configuration$warm_started)
  expect_false(fit$configuration$native_warm_started)
  expect_identical(fit$solver_attempts$stabilization,
    c("previous_validated_primal", "active_set_polish", "upper_bound"))
  expect_equal(fit$solver_attempts$outer_budget, c(10L, 10L, 10L))
  expect_equal(fit$solver_attempts$outer_iterations, c(0L, 0L, 2L))
  expect_false(fit$solver_attempts$huber_audit_passed[2])
  expect_true(fit$solver_attempts$huber_audit_passed[3])
  expect_equal(fit$solver_seconds,
    sum(fit$solver_attempts$solver_seconds), tolerance = 1e-7)
  expect_equal(fit$audit$audit_seconds,
    sum(fit$solver_attempts$audit_seconds), tolerance = 1e-7)
})

test_that("the correction must pass the original Huber audit", {
  withr::local_envvar(SSNAL_ROBUST_REDUCED = "0")  # the routes behind the reduced one
  # Exercises the augmented solver's fallback sequence, which the direct
  # Newton route (R/robust-direct.R) and the separable route
  # (R/robust-separable.R) would otherwise preempt.
  withr::local_options(list(sparsenal.robust_direct = FALSE, sparsenal.robust_separable = FALSE))
  f <- .robust_warm_correction_fixture()
  native_calls <- list()
  invalid_audit <- .robust_warm_correction_audit(valid = FALSE,
    objective = 0.5, audit_seconds = 0.03)
  testthat::local_mocked_bindings(
    .robust_workspace_augmentation = function(workspace, lambda) f$aug,
    .genlasso_polish = function(theta, ...) {
      list(polished = TRUE, beta = matrix(f$start$primal, ncol = 1), kkt = 0)
    },
    .robust_audit = function(...) invalid_audit,
    .robust_group_native = function(...) {
      native_calls[[length(native_calls) + 1L]] <<- list(...)
      .robust_warm_correction_native_fit()
    },
    .robust_group_audit = function(...) .robust_warm_correction_audit(
      valid = TRUE, objective = 2, audit_seconds = 0.04),
    .package = "sparsenal")

  fit <- sparsenal:::.robust_group_solve(f$x, f$y, f$D,
    lambda = 1, delta = 1, weights = rep(1, 2), intercept = TRUE,
    solver_tol = 1e-8, audit_tol = 1e-6, max_outer = 10L, max_inner = 10L,
    group_spec = f$group_spec, scalar_polish = TRUE,
    workspace = f$workspace, start = f$start)

  expect_length(native_calls, 1L)
  expect_null(native_calls[[1]]$start)
  expect_false(fit$solver_attempts$huber_audit_passed[2])
  expect_false(fit$configuration$polish_accepted)
  expect_true(fit$solver_attempts$huber_audit_passed[3])
  expect_identical(fit$status, "validated_numerically")
})
