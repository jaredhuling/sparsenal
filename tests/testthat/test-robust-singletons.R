test_that("scalar Huber fitting agrees with an explicit singleton groupfused fit", {
  skip_if_not_installed("Matrix")
  set.seed(20261027)
  x <- matrix(rnorm(40 * 4), 40, 4)
  y <- 0.35 + as.numeric(x %*% c(0.7, -0.4, 0.2, 0.1)) +
    rnorm(40, sd = 0.3)
  y[c(3, 29)] <- y[c(3, 29)] + c(4, -5)
  # Repeated and non-coordinate analysis rows exercise general D and singleton
  # group reduction, including a rank-deficient row operator.
  D <- rbind(c(1, -1, 0, 0), c(0, 1, -1, 0), c(1, -1, 0, 0),
    c(0, 0, 1, -1), c(1, 0, 0, 0))
  weights <- rep(c(1, 0, 0.5, 2), length.out = length(y))
  labels <- seq_len(nrow(D))
  gw <- stats::setNames(rep(1, nrow(D)), labels)

  scalar <- fit_robust(x, y, penalty = "genlasso", D = D,
    lambda = 0.24, delta = 0.7, weights = weights,
    solver_tol = 1e-8, audit_tol = 3e-5, dual_maxit = 17L)
  grouped <- fit_robust(x, y, penalty = "groupfused", D = D,
    d.groups = labels, group.weights = gw,
    lambda = 0.24, delta = 0.7, weights = weights,
    solver_tol = 1e-8, audit_tol = 3e-5, dual_maxit = 17L)

  expect_identical(scalar$status, "validated_numerically")
  expect_identical(grouped$status, "validated_numerically")
  expect_equal(scalar$intercept, grouped$intercept, tolerance = 2e-5)
  expect_equal(scalar$beta, grouped$beta, tolerance = 2e-5)
  expect_equal(scalar$audit$objective, grouped$audit$objective, tolerance = 2e-6)
  expect_equal(scalar$audit$objective,
    sum(weights * sparsenal:::.robust_huber_loss(
      y - scalar$intercept - as.numeric(x %*% scalar$beta), scalar$delta)) +
      scalar$lambda * sum(abs(D %*% scalar$beta)), tolerance = 2e-8)

  # Recheck the same solution with the retained legacy scalar audit, whose
  # penalty-dual construction is independent of the singleton grouped audit.
  aug <- sparsenal:::.robust_build_augmentation(x, y, D, scalar$lambda,
    scalar$delta, weights, intercept = TRUE)
  legacy <- sparsenal:::.robust_audit(aug$X, y, aug$DF, scalar$beta_full,
    scalar$outlier, weights, scalar$lambda, scalar$delta,
    audit_tol = 5e-5, dual_maxit = 5000L, projection_maxit = 1000L)
  expect_true(legacy$valid)
  expect_equal(legacy$objective, scalar$audit$objective, tolerance = 2e-6)
  expect_lte(abs(legacy$relative_dual_gap), 5e-5)
})

test_that("zero raw penalty remains valid with multirow D and scalar metadata", {
  set.seed(20261028)
  x <- matrix(rnorm(32 * 3), 32, 3,
    dimnames = list(NULL, c("a", "b", "c")))
  y <- 0.2 + as.numeric(x %*% c(0.5, -0.3, 0.8)) + rnorm(32, sd = 0.25)
  D <- rbind(c(1, -1, 0), c(0, 1, -1), c(1, -1, 0), c(0, 0, 1))
  fit <- fit_robust(x, y, penalty = "genlasso", D = D,
    lambda = 0, delta = 0.65, solver_tol = 1e-8, audit_tol = 3e-5,
    dual_maxit = 3L)

  expect_identical(fit$status, "validated_numerically")
  expect_equal(fit$audit$penalty_dual, rep(0, nrow(D)), tolerance = 1e-12)
  expect_identical(fit$penalty, "genlasso")
  expect_equal(as.matrix(fit$D), D)
  expect_null(fit$groups)
  expect_null(fit$d.groups)
  expect_null(fit$group.weights)
  expect_identical(fit$solver_algorithms, "ssnal_groupfused_singletons")
  expect_identical(fit$configuration$dual_maxit_used, FALSE)
  expect_true(is.na(fit$audit$penalty_dual_convergence))
  expect_equal(unname(fit$audit$penalty_dual_counts), c(0, 0))
  expect_named(fit$audit$penalty_dual_counts, c("functions", "gradients"))
  expect_named(stats::coef(fit), c("(Intercept)", "a", "b", "c"))
  expect_length(stats::predict(fit, x[1:5, , drop = FALSE]), 5L)
})

test_that("singleton routing leaves the scalar Gaussian calibration pilot unchanged", {
  skip_on_cran()
  set.seed(20261029)
  x <- matrix(rnorm(36 * 3), 36, 3)
  y <- 0.25 + as.numeric(x %*% c(0.6, -0.2, 0.4)) + rnorm(36, sd = 0.35)
  D <- rbind(c(1, -1, 0), c(0, 1, -1), c(1, -1, 0), c(0, 0, 1))
  seed <- 911L
  alpha <- 0.035
  kappa <- 1.345
  pilot_lambda <- 0.8
  pilot_fraction <- 0.5
  min_calibration <- 4L
  split <- sparsenal:::.robust_make_split(seq_along(y), seed,
    pilot_fraction, min_calibration)
  legacy_scale <- sparsenal:::.robust_scale_contract(x, y, D,
    seq_along(y), split, pilot_lambda, alpha, kappa, min_calibration,
    relative_floor = 1e-8, intercept = TRUE)
  fit <- fit_robust(x, y, penalty = "genlasso", D = D,
    level = alpha, kappa = kappa, pilot_lambda = pilot_lambda,
    seed = seed, pilot_fraction = pilot_fraction,
    min_calibration = min_calibration, solver_tol = 1e-8,
    audit_tol = 3e-5)

  expect_identical(fit$status, "validated_numerically")
  expect_equal(fit$scale_contract$training, legacy_scale$training)
  expect_equal(fit$scale_contract$pilot, legacy_scale$pilot)
  expect_equal(fit$scale_contract$calibration, legacy_scale$calibration)
  expect_equal(fit$scale_contract$pilot_beta, legacy_scale$pilot_beta,
    tolerance = 1e-12)
  expect_equal(fit$scale_contract$scale, legacy_scale$scale, tolerance = 1e-12)
  expect_equal(fit$scale_contract$delta, legacy_scale$delta, tolerance = 1e-12)
  expect_equal(fit$scale_contract$lambda, legacy_scale$lambda, tolerance = 1e-12)
  expect_equal(fit$scale_contract$split_seed, legacy_scale$split_seed)
  expect_identical(fit$scale_contract$scale_method,
    "training-only split-pilot LAD path, smallest calibration residual MAD")
})

test_that("scalar active-set polish rescues an audited singleton fit within budget", {
  withr::local_envvar(SSNAL_ROBUST_REDUCED = "0")  # the routes behind the reduced one
  # Exercises the augmented solver's fallback sequence, which the direct
  # Newton route (R/robust-direct.R) would otherwise preempt.
  # The separable route now validates on the first attempt after the lasso gap fix; the option keeps this test on the active-set polish fallback.
  withr::local_options(list(sparsenal.robust_direct = FALSE, sparsenal.robust_separable = FALSE))
  set.seed(824831)
  x <- matrix(rnorm(120 * 8), 120, 8)
  x[, 1] <- 100 * x[, 1]
  y <- 1 + x[, 1] / 100 - 0.5 * x[, 2] + rnorm(120, sd = 0.3)
  y[1:8] <- y[1:8] + rep(c(-6, 6), 4)
  weights <- rep(c(0, 0.01, 1, 10), 30)

  fit <- fit_robust(x, y, penalty = "lasso", lambda = 0.3, delta = 0.8,
    weights = weights)

  expect_identical(fit$status, "validated_numerically")
  expect_true(fit$audit$valid)
  expect_true(fit$configuration$polish_attempted)
  expect_true(fit$configuration$polish_accepted)
  expect_true(fit$configuration$dual_maxit_used)
  expect_lte(sum(fit$solver_attempts$outer_iterations),
    fit$configuration$max_outer)
  expect_identical(tail(fit$solver_attempts$stabilization, 1),
    "active_set_polish")
  expect_equal(tail(fit$solver_attempts$outer_iterations, 1), 0)

  aug <- sparsenal:::.robust_build_augmentation(x, y, fit$D, fit$lambda,
    fit$delta, weights, intercept = TRUE)
  legacy <- sparsenal:::.robust_audit(aug$X, y, aug$DF, fit$beta_full,
    fit$outlier, weights, fit$lambda, fit$delta,
    audit_tol = fit$audit_limits$tolerance,
    dual_maxit = fit$configuration$dual_maxit,
    projection_maxit = fit$configuration$projection_maxit)
  expect_true(legacy$valid)
  expect_equal(fit$audit$objective, legacy$objective, tolerance = 1e-12)
  expect_equal(fit$audit$kkt, legacy$kkt, tolerance = 1e-12)
})

test_that("active-set polish does not run after the singleton outer budget is spent", {
  set.seed(824831)
  x <- matrix(rnorm(120 * 8), 120, 8)
  x[, 1] <- 100 * x[, 1]
  y <- 1 + x[, 1] / 100 - 0.5 * x[, 2] + rnorm(120, sd = 0.3)
  y[1:8] <- y[1:8] + rep(c(-6, 6), 4)
  weights <- rep(c(0, 0.01, 1, 10), 30)

  fit <- fit_robust(x, y, penalty = "lasso", lambda = 0.3, delta = 0.8,
    weights = weights, solver_tol = 1e-8, max_outer = 1L, max_inner = 1L)

  outer_used <- sum(fit$solver_attempts$outer_iterations)
  expect_lte(outer_used, 1L)
  # The audit may pass or fail at this tiny budget. Once the native solve has
  # consumed the budget, however, the zero-outer active-set repair is barred.
  if (outer_used >= 1L) {
    expect_false(fit$configuration$polish_attempted)
    expect_false("active_set_polish" %in% fit$solver_attempts$stabilization)
  }
})


.robust_singleton_mock_group_fit <- function(x, y, D, lambda, delta,
                                            weights, intercept,
                                            incumbent_objective) {
  p_full <- ncol(x) + as.integer(intercept)
  beta_full <- rep(0, p_full)
  used <- which(weights > 0)
  n_used <- length(used)
  attempts <- data.frame(attempt = 1L, solver_tol = 1e-8,
    outer_budget = 3, outer_iterations = 1, reported_outer_iterations = 1L,
    stabilization = "upper_bound", solver_seconds = 0.2,
    audit_seconds = 0.1, subsolver_certified = FALSE,
    objective = incumbent_objective, huber_kkt = Inf,
    relative_dual_gap = Inf, huber_audit_passed = FALSE)
  list(beta = if (intercept) beta_full[-1L] else beta_full,
    intercept = if (intercept) beta_full[1L] else 0,
    beta_full = beta_full, outlier = numeric(length(y)),
    fitted = rep(0, length(y)), residual = y,
    status = "numerical_failure",
    audit = list(valid = FALSE, objective = incumbent_objective,
      audit_seconds = 0.1, kkt = Inf, relative_dual_gap = Inf),
    storage = NULL, solver_seconds = 0.2,
    gaussian_subsolver_certified = FALSE,
    solver_attempts = attempts,
    gaussian_subsolver_kkt = Inf,
    gaussian_subsolver_objective = NA_real_,
    solver_algorithms = "ssnal_groupfused",
    configuration = list(lambda = lambda, delta = delta,
      solver_tol = 1e-8, audit_tol = 1e-6, max_outer = 3L,
      max_inner = 2L, dual_maxit = 7L, projection_maxit = 20L,
      dual_maxit_used = FALSE))
}

test_that("an error in the optional polish audit retains the incumbent fit", {
  skip_if_not_installed("Matrix")
  x <- matrix(seq_len(12) / 10, 4, 3)
  y <- c(0.2, -0.1, 0.4, 0.3)
  D <- diag(3)
  testthat::local_mocked_bindings(
    .robust_group_solve = function(x, y, D, lambda, delta, weights,
                                   intercept, ...) {
      .robust_singleton_mock_group_fit(x, y, D, lambda, delta, weights,
        intercept, incumbent_objective = 10)
    },
    .genlasso_polish = function(beta, ...) {
      list(beta = beta, a0 = 0, kkt = 0, polished = TRUE)
    },
    .robust_audit = function(...) stop("mock polish audit failure"),
    .package = "sparsenal"
  )

  fit <- sparsenal:::.robust_solve(x, y, D, lambda = 0.2, delta = 0.8,
    intercept = TRUE, solver_tol = 1e-8, audit_tol = 1e-6,
    max_outer = 3L, max_inner = 2L, dual_maxit = 7L,
    projection_maxit = 20L)

  expect_identical(fit$status, "numerical_failure")
  expect_false(fit$audit$valid)
  expect_equal(fit$audit$objective, 10)
  expect_true(fit$configuration$polish_attempted)
  expect_false(fit$configuration$polish_accepted)
  expect_true(fit$configuration$dual_maxit_used)
  expect_identical(fit$configuration$polish_audit_error,
    "mock polish audit failure")
  expect_identical(tail(fit$solver_attempts$stabilization, 1),
    "active_set_polish")
  expect_true(is.finite(tail(fit$solver_attempts$audit_seconds, 1)))
  expect_gte(tail(fit$solver_attempts$audit_seconds, 1), 0)
  expect_equal(fit$audit$audit_seconds,
    sum(fit$solver_attempts$audit_seconds), tolerance = 1e-12)
})

test_that("a nonfinite incumbent objective cannot make polish acceptance NA", {
  skip_if_not_installed("Matrix")
  x <- matrix(seq_len(12) / 10, 4, 3)
  y <- c(0.2, -0.1, 0.4, 0.3)
  D <- diag(3)
  testthat::local_mocked_bindings(
    .robust_group_solve = function(x, y, D, lambda, delta, weights,
                                   intercept, ...) {
      .robust_singleton_mock_group_fit(x, y, D, lambda, delta, weights,
        intercept, incumbent_objective = NA_real_)
    },
    .genlasso_polish = function(beta, ...) {
      list(beta = beta, a0 = 0, kkt = 0, polished = TRUE)
    },
    .robust_audit = function(...) list(valid = TRUE, objective = 0.5,
      audit_seconds = 0.03, kkt = 0, relative_dual_gap = 0,
      augmented_objective = 0.5),
    .package = "sparsenal"
  )

  fit <- sparsenal:::.robust_solve(x, y, D, lambda = 0.2, delta = 0.8,
    intercept = TRUE, solver_tol = 1e-8, audit_tol = 1e-6,
    max_outer = 3L, max_inner = 2L, dual_maxit = 7L,
    projection_maxit = 20L)

  expect_identical(fit$status, "numerical_failure")
  expect_false(fit$configuration$polish_accepted)
  expect_true(is.na(fit$audit$objective))
  expect_identical(tail(fit$solver_attempts$stabilization, 1),
    "active_set_polish")
  expect_true(tail(fit$solver_attempts$huber_audit_passed, 1))
})
