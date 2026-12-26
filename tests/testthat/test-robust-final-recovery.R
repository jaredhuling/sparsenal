.robust_final_recovery_fit <- function(status, outer, label) {
  list(status = status, audit = list(valid = identical(status,
    "validated_numerically")), solver_attempts = data.frame(
      outer_iterations = as.integer(outer)), label = label)
}

.robust_final_recovery_fixture <- function(initial_outer = 4L) {
  x <- matrix(seq_len(8) / 10, ncol = 2)
  y <- seq_len(nrow(x)) / 3
  D <- diag(2)
  initial <- .robust_final_recovery_fit("numerical_failure", initial_outer,
    "initial")
  list(x = x, y = y, D = D, initial = initial,
    scale = list(scale = 2, delta = 3), intercept = FALSE,
    alpha = c(0.01, 0.03, 0.1), selected_alpha = 0.01)
}

test_that("an unstarted full-data path uses one budget and only returns its target", {
  f <- .robust_final_recovery_fixture()
  workspace_calls <- list()
  solve_calls <- list()
  outcomes <- list(
    .robust_final_recovery_fit("validated_numerically", 1L, "high"),
    .robust_final_recovery_fit("numerical_failure", 2L, "middle"),
    .robust_final_recovery_fit("validated_numerically", 3L, "target"))
  testthat::local_mocked_bindings(
    .robust_cv_workspace = function(x, y, D, delta, intercept) {
      workspace_calls[[length(workspace_calls) + 1L]] <<- list(
        x = x, y = y, D = D, delta = delta, intercept = intercept)
      list(token = "full-training-workspace")
    },
    .robust_cv_start = function(previous, workspace, lambda) {
      if (!is.null(previous) && identical(previous$status, "validated_numerically"))
        list(token = previous$label, lambda = lambda) else NULL
    },
    .package = "sparsenal")
  solve <- function(x, y, D, lambda, delta, weights, intercept,
                    solver_tol, audit_tol, max_outer, max_inner, dual_maxit,
                    projection_maxit, workspace = NULL, start = NULL) {
    i <- length(solve_calls) + 1L
    solve_calls[[i]] <<- list(x = x, y = y, D = D, lambda = lambda,
      delta = delta, weights = weights, intercept = intercept,
      max_outer = max_outer, workspace = workspace, start = start)
    outcomes[[i]]
  }

  recovered <- sparsenal:::.robust_final_recover(NULL, solve, f$x, f$y,
    f$D, f$alpha, f$selected_alpha, f$scale, f$intercept,
    solver_tol = 1e-8, audit_tol = 1e-6, max_outer = 10L,
    max_inner = 30L, dual_maxit = 50L, projection_maxit = 40L)

  expect_length(workspace_calls, 1L)
  expect_equal(workspace_calls[[1]]$x, f$x)
  expect_equal(workspace_calls[[1]]$y, f$y)
  expect_equal(workspace_calls[[1]]$D, f$D)
  expect_identical(workspace_calls[[1]]$delta, f$scale$delta)
  expect_identical(recovered$initial_state, "unstarted")
  expect_length(recovered$fits, 3L)
  expect_identical(recovered$alpha, c(0.1, 0.03, 0.01))
  expect_equal(vapply(solve_calls, `[[`, numeric(1), "lambda"),
    length(f$y) * f$scale$scale * c(0.1, 0.03, 0.01))
  expect_true(all(vapply(solve_calls, function(z) identical(z$x, f$x), logical(1))))
  expect_true(all(vapply(solve_calls, function(z) identical(z$y, f$y), logical(1))))
  expect_null(solve_calls[[1]]$start)
  expect_identical(solve_calls[[2]]$start$token, "high")
  expect_null(solve_calls[[3]]$start)
  expect_equal(vapply(solve_calls, `[[`, numeric(1), "max_outer"), c(3, 4, 7))
  expect_equal(recovered$outer_used_by_attempt, c(1, 2, 3))
  expect_equal(recovered$outer_charged_by_attempt, c(1, 2, 3))
  expect_equal(recovered$outer_used, 6)
  expect_lte(recovered$outer_used, recovered$outer_budget)
  expect_identical(recovered$fit, outcomes[[3]])
  expect_identical(recovered$reason, "target_validated")
})

test_that("very long alpha paths are thinned and preserve both ends", {
  alpha <- exp(seq(log(1e4), log(1e-6), length.out = 200))
  path <- sparsenal:::.robust_final_path_alphas(alpha, 12L)

  expect_length(path, 12L)
  expect_equal(path[1L], alpha[1L])
  expect_equal(path[length(path)], alpha[length(alpha)])
  expect_true(all(diff(path) < 0))
})

test_that("unstarted paths reject validated-looking targets with untrusted budget use", {
  testthat::local_mocked_bindings(
    .robust_cv_workspace = function(...) list(token = "workspace"),
    .robust_cv_start = function(previous, ...) {
      if (!is.null(previous)) list(token = previous$label) else NULL
    },
    .package = "sparsenal")
  for (mode in c("over_budget", "unknown")) {
    f <- .robust_final_recovery_fixture()
    intermediate <- .robust_final_recovery_fit("validated_numerically", 1L,
      "intermediate")
    target <- .robust_final_recovery_fit("validated_numerically",
      if (mode == "over_budget") 4L else 1L, "target")
    if (mode == "unknown") target$solver_attempts <- NULL
    calls <- 0L
    solve <- function(...) {
      calls <<- calls + 1L
      if (calls == 1L) intermediate else target
    }

    recovered <- sparsenal:::.robust_final_recover(NULL, solve, f$x, f$y,
      f$D, c(0.01, 0.1), 0.01, f$scale, f$intercept,
      solver_tol = 1e-8, audit_tol = 1e-6, max_outer = 4L,
      max_inner = 30L, dual_maxit = 50L, projection_maxit = 40L)

    expect_null(recovered$fit)
    expect_identical(recovered$fits[[2]], target)
    expect_true(isTRUE(recovered$fits[[2]]$audit$valid))
    expect_identical(recovered$initial_state, "unstarted")
    if (mode == "over_budget") {
      expect_identical(recovered$reason, "target_over_budget")
      expect_identical(recovered$outer_over_budget_by_attempt, c(FALSE, TRUE))
      expect_equal(recovered$outer_used, 5)
    } else {
      expect_identical(recovered$reason, "target_outer_usage_unknown")
      expect_identical(recovered$outer_usage_unknown_by_attempt, c(FALSE, TRUE))
      expect_equal(recovered$outer_used, 4)
    }
  }
})

test_that("final recovery allocates one shared budget and only warm-starts from validated fits", {
  f <- .robust_final_recovery_fixture(initial_outer = 4L)
  workspace_calls <- list()
  solve_calls <- list()
  outcomes <- list(
    .robust_final_recovery_fit("validated_numerically", 1L, "high"),
    .robust_final_recovery_fit("numerical_failure", 2L, "middle"),
    .robust_final_recovery_fit("validated_numerically", 3L, "target"))
  testthat::local_mocked_bindings(
    .robust_cv_workspace = function(x, y, D, delta, intercept) {
      workspace_calls[[length(workspace_calls) + 1L]] <<- list(
        x = x, y = y, D = D, delta = delta, intercept = intercept)
      list(token = "full-training-workspace")
    },
    .robust_cv_start = function(previous, workspace, lambda) {
      if (!is.null(previous) && identical(previous$status, "validated_numerically"))
        list(token = previous$label, lambda = lambda) else NULL
    },
    .package = "sparsenal")
  solve <- function(x, y, D, lambda, delta, weights, intercept,
                    solver_tol, audit_tol, max_outer, max_inner, dual_maxit,
                    projection_maxit, workspace = NULL, start = NULL) {
    i <- length(solve_calls) + 1L
    solve_calls[[i]] <<- list(x = x, y = y, D = D, lambda = lambda,
      delta = delta, weights = weights, intercept = intercept,
      solver_tol = solver_tol, audit_tol = audit_tol, max_outer = max_outer,
      max_inner = max_inner, dual_maxit = dual_maxit,
      projection_maxit = projection_maxit, workspace = workspace, start = start)
    outcomes[[i]]
  }

  recovered <- sparsenal:::.robust_final_recover(f$initial, solve, f$x, f$y,
    f$D, f$alpha, f$selected_alpha, f$scale, f$intercept,
    solver_tol = 1e-8, audit_tol = 1e-6, max_outer = 10L,
    max_inner = 30L, dual_maxit = 50L, projection_maxit = 40L)

  expect_length(workspace_calls, 1L)
  expect_equal(workspace_calls[[1]]$x, f$x)
  expect_equal(workspace_calls[[1]]$y, f$y)
  expect_equal(workspace_calls[[1]]$D, f$D)
  expect_identical(workspace_calls[[1]]$delta, f$scale$delta)
  expect_identical(workspace_calls[[1]]$intercept, f$intercept)
  expect_equal(vapply(solve_calls, `[[`, numeric(1), "lambda"),
    length(f$y) * f$scale$scale * c(0.1, 0.03, 0.01))
  expect_identical(vapply(solve_calls, `[[`, numeric(1), "delta"),
    rep(f$scale$delta, 3))
  expect_equal(vapply(solve_calls, `[[`, numeric(1), "max_outer"), c(2, 2, 3))
  expect_equal(vapply(solve_calls, function(z) sum(z$weights), numeric(1)),
    rep(length(f$y), 3))
  expect_true(all(vapply(solve_calls, function(z) identical(z$x, f$x), logical(1))))
  expect_null(solve_calls[[1]]$start)
  expect_identical(solve_calls[[2]]$start$token, "high")
  expect_null(solve_calls[[3]]$start)
  expect_identical(recovered$fit, outcomes[[3]])
  expect_identical(recovered$alpha, c(0.01, 0.1, 0.03, 0.01))
  expect_equal(recovered$outer_used_by_attempt, c(4, 1, 2, 3))
  expect_equal(recovered$outer_allocated_by_attempt, c(10, 2, 2, 3))
  expect_identical(recovered$outer_usage_unknown_by_attempt,
    c(FALSE, FALSE, FALSE, FALSE))
  expect_equal(recovered$outer_charged_by_attempt, c(4, 1, 2, 3))
  expect_identical(recovered$outer_budget, 10L)
  expect_equal(recovered$outer_used, 10)
  expect_identical(recovered$reason, "target_validated")
})

test_that("only a validated selected-alpha target replaces the initial fit", {
  f <- .robust_final_recovery_fixture(initial_outer = 3L)
  intermediate <- .robust_final_recovery_fit("validated_numerically", 1L,
    "intermediate")
  failed_target <- .robust_final_recovery_fit("numerical_failure", 2L,
    "failed-target")
  calls <- 0L
  testthat::local_mocked_bindings(
    .robust_cv_workspace = function(...) list(token = "workspace"),
    .robust_cv_start = function(...) NULL,
    .package = "sparsenal")
  solve <- function(...) {
    calls <<- calls + 1L
    if (calls == 1L) intermediate else failed_target
  }

  recovered <- sparsenal:::.robust_final_recover(f$initial, solve, f$x, f$y,
    f$D, c(0.01, 0.2), 0.01, f$scale, f$intercept,
    solver_tol = 1e-8, audit_tol = 1e-6, max_outer = 6L,
    max_inner = 30L, dual_maxit = 50L, projection_maxit = 40L)

  expect_identical(recovered$fit, f$initial)
  expect_identical(recovered$fits[[2]], intermediate)
  expect_identical(recovered$fits[[3]], failed_target)
  expect_identical(recovered$alpha, c(0.01, 0.2, 0.01))
  expect_identical(recovered$reason, "target_audit_failed")
  expect_equal(recovered$outer_used_by_attempt, c(3, 1, 2))
  expect_equal(recovered$outer_allocated_by_attempt, c(6, 1, 2))
  expect_identical(recovered$outer_usage_unknown_by_attempt,
    c(FALSE, FALSE, FALSE))
  expect_equal(recovered$outer_charged_by_attempt, c(3, 1, 2))
  expect_equal(recovered$outer_used, 6)
})

test_that("a thrown selected-alpha solve preserves the original fit and error", {
  f <- .robust_final_recovery_fixture(initial_outer = 2L)
  calls <- 0L
  testthat::local_mocked_bindings(
    .robust_cv_workspace = function(...) list(token = "workspace"),
    .robust_cv_start = function(...) NULL,
    .package = "sparsenal")
  solve <- function(...) {
    calls <<- calls + 1L
    if (calls == 1L)
      .robust_final_recovery_fit("validated_numerically", 1L, "intermediate")
    else stop("target solve failed")
  }

  recovered <- sparsenal:::.robust_final_recover(f$initial, solve, f$x, f$y,
    f$D, c(0.01, 0.1), f$selected_alpha, f$scale, f$intercept,
    solver_tol = 1e-8, audit_tol = 1e-6, max_outer = 5L,
    max_inner = 30L, dual_maxit = 50L, projection_maxit = 40L)

  expect_identical(recovered$fit, f$initial)
  expect_true(inherits(recovered$fits[[3]], "error"))
  expect_match(conditionMessage(recovered$fits[[3]]), "target solve failed")
  expect_identical(recovered$reason, "target_solver_error")
  expect_equal(recovered$outer_used_by_attempt, c(2, 1, NA_real_))
  expect_equal(recovered$outer_allocated_by_attempt, c(5, 1, 2))
  expect_identical(recovered$outer_usage_unknown_by_attempt,
    c(FALSE, FALSE, TRUE))
  expect_equal(recovered$outer_charged_by_attempt, c(2, 1, 2))
  expect_equal(recovered$outer_used, 5)
})

test_that("recovery retains an initial fit when the shared budget cannot reach target", {
  f <- .robust_final_recovery_fixture(initial_outer = 5L)
  calls <- 0L
  workspace_calls <- 0L
  testthat::local_mocked_bindings(
    .robust_cv_workspace = function(...) {
      workspace_calls <<- workspace_calls + 1L
      list(token = "workspace")
    },
    .robust_cv_start = function(...) NULL,
    .package = "sparsenal")
  solve <- function(...) {
    calls <<- calls + 1L
    stop("no intermediate call should receive zero iterations")
  }

  recovered <- sparsenal:::.robust_final_recover(f$initial, solve, f$x, f$y,
    f$D, f$alpha, f$selected_alpha, f$scale, f$intercept,
    solver_tol = 1e-8, audit_tol = 1e-6, max_outer = 5L,
    max_inner = 30L, dual_maxit = 50L, projection_maxit = 40L)

  expect_identical(recovered$fit, f$initial)
  expect_identical(workspace_calls, 0L)
  expect_length(recovered$fits, 1L)
  expect_length(recovered$alpha, 1L)
  expect_equal(recovered$outer_used, 5)
  expect_identical(recovered$reason, "target_not_attempted_budget_exhausted")
})

test_that("unknown initial outer usage charges the full budget and stops recovery", {
  f <- .robust_final_recovery_fixture(initial_outer = 2L)
  f$initial$solver_attempts <- NULL
  workspace_calls <- 0L
  testthat::local_mocked_bindings(
    .robust_cv_workspace = function(...) {
      workspace_calls <<- workspace_calls + 1L
      list(token = "workspace")
    },
    .package = "sparsenal")
  solve <- function(...) stop("recovery must stop when initial usage is unknown")

  recovered <- sparsenal:::.robust_final_recover(f$initial, solve, f$x, f$y,
    f$D, f$alpha, f$selected_alpha, f$scale, f$intercept,
    solver_tol = 1e-8, audit_tol = 1e-6, max_outer = 6L,
    max_inner = 30L, dual_maxit = 50L, projection_maxit = 40L)

  expect_identical(recovered$fit, f$initial)
  expect_identical(recovered$reason, "initial_outer_usage_unknown")
  expect_identical(workspace_calls, 0L)
  expect_equal(recovered$outer_used_by_attempt, NA_real_)
  expect_equal(recovered$outer_allocated_by_attempt, 6)
  expect_identical(recovered$outer_usage_unknown_by_attempt, TRUE)
  expect_equal(recovered$outer_charged_by_attempt, 6)
  expect_equal(recovered$outer_used, 6)
})

test_that("unknown intermediate usage is charged and cannot seed the next fit", {
  f <- .robust_final_recovery_fixture(initial_outer = 1L)
  intermediate <- .robust_final_recovery_fit("validated_numerically", 1L,
    "missing-ledger")
  intermediate$solver_attempts <- NULL
  target <- .robust_final_recovery_fit("validated_numerically", 1L, "target")
  calls <- list()
  testthat::local_mocked_bindings(
    .robust_cv_workspace = function(...) list(token = "workspace"),
    .robust_cv_start = function(previous, ...) {
      if (!is.null(previous)) list(token = previous$label) else NULL
    },
    .package = "sparsenal")
  solve <- function(..., workspace = NULL, start = NULL) {
    calls[[length(calls) + 1L]] <<- list(start = start)
    if (length(calls) == 1L) intermediate else target
  }

  recovered <- sparsenal:::.robust_final_recover(f$initial, solve, f$x, f$y,
    f$D, c(0.01, 0.1), 0.01, f$scale, f$intercept,
    solver_tol = 1e-8, audit_tol = 1e-6, max_outer = 6L,
    max_inner = 30L, dual_maxit = 50L, projection_maxit = 40L)

  expect_identical(recovered$fit, target)
  expect_null(calls[[1]]$start)
  expect_null(calls[[2]]$start)
  expect_equal(recovered$outer_allocated_by_attempt, c(6, 2, 3))
  expect_identical(recovered$outer_usage_unknown_by_attempt,
    c(FALSE, TRUE, FALSE))
  expect_equal(recovered$outer_used_by_attempt, c(1, NA_real_, 1))
  expect_equal(recovered$outer_charged_by_attempt, c(1, 2, 1))
  expect_equal(recovered$outer_used, 4)
  expect_identical(recovered$reason, "target_validated")
})

test_that("a fit exceeding its allocation is recorded and rejected", {
  f <- .robust_final_recovery_fixture(initial_outer = 1L)
  intermediate <- .robust_final_recovery_fit("validated_numerically", 1L,
    "intermediate")
  over_budget_target <- .robust_final_recovery_fit("validated_numerically", 6L,
    "over-budget-target")
  calls <- 0L
  testthat::local_mocked_bindings(
    .robust_cv_workspace = function(...) list(token = "workspace"),
    .robust_cv_start = function(...) NULL,
    .package = "sparsenal")
  solve <- function(...) {
    calls <<- calls + 1L
    if (calls == 1L) intermediate else over_budget_target
  }

  recovered <- sparsenal:::.robust_final_recover(f$initial, solve, f$x, f$y,
    f$D, c(0.01, 0.1), 0.01, f$scale, f$intercept,
    solver_tol = 1e-8, audit_tol = 1e-6, max_outer = 6L,
    max_inner = 30L, dual_maxit = 50L, projection_maxit = 40L)

  expect_identical(recovered$fit, f$initial)
  expect_identical(recovered$reason, "target_over_budget")
  expect_equal(recovered$outer_allocated_by_attempt, c(6, 2, 4))
  expect_identical(recovered$outer_usage_unknown_by_attempt,
    c(FALSE, FALSE, FALSE))
  expect_equal(recovered$outer_used_by_attempt, c(1, 1, 6))
  expect_equal(recovered$outer_charged_by_attempt, c(1, 1, 6))
  expect_identical(recovered$outer_over_budget_by_attempt,
    c(FALSE, FALSE, TRUE))
  expect_equal(recovered$outer_used, 8)
})

test_that("CV starts a full-training continuation when reuse has higher alphas", {
  set.seed(20261024)
  x <- matrix(rnorm(24), 12, 2)
  y <- 0.2 + as.numeric(x %*% c(0.5, -0.25)) + rnorm(12, sd = 0.2)
  foldid <- rep(1:2, each = 6)
  recovery_calls <- list()
  solve_calls <- list()
  rejection_reason <- NULL
  testthat::local_mocked_bindings(
    .robust_scale_contract = function(x, y, D, training, split, pilot_lambda,
      alpha, kappa, min_calibration, relative_floor, intercept) {
      list(scale = 2, delta = 2 * kappa,
        lambda = length(training) * 2 * alpha, training = training,
        pilot = split$pilot, calibration = split$calibration)
    },
    .robust_solve = function(x, y, D, lambda, delta, weights, intercept,
      solver_tol, audit_tol, max_outer, max_inner, dual_maxit, projection_maxit,
      workspace = NULL, start = NULL) {
      call_id <- length(solve_calls) + 1L
      # The last call uses all 12 observations; fold calls use six.
      full <- nrow(x) == 12L
      solve_calls[[call_id]] <<- list(n = nrow(x), lambda = lambda,
        delta = delta, max_outer = max_outer)
      status <- if (full) "numerical_failure" else "validated_numerically"
      low_alpha_fit <- !full && lambda < 0.18
      beta <- if (low_alpha_fit) c(0.5, -0.25) else rep(0, ncol(x))
      intercept_fit <- if (low_alpha_fit) 0.2 else mean(y) + 10
      list(beta = beta, intercept = intercept_fit, status = status,
        audit = list(valid = !full, objective = 1, kkt = if (full) 1 else 0,
          relative_dual_gap = if (full) 1 else 0),
        solver_attempts = data.frame(outer_iterations = if (full) 2L else 1L))
    },
    .robust_final_recover = function(initial, solve, x, y, D, alpha,
      selected_alpha, scale, intercept, solver_tol, audit_tol, max_outer,
      max_inner, dual_maxit, projection_maxit) {
      recovery_calls[[length(recovery_calls) + 1L]] <<- list(
        initial = initial, solve = solve, x = x, y = y, D = D,
        alpha = alpha, selected_alpha = selected_alpha, scale = scale,
        intercept = intercept, max_outer = max_outer)
      target <- list(beta = rep(0.1, ncol(x)), intercept = 0.1,
        status = "validated_numerically", audit = list(valid = TRUE,
          objective = 0.5, kkt = 0, relative_dual_gap = 0),
        solver_attempts = data.frame(outer_iterations = 3L))
      if (is.null(rejection_reason)) list(fit = target, reason = "target_validated") else
        list(fit = NULL, fits = if (identical(rejection_reason,
          "intermediate_over_budget")) list() else list(target),
          reason = rejection_reason)
    },
    .package = "sparsenal")

  args <- list(x = x, y = y, penalty = "lasso", alpha = c(0.02, 0.01),
    foldid = foldid, seed = 20261025, min_calibration = 1L,
    intercept = TRUE, max_outer = 7L)
  recovered <- do.call(cv_robust, exported_args(c(args, list(reuse = TRUE)), robust = TRUE))
  expect_length(recovery_calls, 1L)
  rc <- recovery_calls[[1]]
  expect_null(rc$initial)
  expect_equal(as.matrix(rc$x), x)
  expect_equal(rc$y, y)
  expect_equal(rc$scale$training, seq_len(nrow(x)))
  expect_equal(rc$scale$scale, 2)
  expect_equal(rc$scale$delta, 2 * recovered$kappa)
  expect_equal(rc$selected_alpha, recovered$selected_alpha)
  expect_equal(recovered$selected_alpha, 0.01)
  expect_lt(recovered$cv_table$mean_normalized_huber[2],
    recovered$cv_table$mean_normalized_huber[1])
  expect_identical(rc$alpha, recovered$alpha)
  expect_identical(rc$max_outer, 7L)
  expect_true(all(vapply(solve_calls, function(z) z$n == 6L, logical(1))))
  expect_identical(recovered$final_recovery$reason, "target_validated")
  expect_identical(recovered$final_fit$status, "validated_numerically")
  expect_equal(recovered$final_fit$alpha, recovered$selected_alpha)
  expect_equal(recovered$final_fit$delta, recovered$final_scale_contract$delta)
  expect_equal(recovered$final_scale_contract$scale, 2)

  for (reason in c("target_over_budget", "target_outer_usage_unknown",
                   "intermediate_over_budget")) {
    rejection_reason <- reason
    rejected <- do.call(cv_robust, exported_args(c(args, list(reuse = TRUE)), robust = TRUE))
    expect_null(rejected$final_fit)
    expect_identical(rejected$status, "final_fit_failure")
    expect_match(rejected$final_error, reason)
    if (!identical(reason, "intermediate_over_budget"))
      expect_identical(rejected$final_recovery$fits[[1]]$status,
        "validated_numerically")
  }

  rejection_reason <- NULL
  recovery_calls <- list()
  solve_calls <- list()
  single_alpha_args <- args
  single_alpha_args$alpha <- 0.01
  single_alpha <- do.call(cv_robust,
    exported_args(c(single_alpha_args, list(reuse = TRUE)), robust = TRUE))
  expect_equal(single_alpha$selected_alpha, 0.01)
  expect_length(recovery_calls, 1L)
  expect_false(is.null(recovery_calls[[1]]$initial))
  expect_true(any(vapply(solve_calls, function(z) z$n == 12L, logical(1))))
  expect_identical(single_alpha$final_recovery$reason, "target_validated")

  rejection_reason <- NULL
  recovery_calls <- list()
  solve_calls <- list()
  skipped <- do.call(cv_robust, exported_args(c(args, list(reuse = FALSE)), robust = TRUE))
  expect_length(recovery_calls, 0L)
  expect_null(skipped$final_recovery)
  expect_identical(skipped$final_fit$status, "numerical_failure")
})
