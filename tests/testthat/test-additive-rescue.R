.additive_rescue_fixture <- function(n = 64L) {
  x1 <- seq(-1, 1, length.out = n)
  x2 <- x1 + 1e-4 * sin(7 * x1)
  x <- cbind(x1 = x1, x2 = x2)
  y <- 2 * x1 + 2 * x2 + 0.1 * sin(3 * x1)
  list(x = x, y = y)
}

.additive_rescue_response <- function(prepared, y) {
  ii <- prepared$keep
  w <- prepared$weights[ii]
  a0 <- sum(w * y[ii])
  sqrt(w) * (y[ii] - a0)
}

test_that("capped correlated linear lasso rescue is accepted only after objective audit", {
  z <- .additive_rescue_fixture()
  prepared <- sparsenal:::.additive_prepare(z$x, linear = TRUE)
  expect_true(all(unlist(prepared$s, use.names = FALSE) == 0))

  capped <- sparsenal:::.sam_fit(prepared, z$y, lambda = 0.05, mu = 0,
    penalty = "lasso", engine = "residual", tol = 1e-7, maxit = 25L)
  rescued <- sparsenal:::.sam_fit(prepared, z$y, lambda = 0.05, mu = 0,
    penalty = "lasso", engine = "residual", tol = 1e-7, maxit = 25L,
    maxit_rescue = 200L)

  expect_equal(capped$iterations, 25L)
  expect_false(capped$converged)
  expect_identical(capped$solver$rescue$status, "disabled")
  expect_false(rescued$solver$coordinate_converged)
  expect_true(rescued$solver$rescue$attempted)
  expect_true(rescued$solver$rescue$accepted)
  expect_identical(rescued$solver$rescue$status, "certified")
  expect_true(rescued$converged)
  expect_gt(rescued$solver$rescue$iterations, 0L)
  expect_lte(rescued$solver$rescue$iterations, 200L)

  b <- .additive_rescue_response(prepared, z$y)
  audit <- sparsenal:::.additive_audit(prepared, b, rescued$theta, 0.05, 0)
  expect_equal(rescued$audit$objective, audit$objective, tolerance = 1e-12)
  expect_lte(audit$fixed_point, 1e-7)
  expect_lte(audit$relative_gap, 1e-7)
  expect_gte(audit$gap, -1e-12)
  expect_lte(audit$objective, capped$audit$objective + 1e-10)
})

test_that("SSNAL rescue is limited to the linear lasso, and a nonconvex start cannot override its audit", {
  z <- .additive_rescue_fixture()
  linear <- sparsenal:::.additive_prepare(z$x, linear = TRUE)
  no_budget <- sparsenal:::.sam_fit(linear, z$y, 0.05, 0, penalty = "lasso",
    engine = "residual", tol = 1e-12, maxit = 1L, maxit_rescue = 0L)
  expect_false(no_budget$converged)
  expect_false(no_budget$solver$rescue$attempted)
  expect_identical(no_budget$solver$rescue$status, "disabled")

  nonlinear <- sparsenal:::.additive_prepare(z$x, interior = 1L)
  nonlinear_lasso <- sparsenal:::.sam_fit(nonlinear, z$y, 0.05, 0,
    penalty = "lasso", engine = "residual", tol = 1e-12, maxit = 1L,
    maxit_rescue = 20L)
  expect_false(nonlinear_lasso$solver$rescue$attempted)
  expect_identical(nonlinear_lasso$solver$rescue$status, "unsupported_objective")

  # Force an unresolved original-data audit even when a simple nonconvex
  # coordinate fit happens to finish in one sweep. The convex rescue must
  # never be used to override that unresolved nonconvex audit.
  original_audit <- getFromNamespace(".sam_direct_audit", "sparsenal")
  testthat::local_mocked_bindings(.sam_direct_audit = function(...) {
    a <- original_audit(...)
    a$fixed_point <- 1
    a
  }, .package = "sparsenal")
  for (penalty in c("mcp", "twin.b")) {
    fit <- sparsenal:::.sam_fit(linear, z$y, 0.05, 0, penalty = penalty,
      engine = "residual", tol = 1e-12, maxit = 1L, maxit_rescue = 20L)
    # A capped nonconvex start now runs its own Newton rescue, whose
    # sweeps must pass the same audit. SSNAL is still never used.
    expect_false(fit$converged)
    expect_identical(fit$solver$rescue$method, "newton")
    expect_identical(fit$solver$rescue$iterations, 0L)
    expect_true(fit$solver$rescue$attempted)
    expect_false(fit$solver$rescue$accepted)
    expect_identical(fit$solver$rescue$status, "no_progress")
  }
})

test_that("legacy selection configs without maxit_rescue use a zero rescue budget", {
  z <- .additive_rescue_fixture(40L)
  config <- sparsenal:::.sam_config()
  config$interior <- 0L
  config$lambda_fraction <- 0.1
  config$curvature_fraction <- 0
  config$linear_candidate <- FALSE
  config$tol <- 1e-12
  config$maxit <- 1L
  config$maxit_rescue <- NULL

  path <- sparsenal:::.sam_selection_path(z$x, z$y, z$x, "lasso", config)
  expect_false(any(path$ledger$rescue_attempted))
  expect_true(all(path$ledger$rescue_status == "disabled"))
})

test_that("final original-data audit can reject a rescue candidate", {
  z <- .additive_rescue_fixture(32L)
  prepared <- sparsenal:::.additive_prepare(z$x, linear = TRUE)
  bad_rescue <- function(prepared, b, theta, lambda, tol, maxit, A,
                         allocation_bytes, cache_limit) {
    original_rescue_info <- list(attempted = TRUE, accepted = TRUE,
      iterations = 1L, calls = 1L, status = "certified", error = "")
    list(theta = rep.int(1e3, length(theta)), audit = NULL,
         info = original_rescue_info)
  }
  testthat::local_mocked_bindings(.sam_linear_rescue = bad_rescue,
    .package = "sparsenal")

  fit <- sparsenal:::.sam_fit(prepared, z$y, 0.05, 0, penalty = "lasso",
    engine = "residual", tol = 1e-8, maxit = 1L, maxit_rescue = 1L)
  expect_false(fit$converged)
  expect_gt(fit$audit$fixed_point, 1e-8)
  expect_true(fit$solver$rescue$attempted)
  expect_false(fit$solver$rescue$accepted)
  expect_identical(fit$solver$rescue$status, "final_audit_failed")

  config <- sparsenal:::.sam_config()
  config$interior <- 0L
  config$lambda_fraction <- 0.1
  config$curvature_fraction <- 0
  config$linear_candidate <- FALSE
  config$tol <- 1e-8
  config$maxit <- 1L
  config$maxit_rescue <- 1L
  path <- sparsenal:::.sam_selection_path(z$x, z$y, z$x, "lasso", config)
  expect_false(any(path$ledger$converged))
  expect_true(all(path$ledger$rescue_status == "final_audit_failed"))
})

test_that("rescue iteration budget is exact and native errors are retained", {
  z <- .additive_rescue_fixture()
  prepared <- sparsenal:::.additive_prepare(z$x, linear = TRUE)
  b <- .additive_rescue_response(prepared, z$y)
  theta <- numeric(prepared$p)
  A <- do.call(cbind, prepared$A)
  budgets <- integer()
  throw_error <- FALSE
  fake_native <- function(A, b, lambda, x_init, y_init, sigma, solver_code,
                          tol, max_outer, max_inner, sigma_scale, sigma_max) {
    if (throw_error) stop("simulated native failure")
    budgets <<- c(budgets, max_outer)
    list(iter = max_outer, x = x_init, y = y_init, sigma = sigma,
         converged = FALSE)
  }
  testthat::local_mocked_bindings(ssnal_solve_one_cpp = fake_native,
    .package = "sparsenal")
  capped <- sparsenal:::.sam_linear_rescue(prepared, b, theta, 0.05, 1e-8,
    55L, A, 0, 256 * 1024^2)
  expect_true(capped$info$attempted)
  expect_identical(capped$info$status, "iteration_limit")
  expect_identical(capped$info$iterations, 55L)
  expect_identical(capped$info$calls, 2L)
  expect_identical(budgets, c(50L, 5L))
  expect_equal(capped$theta, theta)

  throw_error <- TRUE
  failed <- sparsenal:::.sam_linear_rescue(prepared, b, theta, 0.05, 1e-8,
    10L, A, 0, 256 * 1024^2)
  expect_true(failed$info$attempted)
  expect_identical(failed$info$status, "error")
  expect_identical(failed$info$calls, 1L)
  expect_match(failed$info$error, "simulated native failure")
  expect_equal(failed$theta, theta)
  expect_equal(failed$audit$objective, failed$info$initial_audit$objective)
})

test_that("public rescue ledger uses selection outcomes and inference rows stay isolated", {
  z <- .additive_rescue_fixture(64L)
  z$x[, 2] <- 0.6 * z$x[, 1] + 0.4 * sin(7 * z$x[, 1])
  z$y <- 2 * z$x[, 1] - z$x[, 2] + 0.1 * cos(3 * z$x[, 1])
  rows <- 1:40
  fit_args <- list(formula = y ~ x1 + x2, selection_rows = rows,
    foldid = rep(1:2, length.out = length(rows)), interior = 0L,
    lambda_fraction = 0.1, curvature_fraction = 0,
    linear_candidate = FALSE, nfolds = 2L, seed = 17L,
    tol = 1e-5, maxit = 1L, maxit_rescue = 200L)
  first_data <- data.frame(y = z$y, x1 = z$x[, 1], x2 = z$x[, 2])
  first <- do.call(fit_additive, c(fit_args, list(data = first_data)))
  changed_data <- first_data
  changed_data$y[-rows] <- changed_data$y[-rows] + seq_along(changed_data$y[-rows]) * 10
  second <- do.call(fit_additive, c(fit_args, list(data = changed_data)))

  ledger <- sparsenal:::.additive_diagnostics(first, folds = TRUE)
  expect_true(any(grepl("fold-", ledger$sample)))
  expect_true(any(ledger$sample == "full"))
  expect_true(any(ledger$rescue_attempted))
  rescued <- ledger$rescue_attempted & ledger$converged
  expect_true(any(rescued))
  expect_true(all(ledger$ssnal_iterations[ledger$rescue_attempted] <= 200L))
  expect_true(all(ledger$fixed_point[rescued] <= fit_args$tol))
  expect_true(all(ledger$relative_gap[rescued] <= fit_args$tol))
  expect_identical(first$selection$basis_ledger, second$selection$basis_ledger)
  expect_identical(first$selection$grid, second$selection$grid)
  expect_equal(first$selection$fit$theta, second$selection$fit$theta, tolerance = 0)
  expect_false(isTRUE(all.equal(first$refit$theta, second$refit$theta)))
})
