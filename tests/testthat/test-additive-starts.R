test_that("MCP and TWIN share exactly equal starts within a candidate", {
  set.seed(921)
  x <- matrix(rnorm(240), 80, dimnames = list(NULL, c("a", "b", "c")))
  y <- x[, 1] + sin(x[, 2]) + rnorm(80)
  config <- list(interior = 2L, lambda_fraction = c(1, .2, .05, .01),
    curvature_fraction = c(0, .25), linear_candidate = TRUE,
    gamma = 3, tau = 1, tol = 1e-7, maxit = 1000L)
  solve <- getFromNamespace(".sam_fit", "sparsenal")
  testthat::local_mocked_bindings(.sam_fit = function(...) {
    calls <<- calls + 1L
    solve(...)
  }, .package = "sparsenal")
  for (penalty in c("lasso", "mcp", "twin.b")) {
    calls <- 0L
    path <- sparsenal:::.sam_selection_path(x, y, x, penalty, config)
    d <- path$ledger
    reused <- which(!is.na(d$reused_from))
    expect_equal(calls, nrow(d) - length(reused))
    if (penalty == "lasso") {
      expect_length(reused, 0L)
      expect_equal(nrow(d), 12L)
      next
    }
    expect_equal(nrow(d), 24L)
    expect_true(5L %in% d$candidate[reused])
    expect_true(any(is.na(d$reused_from[d$start == "zero"])))
    expect_true(all(d$start[reused] == "zero" & d$reused_from[reused] == "warm"))
    for (field in c("candidate", "objective", "converged", "fixed_point", "block_improvement"))
      expect_identical(d[[field]][reused], d[[field]][reused - 1L])
    expect_true(all(d$rescue_status[reused] == "reused" & !d$rescue_attempted[reused]))
    expect_true(all(d$iterations[reused] + d$newton_iterations[reused] +
                    d$rescue_sweeps[reused] + d$ssnal_iterations[reused] == 0))
  }
})

test_that("a failed warm solve leaves the zero attempt available", {
  set.seed(922)
  x <- matrix(rnorm(120), 60, dimnames = list(NULL, c("a", "b")))
  y <- x[, 1] + rnorm(60)
  config <- list(interior = 2L, lambda_fraction = 1, curvature_fraction = 0,
    linear_candidate = FALSE, gamma = 3, tau = 1, tol = 1e-7, maxit = 100L)
  solve <- getFromNamespace(".sam_fit", "sparsenal")
  calls <- 0L
  testthat::local_mocked_bindings(.sam_fit = function(...) {
    calls <<- calls + 1L
    if (calls == 1L) stop("injected failure")
    solve(...)
  }, .package = "sparsenal")
  path <- sparsenal:::.sam_selection_path(x, y, x, "mcp", config)
  expect_identical(path$ledger$error, c("injected failure", ""))
  expect_identical(path$ledger$converged, c(FALSE, TRUE))
  expect_true(all(is.na(path$ledger$reused_from)))
  expect_true(all(is.finite(path$predictions)))
})

test_that("reuse requires exact zero, an accepted audit and an unchanged engine", {
  set.seed(923)
  prep <- sparsenal:::.additive_prepare(matrix(rnorm(200), 100), interior = 0L)
  prep$solver_reuse <- 10L
  cache <- prep$solver_cache
  cache$fits <- 1L
  cache$sweeps <- 100L
  fit <- list(converged = TRUE, iterations = 1L, solver = list(engine = "residual"))
  expect_false(sparsenal:::.sam_reuse_zero(prep, NULL, fit))
  cache$sweeps <- 0L
  expect_false(sparsenal:::.sam_reuse_zero(prep, c(1e-30, 0), fit))
  fit$converged <- FALSE
  expect_false(sparsenal:::.sam_reuse_zero(prep, NULL, fit))
  fit$converged <- TRUE
  expect_true(sparsenal:::.sam_reuse_zero(prep, c(0, 0), fit))
})

test_that("diagnostics count the solves and retain requests in older fits", {
  set.seed(924)
  dat <- data.frame(y = rnorm(90), a = runif(90), b = runif(90))
  f <- fit_additive(y ~ a + b, dat, interior = 2L, penalty = "mcp",
    inference = FALSE, lambda_fraction = c(1, .1), curvature_fraction = c(0, 1))
  d <- sparsenal_diagnostics(f, folds = TRUE)
  expect_true(any(!is.na(d$reused_from)))
  expect_equal(f$selection$basis_total_fit_attempts, sum(is.na(d$reused_from)))
  f$selection$basis_ledger$reused_from <- NULL
  expect_true(all(is.na(sparsenal_diagnostics(f, folds = TRUE)$reused_from)))
})
