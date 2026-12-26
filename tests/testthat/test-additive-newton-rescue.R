# Nonconvex additive starts that reach the sweep limit. Seeds are
# 20261106 + the case index, using the first index whose design shows the stall.
.newton_fixture <- function(i, n = 200L) {
  set.seed(20261106L + i)
  x1 <- rnorm(n)
  x2 <- 0.7 * x1 + rnorm(n, sd = 0.3)
  x3 <- x1 + x2 + rnorm(n, sd = 0.02)
  x4 <- runif(n)
  x5 <- x4^2 + rnorm(n, sd = 0.02)
  x6 <- rnorm(n)
  x <- cbind(x1, x2, x3, x4, x5, x6)
  y <- sin(x1) + x2 + 2 * x4 + rnorm(n, sd = 0.3)
  y <- (y - mean(y)) / sd(y)
  prepared <- sparsenal:::.additive_prepare(x, interior = 3L)
  head <- max(vapply(prepared$A, function(a) sqrt(sum(crossprod(a, y / sqrt(n))^2)), numeric(1)))
  list(x = x, y = y, prepared = prepared, head = head)
}

.newton_response <- function(prepared, y) {
  ii <- prepared$keep
  w <- prepared$weights[ii]
  sqrt(w) * (y[ii] - sum(w * y[ii]))
}

test_that("a capped nonconvex start reaches the same acceptance check at the same tol", {
  skip_on_cran()
  cases <- list(list(i = 1L, penalty = "mcp"), list(i = 5L, penalty = "twin.b"))
  for (case in cases) {
    z <- .newton_fixture(case$i)
    lambda <- 0.01 * z$head
    capped <- sparsenal:::.sam_fit(z$prepared, z$y, lambda, 0, penalty = case$penalty,
      tol = 1e-7, maxit = 2000L, maxit_rescue = 0L)
    expect_false(capped$converged)
    expect_equal(capped$iterations, 2000L)
    expect_identical(capped$solver$rescue$status, "disabled")
    fit <- sparsenal:::.sam_fit(z$prepared, z$y, lambda, 0, penalty = case$penalty,
      tol = 1e-7, maxit = 2000L, maxit_rescue = 200L)
    expect_true(fit$converged)
    expect_identical(fit$solver$rescue$status, "certified")
    expect_identical(fit$solver$rescue$method, "newton")
    expect_true(fit$solver$rescue$attempted && fit$solver$rescue$accepted)
    expect_false(fit$solver$coordinate_converged)
    expect_gt(fit$solver$rescue$newton_iterations, 0L)
    expect_identical(fit$solver$rescue$iterations, 0L)
    expect_equal(fit$iterations, 2000L)
    # The check is recomputed here from the coefficients alone.
    audit <- sparsenal:::.sam_audit(z$prepared, .newton_response(z$prepared, z$y), fit$theta,
      lambda, 0, case$penalty, 3, 1)
    expect_lte(audit$fixed_point, 1e-7)
    expect_lte(audit$max_relative_block_improvement, 1e-7)
    expect_false(audit$material_negative_block_improvement)
    expect_lte(audit$objective, capped$audit$objective)
    expect_true(fit$audit$trace_monotone)
    # The R reference solver, started at this point, accepts it within one sweep.
    reference <- sparsenal:::.sam_fit_reference(z$prepared, z$y, lambda, 0, penalty = case$penalty,
      start = fit$theta, tol = 1e-7, maxit = 1L)
    expect_true(reference$converged)
    # Sweeps alone, given a much larger limit, end at the same objective.
    long <- sparsenal:::.sam_fit(z$prepared, z$y, lambda, 0, penalty = case$penalty,
      tol = 1e-7, maxit = 200000L, maxit_rescue = 0L)
    expect_true(long$converged)
    expect_gt(long$iterations, 2000L)
    expect_equal(long$audit$objective, audit$objective, tolerance = 1e-5)
  }
})

test_that("a start accepted within the sweep limit is identical with and without the rescue", {
  z <- .newton_fixture(1L)
  for (penalty in c("mcp", "twin.b")) {
    a <- sparsenal:::.sam_fit(z$prepared, z$y, 0.3 * z$head, 0, penalty = penalty,
      tol = 1e-7, maxit = 2000L, maxit_rescue = 0L)
    b <- sparsenal:::.sam_fit(z$prepared, z$y, 0.3 * z$head, 0, penalty = penalty,
      tol = 1e-7, maxit = 2000L, maxit_rescue = 200L)
    expect_true(a$converged)
    expect_identical(a$theta, b$theta)
    expect_identical(a$iterations, b$iterations)
    expect_identical(b$solver$rescue$status, "not_needed")
    expect_false(b$solver$rescue$attempted)
  }
})

test_that("fit_additive keeps small-lambda nonconvex candidates eligible", {
  z <- .newton_fixture(1L)
  d <- data.frame(z$x, y = z$y)
  foldid <- rep_len(1:3, nrow(d))
  args <- list(formula = y ~ x1 + x2 + x3 + x4 + x5 + x6, data = d, penalty = "mcp", interior = 3L,
    inference = FALSE, foldid = foldid, lambda_fraction = c(0.1, 0.02, 0.01), curvature_fraction = 0,
    linear_candidate = FALSE, tol = 1e-7, maxit = 2000L)
  fit <- do.call(fit_additive, args)
  expect_true(all(fit$selection$basis_candidates$eligible))
  dg <- sparsenal_diagnostics(fit, folds = TRUE)
  expect_true(all(dg$converged))
  rescued <- dg[dg$rescue_attempted, , drop = FALSE]
  expect_gt(nrow(rescued), 0L)
  expect_true(all(rescued$rescue_status == "certified"))
  expect_true(all(rescued$newton_iterations > 0L))
  expect_true(all(rescued$ssnal_iterations == 0L))
  expect_true(all(dg$iterations <= 2000L))
  off <- do.call(fit_additive, c(args, list(maxit_rescue = 0L)))
  expect_false(all(off$selection$basis_candidates$eligible))
  expect_identical(unique(sparsenal_diagnostics(off, folds = TRUE)$newton_iterations), 0L)
})

test_that("the Newton direction uses the derivatives of the objective, including the curvature term", {
  z <- .newton_fixture(1L)
  p <- z$prepared
  b <- .newton_response(p, z$y)
  A <- do.call(cbind, p$A)
  G <- crossprod(A)
  objective <- function(theta, lambda, mu, penalty, tau) {
    blocks <- lapply(p$groups, function(ix) theta[ix])
    sparsenal:::.sam_objective(p, drop(b - A %*% theta), blocks, lambda, mu, penalty, 3, tau)
  }
  set.seed(20261106L + 100L)
  theta <- rnorm(p$p, sd = 0.1)
  theta[p$groups[[2L]]] <- 0
  linear_only <- p$groups[[3L]]
  theta[linear_only[p$s[[3L]] > 0]] <- 0
  # lambda is chosen so that the blocks fall on different penalty pieces.
  for (case in list(list(penalty = "mcp", lambda = 0.1, tau = 1), list(penalty = "twin.b", lambda = 0.05, tau = 0.2))) {
    d <- sparsenal:::.sam_newton_direction(p, G, drop(crossprod(A, b - A %*% theta)), theta,
      case$lambda, 0.02, case$penalty, 3, case$tau)
    expect_false(any(linear_only[p$s[[3L]] > 0] %in% d$free))
    expect_false(any(p$groups[[2L]] %in% d$free))
    h <- 1e-6
    numeric_g <- vapply(d$free, function(k) {
      e <- replace(numeric(p$p), k, h)
      (objective(theta + e, case$lambda, 0.02, case$penalty, case$tau) -
        objective(theta - e, case$lambda, 0.02, case$penalty, case$tau)) / (2 * h)
    }, numeric(1))
    expect_equal(unname(d$g), numeric_g, tolerance = 1e-6)
    expect_lt(sum(d$g * d$direction), 0)
  }
})

test_that("an indefinite active Hessian gets a descent direction that uses negative curvature", {
  # Two single-column blocks with the same column, both inside the MCP knot. The
  # Hessian is [1 - 1/gamma, 1; 1, 1 - 1/gamma], with eigenvalue -1/gamma along
  # (1, -1), where the loss is flat and the penalty is concave.
  a <- matrix(1 / sqrt(6), 6, 1)
  p <- list(groups = list(1L, 2L), s = list(0, 0), A = list(a, a))
  theta <- c(0.3, 0.1)
  G <- matrix(1, 2, 2)
  d <- sparsenal:::.sam_newton_direction(p, G, c(0.05, 0.05), theta, 1, 0, "mcp", 3, 1)
  expect_true(d$eigen_step)
  expect_equal(d$g, c(-0.05 + 1 - 0.1, -0.05 + 1 - 0.1 / 3))
  expect_lt(sum(d$g * d$direction), 0)
  v <- c(1, -1) / sqrt(2)
  expect_gt(abs(sum(v * d$direction)) / sqrt(sum(d$direction^2)), 0.5)
})

test_that("the rescue stops and reports when no accepted point is reached", {
  z <- .newton_fixture(1L)
  lambda <- 0.01 * z$head
  # With one step and no sweeps to spare the start stays uncertified.
  fit <- sparsenal:::.sam_fit(z$prepared, z$y, lambda, 0, penalty = "mcp", tol = 1e-14,
    maxit = 3L, maxit_rescue = 1L)
  expect_false(fit$converged)
  expect_true(fit$solver$rescue$attempted)
  expect_false(fit$solver$rescue$accepted)
  expect_identical(fit$solver$rescue$status, "iteration_limit")
  capped <- sparsenal:::.sam_fit(z$prepared, z$y, lambda, 0, penalty = "mcp", tol = 1e-14,
    maxit = 3L, maxit_rescue = 0L)
  expect_lte(fit$audit$objective, capped$audit$objective)
  # A memory budget too small for the Hessian skips the rescue with its reason.
  small <- sparsenal:::.sam_fit(z$prepared, z$y, lambda, 0, penalty = "mcp", tol = 1e-7,
    maxit = 3L, maxit_rescue = 5L, engine = "residual",
    cache_limit = sparsenal:::.sam_cache_bytes(z$prepared) + 1)
  expect_false(small$converged)
  expect_false(small$solver$rescue$attempted)
  expect_identical(small$solver$rescue$status, "allocation_budget")
})

test_that("a curvature-penalized start is rescued too", {
  z <- .newton_fixture(1L)
  lambda <- 0.02 * z$head
  for (mu in c(1e-3, 1e-2)) {
    capped <- sparsenal:::.sam_fit(z$prepared, z$y, lambda, mu, penalty = "mcp",
      tol = 1e-7, maxit = 10L, maxit_rescue = 0L)
    expect_false(capped$converged)
    fit <- sparsenal:::.sam_fit(z$prepared, z$y, lambda, mu, penalty = "mcp",
      tol = 1e-7, maxit = 10L, maxit_rescue = 200L)
    expect_true(fit$converged)
    expect_lte(fit$audit$objective, capped$audit$objective)
    expect_lte(fit$audit$fixed_point, 1e-7)
  }
})

# Calls to the compiled sweep routine, with an optional edit of each result. The
# start of a sweep is its eighth argument.
.newton_sweep_mock <- function(edit = function(call, result) result) {
  real <- sparsenal:::.sam_fit_cpp
  calls <- new.env(parent = emptyenv())
  calls$n <- 0L
  calls$start <- list()
  mock <- function(...) {
    calls$n <- calls$n + 1L
    calls$start[[calls$n]] <- list(...)[[8L]]
    edit(calls$n, real(...))
  }
  list(calls = calls, mock = mock)
}

.newton_capped_fit <- function(z, lambda, penalty = "mcp", tol = 1e-7, maxit = 2000L, maxit_rescue = 200L) {
  sparsenal:::.sam_fit(z$prepared, z$y, lambda, 0, penalty = penalty, tol = tol, maxit = maxit,
    maxit_rescue = maxit_rescue)
}

test_that("a tolerance no point can meet ends in no_progress", {
  z <- .newton_fixture(1L)
  lambda <- 0.01 * z$head
  for (penalty in c("mcp", "twin.b")) {
    capped <- .newton_capped_fit(z, lambda, penalty, tol = 1e-18, maxit_rescue = 0L)
    fit <- .newton_capped_fit(z, lambda, penalty, tol = 1e-18)
    expect_false(fit$converged)
    expect_true(fit$solver$rescue$attempted)
    expect_false(fit$solver$rescue$accepted)
    expect_identical(fit$solver$rescue$status, "no_progress")
    expect_lt(fit$solver$rescue$newton_iterations, 200L)
    # Sweeps may raise the objective only by rounding, which this level covers.
    expect_lte(fit$audit$objective, capped$audit$objective + 1e-12)
  }
})

test_that("a material artifact in the capped phase prevents the rescue", {
  z <- .newton_fixture(1L)
  sweeps <- .newton_sweep_mock(function(call, result) {
    result$material_artifact <- TRUE
    result
  })
  testthat::local_mocked_bindings(.sam_fit_cpp = sweeps$mock, .package = "sparsenal")
  fit <- .newton_capped_fit(z, 0.01 * z$head)
  expect_equal(sweeps$calls$n, 1L)
  expect_false(fit$converged)
  expect_false(fit$solver$rescue$attempted)
  expect_identical(fit$solver$rescue$status, "material_artifact")
})

test_that("a material artifact in a rescue round stops the rescue with a matching status", {
  z <- .newton_fixture(1L)
  sweeps <- .newton_sweep_mock(function(call, result) {
    if (call == 2L) result$material_artifact <- TRUE
    result
  })
  testthat::local_mocked_bindings(.sam_fit_cpp = sweeps$mock, .package = "sparsenal")
  fit <- .newton_capped_fit(z, 0.01 * z$head)
  expect_equal(sweeps$calls$n, 2L)
  expect_equal(fit$solver$rescue$newton_iterations, 1L)
  expect_false(fit$converged)
  expect_true(fit$solver$rescue$attempted)
  expect_false(fit$solver$rescue$accepted)
  expect_identical(fit$solver$rescue$status, "material_artifact")
  expect_true(fit$audit$material_negative_block_improvement)
})

test_that("a sweep that claims convergence still faces the final audit", {
  z <- .newton_fixture(1L)
  sweeps <- .newton_sweep_mock(function(call, result) {
    if (call == 2L) result$converged <- TRUE
    result
  })
  testthat::local_mocked_bindings(.sam_fit_cpp = sweeps$mock, .package = "sparsenal")
  # At tol 1e-18 the point after one round cannot pass the audit.
  fit <- .newton_capped_fit(z, 0.01 * z$head, tol = 1e-18)
  expect_false(fit$converged)
  expect_false(fit$solver$rescue$accepted)
  expect_identical(fit$solver$rescue$status, "final_audit_failed")
})

test_that("an error in the Newton direction is reported and keeps the latest iterate", {
  z <- .newton_fixture(1L)
  lambda <- 0.01 * z$head
  capped <- .newton_capped_fit(z, lambda, maxit_rescue = 0L)
  real <- sparsenal:::.sam_newton_direction
  calls <- 0L
  fail_at <- 1L
  testthat::local_mocked_bindings(.sam_newton_direction = function(...) {
    calls <<- calls + 1L
    if (calls == fail_at) stop("direction failed")
    real(...)
  }, .package = "sparsenal")
  fit <- .newton_capped_fit(z, lambda)
  expect_false(fit$converged)
  expect_true(fit$solver$rescue$attempted)
  expect_false(fit$solver$rescue$accepted)
  expect_identical(fit$solver$rescue$status, "error")
  expect_identical(fit$solver$rescue$error, "direction failed")
  expect_identical(fit$theta, capped$theta)
  # In a later round the descent already made is kept. A tolerance no point can
  # meet keeps the rescue running until the failing call.
  calls <- 0L
  fail_at <- 2L
  later <- .newton_capped_fit(z, lambda, tol = 1e-18)
  expect_identical(later$solver$rescue$status, "error")
  expect_equal(later$solver$rescue$newton_iterations, 1L)
  expect_lt(later$audit$objective, .newton_capped_fit(z, lambda, tol = 1e-18, maxit_rescue = 0L)$audit$objective)
})

test_that("the line search rejects a step that does not lower the objective enough", {
  z <- .newton_fixture(1L)
  lambda <- 0.01 * z$head
  capped <- .newton_capped_fit(z, lambda, maxit_rescue = 0L)
  b <- .newton_response(z$prepared, z$y)
  objective <- function(theta) sparsenal:::.sam_audit(z$prepared, b, theta, lambda, 0, "mcp", 3, 1)$objective
  real <- sparsenal:::.sam_newton_direction
  factor <- 1e3
  testthat::local_mocked_bindings(.sam_newton_direction = function(...) {
    d <- real(...)
    d$direction <- factor * d$direction
    d
  }, .package = "sparsenal")
  run <- function() {
    sweeps <- .newton_sweep_mock()
    testthat::with_mocked_bindings(.newton_capped_fit(z, lambda, maxit_rescue = 1L),
      .sam_fit_cpp = sweeps$mock, .package = "sparsenal")
    sweeps$calls$start[[2L]]
  }
  # A step 1000 times too long, with a descent slope: the full step raises the
  # objective, so the line search must shorten it, and it must still descend.
  long_step <- run()
  expect_false(identical(long_step, capped$theta))
  expect_lt(objective(long_step), objective(capped$theta))
  full_step <- capped$theta
  d <- real(z$prepared, crossprod(do.call(cbind, z$prepared$A)),
    drop(crossprod(do.call(cbind, z$prepared$A), b - do.call(cbind, z$prepared$A) %*% capped$theta)),
    capped$theta, lambda, 0, "mcp", 3, 1)
  full_step[d$free] <- full_step[d$free] + factor * d$direction
  expect_gt(objective(full_step), objective(capped$theta))
  # An ascent direction has no acceptable length, so the point does not move.
  factor <- -1
  expect_identical(run(), capped$theta)
})

test_that("the Newton Hessian matches finite differences of the objective on each penalty piece", {
  z <- .newton_fixture(1L)
  p <- z$prepared
  b <- .newton_response(p, z$y)
  A <- do.call(cbind, p$A)
  G <- crossprod(A)
  set.seed(20261106L + 101L)
  directions <- lapply(p$groups, function(ix) {
    v <- rnorm(length(ix))
    v / sqrt(sum(v^2))
  })
  # Radii by group, in units of the penalty's knots; one group is zero and one sits
  # on the curvature kink when the curvature term is on.
  cases <- list(
    list(penalty = "mcp", lambda = 0.1, tau = 1, radii = c(0.1, 0, 0.2, 0.25, 0.5, 0.7)),
    list(penalty = "twin.b", lambda = 0.05, tau = 0.2, radii = c(0.1, 0, 0.2, 0.32, 0.36, 0.5)))
  pieces <- function(r, case) {
    if (case$penalty == "mcp") return(ifelse(r < 3 * case$lambda, "inside", "past"))
    u <- r / case$tau
    ifelse(u <= 1.5, "concave", ifelse(u < 2, "convex", "past"))
  }
  for (case in cases) for (mu in c(0, 0.02)) {
    theta <- numeric(p$p)
    for (j in seq_along(p$groups)) theta[p$groups[[j]]] <- case$radii[j] * directions[[j]]
    active <- case$radii > 0
    used <- pieces(case$radii[active], case)
    expect_true(all((if (case$penalty == "mcp") c("inside", "past") else c("concave", "convex", "past")) %in% used))
    kink <- p$groups[[3L]][p$s[[3L]] > 0]
    if (mu > 0) {
      linear <- p$groups[[3L]][p$s[[3L]] == 0]
      theta[kink] <- 0
      theta[linear] <- case$radii[3L]
    }
    system <- sparsenal:::.sam_newton_system(p, G, drop(crossprod(A, b - A %*% theta)), theta,
      case$lambda, mu, case$penalty, 3, case$tau)
    expect_false(any(p$groups[[2L]] %in% system$free))
    if (mu > 0) expect_false(any(kink %in% system$free))
    objective <- function(t) sparsenal:::.sam_objective(p, drop(b - A %*% t),
      lapply(p$groups, function(ix) t[ix]), case$lambda, mu, case$penalty, 3, case$tau)
    h <- 1e-5
    m <- length(system$free)
    numeric_H <- matrix(0, m, m)
    for (i in seq_len(m)) for (l in seq_len(i)) {
      e_i <- replace(numeric(p$p), system$free[i], h)
      e_l <- replace(numeric(p$p), system$free[l], h)
      numeric_H[i, l] <- numeric_H[l, i] <- (objective(theta + e_i + e_l) - objective(theta + e_i - e_l) -
        objective(theta - e_i + e_l) + objective(theta - e_i - e_l)) / (4 * h^2)
    }
    expect_lt(max(abs(unname(system$H) - numeric_H)), 1e-5)
  }
})

test_that("the rescue's cross-products are released with the other Gram state", {
  z <- .newton_fixture(1L)
  lambda <- 0.01 * z$head
  p <- z$prepared
  p$solver_cache <- new.env(parent = emptyenv())
  fit_with <- function(...) sparsenal:::.sam_fit(p, z$y, lambda, 0, penalty = "mcp", tol = 1e-7, ...)
  fit_with(maxit = 3L, maxit_rescue = 1L, engine = "residual")
  expect_false(is.null(p$solver_cache$newton_G))
  # They are kept for a later rescue on the same engine and budget.
  fit_with(maxit = 3L, maxit_rescue = 1L, engine = "residual")
  expect_false(is.null(p$solver_cache$newton_G))
  # A reduced budget releases them.
  limit <- sparsenal:::.sam_cache_bytes(p) + 1
  fit_with(maxit = 3L, maxit_rescue = 1L, engine = "residual", cache_limit = limit)
  expect_null(p$solver_cache$newton_G)
  # A Gram matrix replaces them.
  fit_with(maxit = 3L, maxit_rescue = 1L, engine = "residual")
  expect_false(is.null(p$solver_cache$newton_G))
  fit_with(maxit = 3L, maxit_rescue = 1L, engine = "gram")
  expect_null(p$solver_cache$newton_G)
  expect_false(is.null(p$solver_cache$G))
  sparsenal:::.sam_clear_cache(p)
  expect_length(ls(p$solver_cache, all.names = TRUE), 0L)
})

test_that("the rescue's memory estimate counts an eigenvalue step", {
  expect_equal(sparsenal:::.sam_newton_bytes(100, 10, 1000), 100 + 8 * (6e6 + 40 + 4000))
})
