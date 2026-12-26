.robust_mcp_case <- function(penalty, n, p, seed = 20261026) {
  set.seed(seed)
  x <- matrix(rnorm(n * p), n, p)
  b <- c(rep(c(0, 1.5, 1.5, 0, -1), each = 4, length.out = min(p, 20)), numeric(max(0, p - 20)))
  y <- 0.5 + as.numeric(x %*% b) + rt(n, 3)
  bad <- sample(n, n %/% 10); y[bad] <- y[bad] + 12
  args <- list(x = x, y = y, penalty = penalty)
  if (penalty %in% c("genmcp", "groupfusedmcp")) args$D <- fusion_matrix_1d(p)
  if (penalty == "groupfusedmcp") args$d.groups <- ceiling(seq_len(p - 1) / 4)
  if (penalty == "groupmcp") args$groups <- ceiling(seq_len(p) / 4)
  args
}

test_that("Huber MCP fits reach audited stationary points along the path", {
  for (shape in list(c(200, 20), c(50, 90))) for (penalty in
      c("mcp", "genmcp", "groupmcp", "groupfusedmcp")) {
    args <- .robust_mcp_case(penalty, shape[1], shape[2])
    fit <- do.call(fit_robust, exported_args(c(args, list(alpha = 0.01, seed = 5L)), robust = TRUE))
    expect_identical(fit$status, "validated_numerically")
    expect_true(fit$nonconvex$converged)
    expect_gte(fit$nonconvex$stages, 1L)
    expect_lte(fit$audit$kkt, 1e-6)
    # Exactly solved stages do not raise the MCP objective (MM descent).
    tr <- fit$nonconvex$objective_trace
    expect_lte(fit$nonconvex$max_objective_increase, 1e-8 * (1 + abs(tr[1])))
    # The path runs from alpha = 0.1 through 0.03 to 0.01.
    expect_equal(fit$nonconvex$path_lambda / fit$lambda, c(10, 3, 1), tolerance = 1e-12)
    expect_identical(fit$gamma, 3)
  }
})

test_that("MCP stage weights and values follow the stated penalty", {
  ns <- asNamespace("sparsenal")
  lam <- 2; q <- c(1, 2, 0); cc <- c(4, 1, 3); g <- 3
  t <- c(0, 1, 5)
  knot <- g * lam * q / cc
  expect_equal(ns$.robust_mcp_slope(t, lam, q, cc, g), q * pmax(0, 1 - t / knot) * (q > 0))
  v <- ns$.robust_mcp_value(t, lam, q, cc, g)
  expect_equal(v[1], 0)
  expect_equal(v[2], lam * 2 * 1 - 1 * 1 / (2 * g))
  expect_equal(v[3], 0)
  # Past the knot the value is constant, and it is continuous at the knot.
  expect_equal(ns$.robust_mcp_value(knot[1] * c(1 - 1e-9, 1, 2), lam, 1, 4, g),
    rep(g * lam^2 / (2 * 4), 3), tolerance = 1e-8)
  expect_equal(ns$.robust_mcp_slope(t, 0, q, cc, g), q)
})

test_that("a very large gamma reproduces the convex fit", {
  args <- .robust_mcp_case("mcp", 150, 15)
  convex <- fit_robust(args$x, args$y, lambda = 20, delta = 1.3)
  near <- fit_robust(args$x, args$y, penalty = "mcp", lambda = 20, delta = 1.3, gamma = 1e10)
  expect_identical(near$status, "validated_numerically")
  expect_equal(near$beta, convex$beta, tolerance = 1e-6)
})

test_that("cached path points equal recomputed ones", {
  ns <- asNamespace("sparsenal")
  args <- .robust_mcp_case("groupmcp", 120, 16)
  spec <- ns$.robust_mcp_spec(ns$.robust_penalty_spec(args$x, "group", NULL, args$groups, NULL, NULL))
  curv <- ns$.robust_mcp_curvature(args$x, rep(1, 120), TRUE, spec, plain = FALSE)
  controls <- list(solver_tol = 1e-9, audit_tol = 1e-6, max_outer = 1000L, max_inner = 300L,
    dual_maxit = 5000L, projection_maxit = 1000L)
  lam <- c(60, 20, 6)
  cache <- new.env()
  a <- ns$.robust_nonconvex_path(args$x, args$y, spec$D, lam, format(lam), 1.3, rep(1, 120), TRUE,
    controls, ns$.robust_mcp_solve, list(spec = spec, curvature = curv, gamma = 3), cache)
  b <- ns$.robust_nonconvex_path(args$x, args$y, spec$D, lam, format(lam), 1.3, rep(1, 120), TRUE,
    controls, ns$.robust_mcp_solve, list(spec = spec, curvature = curv, gamma = 3), cache)
  fresh <- ns$.robust_nonconvex_path(args$x, args$y, spec$D, lam, format(lam), 1.3, rep(1, 120), TRUE,
    controls, ns$.robust_mcp_solve, list(spec = spec, curvature = curv, gamma = 3))
  expect_identical(a$beta, b$beta)
  expect_equal(a$beta, fresh$beta, tolerance = 1e-12)
})

test_that("cv_robust fits MCP penalties along the same path", {
  args <- .robust_mcp_case("mcp", 120, 12)
  cv <- cv_robust(args$x, args$y, penalty = "mcp", level = c(0.003, 0.01, 0.03),
    nfolds = 3L, seed = 9L)
  expect_true(all(cv$ledger$huber_audit_passed))
  expect_identical(cv$final_fit$status, "validated_numerically")
  expect_equal(cv$final_fit$nonconvex$path_lambda / cv$final_fit$lambda,
    sparsenal:::.robust_mcp_path_alphas(cv$selected_alpha) / cv$selected_alpha, tolerance = 1e-12)
})

test_that("MCP rejects gamma at or below one", {
  args <- .robust_mcp_case("mcp", 60, 5)
  expect_error(fit_robust(args$x, args$y, penalty = "mcp", gamma = 1), "gamma")
})

test_that("the direct Newton route of plain MCP is certified by an audited LLA stage", {
  # The route used when the Newton steps between the stages are off.
  withr::local_envvar(SSNAL_ROBUST_SUPPORT_NEWTON = "0")
  args <- .robust_mcp_case("mcp", 200, 20)
  fit <- fit_robust(args$x, args$y, penalty = "mcp", level = 0.01)
  expect_identical(fit$status, "validated_numerically")
  expect_identical(fit$solver_algorithms[1L], "huber_mcp_direct_newton")
  expect_true(fit$nonconvex$direct$ok)
  expect_lte(fit$nonconvex$direct$stationarity, 1e-8)
  # On this tall design the LLA stages alone reach the same stationary point.
  old <- options(sparsenal.robust_mcp_direct = FALSE)
  lla <- fit_robust(args$x, args$y, penalty = "mcp", lambda = fit$lambda, delta = fit$delta)
  options(old)
  expect_false("huber_mcp_direct_newton" %in% lla$solver_algorithms)
  expect_identical(lla$status, "validated_numerically")
  expect_equal(fit$nonconvex$objective, lla$nonconvex$objective,
    tolerance = 1e-10 * abs(lla$nonconvex$objective))
})

test_that("the cell Newton step returns only a stationary point of the same cell", {
  ns <- asNamespace("sparsenal")
  args <- .robust_mcp_case("mcp", 150, 10)
  w <- rep(1, 150)
  fit <- fit_robust(args$x, args$y, penalty = "mcp", level = 0.01)
  cc <- ns$.robust_mcp_curvature(args$x, w, TRUE, list(group.weights = rep(1, 10)), plain = TRUE)
  jump <- ns$.robust_mcp_cell_newton(args$x, args$y, w, TRUE, fit$lambda, fit$delta,
    rep(1, 10), cc, 3, fit$intercept, fit$beta)
  expect_false(is.null(jump))
  expect_equal(jump$beta, unname(fit$beta), tolerance = 1e-8)
  # From a point in another cell the step declines.
  expect_null(ns$.robust_mcp_cell_newton(args$x, args$y, w, TRUE, fit$lambda, fit$delta,
    rep(1, 10), cc, 3, 0, numeric(10) + 0.01))
})
