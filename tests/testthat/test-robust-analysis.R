# Huber fits with penalties on graphs with cycles (R/robust-analysis.R), the
# penalty level of the scale step on graphs, and the Newton steps between the
# nonconvex stages (R/robust-support-newton.R).

.grid_edges <- function(k) {
  id <- matrix(seq_len(k^2), k)
  rbind(cbind(c(id[-k, ]), c(id[-1, ])), cbind(c(id[, -k]), c(id[, -1])))
}

.analysis_case <- function(penalty, n, k, seed, weighted = FALSE) {
  set.seed(seed)
  p <- k^2
  x <- matrix(rnorm(n * p), n, p)
  b <- c(outer(seq_len(k), seq_len(k), function(i, j) (i <= k / 2) * (j <= k / 2)))
  y <- 0.5 + as.numeric(x %*% b) / 2 + rt(n, 3)
  D <- graph_diff_matrix(.grid_edges(k), p)
  w <- if (weighted) rep(c(1, 0.5, 2, 0), length.out = n) else rep(1, n)
  args <- list(x = x, y = y, penalty = penalty, D = D, weights = w)
  if (startsWith(penalty, "groupfused")) args$d.groups <- rep(seq_len(nrow(D)), each = 2)[seq_len(nrow(D))]
  if (grepl("twin", penalty)) args$tau <- 0.3
  args
}

test_that("fits on a graph with cycles reach the optimum of the earlier routes", {
  for (penalty in c("genlasso", "groupfused")) for (dims in list(c(120, 5), c(40, 7)))
    for (weighted in c(FALSE, TRUE)) for (delta in c(1.2, 0.02)) {
      args <- .analysis_case(penalty, dims[1], dims[2], 20261224, weighted)
      args$delta <- delta; args$lambda <- 6 * delta; args$intercept <- !weighted
      fit <- do.call(fit_robust, exported_args(args, robust = TRUE))
      expect_identical(fit$status, "validated_numerically")
      expect_identical(fit$solver_algorithms[1L], "huber_analysis_newton")
      withr::with_envvar(c(SSNAL_ROBUST_REDUCED = "0"), ref <- do.call(fit_robust, exported_args(args, robust = TRUE)))
      expect_false("huber_analysis_newton" %in% ref$solver_algorithms)
      if (identical(ref$status, "validated_numerically"))
        expect_equal(fit$audit$objective, ref$audit$objective, tolerance = 1e-6)
    }
})

test_that("a sparse design and a general D with dependent rows use the same route", {
  args <- .analysis_case("genlasso", 80, 5, 20261225)
  args$lambda <- 5; args$delta <- 1
  dense <- do.call(fit_robust, exported_args(args, robust = TRUE))
  args$x <- Matrix::Matrix(args$x, sparse = TRUE)
  expect_equal(do.call(fit_robust, exported_args(args, robust = TRUE))$beta, dense$beta, tolerance = 1e-7)
  args$D <- rbind(as.matrix(args$D), diff(diag(25), differences = 2))
  fit <- do.call(fit_robust, exported_args(args, robust = TRUE))
  expect_identical(fit$status, "validated_numerically")
  expect_identical(fit$solver_algorithms[1L], "huber_analysis_newton")
})

test_that("the bounds that skip draws of the penalty level are valid and keep the quantile", {
  set.seed(20261226)
  k <- 6; p <- k^2; D <- graph_diff_matrix(.grid_edges(k), p); m <- nrow(D)
  G <- matrix(rnorm(p * 60), p); G <- sweep(G, 2, colMeans(G))
  free <- c(0L, rep(1L, p - 1L))
  E <- .graph_incidence(D)
  exact <- apply(G, 2, function(g) graph_head_lambda_max_cpp(E$from, E$to, E$w, g))
  s <- graph_head_screen_cpp(D, seq_len(m) - 1L, rep(1, m), G, free, 7L, 30L)
  expect_true(all(s$lower <= exact * (1 + 1e-9)))
  expect_true(all(s$upper >= exact * (1 - 1e-9)))
  expect_lt(length(s$keep), 60)
  expect_true(all(order(-exact)[1:7] %in% s$keep))
  # Groups of two rows against the solver of the group fused head.
  id <- rep(seq_len(m), each = 2)[seq_len(m)] - 1L; w <- rep(sqrt(2), max(id) + 1)
  head <- apply(G, 2, function(g) .groupfused_rankdef_lambda_max(g, D, id, w))
  s <- graph_head_screen_cpp(D, id, w, G, free, 7L, 30L)
  expect_true(all(s$lower <= head * (1 + 1e-3)))
  expect_true(all(s$upper >= head * (1 - 1e-6)))
})

test_that("the scale step on a graph agrees with the earlier one", {
  skip_on_cran()
  for (penalty in c("genlasso", "groupfused")) {
    args <- .analysis_case(penalty, 150, 5, 20261227); args$weights <- NULL
    fit <- do.call(fit_robust, exported_args(c(args, list(alpha = 0.03)), robust = TRUE))
    withr::with_envvar(c(SSNAL_ROBUST_REDUCED = "0"), ref <- do.call(fit_robust, exported_args(c(args, list(alpha = 0.03)), robust = TRUE)))
    expect_equal(fit$scale_contract$pivotal_level, ref$scale_contract$pivotal_level, tolerance = 2e-3)
    expect_equal(fit$scale_contract$scale, ref$scale_contract$scale, tolerance = 2e-2)
  }
})

test_that("Newton steps lower the nonconvex objective to a stationary point of the face", {
  set.seed(20261228)
  n <- 120; p <- 12; x <- matrix(rnorm(n * p), n); y <- 0.3 + drop(x[, 1:4] %*% c(2, -1.5, 1, 0.4)) + rt(n, 3)
  w <- rep(1, n); D <- .robust_as_csc(diag(p)); lambda <- 12; delta <- 1.3
  spec <- .robust_mcp_spec(list(D = D, grouped = FALSE)); cc <- .robust_mcp_curvature(x, w, TRUE, spec, plain = TRUE)
  tau <- .robust_twin_tau(x, w, TRUE, spec, TRUE, 0.15)
  start <- c(0, c(1.5, -1, 0.7, 0.2, 0.05), numeric(p - 5))
  for (kind in 0:2) {
    s <- .robust_support_newton(x, y, D, lambda, delta, w, TRUE, spec, kind, if (kind) tau else cc / 3, start)
    F <- function(th) if (kind == 0) .robust_mcp_objective(th[1], th[-1], x, y, D, w, lambda, delta, spec, cc, 3) else
      .robust_twin_objective(th[1], th[-1], x, y, D, w, lambda, delta, spec, tau, kind - 1L)
    expect_lt(F(s$theta), F(start))
    expect_true(all(s$beta[6:p] == 0))
    on <- c(1, 1 + which(s$beta != 0))
    g <- vapply(on, function(j) { e <- replace(numeric(p + 1), j, 1e-5); (F(s$theta + e) - F(s$theta - e)) / 2e-5 }, 0)
    expect_lt(max(abs(g)), 1e-4)
  }
})

test_that("nonconvex fits with the Newton steps are certified in fewer stages", {
  skip_on_cran()
  for (penalty in c("genmcp", "gentwin.b", "groupfusedmcp")) {
    args <- .analysis_case(penalty, 100, 6, 20261229); args$weights <- NULL
    fit <- do.call(fit_robust, exported_args(c(args, list(alpha = 0.03)), robust = TRUE))
    withr::with_envvar(c(SSNAL_ROBUST_SUPPORT_NEWTON = "0"), ref <- do.call(fit_robust, exported_args(c(args, list(alpha = 0.03)), robust = TRUE)))
    expect_identical(fit$status, "validated_numerically")
    expect_lte(fit$nonconvex$stages, ref$nonconvex$stages)
    expect_lte(fit$nonconvex$max_objective_increase, 1e-8 * (1 + abs(fit$nonconvex$objective)))
  }
  set.seed(20261230)
  x <- matrix(rnorm(80 * 160), 80); y <- drop(x[, 1:5] %*% rep(1, 5)) + rt(80, 3)
  for (penalty in c("mcp", "twin.b")) {
    fit <- fit_robust(x, y, penalty = penalty, level = 0.03)
    expect_identical(fit$status, "validated_numerically")
    expect_lte(fit$nonconvex$stationarity, 1e-6)
  }
})

test_that("weighted Huber grid paths agree under row permutations and sign changes", {
  args <- .analysis_case("genlasso", 64L, 9L, 20261231, weighted = TRUE)
  args$x <- args$x * .45 + args$x[, 1L]
  args$delta <- 1.2
  args$lambda <- c(24, 12, 6, 3)
  run <- function(a) do.call(fit_robust, exported_args(a, robust = TRUE))
  a <- run(args)
  args$D <- -args$D[rev(seq_len(nrow(args$D))), , drop = FALSE]
  b <- run(args)
  expect_true(all(a$status == "validated_numerically"))
  expect_true(all(b$status == "validated_numerically"))
  expect_equal(a$objective, b$objective, tolerance = 1e-6)
  expect_equal(predict(a, args$x), predict(b, args$x), tolerance = 1e-5)
})
