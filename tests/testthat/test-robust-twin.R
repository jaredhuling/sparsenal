.robust_twin_case <- function(penalty, n, p, seed = 20261026) {
  set.seed(seed)
  x <- matrix(rnorm(n * p), n, p)
  b <- c(rep(c(0, 1.5, 1.5, 0, -1), each = 4, length.out = min(p, 20)), numeric(max(0, p - 20)))
  y <- 0.5 + as.numeric(x %*% b) + rt(n, 3)
  bad <- sample(n, n %/% 10); y[bad] <- y[bad] + 12
  args <- list(x = x, y = y, penalty = penalty)
  if (grepl("^(gen|groupfused)", penalty)) args$D <- fusion_matrix_1d(p)
  if (startsWith(penalty, "groupfused")) args$d.groups <- ceiling(seq_len(p - 1) / 4)
  if (startsWith(penalty, "grouptwin")) args$groups <- ceiling(seq_len(p) / 4)
  if (!penalty %in% c("twin.a", "twin.b")) args$tau <- 0.6
  args
}

test_that("Huber TWIN fits reach audited stationary points along the path", {
  skip_on_cran()
  pens <- c("twin.a", "twin.b", "gentwin.a", "gentwin.b", "grouptwin.a", "grouptwin.b",
    "groupfusedtwin.a", "groupfusedtwin.b")
  for (shape in list(c(200, 20), c(50, 90))) for (penalty in pens) {
    args <- .robust_twin_case(penalty, shape[1], shape[2])
    if (penalty == "groupfusedtwin.a" && shape[1] < shape[2]) {
      # Wide design: the stages alone follow a null-space direction of the
      # design along which the twin.a penalty decays to zero (no minimizer
      # there), so the fit is reported as unbounded descent instead of
      # certified. With the Newton steps between them (the default, checked
      # below) they reach a stationary point with a lower objective.
      withr::with_envvar(c(SSNAL_ROBUST_SUPPORT_NEWTON = "0"),
        fit <- do.call(fit_robust, exported_args(c(args, list(alpha = 0.01, seed = 5L)), robust = TRUE)))
      stages_only <- fit$nonconvex$objective
      expect_identical(fit$status, "numerical_failure")
      expect_identical(fit$nonconvex$stop_reason, "unbounded_descent")
      expect_gte(fit$nonconvex$unbounded_descent$null_fraction, 0.9)
      expect_lt(fit$nonconvex$unbounded_descent$objective_limit, fit$nonconvex$unbounded_descent$objective)
    } else stages_only <- Inf
    fit <- do.call(fit_robust, exported_args(c(args, list(alpha = 0.01, seed = 5L)), robust = TRUE))
    expect_lt(fit$nonconvex$objective, stages_only)
    expect_identical(fit$status, "validated_numerically")
    expect_true(fit$nonconvex$converged)
    expect_false(fit$nonconvex$clipped_rows)
    expect_lte(fit$nonconvex$stationarity, 1e-6)
    tr <- fit$nonconvex$objective_trace
    expect_lte(fit$nonconvex$max_objective_increase, 1e-8 * (1 + abs(tr[1])))
    expect_equal(fit$nonconvex$path_lambda / fit$lambda, c(10, 3, 1), tolerance = 1e-12)
  }
})

test_that("TWIN shapes are scale free and match the native definitions", {
  ns <- asNamespace("sparsenal")
  t <- c(0, 0.1, 0.4, 0.7, 1.3, 3)
  for (variant in 0:1) for (tau in c(0.3, 2)) {
    direct <- ns$.robust_twin_shape_cpp(t, variant, tau)
    scaled <- ns$.robust_twin_shape(t, tau, variant)
    expect_equal(scaled$rho, direct$rho, tolerance = 1e-12)
    expect_equal(scaled$d1, direct$d1, tolerance = 1e-12)
    expect_equal(scaled$kappa[t > tau], direct$kappa_sharp[t > tau], tolerance = 1e-6)
    expect_equal(scaled$d1[1], 2 / tau)
  }
})

test_that("with a large delta, Huber TWIN denoising reproduces the Gaussian TWIN path", {
  set.seed(20261026)
  p <- 60; D <- fusion_matrix_1d(p); dg <- seq_len(p - 1)
  y <- rep(c(0, 2, -1), each = 20) + rnorm(p, sd = 0.3)
  lam <- 0.8; tau <- 0.5
  for (variant in c("gentwin.a", "gentwin.b")) {
    fit <- fit_robust(diag(p), y, penalty = variant, D = D, tau = tau, lambda = lam,
      delta = 1e6, intercept = FALSE)
    expect_identical(fit$status, "validated_numerically")
    v <- if (endsWith(variant, ".a")) 0L else 1L
    # Gaussian objective 1/2 |y - beta|^2 + lambda_G sum rho with lambda_G = lambda tau / 2,
    # along the same lambda path from zero.
    g <- sparsenal:::groupfused_twin_path_cpp(y, sparsenal:::.as_dgC_matrix(D), as.integer(dg - 1L), rep(1, p - 1),
      lam * tau / 2 * c(100, 30, 10, 3, 1), v, tau, 1e-10)
    bg <- g$beta[, 5]
    obj <- function(b) 0.5 * sum((y - b)^2) + lam * tau / 2 *
      sum(sparsenal:::.robust_twin_shape(abs(as.numeric(D %*% b)), tau, v)$rho)
    expect_equal(obj(fit$beta), obj(bg), tolerance = 1e-7)
    expect_equal(unname(fit$beta), bg, tolerance = 1e-5)
  }
})

test_that("cv_robust tunes tau over a grid for the structured TWIN penalties", {
  args <- .robust_twin_case("gentwin.b", 120, 12)
  cv <- cv_robust(args$x, args$y, penalty = "gentwin.b", D = args$D, tau = c(0.3, 1),
    level = c(0.01, 0.03), nfolds = 3L, seed = 9L)
  expect_identical(nrow(cv$tau_table), 2L)
  expect_true(cv$selected_tau %in% c(0.3, 1))
  expect_identical(cv$final_fit$tau, cv$selected_tau)
  expect_identical(cv$final_fit$status, "validated_numerically")
})

test_that("structured TWIN penalties require tau", {
  args <- .robust_twin_case("gentwin.a", 60, 6)
  expect_error(fit_robust(args$x, args$y, penalty = "gentwin.a", D = args$D), "tau is required")
  expect_identical(fit_robust(args$x, args$y, penalty = "twin.a", level = 0.03)$tau, 0.15)
})
