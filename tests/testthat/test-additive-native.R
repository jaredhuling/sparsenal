# Focused contract tests for the additive native solver integration.
# These tests compare independently audited fits; they do not inspect native
# workspaces or depend on the layout of the prepared-design cache.

.additive_native_fixture <- function(n = 32L) {
  u <- seq(-1, 1, length.out = n)
  x <- cbind(x1 = u,
             x2 = 0.82 * u + 0.18 * sin(5 * u),
             x3 = cos(2.7 * u) + 0.08 * sin(9 * u))
  y <- 0.7 * sin(3.2 * u) + 0.35 * x[, "x2"] + 0.12 * cos(6 * u)
  list(x = x, y = y)
}

.additive_native_fit <- function(prepared, y, penalty, engine, ..., start = NULL,
                                 tol = 2e-7, maxit = 1200L,
                                 cache_limit = 256 * 1024^2) {
  sparsenal:::.sam_fit(prepared, y, lambda = 0.035, mu = 0.012,
    penalty = penalty, gamma = 3, tau = 0.7, start = start,
    tol = tol, maxit = maxit, engine = engine, cache_limit = cache_limit, ...)
}

test_that("native additive solvers agree with the reference on audited fits", {
  z <- .additive_native_fixture()
  prepared <- sparsenal:::.additive_prepare(z$x, interior = 2L)
  expect_true(any(unlist(prepared$s) > 0))
  start <- seq(-0.025, 0.035, length.out = prepared$p)

  for (penalty in c("lasso", "mcp", "twin.b")) {
    ref <- .additive_native_fit(prepared, z$y, penalty, "reference", start = start)
    residual <- .additive_native_fit(prepared, z$y, penalty, "residual", start = start)
    gram <- .additive_native_fit(prepared, z$y, penalty, "gram", start = start)

    expect_identical(residual$solver$engine, "residual")
    expect_identical(gram$solver$engine, "gram")
    expect_true(residual$converged)
    expect_true(gram$converged)
    expect_equal(residual$audit$objective, ref$audit$objective, tolerance = 1e-7)
    expect_equal(gram$audit$objective, ref$audit$objective, tolerance = 1e-7)
    expect_equal(sparsenal:::.additive_predict(residual, z$x),
                 sparsenal:::.additive_predict(ref, z$x), tolerance = 1e-6)
    expect_equal(sparsenal:::.additive_predict(gram, z$x),
                 sparsenal:::.additive_predict(ref, z$x), tolerance = 1e-6)
    expect_lte(residual$audit$fixed_point, 3e-7)
    expect_lte(gram$audit$fixed_point, 3e-7)
    if (penalty == "lasso") {
      expect_lte(residual$audit$relative_gap, 3e-7)
      expect_lte(gram$audit$relative_gap, 3e-7)
    } else {
      expect_lte(residual$audit$max_relative_block_improvement, 3e-7)
      expect_lte(gram$audit$max_relative_block_improvement, 3e-7)
    }
  }
})

test_that("weighted zero rows and wide linear designs preserve native fits", {
  z <- .additive_native_fixture(8L)
  u <- seq(-1, 1, length.out = 8L)
  extra <- vapply(1:6, function(j) sin((j + 1) * pi * (u + 1) / 2) +
    0.07 * j * u^2, numeric(8))
  colnames(extra) <- paste0("x", 4:9)
  x <- cbind(z$x, extra)
  weights <- c(1, 0, 2, 1, 0.5, 3, 1, 2)
  prepared <- sparsenal:::.additive_prepare(x, weights = weights, linear = TRUE)
  expect_gt(prepared$p, prepared$n)
  expect_false(2L %in% prepared$keep)

  native <- sparsenal:::.sam_fit(prepared, z$y, 0.04, 0, penalty = "lasso",
    engine = "residual", tol = 2e-7, maxit = 1200L)
  changed_y <- z$y
  changed_y[2L] <- changed_y[2L] + 1e5
  changed <- sparsenal:::.sam_fit(prepared, changed_y, 0.04, 0,
    penalty = "lasso", engine = "residual", tol = 2e-7, maxit = 1200L)
  reference <- sparsenal:::.sam_fit(prepared, changed_y, 0.04, 0,
    penalty = "lasso", engine = "reference", tol = 2e-7, maxit = 1200L)

  expect_true(native$converged)
  expect_equal(native$theta, changed$theta, tolerance = 1e-10)
  expect_equal(changed$audit$objective, reference$audit$objective, tolerance = 2e-7)
  expect_lte(changed$audit$relative_gap, 3e-7)
})

test_that("allocation guard selects reference and preserves its fit", {
  z <- .additive_native_fixture()
  prepared <- sparsenal:::.additive_prepare(z$x, interior = 2L)
  prepared$solver_reuse <- 20L
  auto <- .additive_native_fit(prepared, z$y, "lasso", "auto", cache_limit = 0)
  ref <- .additive_native_fit(prepared, z$y, "lasso", "reference")

  expect_identical(auto$solver$engine, "reference")
  expect_true(auto$converged)
  expect_equal(auto$audit$objective, ref$audit$objective, tolerance = 2e-7)
  expect_equal(auto$theta, ref$theta, tolerance = 3e-6)
})

test_that("auto routing uses observed sweeps, remaining reuse, and Gram memory", {
  z <- .additive_native_fixture()
  prepared <- sparsenal:::.additive_prepare(z$x, interior = 2L)
  prepared$solver_reuse <- 10L
  cache <- new.env(parent = emptyenv())
  cache$fits <- 1L
  cache$sweeps <- 1000L
  plan <- sparsenal:::.sam_solver_plan(prepared, cache, "auto", 256 * 1024^2)
  expect_identical(plan$engine, "gram")

  cache$sweeps <- 0L
  plan <- sparsenal:::.sam_solver_plan(prepared, cache, "auto", 256 * 1024^2)
  expect_identical(plan$engine, "residual")

  cache$sweeps <- 1000L
  gram_bytes <- sparsenal:::.sam_cache_bytes(prepared, gram = TRUE)
  plan <- sparsenal:::.sam_solver_plan(prepared, cache, "auto", gram_bytes - 1)
  expect_identical(plan$engine, "residual")
})

test_that("prepared solver caches do not reuse stale response or mutated design work", {
  z <- .additive_native_fixture()
  prepared <- sparsenal:::.additive_prepare(z$x, interior = 2L)
  expect_true(is.environment(prepared$solver_cache))
  first <- .additive_native_fit(prepared, z$y, "mcp", "gram")

  y2 <- z$y + 0.4 * cos(seq_along(z$y) / 3)
  reused <- .additive_native_fit(prepared, y2, "mcp", "gram")
  fresh <- .additive_native_fit(sparsenal:::.additive_prepare(z$x, interior = 2L),
    y2, "mcp", "reference")
  expect_gt(max(abs(first$theta - reused$theta)), 1e-4)
  expect_equal(reused$audit$objective, fresh$audit$objective, tolerance = 1e-7)
  expect_equal(sparsenal:::.additive_predict(reused, z$x),
               sparsenal:::.additive_predict(fresh, z$x), tolerance = 1e-6)

  # A sign flip keeps each block orthonormal but changes its cached design.
  prepared$A[[1L]] <- -prepared$A[[1L]]
  mutated <- .additive_native_fit(prepared, y2, "mcp", "gram")
  mutated_ref <- .additive_native_fit(prepared, y2, "mcp", "reference")
  expect_equal(mutated$audit$objective, mutated_ref$audit$objective, tolerance = 1e-7)
  expect_equal(mutated$theta, mutated_ref$theta, tolerance = 1e-6)
})

test_that("a failed independent final audit prevents native convergence", {
  z <- .additive_native_fixture()
  prepared <- sparsenal:::.additive_prepare(z$x, interior = 1L)
  original_audit <- getFromNamespace(".sam_direct_audit", "sparsenal")
  testthat::local_mocked_bindings(.sam_direct_audit = function(...) {
    audit <- original_audit(...)
    audit$fixed_point <- 1
    audit
  }, .package = "sparsenal")
  # The large penalty makes zero an accepted inner solution immediately.
  # Only the deliberately rejected original-data audit prevents acceptance.
  for (penalty in c("lasso", "mcp", "twin.b")) {
    fit <- sparsenal:::.sam_fit(prepared, z$y, lambda = 1000, mu = 0,
      penalty = penalty, engine = "residual", maxit = 3L)
    expect_false(fit$converged)
    expect_equal(fit$audit$fixed_point, 1)
    expect_equal(fit$solver$direct_gate_rejections, 3L)
  }
})

test_that("public additive fit keeps caches transient across prediction and serialization", {
  d <- data.frame(x = seq(-1, 1, length.out = 36L))
  d$y <- sin(3 * d$x) + 0.15 * d$x
  fit <- fit_additive(y ~ x, d, interior = 1L, inference = TRUE,
    lambda_fraction = c(1, 0.2), curvature_fraction = 0,
    linear_candidate = TRUE, nfolds = 2L, seed = 19L,
    tol = 1e-5, maxit = 300L)

  prediction <- predict(fit, d[1:5, ])
  inference_prediction <- predict(fit, d[1:5, ], target = "inference")
  expect_length(prediction, 5L)
  expect_length(inference_prediction, 5L)
  expect_true(fit$inference_status$ok)

  cache <- fit$selection$prepared$solver_cache
  expect_true(is.environment(cache))
  expect_length(ls(cache, all.names = TRUE), 0L)

  path <- tempfile(fileext = ".rds")
  on.exit(unlink(path), add = TRUE)
  saveRDS(fit, path)
  restored <- readRDS(path)
  expect_equal(predict(restored, d[1:5, ]), prediction)
  expect_equal(predict(restored, d[1:5, ], target = "inference"), inference_prediction)
  expect_equal(vcov(infer(restored)), vcov(infer(fit)))
})

test_that("native solver validates engine and cache controls", {
  z <- .additive_native_fixture(16L)
  prepared <- sparsenal:::.additive_prepare(z$x, interior = 1L)
  args <- list(prepared = prepared, y = z$y, lambda = 0.04, mu = 0,
    penalty = "lasso")
  expect_error(do.call(sparsenal:::.sam_fit, c(args, list(engine = "unknown"))),
               "one of|engine")
  expect_error(do.call(sparsenal:::.sam_fit, c(args, list(cache_limit = -1))),
               "cache_limit")
  expect_error(do.call(sparsenal:::.sam_fit, c(args, list(cache_limit = Inf))),
               "cache_limit")
})

test_that("compiled scalar and curvature proximals match the R definitions at knots", {
  lambda <- 0.035
  gamma <- 3
  tau <- 0.7
  values <- sort(unique(c(0, lambda, gamma * lambda,
    tau * c(1.5 - 1e-9, 1.5, 1.5 + 1e-9, 2 - 1e-9, 2, 2 + 1e-9),
    seq(0.01, 2, length.out = 31L))))
  for (penalty in c("lasso", "mcp", "twin.b")) {
    native <- sparsenal:::.sam_radial_cpp(values, lambda,
      match(penalty, c("lasso", "mcp", "twin.b")) - 1L, gamma, tau)
    reference <- vapply(values, sparsenal:::.sam_radial_global, numeric(1),
      lambda = lambda, penalty = penalty, gamma = gamma, tau = tau)
    expect_equal(as.numeric(native), unname(reference), tolerance = 2e-12)
  }

  v <- c(0.03, -0.2, 0.9, -1.4)
  s <- c(0, 0.2, 1, 3)
  threshold <- sparsenal:::.additive_norm(v[s > 0] / sqrt(s[s > 0]))
  for (mu in c(0, threshold * (1 - 1e-10), threshold,
               threshold * (1 + 1e-10), 0.2, 1.5)) {
    native <- sparsenal:::.sam_structure_cpp(v, s, mu,
      sparsenal:::.additive_structure_prox)
    reference <- sparsenal:::.additive_structure_prox(v, s, mu)
    expect_equal(as.numeric(native), as.numeric(reference), tolerance = 2e-9)
  }
})


test_that("lowering a cache budget releases previously allocated Gram state", {
  z <- .additive_native_fixture()
  p <- sparsenal:::.additive_prepare(z$x, interior = 1L)
  a <- .additive_native_fit(p, z$y, "lasso", "gram")
  expect_true(is.matrix(p$solver_cache$G))
  limit <- sparsenal:::.sam_cache_bytes(p, gram = TRUE) - 1
  b <- .additive_native_fit(p, z$y, "lasso", "gram", cache_limit = limit)
  expect_identical(b$solver$engine, "residual")
  expect_null(p$solver_cache$G)
  expect_null(p$solver_cache$h)
  expect_equal(a$theta, b$theta, tolerance = 1e-7)
  c <- .additive_native_fit(p, z$y, "lasso", "gram", cache_limit = 0)
  expect_identical(c$solver$engine, "reference")
  expect_length(ls(p$solver_cache, all.names = TRUE), 0L)
  expect_equal(a$theta, c$theta, tolerance = 1e-7)
})
