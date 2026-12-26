.robust_support_case <- function(penalty, n, p, seed = 20261104) {
  set.seed(seed)
  x <- matrix(rnorm(n * p), n, p)
  b <- rep(c(0, 1.5, 1.5, 0, -1), each = 4, length.out = min(p, 20))
  b <- c(b, numeric(p - length(b)))
  y <- 0.5 + as.numeric(x %*% b) + rt(n, 3)
  bad <- sample(n, n %/% 10); y[bad] <- y[bad] + 12
  args <- list(x = x, y = y, penalty = penalty, lambda = 0.15 * n, delta = 1.2)
  if (penalty %in% c("genlasso", "groupfused")) args$D <- fusion_matrix_1d(p)
  if (penalty == "groupfused") args$d.groups <- ceiling(seq_len(p - 1) / 4)
  if (penalty == "group") args$groups <- ceiling(seq_len(p) / 4)
  args
}

.robust_group_norm_vector <- function(fit, args) {
  p <- ncol(args$x)
  u <- if (args$penalty %in% c("lasso", "group")) fit$beta else
    as.numeric(args$D %*% fit$beta)
  id <- switch(args$penalty, group = args$groups,
    groupfused = args$d.groups, seq_along(u))
  sqrt(as.numeric(rowsum(u^2, id)))
}

test_that("validated Huber fits return exact zeros and exact outliers", {
  for (shape in list(c(400, 20), c(60, 150))) for (penalty in
      c("lasso", "genlasso", "group", "groupfused")) {
    args <- .robust_support_case(penalty, shape[1], shape[2])
    fit <- do.call(fit_robust, args)
    expect_identical(fit$status, "validated_numerically")
    expect_lte(fit$audit$kkt, 1e-6)
    expect_true(isTRUE(fit$configuration$exact_support$accepted))
    norms <- .robust_group_norm_vector(fit, args)
    # No group of D beta is left between exact zero and the 1e-7 threshold.
    small <- norms <= 1e-7 * (1 + max(norms))
    # Selection rows (lasso, group) and first differences (genlasso,
    # groupfused) are made exactly zero.
    expect_true(all(norms[small] == 0))
    expect_gt(sum(small), 0)
    r <- args$y - fit$intercept - as.numeric(args$x %*% fit$beta)
    # The outliers are the soft threshold of the fit's own residuals.
    expect_identical(fit$outlier, sign(fit$residual) * pmax(abs(fit$residual) - fit$delta, 0))
    expect_equal(fit$residual, r, tolerance = 1e-12)
    expect_true(all(fit$outlier[abs(r) < fit$delta * (1 - 1e-9)] == 0))
  }
})

test_that("face snapping equalizes difference blocks and zeroes selected blocks", {
  D <- Matrix::sparseMatrix(i = c(1, 1, 2, 2, 3, 4, 4), j = c(1, 2, 2, 3, 5, 6, 7),
    x = c(1, -1, 2, -2, 1, 1, 2), dims = c(4, 7))
  beta <- c(1, 1 + 1e-16, 1 - 2e-16, 4, 1e-17, 3, 3)
  out <- sparsenal:::.robust_snap_face(D, beta)
  expect_identical(out[1], out[2]); expect_identical(out[2], out[3])
  expect_equal(out[1:3], beta[1:3], tolerance = 1e-15)
  expect_identical(out[4], 4); expect_identical(out[5], 0)
  # A row with two entries that is not a difference is left alone.
  expect_identical(out[6:7], c(3, 3))
  expect_true(all(as.numeric(D[1:3, ] %*% out) == 0))
  D2 <- Matrix::sparseMatrix(i = c(1, 1, 2), j = c(1, 2, 2), x = c(1, -1, 1), dims = c(2, 3))
  expect_identical(sparsenal:::.robust_snap_face(D2, c(1e-17, -1e-17, 5)), c(0, 0, 5))
})

test_that("a cleaned point that fails the audit leaves the solver's fit unchanged", {
  withr::local_envvar(SSNAL_ROBUST_REDUCED = "0")  # the routes behind the reduced one
  # The direct and separable routes clean their points before the audit; the augmented route
  # leaves dust, so it supplies the raw fit here.
  withr::local_options(list(sparsenal.robust_direct = FALSE, sparsenal.robust_separable = FALSE))
  args <- .robust_support_case("lasso", 400, 20)
  raw <- testthat::with_mocked_bindings(do.call(fit_robust, args),
    .robust_exact_support = function(fit, ...) fit, .package = "sparsenal")
  expect_identical(raw$status, "validated_numerically")
  expect_true(any(raw$beta != 0 & abs(raw$beta) <= 1e-8))
  spec <- list(id = seq_len(ncol(args$x)), group.weights = rep(1, ncol(args$x)))
  kept <- testthat::with_mocked_bindings(
    sparsenal:::.robust_exact_support(raw, args$x, args$y, diag(ncol(args$x)),
      args$lambda, args$delta, rep(1, nrow(args$x)), TRUE, spec, 1e-6, 1000L),
    .robust_group_audit = function(...) list(valid = FALSE, objective = 0,
      audit_seconds = 0), .package = "sparsenal")
  expect_false(kept$configuration$exact_support$accepted)
  expect_identical(kept$beta, raw$beta)
  expect_identical(kept$outlier, raw$outlier)
  expect_identical(kept$status, raw$status)
  cleaned <- sparsenal:::.robust_exact_support(raw, args$x, args$y,
    diag(ncol(args$x)), args$lambda, args$delta, rep(1, nrow(args$x)), TRUE, spec,
    1e-6, 1000L)
  expect_true(cleaned$configuration$exact_support$accepted)
  expect_false(any(cleaned$beta != 0 & abs(cleaned$beta) <= 1e-8))
  expect_lte(cleaned$audit$objective, raw$audit$objective * (1 + 1e-12))
})
