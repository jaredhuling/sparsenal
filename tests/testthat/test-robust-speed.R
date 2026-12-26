.robust_speed_native_pair <- function(x, y, D, id, group.weights, lambda,
                                     delta, weights = rep(1, length(y)),
                                     intercept = TRUE) {
  # The upper-bound damping can change Newton directions and iterates; these
  # regressions check the original Huber objective/audit, not iterate equality.
  labels <- factor(id)
  id <- as.integer(labels)
  if (!is.null(names(group.weights))) group.weights <- group.weights[levels(labels)]
  spec <- list(id = id, group.weights = group.weights)
  aug <- sparsenal:::.robust_build_augmentation(
    x, y, D, lambda, delta, weights, intercept)
  ng <- length(group.weights)
  if (lambda == 0) {
    gid <- seq_len(aug$n); qw <- rep(1, aug$n)
  } else {
    gid <- c(id, ng + seq_len(aug$n))
    qw <- c(group.weights, rep(1, aug$n))
  }
  solve <- function(diagonal_bound) {
    native <- sparsenal:::.robust_group_native(
      aug$A, aug$b, aug$E, gid, qw, 1, 1e-8, 500L, 100L,
      diagonal_bound = diagonal_bound)
    theta <- as.numeric(native$beta[, 1])
    beta <- theta[seq_len(aug$p)]
    outlier <- numeric(length(y))
    outlier[aug$keep] <- theta[aug$p + seq_len(aug$n)] * sparsenal:::.robust_outlier_scale(aug)
    z <- if (lambda == 0) numeric(nrow(D)) else
      lambda * as.numeric(native$dual[seq_len(nrow(D)), 1])
    audit <- sparsenal:::.robust_group_audit(
      aug$X, y, aug$DF, beta, outlier, as.numeric(weights), lambda, delta,
      spec, z, 3e-5, 1000L)
    list(native = native, audit = audit)
  }
  list(exact = solve(FALSE), bound = solve(TRUE))
}

test_that("Huber sparse damping bound retains audited group fits across designs", {
  skip_if_not_installed("Matrix")
  set.seed(20261024)
  x <- matrix(rnorm(180), 60, 3)
  x[, 1] <- 7 * x[, 1]
  y <- 0.3 + as.numeric(x %*% c(0.4, -0.6, 0.2)) + rnorm(60, sd = 0.2)
  y[c(2, 49)] <- y[c(2, 49)] + c(4, -5)
  w <- rep(c(0.25, 1, 2, 0), length.out = length(y))
  groups <- c("a", "b", "b")

  for (xx in list(x, Matrix::Matrix(x, sparse = TRUE))) {
    pair <- .robust_speed_native_pair(xx, y, diag(3), groups, c(a = 0.8, b = 1.1),
      lambda = 0.22, delta = 0.65, weights = w)
    expect_true(pair$exact$audit$valid)
    expect_true(pair$bound$audit$valid)
    expect_equal(pair$bound$audit$objective, pair$exact$audit$objective,
      tolerance = 3e-5)
    expect_true(is.finite(pair$bound$native$kkt[1]))
  }
})

test_that("Huber damping bound handles rank-deficient wide grouped fusion", {
  skip_if_not_installed("Matrix")
  set.seed(20261025)
  x <- matrix(rnorm(30), 5, 6)
  x[, 2] <- x[, 1]  # wide and rank-deficient design
  y <- 0.5 + as.numeric(x %*% c(0.4, -0.2, 0.1, 0.3, -0.1, 0.2)) +
    rnorm(5, sd = 0.15)
  y[1] <- y[1] + 3
  D <- rbind(c(1, -1, 0, 0, 0, 0), c(0, 1, -1, 0, 0, 0),
    c(1, -1, 0, 0, 0, 0), c(0, 0, 0, 1, -1, 0),
    c(0, 0, 0, 1, -1, 0))
  dgroups <- c("free", "pen", "free", "pen", "pen")
  gw <- c(free = 0, pen = 0.9)
  weights <- c(1, 0.4, 2, 1.3, 0)

  # This small augmented design has a dense Gram fallback; the bound option
  # must remain inert there and preserve the audited result.
  pair <- .robust_speed_native_pair(Matrix::Matrix(x, sparse = TRUE), y,
    Matrix::Matrix(1e2 * D, sparse = TRUE), dgroups, gw, lambda = 0.18,
    delta = 0.7, weights = weights, intercept = FALSE)
  expect_true(pair$exact$audit$valid)
  expect_true(pair$bound$audit$valid)
  expect_equal(pair$bound$audit$objective, pair$exact$audit$objective,
    tolerance = 3e-5)
  expect_true(all(pair$bound$native$iter >= 0))
})

test_that("zero-penalty Huber augmentation remains audited with bound damping", {
  set.seed(20261026)
  x <- matrix(rnorm(180), 60, 3)
  y <- 0.2 + as.numeric(x %*% c(0.3, -0.5, 0.7)) + rnorm(60, sd = 0.2)
  y[3] <- y[3] - 4
  pair <- .robust_speed_native_pair(x, y, diag(3), rep("all", 3),
    c(all = 1), lambda = 0, delta = 0.6)
  expect_true(pair$exact$audit$valid)
  expect_true(pair$bound$audit$valid)
  expect_equal(pair$bound$audit$objective, pair$exact$audit$objective,
    tolerance = 3e-5)
  expect_equal(pair$bound$audit$penalty_dual, rep(0, 3), tolerance = 1e-12)
})

test_that("Gaussian grouped native calls keep exact damping as the default", {
  expect_identical(formals(sparsenal:::.robust_group_native)$diagonal_bound,
    FALSE)
})

test_that("original Huber audit governs stabilization fallback on a scaled design", {
  set.seed(824632)
  x <- matrix(rnorm(200 * 10), 200, 10); x[, 1] <- 100 * x[, 1]
  y <- 1 + x[, 1] / 100 - .5 * x[, 2] + rnorm(200, sd = .3)
  y[1:8] <- y[1:8] + rep(c(-6, 6), 4)
  f <- fit_robust(x, y, penalty = "group", groups = rep(1:5, each = 2),
    group.weights = c(0, 1, 2, .5, 1), lambda = .3, delta = .8,
    weights = rep(c(0, .01, 1, 10), 50))
  expect_identical(f$status, "validated_numerically")
  expect_lte(f$audit$kkt, 1e-6)
  expect_lte(sum(f$solver_attempts$outer_iterations), f$configuration$max_outer)
  expect_lte(nrow(f$solver_attempts), 3L)
  if (isTRUE(f$configuration$stabilization_fallback))
    expect_identical(tail(f$solver_attempts$stabilization, 1), "exact_diagonal")
})
