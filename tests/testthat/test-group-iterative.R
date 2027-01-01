# The group lasso can solve the same Newton equations by applying their
# matrix to vectors or by factoring a system in rows or columns.
test_that("large group Newton steps agree with factorization on the same path", {
  set.seed(9174306)
  n <- 240L
  id <- rep(seq_len(72), each = 5)
  x <- matrix(rnorm(n * length(id)), n)
  for (j in 2:ncol(x)) x[, j] <- 0.8 * x[, j - 1] + 0.6 * x[, j]
  x[, 1] <- 0                              # zero norm in an active group
  x[, 5] <- x[, 4]                         # a singular group
  x[, 11:15] <- x[, 1:5] + 0.03 * x[, 11:15]
  perm <- sample.int(ncol(x))
  w <- runif(n, 0.25, 1.75)
  off <- rnorm(n, sd = 0.1)
  eta <- off + x[, 2] - x[, 21]
  yy <- list(gaussian = eta + rnorm(n), binomial = rbinom(n, 1, plogis(eta)),
             poisson = rpois(n, exp(0.4 * eta)), Gamma = rgamma(n, 3, 3 / exp(0.4 * eta)))
  run <- function(kind, alpha, lambda = NULL) {
    sparsenal(x[, perm], yy[[kind]], weights = w, offset = off, groups = id[perm],
              family = if (kind == "Gamma") Gamma("log") else kind,
              penalty = "sgl", alpha = alpha, lambda = lambda, nlambda = 10,
              lambda.min.ratio = 0.025)
  }
  for (kind in names(yy)) {
    alpha <- if (kind == "poisson") 0.2 else 0
    fit <- withr::with_envvar(c(SPARSENAL_GROUP_PCG = "1"), run(kind, alpha))
    ref <- withr::with_envvar(c(SPARSENAL_GROUP_PCG = "0"),
                             run(kind, alpha, fit$lambda))
    expect_true(any(fit$diagnostics$solver_route == "active-set-newton"), label = kind)
    expect_true(all(fit$certified) && all(ref$certified), label = kind)
    expect_equal(fit$lambda, ref$lambda, tolerance = 1e-12)
    expect_equal(fit$diagnostics$objective, ref$diagnostics$objective, tolerance = 1e-7)
    expect_equal(as.matrix(x[, perm] %*% as.matrix(fit$beta)),
                 as.matrix(x[, perm] %*% as.matrix(ref$beta)), tolerance = 1e-5)
  }
})

test_that("a partial scan gives the Gaussian gap of the full design", {
  set.seed(18934915)
  n <- 180L
  id <- rep(seq_len(130), each = 5)
  x <- matrix(rnorm(n * length(id)), n)
  y <- x[, 2] - 0.5 * x[, 4] + rnorm(n)
  w <- runif(n, 0.3, 2)
  off <- rnorm(n, sd = 0.2)
  for (alpha in c(0, 0.35)) {
    fit <- function() sparsenal(x, y, penalty = "sgl", groups = id, alpha = alpha,
                                weights = w, offset = off, nlambda = 16,
                                lambda.min.ratio = 0.04)
    a <- withr::with_envvar(c(SSNAL_ENGINE_GAP = "1"), fit())
    b <- withr::with_envvar(c(SSNAL_ENGINE_GAP = "0"), fit())
    expect_true(all(a$certified) && all(b$certified))
    expect_lt(max(abs(a$gap - b$gap)), 1e-8)
    expect_equal(a$diagnostics$objective, b$diagnostics$objective, tolerance = 1e-8)
  }
})

test_that("the Gaussian Newton solver supplies the gap at a cold start", {
  set.seed(80716146)
  n <- 220L
  id <- rep(0:75, each = 5)
  a <- scale(matrix(sample(-2:2, n * length(id), replace = TRUE), n),
             scale = FALSE) / sqrt(n)
  y <- as.numeric(scale(rnorm(n), scale = FALSE)) / sqrt(n)
  w <- seq(1.5, 3, length.out = 76)
  lambda <- 0.003
  f <- withr::with_envvar(c(SSNAL_GLM_GROUP_NEWTON = "1", SSNAL_ENGINE_GAP = "1"),
    sparsenal:::group_newton_path_cpp(a, y, rep(n, n), numeric(n), 0L,
      lambda, id, w, 0, 0, 1e-6, intercept = FALSE))
  expect_length(f$engine_gap, 1L)
  b <- f$beta[, 1]
  r <- drop(a %*% b) - y
  norms <- function(v) sqrt(drop(rowsum(v^2, id)))
  primal <- sum(r^2) / 2 + lambda * sum(w * norms(b))
  theta <- 1 / max(1, norms(drop(crossprod(a, r))) / (lambda * w))
  dual <- -theta * sum(y * r) - theta^2 * sum(r^2) / 2
  # Compare on the scale of a relative gap, which can be near zero.
  expect_lt(abs(f$engine_gap - (primal - dual) / primal), 1e-10)
  expect_equal(unname(f$engine_rss), n * sum(r^2), tolerance = 1e-8)
})

test_that("block descent can continue a Gaussian group path with interleaved columns", {
  set.seed(37014291)
  n <- 2100L
  id <- rep(seq_len(100), each = 5L)
  x <- matrix(rnorm(n * length(id)), n)
  x[, 6:10] <- 0.98 * x[, 1:5] + 0.2 * x[, 6:10]
  w <- runif(n, 0.1, 2)
  w[seq_len(50)] <- 0
  off <- rnorm(n, sd = 0.2)
  y <- off + x[, 1] - x[, 18] + rnorm(n)
  perm <- sample.int(ncol(x))
  lambda <- exp(seq(log(0.6), log(0.0005), length.out = 32))
  run <- function(grid, switch) {
    withr::with_envvar(c(SPARSENAL_GROUP_GRAM = switch, SSNAL_SGL_BCD = "1",
                         SSNAL_GLM_GROUP_NEWTON = "1"),
      sparsenal(x[, perm], y, groups = id[perm], weights = w, offset = off,
                penalty = "group", lambda = grid))
  }
  a <- run(lambda, "1")
  b <- run(lambda, "0")
  expect_true(all(a$certified) && all(b$certified))
  expect_equal(a$lambda, lambda, tolerance = 1e-12)
  expect_equal(nrow(a$diagnostics), length(lambda))
  expect_true(all(c("active-set-newton", "block-cd") %in% a$diagnostics$solver_route))
  expect_false(any(b$diagnostics$solver_route == "block-cd"))
  expect_lt(max(abs(a$diagnostics$objective - b$diagnostics$objective)), 1e-7)
  pred <- function(f) sweep(x[, perm] %*% as.matrix(f$beta), 2, f$a0, "+")
  expect_lt(max(sqrt(colMeans((pred(a) - pred(b))^2))), 1e-5)

  # If the first large active set occurs at the last point, forming
  # the full cross product cannot save work at any later point.
  late <- run(c(seq(3, 1, length.out = 31), 0.01), "1")
  expect_true(all(late$certified))
  expect_true(all(late$diagnostics$solver_route == "active-set-newton"))

  # A different allocation of the same effect can change group selection.
  x[, 6:10] <- -x[, 1:5] + 1e-5 * x[, 6:10]
  same <- run(lambda, "1")
  keep <- run(lambda, "0")
  expect_true(all(same$certified))
  expect_true(all(same$diagnostics$solver_route == "active-set-newton"))
  expect_equal(as.matrix(same$beta), as.matrix(keep$beta), tolerance = 1e-8)
})

test_that("related groups retain distinct penalties and predictions under reordering", {
  skip_if_not_installed("withr")
  set.seed(6103982)
  n <- 260L
  id <- rep(seq_len(80), each = 5)
  p <- length(id)
  x <- matrix(rnorm(n * p), n)
  even <- which(id %% 2L == 0)
  x[, even] <- -x[, even - 5L] + 0.12 * x[, even]
  x[, 7] <- 0
  x[, 52] <- x[, 51]
  perm <- sample.int(p)
  w <- runif(n, 0.25, 1.5)
  off <- rnorm(n, sd = 0.1)
  eta <- 0.4 * x[, 12] - 0.5 * x[, 23] + off
  ys <- list(gaussian = eta + rnorm(n), binomial = rbinom(n, 1, plogis(eta)))
  gw <- runif(max(id), 0.85, 1.15)
  run <- function(fam, pairs, idx, lam = NULL) {
    withr::with_envvar(c(SPARSENAL_GROUP_PAIR = pairs, SPARSENAL_GROUP_PCG = "1"),
      sparsenal(x[, idx], ys[[fam]], groups = id[idx], weights = w, offset = off,
                penalty = "group", family = fam, group.weights = gw, lambda = lam,
                nlambda = 12L, lambda.min.ratio = 0.018))
  }
  for (fam in names(ys)) {
    ref <- run(fam, "0", seq_len(p))
    fast <- run(fam, "1", perm, ref$lambda)
    expect_true(all(fast$certified) && all(ref$certified))
    expect_equal(fast$lambda, ref$lambda, tolerance = 1e-12)
    expect_lt(max(abs(fast$objective - ref$objective)), 1e-7)
    pred <- function(fit, idx) sweep(x[, idx] %*% as.matrix(fit$beta), 2L, fit$a0, "+")
    expect_lt(max(sqrt(colMeans((pred(fast, perm) - pred(ref, seq_len(p)))^2))), 1e-5)
  }
})
