test_that("free forests and redundant graph rows agree with Laplacian solves", {
  skip_if_not_installed("withr")
  set.seed(9162)
  p <- 60L
  # Two trees and an isolated vertex. Reverse some rows and vary edge weights.
  edges <- rbind(cbind(2:30, (2:30) %/% 2L),
                 cbind(31:58, 32:59))
  i <- seq(1, nrow(edges), by = 3)
  edges[i, ] <- edges[i, 2:1]
  edges <- edges[sample(nrow(edges)), ]
  tree <- graph_diff_matrix(edges, p, runif(nrow(edges), .5, 2))
  extra <- graph_diff_matrix(rbind(c(2, 3), edges[1, ], c(1, 5)), p, c(1, 2, 0))
  off <- runif(p, -.2, .2)
  w <- sample(1:3, p, TRUE)
  y <- rpois(p, exp(1 + off))
  fit <- function(D, method, gamma = 0) {
    withr::with_envvar(c(SSNAL_GRAPH_PCG = method, SSNAL_GRAPH_NEWTON = "1"),
      sparsenal(NULL, y, D = D, family = if (gamma) gaussian() else poisson(),
                gamma = gamma, penalty = "genlasso", weights = w,
                offset = if (!gamma) off, lambda = c(12, 5, 2), tol = 1e-7))
  }
  for (D in list(tree, rbind(tree, extra))) {
    for (gamma in c(0, .25)) {
      auto <- fit(D, NA_character_, gamma)
      reference <- fit(D, "0", gamma)
      expect_true(all(auto$certified & reference$certified))
      expect_equal(auto$lambda, reference$lambda)
      expect_lt(max(abs(auto$objective - reference$objective)), 1e-6)
      expect_lt(max(abs(as.matrix(auto$beta - reference$beta))), 1e-5)
      expect_equal(auto$a0, reference$a0, tolerance = 1e-6)
    }
  }
})

test_that("a missing Gram diagonal and changing free sets give the dense fit", {
  set.seed(9714)
  p <- 30L
  n <- 3L * p
  x <- Matrix::sparseMatrix(i = 1:n, j = rep(1:p, 3), x = runif(n, .5, 2))
  x <- x + Matrix::rsparsematrix(n, p, .02)
  x[, 8] <- 0
  x <- Matrix::drop0(x)
  y <- rnorm(n)
  D <- fusion_matrix_1d(p)
  fit <- function(a) sparsenal(a, y, penalty = "genlasso", D = D,
    gamma = .25, lambda = c(6, 3, 1.5, .75), tol = 1e-7, control = list(sieve = FALSE))
  sparse <- fit(x)
  dense <- fit(as.matrix(x))
  expect_true(all(sparse$certified & dense$certified))
  expect_equal(sparse$objective, dense$objective, tolerance = 1e-7)
  expect_lt(max(abs(as.matrix(x %*% (sparse$beta - dense$beta)))), 1e-5)
})

test_that("robust workspaces refresh weights, membership and operator entries", {
  set.seed(693)
  A <- Matrix::rsparsematrix(18, 24, .07)
  b <- rnorm(nrow(A))
  create <- function() sparsenal:::.robust_workspace_create(A, b)
  cached <- create()
  solve_one <- function(ws, D, id, weights) {
    sparsenal:::.robust_workspace_solve(ws, sparsenal:::.as_dgC_matrix(D),
      as.integer(id), weights, tol = 1e-8, max_outer = 100L, max_inner = 100L,
      diagonal_bound = TRUE, strict_inner = FALSE)
  }
  D <- Matrix::Diagonal(24)
  id <- rep(0:7, each = 3)
  w <- runif(8, .1, .4)
  for (i in 1:4) {
    if (i == 2) w <- rev(w)
    if (i == 3) id <- sample(id)
    if (i == 4) D <- Matrix::Diagonal(24, x = runif(24, .5, 2))
    warm <- solve_one(cached, D, id, w)
    cold <- solve_one(create(), D, id, w)
    expect_length(warm$beta, 24)
    expect_equal(warm$beta, cold$beta, tolerance = 1e-10)
    expect_equal(warm$kkt, cold$kkt, tolerance = 1e-10)
  }
})

test_that("generalized lasso starts inside each restricted link domain", {
  set.seed(238)
  p <- 8L
  n <- 120L
  x <- matrix(rnorm(p * n), n, p)
  off <- runif(n, -.025, .025)
  w <- sample(1:3, n, TRUE)
  D <- graph_diff_matrix(cbind(2:p, (2:p) %/% 2L), p, runif(p - 1, .7, 1.3))
  s <- as.vector(x %*% rep(c(.07, -.04, 0, .03), each = 2)) + off
  positive <- 2 + .6 * s + runif(n, -.5, .5)
  binary <- rbinom(n, 1, plogis(s - 1))
  counts <- rpois(n, exp(.9 + s))
  families <- list(gaussian("inverse"), binomial("log"), poisson("identity"),
    poisson("sqrt"), Gamma("inverse"), Gamma("identity"),
    inverse.gaussian("1/mu^2"), inverse.gaussian("inverse"))
  if (requireNamespace("statmod", quietly = TRUE))
    families <- c(families, list(statmod::tweedie(var.power = 2.5, link.power = -1)))
  for (family in families) {
    y <- switch(family$family, binomial = binary, poisson = counts, positive)
    fit <- sparsenal(x, y, family = family, penalty = "genlasso", D = D,
      weights = w, offset = off, lambda = c(12, 6), tol = 1e-6)
    label <- paste(family$family, family$link)
    expect_true(all(fit$certified), info = label)
    expect_true(all(is.finite(fit$objective)), info = label)
    for (j in seq_along(fit$lambda)) {
      b <- as.numeric(fit$beta[, j])
      eta <- as.vector(x %*% b) + off + fit$a0[j]
      mu <- family$linkinv(eta)
      expect_true(all(mu > 0) && (family$family != "binomial" || all(mu < 1)),
                  info = label)
      obj <- sum(family$dev.resids(y, mu, w)) / 2 + fit$lambda[j] * sum(abs(D %*% b))
      expect_equal(obj, fit$objective[j], tolerance = 1e-6, info = label)
    }
  }
})

test_that("the denoising start includes the constant in the uncentered signal", {
  n <- 24L
  y <- rep(c(1.2, 1.6, 1.5, 1.8), 6)
  D <- fusion_matrix_1d(n)
  off <- seq(-.05, .05, length.out = n)
  fit <- function(a) sparsenal(a, y, family = Gamma("inverse"), D = D,
    penalty = "genlasso", offset = off, lambda = c(2, 1), tol = 1e-7)
  native <- fit(NULL)
  dense <- fit(diag(n))
  expect_true(all(native$certified & dense$certified))
  expect_lt(max(abs(colSums(as.matrix(native$beta)))), 1e-10)
  expect_equal(native$objective, dense$objective, tolerance = 1e-7)
})
