test_that("component fits recover the Gaussian solution and bounded dual on a cycle", {
  skip_if_not_installed("withr")
  p <- 120L
  set.seed(7902)
  X <- matrix(rnorm(3L*p*p), 3L*p)
  D <- fusion_matrix_1d(p)
  # Two jumps of opposite sign. The initial all-equal fit cannot satisfy
  # the bounds on a cut separating the middle third from the other rows.
  D <- rbind(D, -D[40, , drop = FALSE], 1.5*D[80, , drop = FALSE],
             graph_diff_matrix(matrix(c(1, p), 1), p))
  D <- sparsenal:::.as_dgC_matrix(D)
  b <- rep(c(0, .4, 0), each = 40L)
  y <- drop(X %*% b)
  fit <- function(disable) withr::with_envvar(
    c(SSNAL_NO_GAUSSIAN_FACE = disable, SSNAL_GRAPH_NEWTON = NA_character_),
    sparsenal:::ssnal_genlasso_path_cpp(X, y, D, c(2000, 40, 20), 0, 1,
      1e-7, 200L, 100L, return_dual = TRUE))
  a <- fit(NA_character_)
  ref <- fit("1")
  expect_true(all(a$kkt <= 1e-7))
  expect_true(all(grepl("genlasso-predictor", a$diagnostics$solver_route)))
  expect_equal(a$lambda, ref$lambda)
  expect_lt(max(abs(X %*% (a$beta - ref$beta))), 1e-5)
  for (j in seq_along(a$lambda)) {
    z <- a$dual_z2[, j]
    db <- as.numeric(D %*% a$beta[, j])
    r <- y - drop(X %*% a$beta[, j])
    expect_lte(max(abs(z)), a$lambda[j]*(1+1e-12))
    expect_lt(max(abs(drop(crossprod(X, r)) - as.numeric(Matrix::crossprod(D, z)))), 1e-6)
    expect_lt(abs(sum(z*db) - a$lambda[j]*sum(abs(db))), 1e-6)
  }
})

test_that("changed and pinned components retain the original GLM objective", {
  skip_if_not_installed("withr")
  p <- 120L
  n <- 4L*p
  set.seed(4052)
  X <- matrix(rnorm(n*p), n)
  X[, 3] <- X[, 4]
  off <- runif(n, -.3, .3)
  w <- sample(0:3, n, TRUE)
  y <- rpois(n, exp(off + .35*as.numeric(scale(rowSums(X[, 31:60])))))
  D <- Matrix::Diagonal(p-1L, rep(c(-1, .5, 2), length.out = p-1L)) %*% fusion_matrix_1d(p)
  fit <- function(disable) withr::with_envvar(
    c(SSNAL_NO_DENSE_FACE = disable, SSNAL_GRAPH_NEWTON = NA_character_),
    sparsenal(X, y, family = "poisson", weights = w, offset = off, D = D,
      penalty = "genlasso", gamma = .2, lambda = c(500, 180, 85, 32, 5),
      tol = 1e-6, control = list(sieve = FALSE)))
  a <- fit(NA_character_)
  ref <- fit("1")
  expect_true(all(a$certified & ref$certified))
  expect_equal(a$lambda, ref$lambda)
  expect_true(any(grepl("genlasso-predictor", a$diagnostics$solver_route)))
  # Every working regression is solved on component sums.
  expect_false(any(grepl("genlasso-z", a$diagnostics$solver_route)))
  expect_equal(a$objective, ref$objective, tolerance = 1e-6)
  expect_lt(max(abs(predict(a, X, newoffset = off, type = "link") -
                    predict(ref, X, newoffset = off, type = "link"))), 1e-5)
})
