test_that("incidence components follow the zero edges", {
  D <- fusion_matrix_1d(6)                          # path 1-2-3-4-5-6
  comp <- sparsenal:::.robust_incidence_components(D, rows_Z = c(1, 2, 4))
  expect_identical(comp, c(1L, 1L, 1L, 2L, 2L, 3L))
  expect_identical(sparsenal:::.robust_incidence_components(D, integer(0)), 1:6)
  # An unpenalized intercept column is its own component.
  D0 <- cbind(Matrix::Matrix(0, 5, 1, sparse = TRUE), D)
  expect_identical(sparsenal:::.robust_incidence_components(D0, 1:5), c(1L, 2L, 2L, 2L, 2L, 2L, 2L))
  expect_null(sparsenal:::.robust_incidence_components(diff(diag(6), differences = 2), 1:2))
  expect_null(sparsenal:::.robust_incidence_components(Matrix::Diagonal(6), 1:3))
})

test_that("the graph face polish agrees with the dense polish on a group fused fit", {
  set.seed(20261028)
  n <- 80; p <- 60
  x <- matrix(rnorm(n * p), n, p)
  beta <- rep(c(0, 1.5, 0, -1), each = 15)
  y <- 0.5 + drop(x %*% beta) + rt(n, 3); y[1:8] <- y[1:8] + 15
  D <- fusion_matrix_1d(p); dg <- ceiling(seq_len(p - 1) / 3)
  f <- fit_robust(x, y, penalty = "groupfused", D = D, d.groups = dg, level = 0.1)
  expect_identical(f$status, "validated_numerically")
  ns <- asNamespace("sparsenal")
  spec <- ns$.robust_penalty_spec(x, "groupfused", D, NULL, dg, NULL)
  w <- rep(1, n)
  aug <- ns$.robust_build_augmentation(x, y, spec$D, f$lambda, f$delta, w, TRUE)
  b0 <- c(f$intercept, as.numeric(f$beta)); z0 <- f$audit$penalty_dual
  dense <- ns$.robust_group_polish(aug, y, b0, z0, w, f$lambda, f$delta, spec)
  expect_true(dense$ok)
  # The same face, by the incidence route.
  radius <- f$lambda * as.numeric(spec$group.weights); ng <- length(radius)
  unorm <- ns$.robust_group_norms(as.numeric(aug$DF %*% b0), spec$id, ng)
  zero_g <- radius > 0 & unorm <= 1e-7 * (1 + max(unorm)); free_g <- radius > 0 & !zero_g
  rows_Z <- which(zero_g[spec$id]); rows_N <- which(free_g[spec$id])
  comp <- ns$.robust_incidence_components(aug$DF, rows_Z)
  graph <- ns$.robust_group_polish_graph(aug, y, b0, z0, w, f$lambda, f$delta, spec, comp,
    zero_g, free_g, rows_Z, rows_N, 50L, 4e6)
  expect_true(graph$ok)
  expect_equal(graph$face_dimension, dense$face_dimension)
  expect_equal(graph$beta, dense$beta, tolerance = 1e-8)
  expect_equal(graph$z, dense$z, tolerance = 1e-7)
  au <- ns$.robust_group_audit(aug$X, y, aug$DF, graph$beta, graph$outlier, w, f$lambda,
    f$delta, spec, graph$z, 1e-6, 1000L)
  expect_true(au$valid)
})
