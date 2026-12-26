test_that("difference constructors reject lossy dimension and order coercions", {
  invalid <- list(NA_real_, NaN, Inf, -Inf, NULL, numeric(), c(3, 4),
                  3.5, "3", TRUE, 3 + 0i, matrix(3), .Machine$integer.max + 1)
  for (p in invalid) {
    expect_error(fusion_matrix_1d(p), "p must be")
    expect_error(trendfilter_matrix(p), "p must be")
    expect_error(graph_diff_matrix(matrix(c(1, 2), 1), p), "p must be")
  }
  for (k in c(invalid, list(0, -1)))
    expect_error(trendfilter_matrix(6, k), "k must be")
  expect_error(fusion_matrix_1d(1), "p must be")
  expect_error(trendfilter_matrix(3, 3), "smaller than p")
  expect_error(graph_diff_matrix(matrix(c(1, 1), 1), 0), "p must be")
})

test_that("difference operators reproduce finite differences and polynomial null spaces", {
  beta <- c(3, -2, 8, 1, 0, 4, 5, -1)
  for (k in seq_len(length(beta) - 1L)) {
    D <- trendfilter_matrix(length(beta), k)
    expect_s4_class(D, "sparseMatrix")
    expect_equal(as.numeric(D %*% beta), diff(beta, differences = k))
    for (degree in seq.int(0L, k - 1L))
      expect_equal(as.numeric(D %*% (seq_along(beta)^degree)),
                   rep(0, length(beta) - k))
  }
  expect_equal(trendfilter_matrix(8, 1), fusion_matrix_1d(8))
})

test_that("graph endpoints are validated before Matrix can truncate them", {
  invalid <- list(matrix(c(1.9, 3), 1), matrix(c(1, 2.8), 1),
                  matrix(c(0, 2), 1), matrix(c(-1, 2), 1),
                  matrix(c(1, 4), 1), matrix(c(NA, 2), 1),
                  matrix(c(1, Inf), 1), matrix(c(1, NaN), 1),
                  matrix(c("1", "2"), 1), matrix(c(1+0i, 2), 1),
                  matrix(c(TRUE, FALSE), 1), matrix(numeric(), 0, 2),
                  matrix(1:3, 1), c(1, 2), array(1, c(1, 2, 2)))
  for (edges in invalid)
    expect_error(graph_diff_matrix(edges, 3), "edges must")
  expect_equal(graph_diff_matrix(data.frame(from = c(1, 2), to = c(2, 3)), 3),
               fusion_matrix_1d(3))
})

test_that("weighted graph differences have the declared penalty units", {
  edges <- rbind(c(1, 2), c(2, 3), c(1, 3), c(3, 1))
  weights <- c(2, 0.5, 0, 3)
  beta <- c(1, 4, -2, 9)
  D <- graph_diff_matrix(edges, 4, weights)
  expected <- weights * (beta[edges[, 2]] - beta[edges[, 1]])
  expect_equal(as.numeric(D %*% beta), expected)
  expect_equal(sum(abs(D %*% beta)), sum(weights * abs(
    beta[edges[, 2]] - beta[edges[, 1]])))
  expect_equal(as.numeric(D[, 4]), rep(0, nrow(edges)))
  reverse <- graph_diff_matrix(edges[, 2:1], 4, weights)
  expect_equal(as.matrix(reverse), -as.matrix(D))
  expect_equal(sum(abs(reverse %*% beta)), sum(abs(D %*% beta)))
  expect_equal(graph_diff_matrix(edges, 4, 2), 2 * graph_diff_matrix(edges, 4))
  expect_equal(graph_diff_matrix(edges, 4, rep(1, 4)), graph_diff_matrix(edges, 4))
})

test_that("repeated edges add penalties while loops and zero weights retain zero rows", {
  edges <- rbind(c(1, 2), c(1, 2), c(2, 1), c(2, 2), c(2, 3))
  D <- graph_diff_matrix(edges, 4, c(1, 2, 3, 4, 0))
  expect_equal(dim(D), c(5L, 4L))
  expect_equal(as.numeric(D %*% c(1, 4, 9, 0)), c(3, 6, -9, 0, 0))
  expect_equal(sum(abs(D %*% c(1, 4, 9, 0))), (1 + 2 + 3) * abs(4 - 1))
  expect_equal(Matrix::nnzero(D), 6)
  expect_true(all(D@x != 0))
  zero <- graph_diff_matrix(matrix(c(1, 1), 1), 1, 0)
  expect_equal(dim(zero), c(1L, 1L))
  expect_equal(Matrix::nnzero(zero), 0)
  expect_equal(Matrix::nnzero(graph_diff_matrix(edges, 4, 0)), 0)
})

test_that("graph edge weights reject invalid values and implicit recycling", {
  edges <- rbind(c(1, 2), c(2, 3), c(1, 3))
  invalid <- list(numeric(), c(1, 2), rep(1, 4), NA_real_, NaN, Inf, -Inf,
                  -1, c(1, -1, 1), c(1, NA, 1), "1", TRUE, 1+0i,
                  list(1, 2, 3), matrix(1, 3, 1))
  for (weights in invalid)
    expect_error(graph_diff_matrix(edges, 3, weights), "weights must")
})

test_that("graph construction stays sparse at a useful vertex count", {
  ne <- 100000L
  edges <- cbind(seq_len(ne), seq.int(2L, ne + 1L))
  D <- graph_diff_matrix(edges, ne + 1L, 0.5)
  expect_s4_class(D, "dgCMatrix")
  expect_equal(dim(D), c(ne, ne + 1L))
  expect_equal(Matrix::nnzero(D), 2 * ne)
  expect_lt(as.numeric(object.size(D)), 4e6)
  expect_equal(as.numeric(D %*% seq_len(ne + 1L)), rep(0.5, ne))
})

test_that("weighted graph fits agree with an independently assembled operator", {
  set.seed(241015)
  x <- matrix(rnorm(40 * 4), 40, 4)
  y <- as.numeric(x %*% c(1, 1, -1, -1) + rnorm(40, sd = 0.2))
  edges <- rbind(c(1, 2), c(2, 3), c(3, 4))
  D <- graph_diff_matrix(edges, 4, c(2, 0.5, 3))
  manual <- rbind(c(-2, 2, 0, 0), c(0, -0.5, 0.5, 0), c(0, 0, -3, 3))
  args <- list(x = x, y = y, penalty = "genlasso", gamma = 0,
               lambda = c(2, 0.5), tol = 1e-8, fdev = 0, devmax = 2)
  fit <- do.call(sparsenal, exported_args(c(args, list(D = D))))
  ref <- do.call(sparsenal, exported_args(c(args, list(D = manual))))
  expect_equal(as.matrix(fit$beta), as.matrix(ref$beta), tolerance = 1e-7)
  expect_equal(as.numeric(x %*% fit$beta), as.numeric(x %*% ref$beta), tolerance = 1e-7)
  expect_true(all(is.finite(fit$kkt)))
  expect_lt(max(fit$kkt), 1e-6)
})
