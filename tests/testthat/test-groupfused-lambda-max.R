test_that("rank-deficient group-fused head minimizes the required block gauge", {
  D <- Matrix::Matrix(matrix(c(2, -2, 1, -1), 2, 2, byrow = TRUE),
                      sparse = TRUE)
  b <- c(-1, 1)
  dgroups <- 0:1
  w <- c(1, 1)
  # D' u = (1,-1) means 2*u1 + u2 = 1. The minimum max(|u1|,|u2|)
  # certificate is u=(1/3,1/3), whereas the Moore-Penrose certificate
  # u=(0.4,0.2) has the wrong, larger block gauge.
  expected <- (1 / 3) * 1.005

  got <- sparsenal:::lambda_max_groupfused(NULL, b, D, dgroups, w)
  expect_equal(got, expected, tolerance = 1e-4)

  fit <- sparsenal(
    NULL, b, penalty = "groupfused", D = D, d.groups = dgroups,
    group.weights = w, nlambda = 3, control = list(fdev = 0, devmax = 2)
  )
  expect_true(all(fit$certified))
  expect_equal(fit$lambda[1], expected, tolerance = 1e-4)
  expect_lt(max(abs(fit$beta[, 1])), 1e-8)
})

test_that("full-row-rank group-fused head preserves the direct certificate", {
  set.seed(1601)
  p <- 12
  D <- fusion_matrix_1d(p)
  b <- rnorm(p)
  dgroups <- seq_len(nrow(D)) - 1L
  w <- rep(1, nrow(D))

  N <- sparsenal:::.sparse_null_basis(D)
  coef <- as.numeric(qr.coef(qr(as.matrix(N)), b))
  g <- as.numeric(N %*% coef) - b
  u <- as.numeric(Matrix::solve(D %*% Matrix::t(D), D %*% g))
  expected <- max(abs(u)) * 1.005

  expect_equal(
    sparsenal:::lambda_max_groupfused(NULL, b, D, dgroups, w),
    expected, tolerance = 1e-12
  )
})

test_that("zero group weights leave blocks unpenalized in the default path head", {
  # Weight-zero blocks impose no condition at the head; before this was
  # handled the head search failed ("'from' must be a finite number" for
  # disjoint blocks, "outside the penalized row space" for overlapping ones).
  set.seed(2311012)
  n <- 60; p <- 12
  x <- matrix(rnorm(n * p), n, p); y <- rnorm(n)
  D <- sparsenal:::fusion_matrix_1d(p); dg <- rep(1:4, length.out = nrow(D))
  f <- sparsenal(x, y, penalty = "groupfused", D = D, d.groups = dg,
                 group.weights = c(0, 1, 1, 1), nlambda = 8, control = list(fdev = 0, devmax = 2))
  expect_true(all(f$certified))
  # at the head every positively weighted block of D beta is zero
  Db <- as.numeric(D %*% f$beta[, 1])
  expect_lt(max(abs(Db[dg != 1])), 1e-6)
  expect_error(sparsenal(x, y, penalty = "groupfused", D = D, d.groups = dg,
                         group.weights = rep(0, 4), nlambda = 5), "positive")
})

# The C++ ratio iteration stops at the first solve whose ratio does
# not exceed its lambda; an unconverged solve can end it below lambda_max (BA
# graph, two signals, p = 1e4: 1.7 percent low). The mock stands in for such
# an early stop by returning the capacity lower bound itself.
.t28_graph <- function(p, seed) {
  set.seed(seed)
  # ring plus random chords: a connected graph with cycles (rank-deficient D)
  e <- cbind(seq_len(p), c(seq_len(p)[-1], 1L))
  ch <- cbind(sample.int(p, p), sample.int(p, p)); ch <- ch[ch[, 1] != ch[, 2], , drop = FALSE]
  e <- unique(t(apply(rbind(e, ch), 1, sort)))
  sparsenal::graph_diff_matrix(e, p)
}

test_that("the rank-deficient group-fused head is certified after an early stop", {
  p <- 80
  D <- sparsenal:::.as_dgC_matrix(.t28_graph(p, 2811281L))
  set.seed(2811282L); y <- cumsum(rnorm(p)) + rnorm(p)
  m <- nrow(D); dg0 <- seq_len(m) - 1L; w <- rep(1, m)
  # singleton blocks with unit weights: the head is the graph head of the
  # generalized lasso, exact by max-flow
  g <- y - mean(y)
  gi <- sparsenal:::.graph_incidence(D)
  exact <- sparsenal:::graph_head_lambda_max_cpp(gi$from, gi$to, gi$w, g)
  expect_equal(sparsenal:::lambda_max_groupfused(NULL, y, D, dg0, w),
               1.005 * exact, tolerance = 1e-6)
  testthat::local_mocked_bindings(
    .groupfused_graph_head = function(...) NULL,
    groupfused_lambda_max_ratio_cpp = function(c, D, dgroups, w, lam0, tol) lam0)
  lower <- max(abs(g) / as.numeric(Matrix::t(abs(D)) %*% w[dg0 + 1L]))
  expect_lt(1.005 * lower, exact)                  # the early stop is far below
  got <- sparsenal:::lambda_max_groupfused(NULL, y, D, dg0, w)
  expect_gte(got, exact * (1 - 1e-9))
  expect_lte(got, 1.005 * exact * (1 + 1e-9))
})

test_that("the certified head of a two-signal graph path is fully fused", {
  p <- 60
  D1 <- sparsenal:::.as_dgC_matrix(.t28_graph(p, 2811283L)); m <- nrow(D1)
  D <- methods::as(Matrix::kronecker(Matrix::Diagonal(2), D1), "CsparseMatrix")
  set.seed(2811284L); y1 <- cumsum(rnorm(p)); y <- c(y1, y1 + rnorm(p, sd = 0.3))
  dg <- rep(seq_len(m), 2)
  ref <- sparsenal(NULL, y, penalty = "groupfused", D = D, d.groups = dg, nlambda = 5,
                   control = list(fdev = 0, devmax = 2))
  testthat::local_mocked_bindings(
    groupfused_lambda_max_ratio_cpp = function(c, D, dgroups, w, lam0, tol) lam0)
  f <- sparsenal(NULL, y, penalty = "groupfused", D = D, d.groups = dg, nlambda = 5,
                 control = list(fdev = 0, devmax = 2))
  # the head is at least lambda_max: every block of D beta is zero there
  expect_true(f$certified[1])
  nb <- sqrt(as.numeric(rowsum(as.numeric(D %*% f$beta[, 1])^2, dg)))
  expect_equal(max(nb), 0)
  # and it agrees with the unmocked head to the cushion
  expect_lte(abs(f$lambda[1] / ref$lambda[1] - 1), 5e-3)
})

test_that("without a row-space solver the rank-deficient head is the ratio value", {
  p <- 40
  D <- sparsenal:::.as_dgC_matrix(.t28_graph(p, 2811285L)); m <- nrow(D)
  set.seed(2811286L); y <- cumsum(rnorm(p))
  dg0 <- seq_len(m) - 1L; w <- rep(1, m)
  testthat::local_mocked_bindings(.groupfused_graph_head = function(...) NULL)
  ref <- sparsenal:::lambda_max_groupfused(NULL, y, D, dg0, w)
  testthat::local_mocked_bindings(.genlasso_row_space_solver = function(Ds, N = NULL) NULL)
  expect_equal(sparsenal:::lambda_max_groupfused(NULL, y, D, dg0, w), ref, tolerance = 1e-12)
})
