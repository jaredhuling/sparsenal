# The centered dummy variables of a factor have a dense cross-product, but it is
# sparse after adding a matrix of rank one. The solver factors the sparse matrix
# (inst/include/sparse_sym_factor.h). SSNAL_NO_SPARSE_FACTOR = 1 turns this off.

.region_design <- function(m, n, centered = TRUE) {
  k <- m^2 - 1; f <- sample(k + 1, n, TRUE); a <- matrix(seq_len(k + 1), m)
  E <- rbind(cbind(c(a[-m, ]), c(a[-1, ])), cbind(c(a[, -m]), c(a[, -1])))
  x <- outer(f, 1 + seq_len(k), "==") * 1
  y <- (f %% m > m / 2) + rnorm(n)
  list(x = if (centered) sweep(x, 2, colMeans(x)) else x, y = y - mean(y),
       D = graph_diff_matrix(E, k + 1)[, -1], empty = sum(tabulate(f, k + 1) == 0), reference = sum(f == 1))
}
.no_sparse <- function(code) withr::with_envvar(c(SSNAL_NO_SPARSE_FACTOR = "1"), code)

test_that("the sparse factorization gives the same solutions", {
  skip_on_cran()
  set.seed(81601)
  for (centered in c(TRUE, FALSE)) {
    d <- .region_design(14, 900, centered)
    for (pen in c("groupfused", "groupfusedmcp")) {
      fit <- function(...) sparsenal(d$x, d$y, penalty = pen, D = d$D, d.groups = seq_len(nrow(d$D)), ...)
      f <- fit(nlambda = 20, lambda.min.ratio = 0.01)
      ref <- .no_sparse(fit(lambda = f$lambda))
      expect_true(all(f$certified) && all(ref$certified))
      expect_equal(f$objective, ref$objective, tolerance = 1e-8)
      expect_equal(as.matrix(f$beta), as.matrix(ref$beta), tolerance = 1e-5)
    }
  }
})

test_that("a reference level without observations is no obstacle", {
  set.seed(81602)
  repeat { d <- .region_design(14, 260); if (d$reference == 0) break }
  expect_gt(d$empty, 20)
  for (pen in c("groupfused", "groupfusedmcp")) {
    f <- sparsenal(d$x, d$y, penalty = pen, D = d$D, d.groups = seq_len(nrow(d$D)), nlambda = 20, lambda.min.ratio = 0.02)
    expect_true(all(f$certified))
    # The MCP may have several stationary points, so only the lasso is compared.
    if (pen == "groupfused") {
      expect_true(all(f$solver_route == "groupfused-face"))
      ref <- .no_sparse(sparsenal(d$x, d$y, penalty = pen, D = d$D, d.groups = seq_len(nrow(d$D)), lambda = f$lambda))
      expect_equal(f$objective, ref$objective, tolerance = 1e-7)
    }
  }
})

test_that("the gap from the solver agrees with the separate certificate", {
  set.seed(81603)
  d <- .region_design(10, 400)
  w <- runif(nrow(d$D), 0.5, 1); id <- seq_len(nrow(d$D))
  f <- sparsenal(d$x, d$y, penalty = "groupfusedmcp", D = d$D, d.groups = id, group.weights = w, nlambda = 15, lambda.min.ratio = 0.02)
  expect_true(all(f$local_gap <= 1e-7))
  c0 <- sum(d$x^2) / ncol(d$x)
  D <- methods::as(d$D, "CsparseMatrix")
  own <- .groupfused_mcp_gauss(d$x, d$y, D, id - 1L, 3, f$lambda, w, c0, 1e-6, c(-1, -1, 0, 2, 0))
  separate <- .ncg_certify("gauss", .ncg_par("mcp", D, id, w, gamma = 3, c = c0), d$x, d$y, f$lambda, own$beta, own$kkt, own$dual, 1e-6)
  expect_lt(max(abs(own$gap - separate$local_gap)), 1e-9)
})
