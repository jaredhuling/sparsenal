# Discrete B-spline null basis for trend-filter rows (null_basis.h,
# detect_difference_stencil + dbspline_null_basis). For D = trendfilter_matrix(p, q)
# and constrained rows S (0-based), null(D[S, ]) has dimension p - |S|.

nb_trend_check <- function(p, q, S, force = "auto") {
  D <- trendfilter_matrix(p, q)
  M <- methods::as(D[S + 1L, , drop = FALSE], "dgCMatrix")
  N <- sparsenal:::.null_basis_check(M, force = force)
  list(D = D, M = M, N = N)
}

test_that("trend null basis: exact, full rank, banded, for q = 2, 3, 4", {
  set.seed(161016L)
  for (q in 2:4) for (p in c(q + 1L, q + 2L, 11L, 60L)) {
    m <- p - q
    knot_sets <- list(integer(0), 0:(m - 1L), c(0L, m - 1L),
                      sort(sample(0:(m - 1L), min(m, 3L))),
                      unique(pmin(m - 1L, sample(0:(m - 1L), 1L) + 0:2)))
    for (K in knot_sets) {
      S <- setdiff(0:(m - 1L), K)
      if (length(S) == 0L) next              # Ic empty is handled by genlasso_reduce
      r <- nb_trend_check(p, q, S)
      N <- as.matrix(r$N)
      expect_equal(ncol(N), p - length(S))
      expect_equal(qr(N)$rank, p - length(S))
      expect_lt(max(abs(as.matrix(r$M %*% N))), 1e-12)
      expect_true(all(N >= 0))                # B-splines, not the SparseQR basis
      expect_lte(sum(N != 0), q * (p + q))    # banded: each row in at most q columns
      expect_equal(sqrt(colSums(N^2)), rep(1, ncol(N)), tolerance = 1e-12)
    }
  }
})

test_that("trend null basis: spans the same space as the SparseQR basis, well conditioned", {
  set.seed(7L)
  p <- 120L; q <- 3L; m <- p - q
  S <- setdiff(0:(m - 1L), sort(sample(0:(m - 1L), 9L)))
  r <- nb_trend_check(p, q, S)
  Nb <- as.matrix(r$N)
  Ng <- as.matrix(sparsenal:::.null_basis_check(r$M, force = "general"))
  expect_equal(ncol(Nb), ncol(Ng))
  # projection of the B-spline columns onto span(Ng) reproduces them
  Pg <- Ng %*% solve(crossprod(Ng), t(Ng))
  expect_lt(max(abs(Pg %*% Nb - Nb)), 1e-10)
  expect_lt(kappa(Nb, exact = TRUE), 10)
})

test_that("trend null basis: scaled, permuted and repeated stencil rows still detected", {
  p <- 30L; q <- 2L
  D <- trendfilter_matrix(p, q)
  S <- c(0:9, 12:20, 25:27)
  M <- D[S + 1L, , drop = FALSE]
  M <- Matrix::Diagonal(x = seq(-3, 4, length.out = nrow(M)) + 0.5) %*% M   # no zero scale
  M <- rbind(M[rev(seq_len(nrow(M))), ], 2 * M[1:3, ])
  M <- methods::as(M, "dgCMatrix")
  N <- as.matrix(sparsenal:::.null_basis_check(M))
  expect_equal(ncol(N), p - length(S))
  expect_lt(max(abs(as.matrix(M %*% N))), 1e-12)
  expect_true(all(N >= 0))
})

test_that("trend null basis: non-stencil rows fall back to the general path", {
  # irregular grid: divided-difference rows are not binomial stencils
  x <- c(0, 1, 3, 4, 7, 8, 10, 13, 14, 15)
  Dirr <- trendfilter_matrix_irregular(x, k = 2)
  M <- methods::as(Dirr[-c(3, 6), , drop = FALSE], "dgCMatrix")
  N <- as.matrix(sparsenal:::.null_basis_check(M))
  expect_equal(ncol(N), length(x) - nrow(M))
  expect_lt(max(abs(as.matrix(M %*% N))), 1e-10)
  # force = "trend" on a non-stencil matrix must not return a wrong basis
  N3 <- as.matrix(sparsenal:::.null_basis_check(M, force = "trend"))
  expect_lt(max(abs(as.matrix(M %*% N3))), 1e-10)
  # mixed orders: rows of order 2 and order 3
  M2 <- methods::as(rbind(trendfilter_matrix(12, 2)[1:4, ], trendfilter_matrix(12, 3)[6:8, ]),
                    "dgCMatrix")
  N2 <- as.matrix(sparsenal:::.null_basis_check(M2))
  expect_equal(ncol(N2), 12L - as.integer(Matrix::rankMatrix(as.matrix(M2))))
  expect_lt(max(abs(as.matrix(M2 %*% N2))), 1e-10)
  # chains stay on the union-find indicator basis
  Mc <- methods::as(fusion_matrix_1d(10)[-4, , drop = FALSE], "dgCMatrix")
  Nc <- as.matrix(sparsenal:::.null_basis_check(Mc))
  expect_setequal(unique(as.vector(Nc)), c(0, 1))
})

test_that("genlasso_reduce on a trend filter gives banded D_I N", {
  set.seed(3L)
  n <- 30L; p <- 80L
  D <- methods::as(trendfilter_matrix(p, 2), "dgCMatrix")
  x <- matrix(rnorm(n * p), n)
  I <- sort(sample(0:(nrow(D) - 1L), 6L))
  red <- sparsenal:::.genlasso_reduce_check(x, D, I)
  Ic <- setdiff(seq_len(nrow(D)), I + 1L)
  expect_lt(max(abs(as.matrix(D[Ic, , drop = FALSE] %*% red$N))), 1e-12)
  expect_equal(ncol(red$N), p - length(Ic))
  expect_lte(max(Matrix::rowSums(red$DIN != 0)), 3L)   # at most q + 1 per row
  expect_equal(red$AN, x %*% as.matrix(red$N), tolerance = 1e-12)
})
