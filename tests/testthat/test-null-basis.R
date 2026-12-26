test_that("null basis: chain D fused blocks", {
  p <- 8
  D <- Matrix::bandSparse(p - 1, p, k = c(0, 1), diag = list(rep(-1, p-1), rep(1, p-1)))
  Ic <- setdiff(seq_len(p - 1), c(3, 6))
  N <- sparsenal:::.null_basis_check(methods::as(D[Ic, , drop = FALSE], "dgCMatrix"))
  expect_equal(as.numeric(Matrix::norm(D[Ic, , drop=FALSE] %*% N, "I")), 0, tolerance = 1e-10)
  expect_equal(ncol(N), 3L)
})
test_that("null basis: general (random) D matches DN=0 and nullity", {
  set.seed(1); m <- 12; p <- 10
  D <- methods::as(Matrix::rsparsematrix(m, p, density = 0.4), "dgCMatrix")
  r <- as.integer(Matrix::rankMatrix(as.matrix(D)))
  N <- sparsenal:::.null_basis_check(D)
  expect_equal(as.numeric(Matrix::norm(D %*% N, "I")), 0, tolerance = 1e-8)
  expect_equal(ncol(N), p - r)
})
test_that("null basis: structured fast path == general path on banded D", {
  p <- 20
  D <- Matrix::bandSparse(p - 1, p, k = c(0, 1), diag = list(rep(-1, p-1), rep(1, p-1)))
  Ic <- setdiff(seq_len(p - 1), c(5, 12))
  M <- methods::as(D[Ic, , drop = FALSE], "dgCMatrix")
  Nfast <- sparsenal:::.null_basis_check(M, force = "structured")
  Ngen  <- sparsenal:::.null_basis_check(M, force = "general")
  expect_equal(ncol(Nfast), ncol(Ngen))
  expect_equal(as.numeric(Matrix::norm(M %*% Nfast, "I")), 0, tolerance = 1e-10)
  expect_equal(as.numeric(Matrix::norm(M %*% Ngen,  "I")), 0, tolerance = 1e-8)
})
test_that("a singleton fixes an entire connected component at zero", {
  p <- 10
  Dd <- Matrix::bandSparse(p - 1, p, k = c(0, 1), diag = list(rep(-1, p-1), rep(1, p-1)))
  Did <- methods::as(Matrix::Diagonal(p)[c(2, 5), , drop = FALSE], "dgCMatrix")  # 1-nonzero rows
  M <- methods::as(rbind(Dd, Did), "dgCMatrix")
  N <- sparsenal:::.null_basis_check(M)  # auto
  expect_equal(dim(N), c(10L, 0L))
})

test_that("mixed constraints retain one indicator per unpinned component", {
  # A pinned cycle, a free pair, a pinned singleton and an isolated vertex.
  M <- Matrix::sparseMatrix(i = c(1,2,2,3,3,4,4,5,5,6,7,7),
    j = c(3,1,2,2,3,3,1,4,5,6,3,7),
    x = c(-2,3,-3,1,-1,-4,4,2,-2,5,1,0), dims = c(8,7))
  ref <- cbind(c(0,0,0,1,1,0,0), c(0,0,0,0,0,0,1))
  for (D in list(M, M[8:1, ])) {
    N <- sparsenal:::.null_basis_check(D)
    expect_equal(as.matrix(N), ref)
    expect_equal(ncol(N), ncol(D) - qr(as.matrix(D))$rank)
    expect_equal(max(abs(D %*% N)), 0)
    X <- matrix(seq_len(63), 9)
    red <- sparsenal:::.genlasso_reduce_check(X, D, integer())
    expect_equal(red$AN, X %*% ref)
    sv <- sparsenal:::.genlasso_row_space_solver(D, N)
    v <- seq_len(7)
    expect_equal(as.numeric(Matrix::crossprod(D, sv$solve(v))),
                 v - qr.fitted(qr(ref), v), tolerance = 1e-10)
  }
})

test_that("nearly cancelling rows can increase the rank of a cycle", {
  D <- Matrix::sparseMatrix(i = c(1,1,2,2), j = c(1,2,1,2),
                            x = c(1,-1,1,-1 + 8e-13))
  expect_equal(ncol(sparsenal:::.null_basis_check(D)), 0L)
})
test_that("null basis: auto routes non-cancelling 2-nnz row to general, DN=0", {
  p <- 6
  M <- methods::as(Matrix::sparseMatrix(i = c(1,1,2,2,3,3), j = c(1,2,3,4,5,6),
                                        x = c(2,3,-1,1,4,4), dims = c(3, p)), "dgCMatrix")
  N <- sparsenal:::.null_basis_check(M)  # auto
  expect_equal(as.numeric(Matrix::norm(M %*% N, "I")), 0, tolerance = 1e-8)
})
test_that("null basis: force structured still works on pure chain D", {
  p <- 12
  D <- Matrix::bandSparse(p - 1, p, k = c(0, 1), diag = list(rep(-1, p-1), rep(1, p-1)))
  M <- methods::as(D, "dgCMatrix")
  N <- sparsenal:::.null_basis_check(M, force = "structured")
  expect_equal(as.numeric(Matrix::norm(M %*% N, "I")), 0, tolerance = 1e-10)
  expect_equal(ncol(N), 1L)  # pure chain over 1..p is a single fused block
})
