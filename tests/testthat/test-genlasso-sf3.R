# SF3: sparse-free-set Newton in the genlasso z-form.
#   - denoising (x = NULL, A = I) reproduces the dense diag(p) fit (objective per
#     lambda) and matches CVXR ground truth on a 1D fused signal, KKT-clean.
#   - sparse-x (mode 2) reproduces the dense fit it densifies to.
#   - cyclic (rank-deficient) D: the box / L1 active-set has FINITE identification
#     (unlike the group-ball), so genlasso stays accurate vs CVXR and needs NO
#     rank-deficient warning (regression guard for that finding).

gl_obj <- function(b, y, Dm, lam) 0.5 * sum((y - b)^2) + lam * sum(abs(Dm %*% b))

test_that("genlasso denoising (x=NULL) == dense diag(p), KKT-clean", {
  set.seed(101); p <- 80L
  sig <- c(rep(3, 25), rep(-1, 30), rep(0.5, 25))
  y <- sig + rnorm(p, sd = 0.4)
  D <- sparsenal:::fusion_matrix_1d(p)
  Dm <- as.matrix(D)
  f_id <- sparsenal(x = NULL, y, penalty = "genlasso", D = D, gamma = 0, nlambda = 20)
  f_dn <- sparsenal(diag(p), y, penalty = "genlasso", D = D, gamma = 0, nlambda = 20)
  expect_false(anyNA(f_id$kkt))
  expect_lt(max(f_id$kkt), 1e-6)
  expect_equal(f_id$lambda, f_dn$lambda, tolerance = 1e-10)
  for (k in seq_along(f_id$lambda))
    expect_lt(abs(gl_obj(f_id$beta[, k], y, Dm, f_id$lambda[k]) -
                  gl_obj(f_dn$beta[, k], y, Dm, f_dn$lambda[k])), 1e-6)
})

test_that("genlasso denoising matches CVXR ground truth (1D fused)", {
  skip_if_not_installed("CVXR")
  set.seed(102); p <- 50L
  sig <- c(rep(2, 20), rep(-1.5, 15), rep(0.5, 15))
  y <- sig + rnorm(p, sd = 0.3)
  D <- sparsenal:::fusion_matrix_1d(p); Dm <- as.matrix(D)
  f <- sparsenal(x = NULL, y, penalty = "genlasso", D = D, gamma = 0, nlambda = 15)
  for (k in c(4L, 8L, 12L)) {
    lam <- f$lambda[k]
    bv <- CVXR::Variable(p)
    obj <- 0.5 * CVXR::sum_squares(y - bv) + lam * CVXR::p_norm(Dm %*% bv, 1)
    sol <- CVXR::psolve(CVXR::Problem(CVXR::Minimize(obj)))
    bcvx <- as.numeric(CVXR::value(bv))
    # objective is the exactness arbiter (beta can be non-unique at kinks)
    expect_lt(gl_obj(f$beta[, k], y, Dm, lam), gl_obj(bcvx, y, Dm, lam) + 1e-5)
  }
})

test_that("genlasso sparse-x (mode 2) reproduces the dense fit it densifies to", {
  set.seed(103); n <- 200L; p <- 60L
  # genuinely sparse design: ~5% nonzeros, so the Gram stays sparse and the
  # sparse-saddle (mode 2) path is taken (fill below the 25% densify threshold).
  nnz <- round(0.05 * n * p)
  xs <- Matrix::sparseMatrix(i = sample.int(n, nnz, replace = TRUE),
                             j = sample.int(p, nnz, replace = TRUE),
                             x = rnorm(nnz), dims = c(n, p))
  xs <- methods::as(methods::as(xs, "CsparseMatrix"), "dgCMatrix")
  beta_true <- c(rep(2, 10), rep(0, p - 10))
  y <- as.numeric(xs %*% beta_true + rnorm(n, sd = 0.3))
  D <- sparsenal:::fusion_matrix_1d(p)
  f_sp <- sparsenal(x = xs, y, penalty = "genlasso", D = D, gamma = 0, nlambda = 20)
  f_de <- sparsenal(x = as.matrix(xs), y, penalty = "genlasso", D = D, gamma = 0,
                    nlambda = 20)
  expect_false(anyNA(f_sp$kkt))
  expect_lt(max(f_sp$kkt), 1e-5)
  # same objective per lambda as the densified dense fit
  Dm <- as.matrix(D)
  obj <- function(b, lam) 0.5 * sum((as.numeric(xs %*% b) - y)^2) +
                          lam * sum(abs(Dm %*% b))
  for (k in seq_along(f_sp$lambda))
    expect_lt(abs(obj(f_sp$beta[, k], f_sp$lambda[k]) -
                  obj(f_de$beta[, k], f_de$lambda[k])), 1e-5)
})

# ---- cyclic (rank-deficient) D: genlasso box active-set stays accurate --------
.cyclic_D <- function(p) {
  ed <- rbind(cbind(1:(p - 1), 2:p), c(p, 1))
  i <- integer(0); j <- integer(0); v <- numeric(0)
  for (e in seq_len(nrow(ed))) { i <- c(i, e, e); j <- c(j, ed[e, 1], ed[e, 2]); v <- c(v, 1, -1) }
  methods::as(Matrix::sparseMatrix(i = i, j = j, x = v, dims = c(nrow(ed), p)), "dgCMatrix")
}

test_that("genlasso is accurate (NOT false-clean) on cyclic rank-deficient D", {
  skip_if_not_installed("CVXR")
  set.seed(104); p <- 30L
  D <- .cyclic_D(p)
  expect_lt(as.integer(Matrix::rankMatrix(D, method = "qr")), nrow(D))  # rank-deficient
  sig <- c(rep(2, 10), rep(-1, 10), rep(0.5, 10))
  y <- sig + rnorm(p, sd = 0.3); Dm <- as.matrix(D)
  f <- sparsenal(x = NULL, y, penalty = "genlasso", D = D, gamma = 0, nlambda = 20)
  expect_false(anyNA(f$kkt))
  # The exact (max-flow) head keeps this path to 13 lambdas; stay inside it.
  for (k in unique(pmin(c(6L, 10L, 14L), length(f$lambda)))) {
    lam <- f$lambda[k]
    bv <- CVXR::Variable(p)
    obj <- 0.5 * CVXR::sum_squares(y - bv) + lam * CVXR::p_norm(Dm %*% bv, 1)
    sol <- CVXR::psolve(CVXR::Problem(CVXR::Minimize(obj)))
    bcvx <- as.numeric(CVXR::value(bv))
    # accurate to tol-scale (box active-set has finite identification on cyclic D)
    expect_lt(gl_obj(f$beta[, k], y, Dm, lam), gl_obj(bcvx, y, Dm, lam) + 1e-5)
  }
})

test_that("genlasso cyclic-D denoising does NOT emit a rank-deficient warning", {
  set.seed(105); p <- 24L
  D <- .cyclic_D(p)
  y <- c(rep(1, 12), rep(-1, 12)) + rnorm(p, sd = 0.2)
  expect_silent(sparsenal(x = NULL, y, penalty = "genlasso", D = D, gamma = 0,
                          nlambda = 10))
})
