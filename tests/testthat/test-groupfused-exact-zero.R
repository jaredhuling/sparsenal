# Exact zeros of the group fused lasso: blocks of D beta that the
# returned dual certifies as inactive are set exactly to zero (with the
# coefficients the zeroed rows imply), and the point is kept only if it is
# still certified. For the selection D of overlap_group_matrix(), df counts
# nonzero coefficients. Seeds 2511001 onward, one per test.

.ez_obj <- function(beta, x, y, groups, lam, w) {
  pen <- sum(vapply(seq_along(groups), function(g) w[g] * sqrt(sum(beta[groups[[g]]]^2)), 0))
  r <- if (is.null(x)) y - beta else y - x %*% beta
  0.5 * sum(r^2) + lam * pen
}
# No block of D beta with norm strictly between 0 and `thr`: zero blocks are
# exact. (A single coefficient of a nonzero block can be small and nonzero.)
.no_numerical_zeros <- function(B, D, dg, thr = 1e-6) {
  DB <- as.matrix(D %*% B)
  nb <- sqrt(rowsum(DB^2, dg))
  all(nb == 0 | nb > thr)
}

test_that("wide direct fits return exact zeros, a zero head and df = 0 there", {
  set.seed(2511001)
  n <- 20; p <- 30
  groups <- lapply(seq(1, 25, by = 3), function(s) s:(s + 5))
  x <- matrix(rnorm(n * p), n, p)
  b0 <- numeric(p); b0[groups[[2]]] <- rnorm(6)
  y <- drop(x %*% b0) + rnorm(n)
  og <- overlap_group_matrix(groups, p)
  fit <- sparsenal(x, y, penalty = "groupfused", D = og$D, d.groups = og$d.groups,
                   nlambda = 20, control = list(fdev = 0, devmax = 2))
  expect_true(all(fit$certified))
  expect_true(all(fit$beta[, 1] == 0))
  expect_identical(as.integer(fit$df[1]), 0L)
  expect_true(.no_numerical_zeros(fit$beta, og$D, og$d.groups))
  expect_equal(as.integer(fit$df), as.integer(colSums(as.matrix(fit$beta) != 0)))
  # zero pattern is a union of groups, read without a threshold
  for (k in seq_along(fit$lambda)) {
    b <- fit$beta[, k]
    zero_groups <- vapply(groups, function(g) all(b[g] == 0), TRUE)
    expect_setequal(which(b == 0), sort(unique(as.integer(unlist(groups[zero_groups])))))
  }
  # The active-set solver returns the zeros itself; the earlier engine needs the step.
  old <- withr::with_envvar(c(SSNAL_NO_OVERLAP_FACE = "1"),
    sparsenal(x, y, penalty = "groupfused", D = og$D, d.groups = og$d.groups,
              nlambda = 20, control = list(fdev = 0, devmax = 2)))
  expect_true(any(old$zeroed > 0))
  expect_true(.no_numerical_zeros(old$beta, og$D, og$d.groups))
  expect_equal(fit$objective, old$objective, tolerance = 1e-8)
})

test_that("denoising (x = NULL) with nested groups gives exact prefix supports", {
  set.seed(2511002)
  p <- 20
  groups <- lapply(seq_len(p), function(j) j:p)
  y <- c(3, 2.5, 2, 1.5, 1, rep(0, p - 5)) + rnorm(p, sd = 0.5)
  og <- overlap_group_matrix(groups, p)
  fit <- sparsenal(NULL, y, penalty = "groupfused", D = og$D, d.groups = og$d.groups,
                   nlambda = 15, control = list(fdev = 0, devmax = 2))
  expect_true(all(fit$certified))
  expect_true(.no_numerical_zeros(fit$beta, og$D, og$d.groups))
  for (k in seq_along(fit$lambda)) {
    s <- which(fit$beta[, k] != 0)
    expect_identical(s, seq_along(s))
    expect_identical(as.integer(fit$df[k]), length(s))
  }
})

test_that("tall, weighted-denoising and sparse-x direct fits return exact zeros", {
  set.seed(2511003)
  n <- 80; p <- 12
  groups <- list(1:4, 3:7, 6:10, 9:12)
  og <- overlap_group_matrix(groups, p)
  x <- matrix(rnorm(n * p), n, p)
  y <- drop(x %*% c(0, 0, 1.5, -1, 1, 0.5, 0, 0, 0, 0, 0, 0)) + rnorm(n)
  ft <- sparsenal(x, y, penalty = "groupfused", D = og$D, d.groups = og$d.groups,
                  nlambda = 15, control = list(fdev = 0, devmax = 2))
  xs <- Matrix::Matrix(x * (abs(x) > 0.8), sparse = TRUE)
  fs <- sparsenal(xs, y, penalty = "groupfused", D = og$D, d.groups = og$d.groups,
                  nlambda = 15, control = list(fdev = 0, devmax = 2))
  yd <- c(2, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1) + rnorm(p, sd = 0.3)
  fw <- sparsenal(NULL, yd, penalty = "groupfused", D = og$D, d.groups = og$d.groups,
                  weights = seq(0.5, 2, length.out = p), nlambda = 15, control = list(fdev = 0, devmax = 2))
  for (f in list(ft, fs, fw)) {
    expect_true(all(f$certified))
    expect_true(.no_numerical_zeros(f$beta, og$D, og$d.groups))
    expect_true(all(f$beta[, 1] == 0))
    expect_equal(as.integer(f$df), as.integer(colSums(as.matrix(f$beta) != 0)))
  }
})

test_that("exact zeroing keeps the objective within the certificate (CVXR, ECOS)", {
  skip_if_not_installed("CVXR")
  skip_if_not_installed("ECOSolveR")
  skip_on_cran()
  set.seed(2511004)
  n <- 20; p <- 30
  groups <- lapply(seq(1, 25, by = 3), function(s) s:(s + 5))
  x <- matrix(rnorm(n * p), n, p)
  b0 <- numeric(p); b0[groups[[3]]] <- rnorm(6)
  y <- drop(x %*% b0) + rnorm(n)
  og <- overlap_group_matrix(groups, p); w <- sqrt(lengths(groups))
  fit <- sparsenal(x, y, penalty = "groupfused", D = og$D, d.groups = og$d.groups,
                   nlambda = 12, control = list(fdev = 0, devmax = 2))
  for (k in c(3L, 7L, 11L)) {
    lam <- fit$lambda[k]
    bv <- CVXR::Variable(p)
    pen <- Reduce(`+`, lapply(seq_along(groups), function(g) w[g] * CVXR::p_norm(bv[groups[[g]]], 2)))
    suppressWarnings(CVXR::psolve(CVXR::Problem(CVXR::Minimize(0.5 * CVXR::sum_squares(y - x %*% bv) + lam * pen)),
                                  solver = "ECOS", abstol = 1e-10, reltol = 1e-10, feastol = 1e-10))
    fc <- .ez_obj(as.numeric(CVXR::value(bv)), x, y, groups, lam, w)
    fs <- .ez_obj(fit$beta[, k], x, y, groups, lam, w)
    expect_lt(fs - fc, fit$gap[k] * fs + 1e-9 * (1 + abs(fc)))
  }
})

test_that("group fusion on chains returns exactly fused blocks and counts contrasts", {
  set.seed(2511005)
  Tn <- 40; K <- 3; p <- Tn * K
  sig <- as.numeric(sapply(1:K, function(k) c(rep(rnorm(1, 0, 2), Tn %/% 2), rep(rnorm(1, 0, 2), Tn - Tn %/% 2))))
  y <- sig + rnorm(p, sd = 0.4)
  Dc <- sparsenal:::fusion_matrix_1d(Tn)
  D <- methods::as(kronecker(diag(K), as.matrix(Dc)), "dgCMatrix"); dg <- rep(seq_len(Tn - 1), times = K)
  fit <- sparsenal(NULL, y, penalty = "groupfused", D = D, d.groups = dg, nlambda = 15, control = list(fdev = 0, devmax = 2))
  expect_true(all(fit$certified))
  DB <- as.matrix(D %*% fit$beta)
  expect_true(.no_numerical_zeros(fit$beta, D, dg))
  # df counts the nonzero rows of D beta (contrasts), unchanged in meaning
  expect_equal(as.integer(fit$df), as.integer(colSums(DB != 0)))
  expect_identical(as.integer(fit$df[1]), 0L)
})

test_that("print labels the activity of the direct form as coefficients", {
  set.seed(2511006)
  n <- 40; p <- 8
  x <- matrix(rnorm(n * p), n, p); y <- drop(x[, 1:2] %*% c(1, 1)) + rnorm(n)
  og <- overlap_group_matrix(lapply(seq_len(p), function(j) j:p), p)
  fit <- sparsenal(x, y, penalty = "groupfused", D = og$D, d.groups = og$d.groups, nlambda = 8)
  out <- capture.output(print(fit))
  expect_true(any(grepl("Active coefficients", out)))
  expect_false(any(grepl("Active contrasts", out)))
})

test_that("a zeroed point that fails recertification is rejected", {
  set.seed(2511007)
  p <- 6
  og <- overlap_group_matrix(list(1:3, 3:6), p)
  y <- c(3, -2, 1, 0.8, -0.6, 0.5) + rnorm(p, sd = 0.1)
  gw <- sqrt(c(3, 4)); lam <- 0.3; tol <- 1e-6
  # helper level: a certified point with the engine's dual passes the KKT
  # check before zeroing; forcing every block (all_inactive) zeroes active
  # blocks and must fail the recheck
  eng <- sparsenal:::ssnal_groupfused_path_cpp(matrix(0, 1, 1), y, og$D, og$d.groups - 1L, gw, lam,
    sigma0 = 1, tol = tol, max_outer = 500L, max_inner = 500L, is_identity = TRUE, return_dual = TRUE)
  beta <- eng$beta[, 1]; z <- eng$dual[, 1]
  expect_gt(min(sqrt(rowsum(as.numeric(og$D %*% beta)^2, og$d.groups))), 1e-2)
  st <- sparsenal:::.genlasso_gap_setup(NULL, y, og$D, 0, NULL, grp = list(id = og$d.groups, w = gw))
  pt <- sparsenal:::.genlasso_gap_point(st, lam, beta, z, tol = tol)
  expect_lte(max(sparsenal:::.groupfused_kkt_parts(st, og$D, og$d.groups, gw, lam, beta, z)), tol)
  expect_lte(pt$relative, tol)
  ez <- sparsenal:::.groupfused_zero_point(st, og$D, og$d.groups, gw, lam, beta, z,
                                           rep(TRUE, nrow(og$D)), pt, tol, all_inactive = TRUE)
  expect_false(is.null(ez))
  expect_false(ez$kept)
  # in a fit: with every block forced, each point past the head is rejected and
  # returned unzeroed and certified, with the engine's KKT components
  f0 <- sparsenal(NULL, y, penalty = "groupfused", D = og$D, d.groups = og$d.groups,
                  lambda = c(0.6, lam))
  orig <- sparsenal:::.groupfused_zero_point
  local_mocked_bindings(.groupfused_zero_point = function(..., all_inactive = FALSE)
    orig(..., all_inactive = TRUE), .package = "sparsenal")
  f1 <- sparsenal(NULL, y, penalty = "groupfused", D = og$D, d.groups = og$d.groups,
                  lambda = c(0.6, lam))
  expect_true(all(f1$zero_rejected))
  expect_true(all(f1$zeroed == 0L))
  expect_true(all(f1$certified))
  expect_identical(f1$beta, f0$beta)
  expect_identical(f1$kkt, f0$kkt)
  expect_identical(f1$kkt_stationarity, f0$kkt_stationarity)
})

test_that("a refinement dual that only tightens the gap does not cause a rejection", {
  # small fusion-wide design of the validation (seed make_seed("t25", "fusion_wide")):
  # its last point is gap-refined without replacing beta; zeroing then used to
  # take the refinement's dual and was rejected
  set.seed(1235416896L)
  n <- 30; p <- 60; A <- matrix(rnorm(n * p), n, p)
  b <- as.numeric(A %*% rep(c(1, -1, 0), each = 20) + rnorm(n))
  D <- sparsenal:::fusion_matrix_1d(p); m <- nrow(D); dg <- rep(0:(m %/% 3), each = 3)[1:m]
  fit <- suppressWarnings(sparsenal(A, b, penalty = "groupfused", D = D, d.groups = dg,
                                    nlambda = 20, control = list(fdev = 0, devmax = 2)))
  expect_true(all(fit$certified))
  expect_false(any(fit$zero_rejected))
  expect_true(.no_numerical_zeros(fit$beta, D, dg))
})

test_that("a user-supplied lambda below lambda_max is not forced to zero", {
  set.seed(2511008)
  n <- 20; p <- 30
  groups <- lapply(seq(1, 25, by = 3), function(s) s:(s + 5))
  x <- matrix(rnorm(n * p), n, p)
  y <- drop(x[, 4:9] %*% rnorm(6)) + rnorm(n)
  og <- overlap_group_matrix(groups, p)
  lmax <- sparsenal(x, y, penalty = "groupfused", D = og$D, d.groups = og$d.groups, nlambda = 3)$lambda[1]
  f <- sparsenal(x, y, penalty = "groupfused", D = og$D, d.groups = og$d.groups, lambda = 0.98 * lmax)
  expect_true(f$certified)
  expect_gt(max(abs(f$beta)), 1e-4)
  expect_identical(as.integer(f$df), sum(f$beta != 0))
})

test_that("zeroed difference rows with a design are exactly fused", {
  set.seed(2511009)
  n <- 80; p <- 30
  x <- matrix(rnorm(n * p), n, p)
  y <- drop(x %*% c(rep(2, 10), rep(-1, 10), rep(0.5, 10))) + 0.5 * rnorm(n)
  D <- sparsenal:::fusion_matrix_1d(p); m <- nrow(D)
  dg <- rep(seq_len(ceiling(m / 2)), each = 2)[seq_len(m)]
  fit <- sparsenal(x, y, penalty = "groupfused", D = D, d.groups = dg, nlambda = 15, control = list(fdev = 0, devmax = 2))
  expect_true(all(fit$certified))
  expect_true(.no_numerical_zeros(fit$beta, D, dg))
  DB <- as.matrix(D %*% fit$beta)
  expect_equal(as.integer(fit$df), as.integer(colSums(abs(DB) > 1e-8)))
  expect_true(any(DB[, ncol(DB) %/% 2] == 0))
  # The active-set solver returns exact zeros; the earlier engine sets them.
  expect_true(all(fit$zeroed == 0))
  skip_if_not_installed("withr")
  old <- withr::with_envvar(c(SSNAL_NO_GF_FACE = "1"), sparsenal(x, y, penalty = "groupfused", D = D,
    d.groups = dg, nlambda = 15, control = list(fdev = 0, devmax = 2)))
  expect_true(any(old$zeroed > 0))
  expect_equal(fit$objective, old$objective, tolerance = 1e-8)
})

test_that("observation weights with a design give exact zeros", {
  set.seed(2511010)
  n <- 80; p <- 12
  og <- overlap_group_matrix(list(1:4, 3:7, 6:10, 9:12), p)
  x <- matrix(rnorm(n * p), n, p)
  y <- drop(x %*% c(0, 0, 1.5, -1, 1, 0.5, 0, 0, 0, 0, 0, 0)) + rnorm(n)
  fit <- sparsenal(x, y, penalty = "groupfused", D = og$D, d.groups = og$d.groups,
                   weights = seq(0.5, 2, length.out = n), nlambda = 15, control = list(fdev = 0, devmax = 2))
  expect_true(all(fit$certified))
  expect_true(all(fit$beta[, 1] == 0))
  expect_true(.no_numerical_zeros(fit$beta, og$D, og$d.groups))
  expect_equal(as.integer(fit$df), as.integer(colSums(as.matrix(fit$beta) != 0)))
})

test_that("zero groups whose dual lies on the ball boundary are zeroed in wide fits", {
  # The returned dual can sit on the boundary of a zero group (the dual is not
  # unique when D has more rows than rank); such groups are within the
  # certificate's resolution and are zeroed when the point recertifies.
  set.seed(2511012)
  n <- 25; p <- 40
  groups <- lapply(seq(1, 33, by = 4), function(s) s:(s + 7))
  x <- matrix(rnorm(n * p), n, p); y <- drop(x[, 9:16] %*% rnorm(8)) + rnorm(n)
  og <- overlap_group_matrix(groups, p)
  fit <- sparsenal(x, y, penalty = "groupfused", D = og$D, d.groups = og$d.groups,
                   nlambda = 20, control = list(fdev = 0, devmax = 2))
  expect_true(all(fit$certified))
  expect_true(.no_numerical_zeros(fit$beta, og$D, og$d.groups))
  expect_false(any(fit$zero_rejected))
})

test_that("connected components of zeroed difference rows match a search", {
  set.seed(2511013)
  for (p in c(1L, 2L, 50L, 400L)) {
    m <- if (p > 1) sample(0:(2 * p), 1) else 0
    u <- sample(p, m, TRUE); v <- sample(p, m, TRUE)
    lab <- sparsenal:::.gf_components(p, u, v)
    ref <- seq_len(p)
    repeat {  # reference: repeated relaxation to the smallest label
      old <- ref
      for (e in seq_along(u)) { k <- min(ref[u[e]], ref[v[e]]); ref[u[e]] <- k; ref[v[e]] <- k }
      if (identical(old, ref)) break
    }
    expect_identical(lab, ref)
  }
  # a long chain in reverse order
  p <- 2000L
  expect_identical(sparsenal:::.gf_components(p, p:2, (p - 1):1), rep(1L, p))
})

test_that("a failed head set falls back to the smaller candidate sets", {
  # When the computed lambda_max lies below the exact value (rank-deficient
  # route), the head set holds an active block and fails; the smaller sets must
  # still be tried. Forcing the head set at every point must leave the result
  # of a normal fit unchanged.
  set.seed(2511014)
  n <- 25; p <- 40
  groups <- lapply(seq(1, 33, by = 4), function(s) s:(s + 7))
  x <- matrix(rnorm(n * p), n, p); y <- drop(x[, 9:16] %*% rnorm(8)) + rnorm(n)
  og <- overlap_group_matrix(groups, p)
  f0 <- sparsenal(x, y, penalty = "groupfused", D = og$D, d.groups = og$d.groups,
                  nlambda = 12, control = list(fdev = 0, devmax = 2))
  orig <- sparsenal:::.groupfused_zero_point
  local_mocked_bindings(.groupfused_zero_point = function(..., all_inactive = FALSE)
    orig(..., all_inactive = TRUE), .package = "sparsenal")
  f1 <- sparsenal(x, y, penalty = "groupfused", D = og$D, d.groups = og$d.groups,
                  nlambda = 12, control = list(fdev = 0, devmax = 2))
  expect_true(all(f1$certified))
  expect_true(.no_numerical_zeros(f1$beta, og$D, og$d.groups))
  expect_identical(f1$beta != 0, f0$beta != 0)
  expect_lt(max(abs(f1$beta - f0$beta)), 1e-12)
})

test_that("when the small-norm set fails, its blocks are added by increasing norm", {
  # Denoising with singleton groups, lambda = 1. Block 1 is active, block 2 is a
  # small active block (5e-7), and blocks 3 to 6 are zero at the solution but
  # returned as 1e-13 to 4e-13 with their duals on the ball boundary, so the
  # proximal map does not send them to zero. The recheck is made to fail
  # whenever block 2 is zeroed: the tiny blocks must still be zeroed, by
  # increasing norm, and block 2 kept.
  p <- 6; lam <- 1; tol <- 1e-6
  y <- c(3, 1 + 5e-7, rep(1 - 1e-12, 4))
  beta <- c(2, 5e-7, (1:4) * 1e-13); z <- c(1, 1, rep(1, 4))
  D <- methods::as(Matrix::Diagonal(p), "CsparseMatrix"); gid1 <- seq_len(p); gw <- rep(1, p)
  st <- sparsenal:::.genlasso_gap_setup(NULL, y, D, 0, NULL, grp = list(id = gid1, w = gw))
  pt <- sparsenal:::.genlasso_gap_point(st, lam, beta, z, tol = tol)
  expect_lte(pt$relative, tol)
  orig <- sparsenal:::.groupfused_kkt_parts
  local_mocked_bindings(.groupfused_kkt_parts = function(st, D, gid1, gw, lam, beta, z)
    if (beta[2] == 0) c(1, 0, 0) else orig(st, D, gid1, gw, lam, beta, z), .package = "sparsenal")
  ez <- sparsenal:::.groupfused_zero_point(st, D, gid1, gw, lam, beta, z, rep(TRUE, p), pt, tol)
  expect_true(ez$kept)
  expect_identical(ez$tier, 4L)
  expect_true(all(ez$beta[3:6] == 0))
  expect_equal(ez$beta[1:2], beta[1:2])
})
