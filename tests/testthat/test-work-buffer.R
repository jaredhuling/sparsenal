# Reusable storage for working blocks (work_buffer.h). The engine's
# copy of the active columns A[, J], the certificate polish's blocks and the
# tangent Newton step of group fusion keep their storage along the path, and
# the group-fusion H0 factor cache is capped in bytes. Only where the values are stored changes, so every fit must be
# identical with the path-level buffers on (the default) and off
# (SSNAL_WORK_BUFFER=0). No timing or memory thresholds.
.wb_fit <- function(flag, ...) {
  withr::with_envvar(c(SSNAL_WORK_BUFFER = flag), do.call(sparsenal, exported_args(list(...))))
}
.wb_same <- function(on, off) {
  if (reference_blas()) {
    expect_identical(as.matrix(on$beta), as.matrix(off$beta))
    expect_identical(on$a0, off$a0)
    expect_identical(on$kkt, off$kkt)
  } else {                                     # equal up to rounding (helper-blas.R)
    expect_equal(as.matrix(on$beta), as.matrix(off$beta), tolerance = 1e-9)
    expect_equal(on$a0, off$a0, tolerance = 1e-9)
    expect_lt(max(abs(on$kkt - off$kkt)), 1e-8)
  }
}
# Buffer reallocations per path point (diagnostic work_buffer_grows).
.wb_grows <- function(fit) sparsenal_diagnostics(fit)$work_buffer_grows
.wb_design <- function(n, p, seed, rho = 0.5) {
  set.seed(seed)
  z <- rnorm(n)
  x <- sqrt(rho) * z + sqrt(1 - rho) * matrix(rnorm(n * p), n, p)
  y <- drop(x[, 1:10] %*% rep(1, 10)) / sqrt(10) + rnorm(n)
  list(x = x, y = y)
}

test_that("lasso dual-space path: identical with the path-level buffer on and off", {
  withr::local_envvar(SSNAL_LASSO_DESIGN = "0")   # the engine under test, not the working-set lasso path
  d <- .wb_design(300, 250, 6464101)   # p <= 2n, n < 3p: dual space with a Gram
  on <- .wb_fit(NA, d$x, d$y)
  .wb_same(on, .wb_fit("0", d$x, d$y))
  # The buffer grew more than once, and also after the first point: the
  # active set outgrew it in the middle of the path.
  g <- .wb_grows(on)
  expect_gt(sum(g), 1)
  expect_gt(sum(g[-1]), 0)
})

test_that("lasso without a Gram (CG Newton solves) is identical on and off", {
  d <- .wb_design(200, 150, 6464103)
  on <- .wb_fit(NA, d$x, d$y, solver = "cg")
  off <- .wb_fit("0", d$x, d$y, solver = "cg")
  .wb_same(on, off)
})

test_that("wide lasso by adaptive sieving is identical on and off", {
  d <- .wb_design(100, 3200, 6464105, rho = 0.3)   # p > 3000 and p > 2n
  .wb_same(.wb_fit(NA, d$x, d$y, nlambda = 30), .wb_fit("0", d$x, d$y, nlambda = 30))
})

test_that("wide lasso on the working-set path (sieve = FALSE) is identical on and off", {
  d <- .wb_design(100, 3200, 6464105, rho = 0.3)   # p > 3000 and p > 2n
  on <- .wb_fit(NA, d$x, d$y, nlambda = 30, sieve = FALSE)
  expect_false(any(grepl("sieving", unlist(on$solver_algorithms))))
  .wb_same(on, .wb_fit("0", d$x, d$y, nlambda = 30, sieve = FALSE))
  g <- .wb_grows(on)
  expect_gt(sum(g), 1)
  expect_gt(sum(g[-1]), 0)
})

test_that("cross-validation folds are identical on and off", {
  d <- .wb_design(200, 120, 6464107)
  foldid <- rep_len(1:5, 200)
  on <- withr::with_envvar(c(SSNAL_WORK_BUFFER = NA),
    cv.sparsenal(d$x, d$y, foldid = foldid, threads = 2, parallel = FALSE))
  off <- withr::with_envvar(c(SSNAL_WORK_BUFFER = "0"),
    cv.sparsenal(d$x, d$y, foldid = foldid, threads = 2, parallel = FALSE))
  expect_same(on$cvm, off$cvm)
  expect_identical(on$lambda.min, off$lambda.min)
})

test_that("SSL (SSNAL engine along the lambda0 ladder) is identical on and off", {
  d <- .wb_design(150, 100, 6464109)
  .wb_same(.wb_fit(NA, d$x, d$y, penalty = "ssl"), .wb_fit("0", d$x, d$y, penalty = "ssl"))
})

test_that("a path whose certificate polishes points is identical on and off", {
  withr::local_envvar(SSNAL_LASSO_DESIGN = "0")   # the engine under test, not the working-set lasso path
  # A strongly correlated design, where the certificate polishes points.
  d <- .wb_design(120, 100, 6464111, rho = 0.95)
  on <- .wb_fit(NA, d$x, d$y)
  off <- .wb_fit("0", d$x, d$y)
  expect_gt(sum(on$polished), 0)
  .wb_same(on, off)
  expect_identical(sparsenal_diagnostics(on)$certified, sparsenal_diagnostics(off)$certified)
})

test_that("the group-fusion H0 cache keeps more than three factors at small p", {
  skip_if_not_installed("withr")
  withr::local_envvar(c(SSNAL_NO_GF_FACE = "1"))   # the earlier engines
  n <- 300L; p <- 40L
  D <- Matrix::sparseMatrix(i = rep(seq_len(p - 2), 2), j = c(seq_len(p - 2), seq_len(p - 2) + 2),
                            x = rep(c(-1, 1), each = p - 2), dims = c(p - 2, p))
  dg <- rep(seq_len(p / 2 - 1), each = 2)
  cnt <- function(f, k) sum(sparsenal_diagnostics(f)[[k]])
  served <- function(f) cnt(f, "gf_h0_cache_hit") + cnt(f, "gf_h0_cache_miss")
  total <- c(big = 0, small = 0, served_big = 0, served_small = 0)
  for (s in 0:5) {
    set.seed(6464113 + s)
    x <- matrix(rnorm(n * p), n, p) %*% diag(exp(rnorm(p)))
    y <- drop(x %*% rep(rep(c(0, 1, -1, 0.5), each = 5), each = 2)) + rnorm(n)
    fit <- function(...) withr::with_envvar(c(...),
      sparsenal(x, y, penalty = "groupfused", D = D, d.groups = dg, nlambda = 20, tol = 1e-9))
    big <- fit(SSNAL_GF_H0_CACHE_MB = NA); small <- fit(SSNAL_GF_H0_CACHE_MB = "0")
    four <- fit(SSNAL_GF_H0_CACHE_MB = "0.05"); nobuf <- fit(SSNAL_WORK_BUFFER = "0")
    # The tangent-reduced Newton step (path-level work matrices) is used.
    expect_gt(cnt(big, "groupfused_tangent_newton_accepted"), 0)
    expect_identical(big$beta, nobuf$beta)
    expect_identical(big$beta, small$beta)
    expect_identical(four$beta, small$beta)
    # A budget of 0.05 MiB holds floor(52428.8 / (8 * 40^2)) = 4 factors at
    # p = 40; the minimum is 3.
    expect_lte(cnt(small, "gf_h0_cache_miss"), 3)
    expect_lte(cnt(four, "gf_h0_cache_miss"), 4)
    total <- total + c(cnt(big, "gf_h0_cache_miss"), cnt(small, "gf_h0_cache_miss"), served(big), served(small))
  }
  # The number of different sigmas in one fit depends on the rounding of the
  # iterates, so the effect of the budget is checked over all data sets.
  expect_gt(total[["big"]], total[["small"]])
  expect_gt(total[["served_big"]], total[["served_small"]])
})
