# The Gaussian coefficient certificate keeps the Cholesky factor of G_UU (U the
# unpenalized coordinates of a point: MCP coordinates and group MCP groups
# past the knot) from one point of a path to the next, dropping and appending
# coordinates instead of refactoring (inst/include/coef_certificate.h,
# CoefUUCache over chol_update.h's CholFactor). The gap is then that of the
# same projection up to rounding, so certification, refinement and the
# returned path must not change; SSNAL_COEF_UU_CACHE=0 restores a fresh
# factor per point. uu_factor counts repaired points, fresh factors, retries
# with a fresh factor, and coordinates dropped and appended.

uu_scaled <- function(x, y) {
  n <- nrow(x)
  s <- sqrt(colMeans(sweep(x, 2, colMeans(x))^2))
  list(A = scale(x, center = TRUE, scale = s) / sqrt(n), b = (y - mean(y)) / sqrt(n), s = s)
}

uu_cert <- function(d, lambda, B, kkt, cache, kind = 1L, gid = seq_len(ncol(B)) - 1L,
                    gw = rep(1, ncol(d$A)), gamma = 3, polish = TRUE) {
  withr::with_envvar(c(SSNAL_COEF_UU_CACHE = if (cache) "1" else "0"),
    sparsenal:::coef_certify_gaussian_cpp(d$A, d$b, lambda, B, kkt, kind = kind,
      group_id = gid, group_weights = gw, gamma = gamma, tol = 1e-6, polish = polish,
      gram = crossprod(d$A), Atb = drop(crossprod(d$A, d$b)), bb = sum(d$b^2)))
}

uu_same <- function(on, off, gap_tol = 1e-10) {
  expect_identical(on$beta, off$beta)
  expect_identical(on$kkt, off$kkt)
  expect_identical(on$polished, off$polished)
  expect_identical(on$gap <= 1e-6, off$gap <= 1e-6)
  expect_identical(is.finite(on$gap), is.finite(off$gap))
  fin <- is.finite(off$gap)
  expect_lt(max(abs(on$gap[fin] - off$gap[fin]) / pmax(abs(off$gap[fin]), 1e-12)), gap_tol)
}

uu_design <- function(n = 300, p = 60, seed = 20261114, dup = FALSE) {
  set.seed(seed)
  x <- 0.7 * rnorm(n) + matrix(rnorm(n * p), n, p)
  if (dup) x[, 4] <- x[, 3] + 1e-9 * rnorm(n)   # near-duplicate pair
  beta <- c(rep(c(2, -1.5, 1), 5), rep(0, p - 15))
  list(x = x, y = drop(x %*% beta) + rnorm(n))
}

# An MCP path whose set U past the knot is chosen per point: a walk that drops
# up to 3 coordinates and adds 4 at every point, so both repairs occur.
uu_walk <- function(d, nl = 40, gamma = 3, seed = 20261118) {
  p <- ncol(d$A); lam <- exp(seq(log(0.5), log(0.02), length.out = nl))
  B <- matrix(0, p, nl); U <- 1:10
  set.seed(seed)
  for (j in seq_len(nl)) {
    if (j > 1) U <- sort(union(setdiff(U, sample(U, min(length(U) - 1, 3))),
                               sample(setdiff(seq_len(p), U), 4)))
    B[U, j] <- sample(c(-1, 1), length(U), TRUE) * gamma * lam[j] * runif(length(U), 1.2, 3)
  }
  list(lambda = lam, B = B, kkt = rep(1, nl))   # kkt above tol: gap only, no refinement
}

test_that("the carried G_UU factor repairs by drops and appends and matches a fresh factor", {
  dd <- uu_design()
  d <- uu_scaled(dd$x, dd$y)
  w <- uu_walk(d)
  on <- uu_cert(d, w$lambda, w$B, w$kkt, cache = TRUE, polish = FALSE)
  off <- uu_cert(d, w$lambda, w$B, w$kkt, cache = FALSE, polish = FALSE)
  expect_gt(on$uu_factor[["updates"]], 0)
  expect_gt(on$uu_factor[["deletions"]], 0)
  expect_gt(on$uu_factor[["insertions"]], 0)
  expect_gt(on$uu_factor[["fresh"]], 0)          # the first point, at least
  uu_same(on, off)
})

test_that("a repaired factor that misses rounding level is redone with a fresh one", {
  retries <- 0
  for (s in c(0, 2, 9)) {
    dd <- uu_design(p = 120, dup = TRUE, seed = 20261114 + s)
    d <- uu_scaled(dd$x, dd$y)
    w <- uu_walk(d, nl = 60, seed = 20261119 + s)
    on <- uu_cert(d, w$lambda, w$B, w$kkt, cache = TRUE, polish = FALSE)
    off <- uu_cert(d, w$lambda, w$B, w$kkt, cache = FALSE, polish = FALSE)
    retries <- retries + on$uu_factor[["retries"]]
    uu_same(on, off, gap_tol = 1e-3)            # nearly collinear columns: the gap is less accurate
  }
  expect_gt(retries, 0)                         # about 10 per data set; the count depends on rounding
})

test_that("MCP and group MCP fits certify identically with and without the carried factor", {
  dd <- uu_design(n = 400, p = 90, seed = 20261120)
  dd$x[, 7] <- dd$x[, 6] + 1e-6 * rnorm(400)
  d <- uu_scaled(dd$x, dd$y)
  fit <- sparsenal(dd$x, dd$y, penalty = "mcp", gamma = 3, nlambda = 50)
  B <- as.matrix(fit$beta) * d$s
  on <- uu_cert(d, fit$lambda, B, fit$kkt, cache = TRUE)
  off <- uu_cert(d, fit$lambda, B, fit$kkt, cache = FALSE)
  expect_gt(on$uu_factor[["updates"]], 0)
  uu_same(on, off)

  grp <- rep(1:30, each = 3)
  gfit <- sparsenal(dd$x, dd$y, penalty = "groupmcp", groups = grp, gamma = 1.5, nlambda = 50)
  G <- as.matrix(gfit$beta) * d$s
  gid <- grp - 1L; gw <- rep(sqrt(3), 30)
  gon <- uu_cert(d, gfit$lambda, G, gfit$kkt, cache = TRUE, kind = 2L, gid = gid, gw = gw, gamma = 1.5)
  goff <- uu_cert(d, gfit$lambda, G, gfit$kkt, cache = FALSE, kind = 2L, gid = gid, gw = gw, gamma = 1.5)
  expect_gt(gon$uu_factor[["updates"]] + gon$uu_factor[["fresh"]], 0)
  uu_same(gon, goff)
})

test_that("MCP cross-validation is unchanged by the carried factor", {
  dd <- uu_design(n = 200, p = 40)
  set.seed(20261116); foldid <- sample(rep(1:5, length.out = 200))
  a <- withr::with_envvar(c(SSNAL_COEF_UU_CACHE = "0"),
    cv.sparsenal(dd$x, dd$y, penalty = "mcp", foldid = foldid, nlambda = 30))
  b <- cv.sparsenal(dd$x, dd$y, penalty = "mcp", foldid = foldid, nlambda = 30)
  expect_same(a$cvm, b$cvm)
  expect_identical(a$eligible, b$eligible)
  expect_identical(a$index, b$index)
})
