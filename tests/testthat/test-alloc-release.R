# Memory fixes that must leave results unchanged.
# - The allocator cache release (alloc_release.h) only returns freed memory to
#   the system, so fits with it on (the default) and off
#   (SSNAL_MALLOC_RELEASE=0) must be identical.
# - CholFactor grows its buffer by a quarter instead of doubling, so a long run
#   of appends crosses many capacity changes; the maintained factor must still
#   match a fresh factorization.

with_release_off <- function(expr) {
  old <- Sys.getenv("SSNAL_MALLOC_RELEASE", unset = NA)
  Sys.setenv(SSNAL_MALLOC_RELEASE = "0")
  on.exit(if (is.na(old)) Sys.unsetenv("SSNAL_MALLOC_RELEASE") else
            Sys.setenv(SSNAL_MALLOC_RELEASE = old))
  expr
}

test_that("CholFactor appends across many capacity changes match a fresh factor", {
  p <- 160
  set.seed(6407)
  A <- matrix(rnorm(3 * p * p), 3 * p, p)
  G <- crossprod(A) / (3 * p)
  idx0 <- 1:10
  # 140 appends grow the set from 10 to 150 columns, through capacities
  # 64, 81, 102, 128 and 161; then drop a few and append again.
  ops <- rbind(cbind(1L, 11:150), cbind(2L, c(3L, 77L, 150L)), cbind(1L, c(151L, 3L)))
  r <- sparsenal:::.chol_probe(G, sigma = 3.1, idx0 = idx0, ops = ops,
                               rhs_seed = rnorm(p))
  expect_true(r$valid)
  expect_lt(r$maxdiff, 1e-8)
})

test_that("releasing the allocator cache leaves Gaussian lasso fits unchanged", {
  set.seed(6411)
  n <- 150; p <- 120
  x <- matrix(rnorm(n * p), n, p)
  y <- drop(x[, 1:5] %*% c(2, -1, 1, 0.5, -0.5)) + rnorm(n)
  f_on <- sparsenal(x, y)
  f_off <- with_release_off(sparsenal(x, y))
  expect_identical(as.matrix(f_on$beta), as.matrix(f_off$beta))
  expect_identical(f_on$a0, f_off$a0)
  expect_identical(f_on$kkt, f_off$kkt)
})

test_that("releasing the allocator cache leaves binomial lasso fits unchanged", {
  set.seed(6413)
  n <- 200; p <- 60
  x <- matrix(rnorm(n * p), n, p)
  y <- rbinom(n, 1, plogis(drop(x[, 1:3] %*% c(1, -1, 0.5))))
  f_on <- sparsenal(x, y, family = "binomial")
  f_off <- with_release_off(sparsenal(x, y, family = "binomial"))
  expect_identical(as.matrix(f_on$beta), as.matrix(f_off$beta))
  expect_identical(f_on$a0, f_off$a0)
})

# The release itself (macOS only): .alloc_release_probe(mb) frees mb megabytes
# of large blocks into the allocator's cache and runs the release check once.
test_that("the release runs once the cached excess crosses the threshold", {
  skip_on_os(c("windows", "linux", "solaris"))
  r <- sparsenal:::.alloc_release_probe(600)
  skip_if(is.na(r$gap_before), "the platform does not report the cached gap")
  skip_if(r$gap_before < 200, "the allocator did not cache the freed blocks")
  expect_equal(r$count_after - r$count_before, 1)
  expect_lt(r$gap_after, r$gap_before - 100)
})

test_that("SSNAL_MALLOC_RELEASE=0 stops the release", {
  skip_on_os(c("windows", "linux", "solaris"))
  r <- with_release_off(sparsenal:::.alloc_release_probe(600))
  skip_if(is.na(r$gap_before), "the platform does not report the cached gap")
  expect_equal(r$count_after, r$count_before)
  sparsenal:::.alloc_release_probe(0)   # return what the test left cached
})

test_that("tiny fits never trigger a release", {
  sparsenal:::.alloc_release_probe(0)   # settle the baseline
  set.seed(6419)
  x <- matrix(rnorm(100 * 50), 100, 50)
  y <- drop(x[, 1:3] %*% c(1, -1, 1)) + rnorm(100)
  c0 <- sparsenal:::.alloc_release_count()
  for (i in 1:50) sparsenal(x, y)
  expect_equal(sparsenal:::.alloc_release_count(), c0)
})
