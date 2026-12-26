# CholFactor (chol_update.h) property tests via the .chol_probe export:
# maintained append/drop factor must match a fresh dense factorization.

make_pd <- function(p, seed) {
  set.seed(seed)
  A <- matrix(rnorm(3 * p * p), 3 * p, p)
  crossprod(A) / (3 * p)
}

test_that("random append/drop sequences match fresh factorization", {
  for (seed in 1:5) {
    p <- 60
    G <- make_pd(p, seed)
    set.seed(100 + seed)
    idx0 <- sort(sample(p, 20))
    inset <- logical(p); inset[idx0] <- TRUE
    ops <- matrix(0L, 0, 2)
    for (s in 1:40) {                       # random walk on the active set
      k <- sum(inset)
      if (k <= 2 || (k < p && runif(1) < 0.5)) {
        j <- sample(which(!inset), 1); ops <- rbind(ops, c(1L, j)); inset[j] <- TRUE
      } else {
        j <- sample(which(inset), 1); ops <- rbind(ops, c(2L, j)); inset[j] <- FALSE
      }
    }
    r <- sparsenal:::.chol_probe(G, sigma = 7.3, idx0 = idx0, ops = ops,
                                 rhs_seed = rnorm(p))
    expect_true(r$valid)
    expect_lt(r$maxdiff, 1e-8)
  }
})

test_that("drop of first and last positions both work", {
  G <- make_pd(30, 42)
  idx0 <- 1:10
  ops <- rbind(c(2L, 1L), c(2L, 10L), c(1L, 25L), c(2L, 5L))
  r <- sparsenal:::.chol_probe(G, 2.0, idx0, ops, rnorm(30))
  expect_true(r$valid)
  expect_lt(r$maxdiff, 1e-8)
})

test_that("appending a duplicate (dependent) column fails gracefully", {
  G <- make_pd(20, 7)
  G[, 15] <- G[, 3]; G[15, ] <- G[3, ]; G[15, 15] <- G[3, 3]  # exact duplicate
  # With the (1/sigma) ridge M stays PD, so use a huge sigma to make the
  # bordered pivot collapse below the 1e-12 relative floor.
  r <- sparsenal:::.chol_probe(G, 1e14, idx0 = c(3L, 8L), ops = rbind(c(1L, 15L)),
                               rhs_seed = rnorm(20))
  expect_false(r$valid)   # graceful failure, no crash
})

test_that("appending an index already in the set fails gracefully", {
  G <- make_pd(20, 11)
  r <- sparsenal:::.chol_probe(G, 2.0, idx0 = c(3L, 8L), ops = rbind(c(1L, 8L)),
                               rhs_seed = rnorm(20))
  expect_false(r$valid)
})
