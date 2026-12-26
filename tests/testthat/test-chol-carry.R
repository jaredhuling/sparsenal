# Newton factors carried along the lambda path: the lasso
# CholFactor on the dual-space and Gram-space routes and the group-fusion H0
# factor cache. Each carry is compared with SSNAL_CHOL_CARRY=0 (a cold factor
# per lambda); SSNAL_CHOL_CARRY=reject makes every carried CholFactor fail its
# check, so the refactoring fallback runs. No timing thresholds.
.carry_fit <- function(flag, ..., budget = NA) {
  # The working-set lasso path does not use these factors.
  withr::with_envvar(c(SSNAL_CHOL_CARRY = flag, SSNAL_CHOL_REPAIR_BUDGET = budget, SSNAL_LASSO_DESIGN = "0"),
                     sparsenal(...))
}
.carry_sum <- function(fit, k) sum(sparsenal_diagnostics(fit)[[k]])
.carry_obj <- function(x, y, beta, a0, lam) {
  n <- length(y)
  vapply(seq_along(lam), function(j) {
    r <- y - a0[j] - drop(x %*% beta[, j])
    sum(r^2) / (2 * n) + lam[j] * sum(abs(beta[, j]))
  }, 0)
}
.carry_design <- function(n, p, seed) {
  set.seed(seed)
  z <- rnorm(n)
  x <- sqrt(0.5) * z + sqrt(0.5) * matrix(rnorm(n * p), n, p)
  y <- drop(x[, 1:10] %*% rep(1, 10)) / sqrt(10) + rnorm(n)
  list(x = x, y = y)
}
.gf_design <- function(seed, n = 300L, p = 40L) {
  set.seed(seed)
  x <- matrix(rnorm(n * p), n, p)
  beta <- rep(rep(c(0, 1, -1, 0.5), each = 5), each = 2)
  y <- drop(x %*% beta) + rnorm(n)
  D <- Matrix::sparseMatrix(i = rep(seq_len(p - 2), 2), j = c(seq_len(p - 2), seq_len(p - 2) + 2),
                            x = rep(c(-1, 1), each = p - 2), dims = c(p - 2, p))
  list(x = x, y = y, D = D, dg = rep(seq_len(p / 2 - 1), each = 2))
}

test_that("lasso dual-space path: the carried factor is repaired across lambdas", {
  d <- .carry_design(200L, 150L, 6411601)       # n < 3p: dual-space route
  on <- .carry_fit(NA, d$x, d$y)
  off <- .carry_fit("0", d$x, d$y)
  expect_equal(on$lambda, off$lambda)
  expect_equal(sum(on$certified), sum(off$certified))
  expect_lte(max(abs(as.matrix(on$beta) - as.matrix(off$beta))), 1e-7)
  fo <- .carry_obj(d$x, d$y, as.matrix(off$beta), off$a0, off$lambda)
  fn <- .carry_obj(d$x, d$y, as.matrix(on$beta), on$a0, on$lambda)
  expect_lte(max(abs(fn - fo) / fo), 1e-9)
  expect_lte(max(on$kkt), max(max(off$kkt), 1e-6))
  expect_gt(.carry_sum(on, "factor_carried"), 0)
  expect_equal(.carry_sum(off, "factor_carried"), 0)
  # Carried factors are repaired at the lambda boundaries instead of rebuilt.
  expect_gt(.carry_sum(on, "factor_repaired"), .carry_sum(off, "factor_repaired"))
  expect_lt(.carry_sum(on, "factor_refactored"), .carry_sum(off, "factor_refactored"))
  expect_equal(.carry_sum(on, "factor_carry_rejected"), 0)
})

test_that("lasso Gram-space path: carried factor gives the cold-factor fit", {
  d <- .carry_design(900L, 120L, 6411602)       # n >= 3p: Gram-space route
  on <- .carry_fit(NA, d$x, d$y)
  off <- .carry_fit("0", d$x, d$y)
  expect_equal(on$lambda, off$lambda)
  expect_equal(sum(on$certified), sum(off$certified))
  expect_lte(max(abs(as.matrix(on$beta) - as.matrix(off$beta))), 1e-7)
  expect_gt(.carry_sum(on, "factor_carried"), 0)
  expect_equal(.carry_sum(off, "factor_carried"), 0)
})

test_that("forced rejection is bitwise identical to the cold-factor path", {
  d <- .carry_design(200L, 150L, 6411603)
  rej <- .carry_fit("reject", d$x, d$y)
  off <- .carry_fit("0", d$x, d$y)
  expect_gt(.carry_sum(rej, "factor_carry_rejected"), 0)
  expect_equal(.carry_sum(rej, "factor_carry_rejected"), .carry_sum(rej, "factor_carried"))
  expect_identical(rej$beta, off$beta)
  expect_identical(rej$a0, off$a0)
  expect_identical(rej$kkt, off$kkt)
  expect_identical(rej$certified, off$certified)
  # Only the exact string "0" switches the carry off.
  odd <- .carry_fit("00", d$x, d$y)
  expect_gt(.carry_sum(odd, "factor_carried"), 0)
})

test_that("an exhausted repair budget falls back to fresh factorizations", {
  d <- .carry_design(200L, 150L, 6411604)
  on <- .carry_fit(NA, d$x, d$y)
  b0 <- .carry_fit(NA, d$x, d$y, budget = "0")
  off <- .carry_fit("0", d$x, d$y)
  expect_equal(.carry_sum(b0, "factor_repaired"), 0)
  expect_gt(.carry_sum(b0, "factor_refactored"), .carry_sum(on, "factor_refactored"))
  expect_equal(sum(b0$certified), sum(off$certified))
  expect_lte(max(abs(as.matrix(b0$beta) - as.matrix(off$beta))), 1e-7)
})

test_that("the carry check rejects a factor of a different matrix", {
  # A factor built from G + delta ||M|| u u', with u orthogonal to M^{-1} 1:
  # a check on the all-ones probe sees a zero residual for any delta; the
  # hashed +-1 probe must reject it.
  set.seed(6411605)
  x <- matrix(rnorm(200 * 100), 200, 100)
  G <- crossprod(x) / 200
  J <- c(2L, 5L, 9L, 20L, 33L, 47L, 60L, 88L); sig <- 50
  M <- G[J, J] + diag(1 / sig, length(J))
  w <- solve(M, rep(1, length(J)))
  u <- rnorm(length(J)); u <- u - sum(u * w) / sum(w * w) * w; u <- u / sqrt(sum(u^2))
  expect_lt(abs(sum((M %*% w) - 1)), 1e-10)
  expect_lte(sparsenal:::.chol_backward_error_probe(G, G, J, sig), 1e-13)
  for (delta in c(1e-8, 1e-4, 1e-1)) {
    Gf <- G
    Gf[J, J] <- Gf[J, J] + delta * norm(M, "2") * tcrossprod(u)
    expect_gt(sparsenal:::.chol_backward_error_probe(G, Gf, J, sig), 1e-10, label = paste("delta", delta))
  }
})

test_that("a failed append invalidates the factor", {
  # Appending a column already spanned (sigma huge, so the pivot vanishes)
  # fails; the engine then refactors instead of using the factor.
  set.seed(6411606)
  x <- matrix(rnorm(40 * 20), 40, 20); x[, 15] <- x[, 3]
  G <- crossprod(x)
  r <- sparsenal:::.chol_probe(G, 1e14, idx0 = c(3L, 8L), ops = rbind(c(1L, 15L)), rhs_seed = rnorm(20))
  expect_false(r$valid)
})

test_that("tall group fusion reuses cached H0 factors exactly, past the cache limit", {
  skip_if_not_installed("withr")
  withr::local_envvar(c(SSNAL_NO_GF_FACE = "1"))   # the earlier engines
  d <- .gf_design(6411606)   # a path whose sigmas overflow the cache
  # A zero byte budget leaves the minimum of three entries.
  on <- withr::with_envvar(c(SSNAL_GF_H0_CACHE_MB = "0"),
    .carry_fit(NA, d$x, d$y, penalty = "groupfused", D = d$D, d.groups = d$dg, nlambda = 20))
  off <- .carry_fit("0", d$x, d$y, penalty = "groupfused", D = d$D, d.groups = d$dg, nlambda = 20)
  hit <- .carry_sum(on, "gf_h0_cache_hit"); miss <- .carry_sum(on, "gf_h0_cache_miss")
  expect_gt(hit, 0)
  expect_lte(miss, 3)                                  # at most three cached factors
  expect_lte(hit + miss, .carry_sum(on, "ssnal_outer"))  # sigmas that overflowed the cache are not counted
  expect_equal(.carry_sum(off, "gf_h0_cache_hit") + .carry_sum(off, "gf_h0_cache_miss"), 0)
  expect_equal(.carry_sum(on, "factor_carried"), 0)    # lasso counters stay lasso-only
  expect_identical(on$beta, off$beta)
})

test_that("group-fused MCP and the sparse-design dense fallback use the cache exactly", {
  withr::local_envvar(c(SSNAL_GFMCP_NEWTON = "0"))      # counts work in the LLA stages
  skip_if_not_installed("withr")
  withr::local_envvar(c(SSNAL_NO_GF_FACE = "1"))   # the earlier engines
  d <- .gf_design(6411608)
  on <- .carry_fit(NA, d$x, d$y, penalty = "groupfusedmcp", D = d$D, d.groups = d$dg, nlambda = 20)
  off <- .carry_fit("0", d$x, d$y, penalty = "groupfusedmcp", D = d$D, d.groups = d$dg, nlambda = 20)
  expect_gt(.carry_sum(on, "gf_h0_cache_hit"), 0)
  expect_identical(on$beta, off$beta)
  set.seed(6411609)
  xs <- Matrix::rsparsematrix(300, 40, density = 0.4)   # Gram fill > 25%: dense fallback
  on <- .carry_fit(NA, xs, d$y, penalty = "groupfused", D = d$D, d.groups = d$dg, nlambda = 20)
  off <- .carry_fit("0", xs, d$y, penalty = "groupfused", D = d$D, d.groups = d$dg, nlambda = 20)
  expect_gt(.carry_sum(on, "gf_h0_cache_hit"), 0)
  expect_identical(on$beta, off$beta)
})
