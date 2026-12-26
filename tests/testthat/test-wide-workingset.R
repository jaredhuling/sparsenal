# Wide-path working-set growth: route equivalence on a correlated design.
# The dense dual path (solver = "cg" bypasses the p>3000 wide gate) is the
# independent reference. It is run at a tighter tolerance, because at the
# default its own coefficients are off by more than the bound checked here.

make_ar1 <- function(n, p, rho, k = 10, seed = 7) {
  set.seed(seed)
  Z <- matrix(rnorm(n * p), n, p)
  X <- Z
  for (j in 2:p) X[, j] <- rho * X[, j - 1] + sqrt(1 - rho^2) * Z[, j]
  b <- numeric(p); b[sample(p, k)] <- rnorm(k)
  list(X = X, y = as.numeric(X %*% b + rnorm(n)))
}

test_that("wide path matches dense-path oracle on correlated design", {
  d <- make_ar1(100, 3100, rho = 0.9)
  f0 <- sparsenal(d$X, d$y)            # wide path (p > 3000, p > 2n)
  lam <- f0$lambda[seq_len(min(30, length(f0$lambda)))]
  f_wide  <- sparsenal(d$X, d$y, lambda = lam)
  f_dense <- sparsenal(d$X, d$y, lambda = lam, control = list(solver = "cg"), tol = 1e-9)
  expect_false(identical(f_wide$solver_route, f_dense$solver_route) &&
                 identical(f_wide$beta, f_dense$beta))   # two different solvers
  expect_lt(max(abs(f_wide$beta - f_dense$beta)), 1e-6)
})
