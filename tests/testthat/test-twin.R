brute_prox <- function(z, t, tau, rho) {
  # global argmin of 0.5*(b-z)^2 + t*rho(b) on a dense grid + the 0 candidate
  # A 50k grid is finer than the 5e-4 assertion tolerance even in the widest
  # interval below; the former 400k grid added tens of CRAN seconds without
  # changing which global basin wins.
  bg <- seq(0, abs(z) + 3 * t / tau + 5 * tau, length.out = 50000)
  L  <- 0.5 * (bg - abs(z))^2 + t * vapply(bg, rho, numeric(1))
  b  <- bg[which.min(L)]
  if (0.5 * abs(z)^2 <= min(L)) b <- 0
  sign(z) * b
}
rho_a <- function(tau) { m <- 4*tau/3; d <- 32*tau/27
  function(b) if (b == 0) 0 else if (b <= m) 1 - ((b - tau)/tau)^2 else d / b }
rho_b <- function(tau) { m <- 1.5*tau; d <- 2*tau
  function(b) if (b == 0) 0 else if (b < m) 1 - ((b - tau)/tau)^2
              else if (b <= d) ((b - d)/tau)^2 + 0.5 else 0.5 }
rho_e <- function(tau) function(b) { u <- exp(-b/tau); u * (1 - u) }

test_that("TWIN prox matches the brute-force global argmin (all variants, incl. t > tau^2/2)", {
  skip_on_cran()
  for (cfg in list(list(v=0L, tau=0.5, rho=rho_a), list(v=1L, tau=0.5, rho=rho_b),
                   list(v=2L, tau=0.5, rho=rho_e),
                   list(v=0L, tau=0.15, rho=rho_a),   # t > tau^2/2 regime below
                   list(v=1L, tau=0.15, rho=rho_b), list(v=2L, tau=0.15, rho=rho_e))) {
    rho <- cfg$rho(cfg$tau)
    for (t in c(0.005, 0.05, 0.3)) {                  # spans t <, ~, >> tau^2/2
      arg <- c(0.01, 0.1, 0.3, 0.7, 1.5, 4.0, -0.4, -2.0)
      got <- sparsenal:::.twin_prox_check(arg, variant = cfg$v, tau = cfg$tau, t = t)
      ref <- vapply(arg, brute_prox, numeric(1), t = t, tau = cfg$tau, rho = rho)
      expect_equal(got$prox, ref, tolerance = 5e-4,
                   label = sprintf("v=%d tau=%g t=%g", cfg$v, cfg$tau, t))
    }
  }
})
test_that("TWIN prox Jacobian matches central differences on the active set", {
  for (v in 0:2) {
    tau <- 0.5; t <- 0.05; h <- 1e-6
    arg <- c(0.3, 0.7, 1.5, 4.0, -2.0)
    got <- sparsenal:::.twin_prox_check(arg, variant = v, tau = tau, t = t)
    num <- vapply(arg, function(a) {
      p1 <- sparsenal:::.twin_prox_check(a + h, variant = v, tau = tau, t = t)$prox
      p0 <- sparsenal:::.twin_prox_check(a - h, variant = v, tau = tau, t = t)$prox
      (p1 - p0) / (2 * h) }, numeric(1))
    keep <- got$prox != 0 & abs(num) > 1e-8       # skip the selection jump itself
    expect_equal(got$jac[keep], num[keep], tolerance = 1e-3)
  }
})
test_that("TWIN Gaussian path: KKT-clean, sparse-to-dense, lambda_max gives the zero model", {
  set.seed(9); n <- 200; p <- 80; s <- 6
  X <- matrix(rnorm(n * p), n, p) %*% diag(runif(p, 0.5, 2))
  act <- sort(sample(p, s)); bt <- numeric(p); bt[act] <- runif(s, .5, 2) * sample(c(-1, 1), s, TRUE)
  y <- as.numeric(X %*% bt + rnorm(n, sd = 0.5))
  for (pen in c("twin.a", "twin.b")) {
    fit <- sparsenal(X, y, penalty = pen, tau = 0.15, nlambda = 10, tol = 1e-7)
    expect_lt(max(fit$kkt), 1e-6); expect_false(anyNA(fit$kkt))
    nz1 <- sum(as.numeric(fit$beta[, 1]) != 0)
    expect_equal(nz1, 0) # certified zero-model head
    expect_gt(sum(as.numeric(fit$beta[, ncol(fit$beta)]) != 0), 0) # path densifies
  }
})

# ---------------------------------------------------------------------------
# Matched-objective gate vs the reference `twin` package (Gaussian).
#
# CALIBRATED CONVENTION (verified EMPIRICALLY by a stationarity check, not
# assumed).  `twin` fits with standardize = TRUE, intercept = TRUE (flag 3 in
# its DataStd.h): it standardizes X to POPULATION-sd columns AND scales y by
# scaleY = sd_n(y - mean y).  Its internal lambda is ilambda = lambda * n /
# scaleY, and its penalty acts on the FULLY standardized coefficient
# b_std_j = beta_j * sd_j / scaleY (both X and y standardized).  Recovering to
# the original scale, the objective `twin` actually minimizes is (up to a
# positive constant that does not move the argmin)
#
#     objB(a0, beta) = (1/2n) RSS + (lambda * scaleY) *
#                       sum_j rho( |beta_j| * sd_j / scaleY ) .
#
# Stationarity evidence (twin.a, seed 123, correlated non-unit-variance design,
# mid lambda k = 20, gradient by central differences at twin's OWN solution):
#   * raw y (scaleY = 6.29):  max|grad_active| under objB = 2.8e-9 (STATIONARY);
#     under objA (= (1/2n)RSS + lambda * sum rho(|beta_j| sd_j), i.e. the naive
#     "penalize beta*sd, identity lambda") = 1.4e-1 (NOT stationary).  So the
#     scaleY factor in BOTH the weight and the penalty argument is real.
#   * y scaled to unit population sd (scaleY = 1): objA and objB coincide and
#     both give max|grad_active| = 4.3e-10 (STATIONARY).
#
# sparsenal's TWIN engine standardizes X to population sd but only CENTERS y, so
# it minimizes  (1/2n) RSS + lambda_ss * sum_j rho(|beta_j| * sd_j)  = objA.  It
# CANNOT represent objB's sd_j/scaleY penalty argument through lambda alone
# (rho is non-homogeneous).  The lambda BRIDGE that makes both solvers minimize
# the IDENTICAL objective is therefore to remove scaleY entirely: rescale y to
# unit population sd (scaleY = 1) before fitting BOTH.  Then objB = objA and the
# lambda map is the IDENTITY (lambda_ss = tw$lambda[k]).  Verified: sparsenal at
# lambda = tw$lambda[k] reaches objA gaps of ~1e-16 (twin.a/twin.b, machine
# precision) vs twin.
# ---------------------------------------------------------------------------
test_that("TWIN Gaussian reaches an objective no worse than the twin package (matched objective, general design)", {
  skip_if_not_installed("twin")
  skip_on_cran() # external nonconvex oracle; prox/Jacobian/KKT gates run above
  set.seed(123); n <- 200; p <- 60; s <- 5; tau <- 0.15
  Z <- matrix(rnorm(n * p), n, p); common <- rnorm(n)
  X <- (Z + 0.7 * common) %*% diag(runif(p, 0.2, 3))
  act <- sort(sample(p, s)); bt <- numeric(p); bt[act] <- runif(s, .5, 2) * sample(c(-1, 1), s, TRUE)
  y <- as.numeric(X %*% bt + rnorm(n, sd = 0.5))
  # Lambda bridge: rescale y to unit population sd so scaleY = 1 and the two
  # solvers minimize the IDENTICAL objA objective (see header block).
  y <- (y - mean(y)) / sqrt(sum((y - mean(y))^2) / n)
  sdj <- sqrt(colSums(scale(X, center = TRUE, scale = FALSE)^2) / n)  # population col sd
  rho <- local({ m <- 4 * tau / 3; d <- 32 * tau / 27
    function(b) if (b == 0) 0 else if (b <= m) 1 - ((b - tau)/tau)^2 else d / b })

  tw <- twin::twin(X, y, penalty = "twin.a", tau = tau, family = "gaussian",
                   nlambda = 40, tol = 1e-10, maxit = 100000L)   # CONVERGED reference
  k <- 20; lam <- tw$lambda[k]
  # twin CONVERGED (did NOT early-exit): full lambda grid returned, no early
  # break at/ before column k, no NA/divergence, and niter well under the cap.
  expect_gte(length(tw$lambda), 40)
  expect_gte(tw$last, k)
  expect_false(anyNA(as.matrix(tw$beta)))
  expect_lt(max(tw$niter), 100000L)

  # obj = objA (== objB at scaleY = 1): (1/2n) RSS + lam * sum rho(|beta_j| sd_j)
  obj <- function(a0, beta) {
    r <- y - a0 - X %*% beta
    as.numeric(0.5 / n * sum(r^2) + lam * sum(vapply(abs(beta) * sdj, rho, numeric(1))))
  }
  fit <- sparsenal(X, y, penalty = "twin.a", tau = tau, lambda = lam, tol = 1e-8)
  o_tw <- obj(tw$beta[1, k], as.numeric(tw$beta[-1, k]))
  o_ss <- obj(fit$a0, as.numeric(fit$beta))
  expect_lte(o_ss, o_tw + 1e-6)                 # NEVER compare coefficients (non-convex)
  expect_lt(max(fit$kkt), 1e-6); expect_false(anyNA(fit$kkt))
})
