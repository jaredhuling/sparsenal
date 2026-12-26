# Group MCP on near-saturated, rank-deficient designs (November 2026).
# On a spline design (797 x 703, 90 orthonormal groups, an exact two-dimensional
# null space) the small-lambda points of a group MCP path were left uncertified:
# block coordinate descent ran to its sweep cap with a stationarity residual of
# 4e-3 (the restricted Hessian was indefinite, and Newton steps were taken only
# when it was positive definite), and the local-model gap was infinite because
# the projection off the unpenalized columns failed when those columns were
# linearly dependent. Seeds: 20261102 + 1800 (task 18h) + the case index.

# Groups orthonormal within (centered, X_g'X_g = n I) whose spans share one
# direction: an exact null direction of the design across groups 1 to 3.
.gmcp_null_design <- function(seed, n = 60, ng = 14, k = 4) {
  set.seed(seed)
  Z <- matrix(rnorm(n * ng * k), n, ng * k)
  Z[, k + 1] <- Z[, 1] + Z[, 2 * k + 1]
  grp <- rep(seq_len(ng), each = k); X <- Z
  for (g in seq_len(ng)) { j <- which(grp == g); X[, j] <- sqrt(n) * qr.Q(qr(scale(Z[, j], scale = FALSE))) }
  y <- drop(X[, 1:(3 * k)] %*% rnorm(3 * k, sd = 0.5)) + rnorm(n)
  list(X = X, y = y, grp = grp)
}

# Additive cubic spline bases of correlated covariates, two of them
# compositional (exact linear dependencies between groups), each group's basis
# orthonormalized: a small version of the design of the report.
.gmcp_spline_design <- function(seed, n = 120, d = 17, rho = 0.8) {
  set.seed(seed)
  f <- rnorm(n); U <- pnorm(sqrt(rho) * f + sqrt(1 - rho) * matrix(rnorm(n * d), n, d))
  U[, 3] <- 1 - U[, 1] - U[, 2]; U[, 5] <- 2 - U[, 4]
  basis <- function(x) { kn <- quantile(x, c(0.25, 0.5, 0.75))
    cbind(x, x^2, x^3, pmax(x - kn[1], 0)^3, pmax(x - kn[2], 0)^3, pmax(x - kn[3], 0)^3) }
  X <- NULL
  for (j in seq_len(d)) X <- cbind(X, sqrt(n) * qr.Q(qr(scale(basis(U[, j]), scale = FALSE))))
  y <- sin(2 * pi * U[, 1]) + U[, 4]^2 + 0.5 * U[, 6] + rnorm(n, sd = 0.5)
  list(X = X, y = y, grp = rep(seq_len(d), each = 6))
}

test_that("the local-model gap is finite when the unpenalized columns are linearly dependent", {
  z <- .gmcp_null_design(20261102L + 1800L + 1L)
  G <- max(z$grp)
  f0 <- sparsenal(z$X, z$y, penalty = "groupmcp", groups = z$grp, group.weights = rep(1, G),
                  standardize = FALSE, nlambda = 2)
  lam <- f0$lambda[1] * exp(seq(0, log(0.01), length.out = 12))
  f <- sparsenal(z$X, z$y, penalty = "groupmcp", gamma = 3, groups = z$grp, group.weights = rep(1, G),
                 lambda = lam, standardize = FALSE, tol = 1e-6)
  # the small-lambda points leave groups 1 to 3 past their knots (unpenalized)
  nr <- sqrt(rowsum(f$beta[, 12]^2, z$grp)[, 1])
  expect_true(all(nr[1:3] >= 3 * lam[12]))
  expect_true(all(is.finite(f$local_gap)))
  expect_true(all(f$certified))
  expect_true(all(f$kkt <= 1e-6) && all(f$local_gap <= 1e-6))
})

test_that("block CD with a short sweep budget is rescued at indefinite active sets", {
  z <- .gmcp_spline_design(20261102L + 1800L + 2L)
  G <- max(z$grp); n <- nrow(z$X)
  s <- .gaussian_standardize(z$X, z$y, FALSE, NULL)
  A <- s$Xs / sqrt(n); b <- s$yc / sqrt(n)
  lmax <- max(sqrt(rowsum(drop(crossprod(A, b))^2, z$grp)[, 1]))
  lam <- lmax * exp(seq(0, log(0.01), length.out = 12))
  # max_sweeps = 1000: the rescue starts after 200 sweeps at a point (a fifth
  # of the budget); without it block CD ends uncertified at several points
  r <- group_mcp_bcd_path_cpp(A, b, lam, group_id = z$grp - 1L, weights = rep(1, G),
                              gamma = 3, tol = 1e-6, max_sweeps = 1000L)
  expect_true(all(r$kkt <= 1e-6))
  expect_true(all(r$iter < 1000L))
  # the package's objective-scale certificate also passes at every point
  cert <- .coef_certify_gaussian(A, s, b, lam, r$beta, r$kkt,
                                 .coef_args("groupmcp", ncol(A), z$grp - 1L, rep(1, G), gamma = 3),
                                 1e-6, polish = FALSE)
  expect_true(all(is.finite(cert$gap)) && all(cert$gap <= 1e-6))
})
