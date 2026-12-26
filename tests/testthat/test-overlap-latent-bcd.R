# The latent (overlapping) Gaussian group lasso runs exact block coordinate
# descent on the implicit expanded design (gaussian_group_bcd.h with a column
# map); SSNAL_LATENT_BCD=0 keeps the SSNAL / sieve routes for A/B comparison.

.latent_env <- function(value, code) {
  old <- Sys.getenv("SSNAL_LATENT_BCD", unset = NA)
  if (is.na(value)) Sys.unsetenv("SSNAL_LATENT_BCD") else Sys.setenv(SSNAL_LATENT_BCD = value)
  on.exit(if (is.na(old)) Sys.unsetenv("SSNAL_LATENT_BCD") else Sys.setenv(SSNAL_LATENT_BCD = old))
  force(code)
}
.exact_std <- function(x) {
  x <- sweep(x, 2, colMeans(x), "-")
  sweep(x, 2, sqrt(colMeans(x^2)), "/")
}
.gnorm_mat <- function(gamma, gid) apply(as.matrix(gamma), 2, function(g) sqrt(as.numeric(rowsum(g^2, gid))))
.latent_grid <- function(x, y, G, ratio, nl = 20L) {
  Z <- x[, unlist(G), drop = FALSE]; gid <- rep(seq_along(G), lengths(G))
  s <- drop(crossprod(Z, y)) / nrow(x)
  lmax <- max(sqrt(as.numeric(rowsum(s^2, gid))) / sqrt(lengths(G)))
  exp(seq(log(lmax), log(ratio * lmax), length.out = nl))
}

test_that("the latent group lasso uses block CD, certifies every point and matches SSNAL", {
  set.seed(672117806)   # make_seed("t30c", "latent-bcd-route"), analysis/_common.R
  n <- 300; p <- 60
  G <- lapply(seq(1, p - 9, by = 5), function(s) s:(s + 9))   # windows of 10, step 5
  x <- matrix(rnorm(n * p), n, p)
  y <- drop(x %*% c(rnorm(10), rep(0, p - 10))) + rnorm(n, sd = 2)
  fit <- .latent_env(NA, sparsenal(x, y, penalty = "group", groups = G, nlambda = 30,
                                   lambda.min.ratio = 1e-3))
  ref <- .latent_env("0", sparsenal(x, y, penalty = "group", groups = G, lambda = fit$lambda))
  expect_true(all(fit$diagnostics$solver_route == "block-cd"))
  expect_false(any(ref$diagnostics$solver_route == "block-cd"))
  expect_true(all(fit$certified))
  expect_true(all(fit$kkt <= 1e-6))
  expect_true(all(fit$gap <= 1e-6))
  expect_false(any(fit$polished))
  rel <- abs(fit$objective - ref$objective) / abs(ref$objective)
  expect_lt(max(rel), 1e-7)
  # beta = S gamma reconstructs the physical coefficients
  m <- sparsenal:::build_overlap_map(G, p)
  expect_equal(as.matrix(fit$beta), apply(as.matrix(fit$gamma), 2, m$scatter), tolerance = 1e-12)
})

# What the certificate guarantees for a loose fit (tol) against a tightly solved
# one (tol 1e-10) on exactly standardized data, where the engine scale is
# A = x / sqrt(n), b = y / sqrt(n):
# - objective: the relative duality gap bounds the relative excess objective,
#   so F_loose - F_tight <= (tol + 1e-10) F_loose at every point;
# - support: the certificate bounds no coefficient, so supports are compared
#   only for groups above a margin. The stationarity residual is measured in
#   units of s = 1 + max|gamma| + max|A'b| and accepted at tol; a group whose
#   norm exceeds 10 tol s (ten accepted residuals) is above the stopping
#   resolution, and must then be nonzero in both fits. Groups below it may
#   differ (a group of norm 4.9e-6 at tol 1e-5 on a large design).
.check_against_tight <- function(loose, tight, x, y, gid, tol) {
  expect_true(all(loose$certified))
  expect_true(all(loose$objective - tight$objective <= (tol + 1e-10) * loose$objective))
  gl <- .gnorm_mat(loose$gamma, gid); gt <- .gnorm_mat(tight$gamma, gid)
  s <- 1 + apply(abs(as.matrix(tight$gamma)), 2, max) + max(abs(crossprod(x, y))) / nrow(x)
  margin <- matrix(10 * tol * s, nrow(gt), ncol(gt), byrow = TRUE)
  expect_false(any(gt > margin & gl == 0))
  expect_false(any(gl > margin & gt == 0))
}

test_that("at tol 1e-4 the latent fit agrees with the tightly solved path (random overlap)", {
  # Random-groups design (n = 500, p = 200, 200 random groups of 5 to
  # 15). The generator set make_seed("t27", "random", "gaussian") and then
  # reset the stream with make_seed("t27", "random-groups") before drawing the
  # groups, so only the second seed determines the data.
  n <- 500; p <- 200
  set.seed(623147327)    # make_seed("t27", "random-groups"), analysis/_common.R
  G <- lapply(1:200, function(g) sort(sample(p, sample(5:15, 1))))
  b <- numeric(p)
  act <- unique(unlist(G[c(1, 3, length(G) %/% 2)]))
  b[act] <- rnorm(length(act))
  x <- matrix(rnorm(n * p), n, p)
  y <- drop(x %*% b) + rnorm(n, sd = 2)
  x <- .exact_std(x); y <- y - mean(y)
  lam <- .latent_grid(x, y, G, 1e-2)
  gid <- rep(seq_along(G), lengths(G))
  loose <- .latent_env(NA, sparsenal(x, y, penalty = "group", groups = G, lambda = lam, tol = 1e-4))
  tight <- .latent_env(NA, sparsenal(x, y, penalty = "group", groups = G, lambda = lam, tol = 1e-10))
  .check_against_tight(loose, tight, x, y, gid, 1e-4)
})

test_that("at tol 1e-4 the latent fit agrees with the tightly solved path (main effects and interactions)", {
  # Simulated design with the latent group structure of the diabetes overlap
  # study: 10 main effects (correlated, heavy tailed; four of them correlated
  # 0.85) and their 45 products, with groups {j} and {j, k, jk}. At tol 1e-4
  # the former SSNAL route kept a latent group of norm 0.081, above the margin
  # (0.03 to 0.05), that is zero in the tight solution.
  set.seed(713758760)    # make_seed("t30c", "anc-sim", 24L), analysis/_common.R
  n <- 442; q <- 10
  S <- 0.3^abs(outer(1:q, 1:q, "-")); S[5:8, 5:8] <- 0.85; diag(S) <- 1
  X0 <- .exact_std((matrix(rnorm(n * q), n, q) %*% chol(S)) * matrix(stats::rexp(n * q) + 0.2, n, q))
  pr <- t(utils::combn(q, 2))
  x <- .exact_std(cbind(X0, X0[, pr[, 1]] * X0[, pr[, 2]]))
  inter <- q + seq_len(nrow(pr))
  G <- c(as.list(seq_len(q)), lapply(seq_along(inter), function(r) c(pr[r, 1], pr[r, 2], inter[r])))
  G <- lapply(G, as.integer)
  b <- numeric(ncol(x)); b[c(2, 3, 4, 9)] <- c(25, 20, 15, 30); b[c(5, 6)] <- c(10, -10)
  b[inter[c(3, 12, 30)]] <- c(8, -6, 5)
  y <- drop(x %*% b) + rnorm(n, sd = 55); y <- y - mean(y)
  lam <- .latent_grid(x, y, G, 1e-2)
  gid <- rep(seq_along(G), lengths(G))
  loose <- .latent_env(NA, sparsenal(x, y, penalty = "group", groups = G, lambda = lam, tol = 1e-4))
  tight <- .latent_env(NA, sparsenal(x, y, penalty = "group", groups = G, lambda = lam, tol = 1e-10))
  .check_against_tight(loose, tight, x, y, gid, 1e-4)
})

test_that("an unpenalized latent group stays on the previous route", {
  # A weight-0 latent group holding two identical columns: the exact block
  # solve with zero penalty and a singular block Gram is not reliable (it
  # returns NaN here), so such fits keep the previous SSNAL route, with the
  # same result as SSNAL_LATENT_BCD=0.
  set.seed(39922317)     # make_seed("t30c", "zero-weight-group"), analysis/_common.R
  n <- 200; p <- 50
  x <- matrix(rnorm(n * p), n, p); y <- drop(x[, 1:8] %*% rnorm(8)) + rnorm(n, sd = 2)
  x[, 2] <- x[, 1]
  G <- c(list(1:5), lapply(seq(6, p - 9, by = 5), function(s) s:(s + 9)))
  gw <- c(0, rep(sqrt(10), length(G) - 1))
  lam <- exp(seq(log(0.5), log(0.002), length.out = 15))
  fit <- suppressWarnings(.latent_env(NA, sparsenal(x, y, penalty = "group", groups = G,
                                                    group.weights = gw, lambda = lam)))
  off <- suppressWarnings(.latent_env("0", sparsenal(x, y, penalty = "group", groups = G,
                                                     group.weights = gw, lambda = lam)))
  expect_false(any(fit$diagnostics$solver_route == "block-cd"))
  expect_true(all(is.finite(as.matrix(fit$gamma))))
  expect_identical(as.matrix(fit$gamma), as.matrix(off$gamma))
  expect_identical(fit$certified, off$certified)
})
