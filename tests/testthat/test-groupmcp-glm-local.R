# Binomial group MCP stalls past the knot. One group of three nearly
# collinear columns carries a strong signal, so near the top of the path the
# group's norm is far past its knot (flat penalty) while every eigenvalue of
# its weighted block is below 1/gamma (logistic weights are small and the
# columns nearly collinear). The global minimizer of the nonconvex block model
# is then beta_g = 0, the segment toward it ascends, the line search fails at a
# point that is not stationary, and the cold restart replays the same
# trajectory. The local fallback of the cold restart (SSNAL_GROUPMCP_LOCAL)
# certifies these points. Seed: make_seed("task49", "regression-test", 200, 8,
# 0.02, 5, 1L) from analysis/_common.R (1L: make_seed deparses its arguments).

# names = TRUE: Sys.getenv() drops the names of a length-one result, and the
# restore loop below would then not run.
with_env <- function(vars, code) {
  old <- Sys.getenv(names(vars), unset = NA, names = TRUE)
  on.exit({
    for (key in names(old))
      if (is.na(old[[key]])) Sys.unsetenv(key) else do.call(Sys.setenv, as.list(old[key]))
  }, add = TRUE)
  do.call(Sys.setenv, as.list(vars))
  force(code)
}

local_stall_design <- function(seed = 1569570666L, n = 200, ng = 5) {
  set.seed(seed)
  z <- stats::rnorm(n)
  x1 <- sapply(1:3, function(i) z + 0.02 * stats::rnorm(n))
  x <- cbind(x1, matrix(stats::rnorm(n * 3 * (ng - 1)), n, 3 * (ng - 1)))
  y <- stats::rbinom(n, 1, stats::plogis(8 * z))
  list(x = x, y = y, groups = rep(seq_len(ng), each = 3))
}

test_that("binomial group MCP certifies points where the global block step ascends", {
  d <- local_stall_design()
  fit <- function() suppressWarnings(sparsenal(d$x, d$y, family = "binomial",
    penalty = "groupmcp", gamma_scale = "none", groups = d$groups, gamma = 3, nlambda = 30))
  # The fallback belongs to the engine used when glm_group_newton.h is off.
  f_off <- with_env(c(SSNAL_GLM_GROUP_NEWTON = "0", SSNAL_GROUPMCP_LOCAL = "0"), fit())
  f_on <- with_env(c(SSNAL_GLM_GROUP_NEWTON = "0"), fit())
  f_new <- fit()
  k <- seq_len(min(length(f_off$lambda), length(f_on$lambda)))
  expect_equal(f_on$lambda[k], f_off$lambda[k])

  # The mechanism: at points 2 to 4 only group 1 is nonzero, its standardized
  # norm is past the knot gamma lambda sqrt(3), and every eigenvalue of its
  # weighted, weighted-centered block is below 1/gamma.
  affected <- 2:4
  B <- as.matrix(f_on$beta)
  sdv <- apply(d$x, 2, function(v) sqrt(mean((v - mean(v))^2)))
  xs <- scale(d$x, scale = sdv)
  for (j in affected) {
    expect_identical(which(B[, j] != 0), 1:3)
    expect_gt(sqrt(sum((B[1:3, j] * sdv[1:3])^2)), 3 * sqrt(3) * f_on$lambda[j])
    cf <- as.matrix(coef(f_on))[, j]
    mu <- stats::plogis(drop(cf[1] + d$x %*% cf[-1]))
    w <- mu * (1 - mu)
    xg <- sweep(xs[, 1:3], 2, colSums(w * xs[, 1:3]) / sum(w))
    expect_lt(max(eigen(crossprod(xg, w * xg) / nrow(d$x), symmetric = TRUE)$values), 1 / 3)
  }

  # Without the fallback these points stall uncertified; with it they are
  # certified, at a lower objective, and the fallback is recorded.
  expect_true(all(!f_off$certified[affected]))
  expect_true(all(f_off$kkt[affected] > 1e-6))
  expect_true(all(f_on$certified[affected]))
  expect_true(all(f_on$kkt[affected] <= 1e-6))
  expect_true(all(f_new$certified[affected]))
  expect_equal(f_new$objective[affected], f_on$objective[affected], tolerance = 1e-7)
  expect_true(all(f_on$objective[affected] < f_off$objective[affected]))
  dg <- f_on$diagnostics
  expect_gt(sum(dg$groupmcp_local_attempted[affected]), 0)
  expect_gt(sum(dg$groupmcp_local_newton[affected] + dg$groupmcp_local_proxgrad[affected]), 0)
  expect_equal(sum(f_off$diagnostics$groupmcp_local_attempted), 0)

  # No certified point is lost, and points certified without the fallback keep
  # their objective to within the accuracy that tol = 1e-6 allows on this
  # nearly singular block (smallest weighted eigenvalue about 2e-5).
  both <- k[f_off$certified[k]]
  expect_true(all(f_on$certified[both]))
  expect_lt(max(abs(f_on$objective[both] - f_off$objective[both]) /
                pmax(abs(f_off$objective[both]), 1)), 1e-7)
})

# Poisson with low counts: the same stall past the knot, certified by the
# restricted Newton step. Seed: make_seed("task49", "poisson-search", 100L, -3,
# 2, 0.02, 1L).
poisson_stall_design <- function(seed, s, noise, n = 100) {
  set.seed(seed)
  z <- stats::rnorm(n)
  x <- cbind(sapply(1:3, function(i) z + noise * stats::rnorm(n)), matrix(stats::rnorm(n * 12), n, 12))
  list(x = x, y = stats::rpois(n, exp(-3 + s * z)), groups = rep(1:5, each = 3))
}

test_that("Poisson group MCP stall past the knot is certified by the Newton step", {
  d <- poisson_stall_design(1576825171L, 2, 0.02)
  fit <- function() suppressWarnings(sparsenal(d$x, d$y, family = "poisson",
    penalty = "groupmcp", gamma_scale = "none", groups = d$groups, gamma = 3, nlambda = 30))
  # The fallback belongs to the engine used when glm_group_newton.h is off.
  f_off <- with_env(c(SSNAL_GLM_GROUP_NEWTON = "0", SSNAL_GROUPMCP_LOCAL = "0"), fit())
  f_on <- with_env(c(SSNAL_GLM_GROUP_NEWTON = "0"), fit())
  f_new <- fit()
  j <- 3
  expect_false(f_off$certified[j])
  expect_gt(f_off$kkt[j], 1e-6)
  expect_true(f_on$certified[j])
  expect_true(f_new$certified[j])
  expect_equal(f_new$objective[j], f_on$objective[j], tolerance = 1e-7)
  expect_lt(f_on$objective[j], f_off$objective[j])
  expect_gt(f_on$diagnostics$groupmcp_local_newton[j], 0)
  both <- which(f_off$certified & f_on$certified)
  expect_true(all(f_on$certified[f_off$certified]))
  expect_lt(max(abs(f_on$objective[both] - f_off$objective[both]) /
                pmax(abs(f_off$objective[both]), 1)), 1e-7)
})

# The proximal-gradient step, through a direct call of the path engine from a
# perturbed start. The step is needed when the restricted Newton step does not
# apply (every group zero, or an indefinite restricted Hessian). sparsenal()
# starts every GLM group MCP path at the null-model intercept, the exact
# intercept at lambda_max, and in a search of 144 binomial and Poisson designs
# (gamma 1.5 to 3, a nearly collinear group) no path triggered this step from
# its own warm starts. The test therefore depends on the start a0_init = 0,
# 2.3 units from the null intercept log(mean(y)): the global step from there
# fails, the cold restart (from the same start) has no nonzero group, and the
# proximal-gradient step, a gradient step on the intercept at beta = 0,
# certifies the point. Seed: make_seed("task49", "poisson-search", 100L, -3, 1,
# 0.1, 2L).
test_that("the proximal-gradient step certifies a stalled lambda_max point", {
  d <- poisson_stall_design(299660886L, 1, 0.1)
  ns <- asNamespace("sparsenal")
  spec <- ns$glm_family_spec(stats::poisson())
  n <- length(d$y); w <- rep(1, n); off <- rep(0, n)
  s <- ns$standardize_inputs(d$x, d$y, TRUE, w)
  a0_null <- ns$.glm_null_intercept(d$y, spec, w, off)
  expect_equal(a0_null, log(mean(d$y)), tolerance = 1e-8)
  lam <- suppressWarnings(sparsenal(d$x, d$y, family = "poisson", penalty = "groupmcp", gamma_scale = "none",
    groups = d$groups, gamma = 3, nlambda = 30))$lambda[1:2]
  run <- function(a0_init) ns$glm_group_mcp_path_cpp(s$Xs, as.double(d$y), w, off, spec$code,
    spec$theta, spec$var_power, lam, d$groups - 1L, rep(sqrt(3), 5), 3, 1e-6, 200L, a0_init, NULL)
  r_off <- with_env(c(SSNAL_GROUPMCP_LOCAL = "0"), run(0))
  r_on <- run(0)
  r_null <- with_env(c(SSNAL_GROUPMCP_LOCAL = "0"), run(a0_null))
  # From the null intercept no fallback is needed.
  expect_lte(r_null$kkt[1], 1e-6)
  # From a0 = 0 the point stalls without the fallback and is certified with it.
  # Whether it stalls depends on rounding (it does not with RcppEigen 0.5).
  stalled <- r_off$kkt[1] > 1e-6
  expect_lte(r_on$kkt[1], 1e-6)
  # The objective is not convex, and on some platforms the fit from a0 = 0 is
  # certified at a stationary point with nonzero groups.
  if (all(r_on$beta[, 1] == 0)) expect_equal(r_on$a0[1], a0_null, tolerance = 1e-8)
  if (stalled) expect_gt(r_on$diagnostics$groupmcp_local_proxgrad[1], 0)
  expect_equal(r_on$diagnostics$groupmcp_local_newton[1], 0)
})
