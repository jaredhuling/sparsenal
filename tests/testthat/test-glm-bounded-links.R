# Bounded-domain GLM links and the null-intercept (a0_init) path seed.
#
# Four native links put mu on a degenerate variance = 0 boundary when the warm
# intercept starts at a0 = 0: binomial/log (mu = 1), poisson/identity (mu = 0),
# poisson/sqrt (mu = 0), Gamma/identity (mu = 0). The C++ path drivers used to
# hardcode the first-lambda warm intercept to 0, so the IRLS working weights blew
# up (Inf/NaN) and the solver was stuck at the all-zero degenerate iterate -- the
# whole path came back a0 = 0, beta = 0.
#
# The fix computes a LINK-VALID null intercept in R (.glm_null_intercept, the same
# interior-init IRLS used for lambda_max) and threads it into both C++ path drivers
# (glm_solve_path_cpp / glm_sieve_path_cpp) as a0_init. These tests pin that the
# bounded links now fit a NON-degenerate path with a sane head intercept
# (a0[1] ~ family$linkfun(mean(y)) -- the null fit at lambda_max), and that the
# head (lambda_max) solution is KKT-clean.
#
# The convex lasso links now include their domain normals in an observation-
# space solve. These tests require certification of the entire path. The
# interior score below is only used at the strictly interior null fit.

# family-aware relative inactive-set KKT violation at path point k, in the engine's
# standardized 1/n gradient space: g = Xs^T W (y - mu) (mu_eta/var) / n. For an
# inactive coefficient optimality requires |g_j| <= lambda.
glm_bounded_inact_kkt <- function(fit, X, y, fam, k) {
  b <- fit$beta[, k]; a0 <- fit$a0[k]; lam <- fit$lambda[k]
  eta <- a0 + as.numeric(X %*% b); mu <- fam$linkinv(eta)
  me <- fam$mu.eta(eta); v <- fam$variance(mu)
  g <- as.numeric(crossprod(scale(X), (y - mu) * me / v)) / length(y)
  inact <- abs(b) < 1e-8
  if (!any(inact)) return(-Inf)
  max(abs(g[inact]) - lam) / (1 + lam)
}

mk_bounded <- function(n, p, fam, seed = 1) {
  set.seed(seed)
  X <- scale(matrix(rnorm(n * p), n, p))
  b <- numeric(p); b[1:3] <- c(.3, -.2, .25)
  eta <- 1.2 + as.numeric(X %*% b); mu <- fam$linkinv(eta)
  y <- switch(fam$family,
    binomial = rbinom(n, 1, pmin(pmax(mu, 1e-3), 1 - 1e-3)),
    poisson  = rpois(n, pmax(mu, .05)),
    Gamma    = rgamma(n, shape = 2, scale = pmax(mu, .05) / 2))
  list(X = X, y = y)
}

test_that("bounded-domain links fit non-degenerately with a sane head intercept", {
  skip_on_cran()
  # poisson/identity, poisson/sqrt, Gamma/identity all have an interior mean for
  # this data (mean(y) > 0), so a0_init lifts mu off the variance = 0 boundary and
  # the path fits with beta_max > 0 and a head intercept matching the null fit.
  cases <- list(
    list(fam = poisson(link = "identity")),
    list(fam = poisson(link = "sqrt")),
    list(fam = Gamma(link = "identity"))
  )
  for (cs in cases) {
    fam <- cs$fam
    d <- mk_bounded(500, 50, fam)
    fit <- sparsenal(d$X, d$y, family = fam, nlambda = 30)
    label <- paste(fam$family, fam$link, sep = "/")

    # non-degenerate: the path leaves the all-zero solution somewhere.
    expect_gt(max(abs(fit$beta)), 1e-2, label = paste0(label, " beta_max"))
    # head intercept matches the link-valid null fit (a0 at lambda_max).
    expect_equal(fit$a0[1], fam$linkfun(mean(d$y)), tolerance = 1e-2,
                 label = paste0(label, " a0[1]"))
    # head (lambda_max) solution is KKT-clean: beta = 0 there, no inactive
    # coordinate violates stationarity.
    expect_lte(glm_bounded_inact_kkt(fit, d$X, d$y, fam, 1L), 1e-3)
    expect_true(all(is.finite(fit$a0)))
    expect_true(all(is.finite(fit$beta)))
    expect_true(all(fit$certified))
  }
})

test_that("binomial/log fits non-degenerately on non-saturated data", {
  skip_on_cran()
  # binomial/log needs eta = log(mu) <= 0; build data with a negative intercept so
  # the null mean is strictly inside (0, 1) (a saturated all-success sample puts
  # mu = 1 on the boundary, where the link is genuinely degenerate). The head
  # intercept must then match the link-valid null fit.
  set.seed(7)
  n <- 600; p <- 40
  X <- scale(matrix(rnorm(n * p), n, p))
  b <- numeric(p); b[1:3] <- c(.25, -.2, .2)
  eta <- -0.8 + as.numeric(X %*% b)
  mu <- exp(pmin(eta, -1e-3))
  y <- rbinom(n, 1, pmin(pmax(mu, 1e-3), 1 - 1e-3))
  fam <- binomial(link = "log")
  fit <- sparsenal(X, y, family = fam, nlambda = 40)

  expect_gt(max(abs(fit$beta)), 1e-2)
  expect_equal(fit$a0[1], log(mean(y)), tolerance = 1e-2)
  expect_lte(glm_bounded_inact_kkt(fit, X, y, fam, 1L), 1e-3)
  expect_true(all(is.finite(fit$a0)))
  expect_true(all(is.finite(fit$beta)))
  expect_true(all(fit$certified))
})

test_that("a0_init default leaves canonical-link paths unchanged", {
  # a0_init defaults to 0.0 at the C++ layer; the R fit always passes the null
  # intercept. For canonical links (logit code 3, poisson/log code 7) the solver
  # converges to that same null intercept at lambda_max anyway, so the path must be
  # objective-identical whether seeded from 0 or from the null intercept. Pin that
  # the explicit a0_init = 0 path and the null-intercept path agree to solver tol.
  for (cs in list(c("binomial", "logit"), c("poisson", "log"))) {
    fam <- do.call(cs[1], list(link = cs[2]))
    spec <- sparsenal:::glm_family_spec(fam)
    d <- mk_bounded(400, 30, fam)
    xs <- scale(d$X); y <- as.double(d$y)
    n <- length(y); w <- rep(1.0, n); off <- rep(0.0, n)
    lmax <- sparsenal:::glm_lambda_max(xs, y, spec, w, off)
    lam <- lmax * exp(seq(0, log(1e-3), length.out = 25))
    a0n <- sparsenal:::.glm_null_intercept(y, spec, w, off)
    args <- list(xs, y, w, off, code = spec$code, theta = spec$theta,
                 var_power = spec$var_power, lambda = lam, sigma_init = 1,
                 solver_code = 1L, tol = 1e-8, max_irls = 100L, max_outer = 200L,
                 max_inner = 50L, sigma_scale = 1.5, sigma_max = 1e6,
                 glm_method = 1L)
    p0 <- do.call(sparsenal:::glm_solve_path_cpp, c(args, list(a0_init = 0.0)))
    pn <- do.call(sparsenal:::glm_solve_path_cpp, c(args, list(a0_init = a0n)))
    expect_lt(max(abs(p0$beta - pn$beta)), 1e-6)
    expect_lt(max(abs(p0$a0 - pn$a0)), 1e-6)
  }
})
