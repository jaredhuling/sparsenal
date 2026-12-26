# The weighted Gram of a frozen-weight window (GlmWindowGram in
# inst/include/glm_cd_inner.h) serves the restricted Newton steps of the GLM
# coordinate descent solves and, on tall reduced designs, a covariance-form
# active cycle; the second pass of a refuted path stop continues from the
# first pass instead of restarting. Each is checked against its off switch:
# the certified path must be the same to precision.

wg_fit <- function(env, ...) withr::with_envvar(env, suppressWarnings(sparsenal(...)))
wg_rel <- function(a, b) max(abs(a$diagnostics$objective - b$diagnostics$objective) /
                               pmax(1, abs(b$diagnostics$objective)))
# Check mode (SSNAL_GLM_WGRAM_CHECK=1) compares, on every use, the reused
# Gram with one formed afresh from the current weighted design, each
# covariance-form gradient and Anderson objective change with the same
# quantity formed from a fresh residual, and every residual read with
# btil - Atil beta; and any read of a residual that has diverged from beta
# is counted. Both counters must stay at zero.
wg_checks_clean <- function(fit) {
  expect_equal(sum(fit$diagnostics$glm_window_gram_stale_read), 0)
  expect_equal(sum(fit$diagnostics$glm_window_gram_check_failed), 0)
}
wg_check_env <- c(SSNAL_GLM_WGRAM = NA, SSNAL_GLM_WGRAM_CHECK = "1")
wg_same_path <- function(on, off) {
  expect_identical(on$lambda, off$lambda)
  expect_identical(sum(on$certified), sum(off$certified))
  expect_true(all(on$kkt <= on$tol))
  expect_lte(max(on$kkt), max(max(off$kkt), on$tol))
  expect_lt(wg_rel(on, off), 1e-9)
}

test_that("covariance active cycle on the window Gram keeps the binomial and Poisson paths", {
  skip_on_cran()
  withr::local_envvar(c(SSNAL_GLM_ACTIVE_NEWTON = "0"))   # the coordinate-descent engine
  set.seed(6430101)
  n <- 1200; p <- 40
  z <- matrix(rnorm(n * p), n, p); x <- z
  for (j in 2:p) x[, j] <- 0.6 * x[, j - 1] + 0.8 * z[, j]
  eta <- drop(x[, 1:6] %*% c(1, -1, 0.8, -0.6, 0.5, 0.4))
  for (fam in c("binomial", "poisson")) {
    y <- if (fam == "binomial") rbinom(n, 1, plogis(eta)) else rpois(n, exp(0.3 * eta))
    off <- wg_fit(c(SSNAL_GLM_WGRAM = "0"), x, y, family = fam)
    on <- wg_fit(wg_check_env, x, y, family = fam)
    wg_same_path(on, off)
    expect_gt(sum(on$diagnostics$glm_window_gram_built), 0)
    expect_gt(sum(on$diagnostics$glm_window_gram_reused), 0)
    expect_equal(sum(off$diagnostics$glm_window_gram_built), 0)
    wg_checks_clean(on)
    # The covariance cycle alone can be switched off.
    nocd <- wg_fit(c(SSNAL_GLM_WGRAM_CD = "0"), x, y, family = fam)
    wg_same_path(nocd, off)
  }
})

test_that("window Gram Newton steps keep a correlated binomial path with n < 4 p", {
  withr::local_envvar(c(SSNAL_GLM_ACTIVE_NEWTON = "0"))   # the coordinate-descent engine
  set.seed(6430102)
  n <- 300; p <- 150
  z <- matrix(rnorm(n * p), n, p); x <- z
  for (j in 2:p) x[, j] <- 0.9 * x[, j - 1] + sqrt(1 - 0.81) * z[, j]
  y <- rbinom(n, 1, plogis(2 * x[, 1] - 2 * x[, 40] + x[, 90]))
  off <- wg_fit(c(SSNAL_GLM_WGRAM = "0"), x, y, family = "binomial", lambda.min.ratio = 1e-3)
  on <- wg_fit(wg_check_env, x, y, family = "binomial", lambda.min.ratio = 1e-3)
  wg_same_path(on, off)
  expect_gt(sum(on$diagnostics$mcp_newton_attempted), 0)
  expect_gt(sum(on$diagnostics$glm_window_gram_built), 0)
  wg_checks_clean(on)   # here the reused-Gram check is the one exercised
})

test_that("the window Gram follows weight refreshes inside a path (covariance cycle on)", {
  skip_on_cran()
  withr::local_envvar(c(SSNAL_GLM_ACTIVE_NEWTON = "0"))   # the coordinate-descent engine
  # Non-canonical links refresh the working weights at every outer step, and
  # the canonical paths refresh after stalls and backtracks, so the Gram is
  # invalidated many times within one path. A missed invalidation would
  # leave a Gram of old weights in use: in check mode every reuse is
  # compared with a Gram formed afresh, and the path is compared with the
  # path computed without the window Gram.
  set.seed(6430106)
  n <- 1500; p <- 40
  z <- matrix(rnorm(n * p), n, p); x <- z
  for (j in 2:p) x[, j] <- 0.7 * x[, j - 1] + sqrt(1 - 0.49) * z[, j]
  eta <- drop(x[, 1:6] %*% c(0.8, -0.8, 0.6, -0.5, 0.4, 0.3))
  w <- runif(n, 0.2, 2)
  cases <- list(
    list(fam = binomial(link = "probit"), y = rbinom(n, 1, pnorm(eta)), args = list()),
    list(fam = Gamma(link = "log"), y = rgamma(n, shape = 3, rate = 3 / exp(0.5 * eta)), args = list()),
    list(fam = "binomial", y = rbinom(n, 1, plogis(1.5 * eta)), args = list(weights = w)))
  for (cs in cases) {
    off <- do.call(wg_fit, c(list(c(SSNAL_GLM_WGRAM = "0"), x, cs$y, family = cs$fam), cs$args))
    on <- do.call(wg_fit, c(list(wg_check_env, x, cs$y, family = cs$fam), cs$args))
    wg_same_path(on, off)
    # Probit and Gamma refresh at every outer step, so each window's Gram is
    # formed anew and never reused; the weighted logistic path reuses it
    # between refreshes, and every reuse is checked.
    expect_gt(sum(on$diagnostics$glm_window_gram_built), 1)
    if (identical(cs$fam, "binomial")) expect_gt(sum(on$diagnostics$glm_window_gram_reused), 0)
    wg_checks_clean(on)
  }
})

test_that("window Gram keeps the GLM MCP, TWIN and sparse group lasso paths", {
  withr::local_envvar(c(SSNAL_GLM_ACTIVE_NEWTON = "0"))   # the coordinate-descent engine
  set.seed(6430103)
  n <- 800; p <- 30
  x <- matrix(rnorm(n * p), n, p)
  y <- rbinom(n, 1, plogis(drop(x[, 1:4] %*% c(1.5, -1, 1, -0.5))))
  for (pen in c("mcp", "twin.b")) {
    off <- wg_fit(c(SSNAL_GLM_WGRAM = "0"), x, y, family = "binomial", penalty = pen)
    on <- wg_fit(wg_check_env, x, y, family = "binomial", penalty = pen)
    expect_identical(on$lambda, off$lambda)
    expect_identical(sum(on$certified), sum(off$certified))
    expect_lt(wg_rel(on, off), 1e-9)
    wg_checks_clean(on)
  }
  g <- rep(1:10, each = 3)
  off <- wg_fit(c(SSNAL_GLM_WGRAM = "0"), x, y, family = "binomial", penalty = "sgl", groups = g, alpha = 0.5)
  on <- wg_fit(wg_check_env, x, y, family = "binomial", penalty = "sgl", groups = g, alpha = 0.5)
  wg_checks_clean(on)
  expect_identical(on$lambda, off$lambda)
  expect_lt(wg_rel(on, off), 1e-9)
})

test_that("a continued sieve path equals the path re-solved from lambda_max", {
  withr::local_envvar(c(SSNAL_GLM_ACTIVE_NEWTON = "0"))   # the coordinate-descent engine
  # The second pass of a refuted path stop continues from the first pass's
  # state (GlmPathResume). Continuing after k points must give, bit for bit,
  # the points a single pass computes.
  set.seed(6430104)
  n <- 500; p <- 80
  x <- scale(matrix(rnorm(n * p), n, p)) / sqrt((n - 1) / n)
  y <- rbinom(n, 1, plogis(drop(x[, 1:5] %*% c(1, -1, 0.8, 0.6, -0.5))))
  spec <- glm_family_spec(binomial())
  a0 <- .glm_null_intercept(y, spec, rep(1, n), rep(0, n))
  lmax <- max(abs(crossprod(x, y - mean(y)))) / n
  lam <- lmax * exp(seq(0, log(1e-3), length.out = 40))
  call <- function(lam, ...) glm_sieve_path_cpp(x, y, rep(1, n), rep(0, n),
    code = spec$code, theta = spec$theta, var_power = spec$var_power, lambda = lam,
    solver_code = 0L, tol = 1e-6, max_irls = 100L, max_outer = 200L, max_inner = 50L,
    sigma_scale = 1.5, sigma_max = 1e6, glm_method = 2L, fdev = 0, devmax = 2, ...)
  full <- call(lam, sigma_init = 1, a0_init = a0)
  k <- 17L
  head <- call(lam[seq_len(k)], sigma_init = 1, a0_init = a0)
  tail <- call(lam[-seq_len(k)], sigma_init = head$sigma_next, a0_init = head$a0[k],
               x_init = head$beta[, k], lambda_prev = lam[k], nsolved = k,
               seen = rowSums(head$beta != 0) > 0)
  expect_identical(cbind(head$beta, tail$beta), full$beta)
  expect_identical(c(head$a0, tail$a0), full$a0)
  expect_identical(c(head$kkt, tail$kkt), full$kkt)
  expect_identical(c(head$npasses, tail$npasses), full$npasses)
  sp <- .splice_path(head, tail)
  expect_identical(sp$beta, full$beta)
  expect_identical(sp$diagnostics$point, seq_len(length(lam)))
  expect_identical(sp$diagnostics$cd_sweeps, full$diagnostics$cd_sweeps)
})

test_that("the refit of a refuted path stop is unchanged by the continuation", {
  skip_on_cran()
  withr::local_envvar(c(SSNAL_GLM_ACTIVE_NEWTON = "0"))   # the coordinate-descent engine
  # One-factor designs on which the engine's fdev stop is refuted by the
  # returned points (the warm start of a saturating point passes the relative
  # residual test unchanged), at a loose and at the default tolerance. The
  # engine's acceptance rule removes that stop, so it is switched
  # off here (SSNAL_GLM_ACCEPT_MATCH=0) to keep a refit to continue.
  ns <- asNamespace("sparsenal"); cnt <- new.env()
  trace("glm_sieve_path_cpp", where = ns, print = FALSE,
        tracer = bquote({
          assign("calls", get("calls", envir = .(cnt)) + 1L, envir = .(cnt))
          if (!is.null(x_init)) assign("resumed", get("resumed", envir = .(cnt)) + 1L, envir = .(cnt))
        }))
  on.exit(untrace("glm_sieve_path_cpp", where = ns), add = TRUE)
  for (cfg in list(c(3000, 60, 1e-4), c(600, 300, 1e-6))) {
    set.seed(6431201)
    n <- cfg[1]; p <- cfg[2]
    x <- 0.6 * matrix(rnorm(n * p), n, p) + 0.8 * rnorm(n)
    y <- rbinom(n, 1, plogis(drop(x[, 1:10] %*% rep(c(1, -1), 5))))
    cnt$calls <- 0L; cnt$resumed <- 0L
    off <- wg_fit(c(SSNAL_GLM_PATH_RESUME = "0", SSNAL_GLM_ACCEPT_MATCH = "0"), x, y, family = "binomial", tol = cfg[3])
    expect_equal(c(cnt$calls, cnt$resumed), c(2L, 0L))       # a refit, restarted
    cnt$calls <- 0L; cnt$resumed <- 0L
    on <- wg_fit(c(SSNAL_GLM_PATH_RESUME = NA, SSNAL_GLM_ACCEPT_MATCH = "0"), x, y, family = "binomial", tol = cfg[3])
    expect_equal(c(cnt$calls, cnt$resumed), c(2L, 1L))       # the same refit, continued
    expect_identical(on$lambda, off$lambda)
    expect_identical(as.matrix(on$beta), as.matrix(off$beta))
    expect_identical(on$a0, off$a0)
    expect_identical(on$kkt, off$kkt)
    expect_identical(on$npasses, off$npasses)
    expect_identical(on$diagnostics$cd_sweeps, off$diagnostics$cd_sweeps)
  }
})
