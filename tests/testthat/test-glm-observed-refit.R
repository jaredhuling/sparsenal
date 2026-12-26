# The certificates' refit over the intercept and the unpenalized
# coordinates takes Newton steps with the observed information for the
# non-canonical links (glm_observed_info.h). Fisher scoring, used before,
# converges only linearly there, and its slow-progress rule (meant for
# separation) stopped refits that were still converging, so points with a
# passing residual were left uncertified.

t59_design <- function(seed, n, p, family) {
  set.seed(seed)
  x <- matrix(rnorm(n * p), n, p)
  b <- numeric(p); b[1:8] <- c(1, -1, 0.8, -0.8, 0.6, -0.6, 0.5, -0.5)
  eta <- drop(x %*% b); s <- sd(eta)
  y <- switch(family,
    gamma = { mu <- exp(log(2) + 0.5 * eta / s); rgamma(n, shape = 2, rate = 2 / mu) },
    probit = rbinom(n, 1, pnorm(eta / s)),
    cloglog = rbinom(n, 1, 1 - exp(-exp(-0.3 + 0.8 * eta / s))))
  list(x = x, y = y)
}

t59_fit <- function(d, family, newton, ...) {
  withr::with_envvar(c(SSNAL_GLM_REFIT_NEWTON = if (newton) "1" else "0"),
    suppressWarnings(sparsenal(d$x, d$y, family = family, ...)))
}

t59_std <- function(x) {
  x <- sweep(x, 2, colMeans(x)); sweep(x, 2, sqrt(colMeans(x^2)), "/")
}

# The coefficient certificate on a standardized design (MCP), returning the
# refit diagnostics of every point (refit_iter, refit_stop).
t59_refit_stats <- function(x, y, fit, code, newton) {
  ca <- sparsenal:::.coef_args("mcp", ncol(x), gamma = 3)
  withr::with_envvar(c(SSNAL_GLM_REFIT_NEWTON = if (newton) "1" else "0"),
    do.call(sparsenal:::coef_certify_glm_cpp, c(list(A = x, y = as.double(y), weights = rep(1, nrow(x)),
      offset = rep(0, nrow(x)), code = code, fam_theta = 1, var_power = 0, lambda = fit$lambda,
      beta = as.matrix(fit$beta), a0 = fit$a0, kkt = fit$kkt, dev = rep(NA_real_, length(fit$lambda))), ca,
      list(tol = 1e-6, polish = FALSE, sat_dev = 0))))
}

test_that("observed-information refits certify non-canonical MCP points that Fisher scoring left open", {
  skip_on_cran()
  cases <- list(list(seed = 5905901, fam = "gamma", family = Gamma("log")),
                list(seed = 5905902, fam = "probit", family = binomial("probit")),
                list(seed = 5905903, fam = "cloglog", family = binomial("cloglog")))
  for (cs in cases) {
    d <- t59_design(cs$seed, 400, 80, cs$fam)
    on <- t59_fit(d, cs$family, TRUE, penalty = "mcp", gamma_scale = "none", gamma = 3, nlambda = 60)
    off <- t59_fit(d, cs$family, FALSE, penalty = "mcp", gamma_scale = "none", gamma = 3, nlambda = 60)
    # The refit only enters the bound; unrefined points keep the solver's
    # coefficients, so the paths agree to the refinement's tolerance.
    expect_equal(on$lambda, off$lambda)
    expect_equal(on$diagnostics$objective, off$diagnostics$objective, tolerance = 1e-8)
    expect_gte(sum(on$certified), sum(off$certified))
    # With Fisher scoring 36, 38 and 50 of the 60 points with a passing
    # residual stay uncertified here; allow one for platform differences.
    passing <- on$kkt <= on$tol
    expect_lte(sum(passing & !on$certified), 1, label = paste(cs$fam, "passing points left uncertified"))
  }
})

test_that("the refit converges in a few Newton steps where Fisher scoring stopped on its slow rule", {
  # The points of the active-set Newton solver need no slow refit.
  withr::local_envvar(SSNAL_GLM_ACTIVE_NEWTON = "0")
  for (cs in list(list(5905901, "gamma", Gamma("log"), 10L), list(5905903, "cloglog", binomial("cloglog"), 5L))) {
    d <- t59_design(cs[[1]], 400, 80, cs[[2]]); x <- t59_std(d$x)
    fit <- t59_fit(list(x = x, y = d$y), cs[[3]], TRUE, penalty = "mcp", gamma_scale = "none", gamma = 3, nlambda = 60,
                   standardize = FALSE)
    on <- t59_refit_stats(x, d$y, fit, cs[[4]], TRUE)
    off <- t59_refit_stats(x, d$y, fit, cs[[4]], FALSE)
    expect_true(all(on$refit_stop == "converged"))
    expect_lte(max(on$refit_iter), 4)
    expect_true(any(off$refit_stop == "slow"))
  }
})

test_that("the lasso certificate's refit over unpenalized columns converges where Fisher scoring did not", {
  # Gamma (shape 1) responses with 25 of 40 columns unpenalized: Fisher
  # scoring on that block stops above the score test at every point.
  set.seed(5905910 + 7 * 120 + 25)
  n <- 120; p <- 40
  x <- matrix(rnorm(n * p), n, p)
  y <- rgamma(n, shape = 1, rate = 1 / exp(drop(x[, 1:6] %*% c(1, -1, 0.7, -0.7, 0.5, -0.5)) / 2))
  d <- list(x = x, y = y); pf <- c(rep(0, 25), rep(1, 15))
  on <- t59_fit(d, Gamma("log"), TRUE, penalty.factor = pf, nlambda = 40)
  off <- t59_fit(d, Gamma("log"), FALSE, penalty.factor = pf, nlambda = 40)
  expect_equal(on$diagnostics$objective, off$diagnostics$objective, tolerance = 1e-10)
  expect_true(all(on$certified[on$kkt <= on$tol]))
  expect_gt(sum(on$certified), sum(off$certified))
})

test_that("the restated separation rule stops refits on separated blocks and leaves those points uncertified", {
  skip_on_cran()
  set.seed(5905905)
  n <- 150; p <- 30
  x <- t59_std(matrix(rnorm(n * p), n, p))
  y <- as.numeric(x[, 1] + 0.1 * rnorm(n) > 0)
  for (link in c("logit", "probit")) {
    d <- list(x = x, y = y)
    on <- t59_fit(d, binomial(link), TRUE, penalty = "mcp", gamma_scale = "none", gamma = 3, nlambda = 30)
    off <- t59_fit(d, binomial(link), FALSE, penalty = "mcp", gamma_scale = "none", gamma = 3, nlambda = 30)
    expect_equal(on$lambda, off$lambda)
    expect_equal(on$certified, off$certified)
    ud <- on$diagnostics$stopping_reason == "unbounded_descent"
    expect_false(any(on$certified[ud]))
  }
  # The refit diagnostics: on the separated logistic block (the last point,
  # all columns past the knot) the refit does not converge (here the rule
  # stops it at iteration 28 of 30, so a slightly different start could end
  # on the budget instead); the earlier points' refits converge.
  fit <- t59_fit(list(x = x, y = y), binomial(), TRUE, penalty = "mcp", gamma_scale = "none", gamma = 3, nlambda = 30,
                 standardize = FALSE)
  r <- t59_refit_stats(x, y, fit, 3L, TRUE)
  last <- max(which(!is.na(r$refit_stop) & r$refit_stop != "skipped"))
  expect_true(r$refit_stop[last] %in% c("separation", "budget"))
  expect_true(all(r$refit_stop[seq_len(last - 1)] %in% c("converged", "skipped")))
  expect_false(is.finite(r$gap[last]) && r$gap[last] <= 1e-6)
})
