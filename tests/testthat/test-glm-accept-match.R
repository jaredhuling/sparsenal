# At a new lambda the previous lambda's (nonzero) solution is
# accepted only after one outer step (GlmAcceptMatch in
# inst/include/glm_solve.h). Checked against the off switch
# SSNAL_GLM_ACCEPT_MATCH=0: both paths must be certified, with objectives
# within what tol allows.

am_fit <- function(env, ...) withr::with_envvar(env, suppressWarnings(sparsenal(...)))
am_off <- c(SSNAL_GLM_ACCEPT_MATCH = "0")
am_on <- c(SSNAL_GLM_ACCEPT_MATCH = NA)
am_count <- function(fit, k) sum(fit$diagnostics[[k]])
# Both paths certified at tol: each objective is within tol / (1 - tol) of the
# optimum relative to it, so the two differ by at most about tol relative.
am_agree <- function(on, off, tol) {
  expect_identical(on$lambda, off$lambda)
  expect_true(all(on$diagnostics$certified))
  expect_identical(sum(on$diagnostics$certified), sum(off$diagnostics$certified))
  expect_true(all(on$kkt <= tol))
  rel <- abs(on$diagnostics$objective - off$diagnostics$objective) / off$diagnostics$objective
  expect_lte(max(rel), 1.01 * tol)
}
# One-factor binomial designs on which the engine's fdev stop was refuted by
# the certificate (an unchanged warm start passed the relative residual test),
# at a loose and at the default tolerance (as in test-glm-window-gram.R).
am_design <- function(n, p) {
  set.seed(6431201)
  x <- 0.6 * matrix(rnorm(n * p), n, p) + 0.8 * rnorm(n)
  list(x = x, y = rbinom(n, 1, plogis(drop(x[, 1:10] %*% rep(c(1, -1), 5)))))
}

test_that("no unchanged warm start ends the path, so the refuted stop is gone", {
  skip_on_cran()
  withr::local_envvar(c(SSNAL_GLM_ACTIVE_NEWTON = "0"))   # the coordinate-descent engine
  ns <- asNamespace("sparsenal"); cnt <- new.env(); cnt$calls <- 0L
  trace("glm_sieve_path_cpp", where = ns, print = FALSE,
        tracer = bquote(assign("calls", get("calls", envir = .(cnt)) + 1L, envir = .(cnt))))
  on.exit(untrace("glm_sieve_path_cpp", where = ns), add = TRUE)
  for (cfg in list(c(3000, 60, 1e-4), c(600, 300, 1e-6))) {
    d <- am_design(cfg[1], cfg[2])
    cnt$calls <- 0L
    off <- am_fit(am_off, d$x, d$y, family = "binomial", tol = cfg[3])
    expect_equal(cnt$calls, 2L)                     # refuted stop: a second pass
    expect_equal(am_count(off, "glm_accept_fresh_held"), 0)
    cnt$calls <- 0L
    on <- am_fit(am_on, d$x, d$y, family = "binomial", tol = cfg[3])
    expect_equal(cnt$calls, 1L)                     # one pass
    expect_gt(am_count(on, "glm_accept_fresh_held"), 0)
    am_agree(on, off, cfg[3])
  }
})

test_that("the fresh-start rule leaves the strong-rule and Poisson paths certified", {
  skip_on_cran()
  withr::local_envvar(c(SSNAL_GLM_ACTIVE_NEWTON = "0"))   # the coordinate-descent engine
  d <- am_design(600, 300)
  pf <- c(0, rep(1, ncol(d$x) - 1))
  on <- am_fit(am_on, d$x, d$y, family = "binomial", penalty.factor = pf)
  off <- am_fit(am_off, d$x, d$y, family = "binomial", penalty.factor = pf)
  am_agree(on, off, 1e-6)
  set.seed(6431202)
  xs <- Matrix::rsparsematrix(800, 400, density = 0.05)
  ys <- rpois(800, exp(0.4 * drop(as.matrix(xs[, 1:8]) %*% rep(c(1, -1), 4))))
  on <- am_fit(am_on, xs, ys, family = "poisson")
  off <- am_fit(am_off, xs, ys, family = "poisson")
  am_agree(on, off, 1e-6)
})
