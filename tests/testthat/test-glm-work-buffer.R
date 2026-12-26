# The GLM reduced solves keep their working matrices in
# path-level buffers (work_buffer.h): the reduced design A[, I] of each
# adaptive sieving round and, in glm_solve_one, the weighted design Atil, its
# working-set copy and the inner engine's active columns (GlmWork). Only where
# the values are stored changes, so fits must be identical with the buffers on
# (the default) and off (SSNAL_WORK_BUFFER=0). No timing or memory thresholds.
.gwb_fit <- function(flag, ...) {
  withr::with_envvar(c(SSNAL_WORK_BUFFER = flag), do.call(sparsenal, exported_args(list(...))))
}
.gwb_same <- function(on, off) {
  expect_identical(as.matrix(on$beta), as.matrix(off$beta))
  expect_identical(on$a0, off$a0)
  expect_identical(on$kkt, off$kkt)
  expect_identical(sparsenal_diagnostics(on)$certified, sparsenal_diagnostics(off)$certified)
}
.gwb_design <- function(n, p, seed, family) {
  set.seed(seed)
  z <- rnorm(n)
  x <- sqrt(0.4) * z + sqrt(0.6) * matrix(rnorm(n * p), n, p)
  eta <- drop(x[, 1:8] %*% rep(0.5, 8))
  y <- if (family == "binomial") rbinom(n, 1, plogis(eta)) else rpois(n, exp(eta / 2))
  list(x = x, y = y)
}

test_that("binomial lasso paths are identical with the buffers on and off", {
  withr::local_envvar(c(SSNAL_GLM_ACTIVE_NEWTON = "0"))   # the coordinate-descent engine
  d <- .gwb_design(400, 300, 6464201, "binomial")
  for (m in c("direct", "cd")) {
    on <- .gwb_fit(NA, d$x, d$y, family = "binomial", glm_method = m, nlambda = 40)
    off <- .gwb_fit("0", d$x, d$y, family = "binomial", glm_method = m, nlambda = 40)
    .gwb_same(on, off)
  }
})

test_that("Poisson lasso paths on a wide design are identical on and off", {
  withr::local_envvar(c(SSNAL_GLM_ACTIVE_NEWTON = "0"))   # the coordinate-descent engine
  d <- .gwb_design(200, 500, 6464203, "poisson")
  on <- .gwb_fit(NA, d$x, d$y, family = "poisson", nlambda = 40)
  off <- .gwb_fit("0", d$x, d$y, family = "poisson", nlambda = 40)
  .gwb_same(on, off)
  # The path-level buffers grew more than once, also after the first point.
  g <- sparsenal_diagnostics(on)$work_buffer_grows
  expect_gt(sum(g), 1)
  expect_gt(sum(g[-1]), 0)
})

test_that("cross-validated binomial fits are identical on and off", {
  skip_on_cran()
  withr::local_envvar(c(SSNAL_GLM_ACTIVE_NEWTON = "0"))   # the coordinate-descent engine
  d <- .gwb_design(300, 200, 6464205, "binomial")
  foldid <- rep_len(1:5, 300)
  on <- withr::with_envvar(c(SSNAL_WORK_BUFFER = NA),
    cv.sparsenal(d$x, d$y, family = "binomial", foldid = foldid, threads = 2, parallel = FALSE))
  off <- withr::with_envvar(c(SSNAL_WORK_BUFFER = "0"),
    cv.sparsenal(d$x, d$y, family = "binomial", foldid = foldid, threads = 2, parallel = FALSE))
  expect_identical(on$cvm, off$cvm)
  expect_identical(on$lambda.min, off$lambda.min)
})

test_that("probit and Gamma(log) cd fits on the sieve's reduced views pass the window-Gram check", {
  withr::local_envvar(c(SSNAL_GLM_ACTIVE_NEWTON = "0"))   # the coordinate-descent engine
  # Non-canonical links refresh the weighted design at every outer step;
  # weights and an offset; p > 2n, so the path is solved by adaptive sieving
  # on reduced designs read as views. Check mode compares every reused window
  # Gram with a fresh one.
  set.seed(6464207)
  n <- 120; p <- 300
  x <- matrix(rnorm(n * p), n, p)
  eta <- drop(x[, 1:5] %*% rep(0.4, 5))
  w <- runif(n, 0.5, 1.5); off <- rnorm(n, sd = 0.2)
  cases <- list(
    list(fam = binomial(link = "probit"), y = rbinom(n, 1, pnorm(eta + off))),
    list(fam = Gamma(link = "log"), y = rgamma(n, shape = 3, rate = 3 / exp(0.5 * (eta + off)))))
  cnt <- function(f, k) sum(sparsenal_diagnostics(f)[[k]])
  for (cs in cases) {
    fit <- function(flag) withr::with_envvar(
      c(SSNAL_WORK_BUFFER = flag, SSNAL_GLM_WGRAM_CHECK = "1"),
      sparsenal(x, cs$y, family = cs$fam, control = list(glm_method = "cd"), weights = w, offset = off,
                nlambda = 25))
    on <- fit(NA); off_fit <- fit("0")
    .gwb_same(on, off_fit)
    expect_gt(cnt(on, "glm_window_gram_built"), 0)
    expect_equal(cnt(on, "glm_window_gram_stale_read"), 0)
    expect_equal(cnt(on, "glm_window_gram_check_failed"), 0)
  }
})

test_that("a sparse design (dgCMatrix) is identical on and off", {
  withr::local_envvar(c(SSNAL_GLM_ACTIVE_NEWTON = "0"))   # the coordinate-descent engine
  set.seed(6464209)
  n <- 200; p <- 400
  xs <- Matrix::rsparsematrix(n, p, density = 0.1)
  y <- rbinom(n, 1, plogis(as.numeric(xs[, 1:5] %*% rep(1, 5))))
  on <- .gwb_fit(NA, xs, y, family = "binomial", nlambda = 30)
  off <- .gwb_fit("0", xs, y, family = "binomial", nlambda = 30)
  .gwb_same(on, off)
})
