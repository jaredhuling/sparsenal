# Factor updates and related refinements of the GLM lasso:
# (1) the exact active-set polish keeps the Cholesky factor of A_J'A_J across
#     its iterations (lasso_certificate.h), and a sparse design forms its first
#     Gram from its stored entries;
# (2) the engine's restricted Newton step repairs the factor of each system
#     from the previous one within a weight window (glm_cd_inner.h);
# (3) the certificate's support Newton step pivots a coordinate out at zero;
# (4) the polish keeps its model's curvature after full-length steps.
# Each test checks that the mechanism runs (its counter is positive) and that
# the results agree with a reference: the same mechanism switched off, or for
# (1) a fit at a tighter tolerance.

pf_all_off <- c(SSNAL_CERT_NEWTON_PIVOT = "0",
                SSNAL_POLISH_CURVATURE_REUSE = "0", SSNAL_GLM_NEWTON_FACTOR_UPDATE = "0")
pf_on <- c(SSNAL_CERT_NEWTON_PIVOT = NA,
           SSNAL_POLISH_CURVATURE_REUSE = NA, SSNAL_GLM_NEWTON_FACTOR_UPDATE = NA)
pf_fit <- function(env, ...) withr::with_envvar(env, suppressWarnings(sparsenal(...)))
pf_dense <- function(n, p, seed) {
  set.seed(seed)
  x <- 0.6 * matrix(rnorm(n * p), n, p) + 0.8 * rnorm(n)
  list(x = x, y = rbinom(n, 1, plogis(drop(x[, 1:10] %*% rep(c(1.5, -1.5), 5)))))
}
pf_sparse <- function(seed) {
  set.seed(seed)
  xs <- Matrix::rsparsematrix(1000, 1500, density = 0.02)
  list(x = xs, y = rbinom(1000, 1, plogis(drop(as.matrix(xs[, 1:12]) %*% rep(c(2, -2), 6)))))
}
# The arguments of the certificate call of a path fit (captured), so that the
# certificate can be run again under other switches.
pf_capture <- function(entry, ...) {
  ns <- asNamespace("sparsenal"); cap <- new.env()
  trace(entry, where = ns, print = FALSE,
        tracer = bquote(assign("args", as.list(environment()), envir = .(cap))))
  tryCatch(pf_fit(pf_on, ...), finally = untrace(entry, where = ns))
  cap$args
}
pf_cert <- function(entry, a, env) withr::with_envvar(env, do.call(asNamespace("sparsenal")[[entry]], a))
# Objective of the certificate's returned points (deviance / 2n + penalty).
pf_obj <- function(r, a) {
  n <- sum(a$weights > 0)
  r$dev / (2 * n) + a$lambda * colSums(abs(as.matrix(r$beta)))
}
pf_passed <- function(r, tol) r$kkt <= tol & r$gap <= tol

test_that("adopted and repaired factors match a fresh factorization", {
  for (seed in 1:4) {
    p <- 60
    set.seed(6470200 + seed)
    A <- matrix(rnorm(3 * p * p), 3 * p, p); G <- crossprod(A) / (3 * p)
    idx0 <- sort(sample(p, 20)); inset <- logical(p); inset[idx0] <- TRUE
    ops <- matrix(0L, 0, 2)
    for (s in 1:60) {
      if (sum(inset) <= 2 || (sum(inset) < p && runif(1) < 0.5)) {
        j <- sample(which(!inset), 1); ops <- rbind(ops, c(1L, j)); inset[j] <- TRUE
      } else {
        j <- sample(which(inset), 1); ops <- rbind(ops, c(2L, j)); inset[j] <- FALSE
      }
    }
    r <- sparsenal:::.chol_probe_adopt(G, idx0, ops, rnorm(p))
    expect_true(r$valid)
    expect_lt(r$maxdiff, 1e-8)
    expect_lt(r$backward_error, 1e-10)
    expect_equal(r$repairs, nrow(ops))
  }
})

test_that("polish factor updates run and the refined points are those of a tight fit", {
  skip_on_cran()
  withr::local_envvar(c(SSNAL_GLM_ACTIVE_NEWTON = "0"))   # its points need refinement
  # Loose engine points certified again at tol 1e-8 (every point refined; many
  # active-set iterations).
  d <- pf_dense(1000, 400, 6470103)
  a <- pf_capture("glm_lasso_certify_cpp", d$x, d$y, family = "binomial", tol = 1e-3, nlambda = 20)
  a$tol <- 1e-8; a$kkt <- rep(0, length(a$kkt))
  base_env <- c(SSNAL_CERT_NEWTON_PIVOT = "0", SSNAL_POLISH_CURVATURE_REUSE = "0")
  on <- pf_cert("glm_lasso_certify_cpp", a, base_env)
  ref <- pf_fit(pf_on, d$x, d$y, family = "binomial", tol = 1e-9, lambda = a$lambda)
  expect_gt(on$work[["polish_factor_repaired"]], 0)
  expect_gt(on$work[["polish_factor_rebuilt"]], 0)
  expect_gt(sum(on$polished), 5)
  expect_gt(sum(pf_passed(on, 1e-8)), 0.8 * length(on$kkt))
  expect_lte(max(abs(pf_obj(on, a) - ref$objective) / ref$objective), 1e-8)
})

test_that("a sparse design forms the polish's first Gram from its entries", {
  d <- pf_sparse(6470102)
  a <- pf_capture("sparse_glm_lasso_certify_cpp", d$x, d$y, family = "binomial", tol = 1e-3,
                  nlambda = 20)
  a$tol <- 1e-8; a$kkt <- rep(0, length(a$kkt))
  base_env <- c(SSNAL_CERT_NEWTON_PIVOT = "0", SSNAL_POLISH_CURVATURE_REUSE = "0")
  on <- pf_cert("sparse_glm_lasso_certify_cpp", a, base_env)
  ref <- pf_fit(pf_on, d$x, d$y, family = "binomial", tol = 1e-9, lambda = a$lambda)
  expect_gt(on$work[["polish_sparse_gram"]], 0)
  expect_gt(sum(pf_passed(on, 1e-8)), 0.8 * length(on$kkt))
  expect_lte(max(abs(pf_obj(on, a) - ref$objective) / ref$objective), 1e-8)
})

test_that("support Newton pivots and kept curvature run, switch off, and certify the same points", {
  skip_on_cran()
  withr::local_envvar(c(SSNAL_GLM_ACTIVE_NEWTON = "0"))   # the coordinate-descent engine
  for (cfg in list(list(entry = "glm_lasso_certify_cpp", d = pf_dense(1000, 400, 6470107)),
                   list(entry = "sparse_glm_lasso_certify_cpp", d = pf_sparse(6470108)))) {
    a <- pf_capture(cfg$entry, cfg$d$x, cfg$d$y, family = "binomial", tol = 1e-3, nlambda = 20)
    a$tol <- 1e-6; a$kkt <- rep(0, length(a$kkt))
    on <- pf_cert(cfg$entry, a, pf_on)
    pv_off <- pf_cert(cfg$entry, a, c(pf_on[-1], SSNAL_CERT_NEWTON_PIVOT = "0"))
    cu_off <- pf_cert(cfg$entry, a, c(pf_on[-2], SSNAL_POLISH_CURVATURE_REUSE = "0"))
    expect_gt(on$work[["support_newton_pivots"]], 0)
    expect_equal(pv_off$work[["support_newton_pivots"]], 0)
    expect_equal(cu_off$work[["polish_kept_curvature_steps"]], 0)
    for (r in list(pv_off, cu_off)) {
      expect_identical(pf_passed(on, 1e-6), pf_passed(r, 1e-6))
      expect_lte(max(abs(pf_obj(on, a) - pf_obj(r, a)) / pf_obj(r, a)), 2.01e-6)
    }
  }
  # Kept curvature is used on loose points of a near-separated dense design.
  d <- pf_dense(1500, 500, 6470109)
  a <- pf_capture("glm_lasso_certify_cpp", d$x, d$y, family = "binomial", tol = 1e-3, nlambda = 25)
  a$tol <- 1e-8; a$kkt <- rep(0, length(a$kkt))
  on <- pf_cert("glm_lasso_certify_cpp", a, pf_on)
  expect_gt(on$work[["polish_kept_curvature_steps"]], 0)
})

test_that("engine Newton factor updates run, switch off, and give the same path", {
  skip_on_cran()
  withr::local_envvar(c(SSNAL_GLM_ACTIVE_NEWTON = "0"))   # the coordinate-descent engine
  d <- pf_dense(1200, 500, 6470106)
  cnt <- function(f, k) sum(sparsenal_diagnostics(f)[[k]])
  for (tol in c(1e-4, 1e-6)) {
    on <- pf_fit(pf_on, d$x, d$y, family = "binomial", tol = tol)
    off <- pf_fit(c(SSNAL_GLM_NEWTON_FACTOR_UPDATE = "0"), d$x, d$y, family = "binomial", tol = tol)
    expect_gt(cnt(on, "glm_newton_factor_repaired"), 0)
    expect_equal(cnt(off, "glm_newton_factor_repaired") + cnt(off, "glm_newton_factor_refactored"), 0)
    expect_identical(on$lambda, off$lambda)
    expect_true(all(on$diagnostics$certified))
    expect_identical(sum(on$diagnostics$certified), sum(off$diagnostics$certified))
    rel <- abs(on$diagnostics$objective - off$diagnostics$objective) / off$diagnostics$objective
    expect_lte(max(rel), 2.01 * tol)
  }
  # MCP never takes the update route: identical results, no counts.
  on <- pf_fit(pf_on, d$x, d$y, family = "binomial", penalty = "mcp", nlambda = 20)
  off <- pf_fit(pf_all_off, d$x, d$y, family = "binomial", penalty = "mcp", nlambda = 20)
  expect_identical(as.matrix(on$beta), as.matrix(off$beta))
  expect_equal(cnt(on, "glm_newton_factor_repaired") + cnt(on, "glm_newton_factor_refactored"), 0)
})

test_that("GLM and Gaussian paths agree with every switch off", {
  skip_on_cran()
  d <- pf_dense(800, 300, 6470101)
  for (tol in c(1e-4, 1e-6)) {
    on <- pf_fit(pf_on, d$x, d$y, family = "binomial", tol = tol)
    off <- pf_fit(pf_all_off, d$x, d$y, family = "binomial", tol = tol)
    expect_identical(on$lambda, off$lambda)
    expect_true(all(on$diagnostics$certified))
    expect_true(all(on$kkt <= tol))
    rel <- abs(on$diagnostics$objective - off$diagnostics$objective) / off$diagnostics$objective
    expect_lte(max(rel), 2.01 * tol)
  }
  s <- pf_sparse(6470110)
  yp <- rpois(1000, exp(0.5 * drop(as.matrix(s$x[, 1:12]) %*% rep(c(1, -1), 6))))
  on <- pf_fit(pf_on, s$x, yp, family = "poisson", tol = 1e-4)
  off <- pf_fit(pf_all_off, s$x, yp, family = "poisson", tol = 1e-4)
  expect_true(all(on$diagnostics$certified))
  expect_lte(max(abs(on$diagnostics$objective - off$diagnostics$objective) / off$diagnostics$objective), 2.01e-4)
  set.seed(6470104)
  x <- 0.6 * matrix(rnorm(150 * 600), 150, 600) + 0.8 * rnorm(150)
  y <- drop(x[, 1:15] %*% rep(c(1, -1), length.out = 15)) + rnorm(150)
  on <- pf_fit(pf_on, x, y, tol = 1e-6)
  off <- pf_fit(pf_all_off, x, y, tol = 1e-6)
  expect_true(all(on$diagnostics$certified))
  expect_lte(max(abs(on$diagnostics$objective - off$diagnostics$objective) / off$diagnostics$objective), 2.01e-6)
})
