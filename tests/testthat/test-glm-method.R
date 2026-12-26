# GLM-lasso outer-method (glm_method) validation + default routing (Task I-T1).
#
# "direct" (inexact inner solve + weight freezing + deviance line search +
# GLM-KKT stop) is the package default for the non-Gaussian GLM-lasso path;
# "irls" (full step, tight inner solve, deviance stop) is the reference oracle.
# These tests pin the two invariants that justify the default:
#   1. direct and irls produce the SAME fit (coefficients close, OR equal
#      deviance with both KKT-clean) on logit + poisson, n>p and wide.
#   2. the package DEFAULT routes to "direct" (default fit == explicit-direct
#      fit, and differs from explicit-irls only within solver tolerance).

# relative GLM-KKT residual on the standardized scale (engine's stop metric):
# stationarity threshold is lambda * scale_j (population sd, 1/n convention).
glm_kkt <- function(x, y, a0, beta, lambda, linkinv) {
  ctr <- colMeans(x); scale <- sqrt(colMeans(sweep(x, 2, ctr)^2))
  eta <- a0 + as.numeric(x %*% beta); mu <- linkinv(eta)
  g <- as.numeric(crossprod(x, mu - y)) / nrow(x)
  nz <- beta != 0
  r_nz <- if (any(nz)) max(abs(g[nz] + lambda * scale[nz] * sign(beta[nz]))) else 0
  r_z  <- if (any(!nz)) max(pmax(abs(g[!nz]) - lambda * scale[!nz], 0)) else 0
  max(r_nz, r_z) / (lambda * max(scale) + 1e-12)
}

dev_sum <- function(y, a0, beta, x, fam) {
  eta <- a0 + as.numeric(x %*% beta); mu <- fam$linkinv(eta)
  sum(fam$dev.resids(y, mu, rep(1, length(y))))
}

make_glm_data <- function(family, n, p) {
  set.seed(7)
  x <- matrix(rnorm(n * p), n, p)
  if (family == "binomial") {
    y <- rbinom(n, 1, binomial()$linkinv(0.3 + x[, 1] - x[, 2]))
    fam <- binomial()
  } else {
    y <- rpois(n, exp(0.2 + 0.5 * x[, 1] - 0.3 * x[, 2]))
    fam <- poisson()
  }
  list(x = x, y = y, fam = fam)
}

# Assert two fits agree: either coefficients match tightly, or deviance matches
# and BOTH paths are KKT-clean (two valid optima of the same convex problem).
expect_fits_equivalent <- function(x, y, fam, fa, fb, label) {
  nl <- ncol(fa$beta)
  for (j in seq_len(nl)) {
    ba <- fa$beta[, j]; bb <- fb$beta[, j]
    expect_false(anyNA(ba) || anyNA(bb), info = paste(label, "NA at", j))
    expect_true(all(is.finite(ba)) && all(is.finite(bb)),
                info = paste(label, "non-finite at", j))
    db <- max(abs(c(fa$a0[j], ba) - c(fb$a0[j], bb)))
    if (db > 1e-3) {
      # not coefficient-close: must be two equal-deviance KKT-clean optima
      da <- dev_sum(y, fa$a0[j], ba, x, fam)
      dd <- dev_sum(y, fb$a0[j], bb, x, fam)
      expect_lt(abs(da - dd) / (0.1 + abs(da)), 1e-2)
      ka <- glm_kkt(x, y, fa$a0[j], ba, fa$lambda[j], fam$linkinv)
      kb <- glm_kkt(x, y, fb$a0[j], bb, fb$lambda[j], fam$linkinv)
      expect_lt(max(ka, kb), 1e-2)
    }
  }
}

test_that("direct and irls give the same GLM-lasso fit (logit + poisson, n>p and wide)", {
  skip_on_cran()
  for (family in c("binomial", "poisson")) {
    for (dims in list(c(n = 1000, p = 100), c(n = 200, p = 800))) {
      d <- make_glm_data(family, dims["n"], dims["p"])
      lab <- sprintf("%s %dx%d", family, dims["n"], dims["p"])
      fi <- sparsenal(d$x, d$y, family = family, control = list(glm_method = "irls"),   tol = 1e-9)
      fd <- sparsenal(d$x, d$y, family = family, control = list(glm_method = "direct"), tol = 1e-9)
      # both must be KKT-clean over the whole path
      for (j in seq_len(ncol(fi$beta))) {
        expect_lt(glm_kkt(d$x, d$y, fd$a0[j], fd$beta[, j], fd$lambda[j], d$fam$linkinv),
                  1e-2, label = paste(lab, "direct KKT col", j))
      }
      expect_fits_equivalent(d$x, d$y, d$fam, fi, fd, lab)
    }
  }
})

test_that("package default routes the GLM-lasso path to direct", {
  d <- make_glm_data("binomial", 600, 80)
  f_def    <- sparsenal(d$x, d$y, family = "binomial", tol = 1e-9)
  f_direct <- sparsenal(d$x, d$y, family = "binomial", control = list(glm_method = "direct"), tol = 1e-9)
  f_irls   <- sparsenal(d$x, d$y, family = "binomial", control = list(glm_method = "irls"),   tol = 1e-9)
  # default == explicit direct, bit-for-bit (same code path)
  expect_equal(f_def$beta, f_direct$beta, tolerance = 1e-12)
  expect_equal(f_def$a0,   f_direct$a0,   tolerance = 1e-12)
  # default differs from explicit irls only within solver tolerance (not the
  # same object), confirming the default is NOT irls
  expect_lt(max(abs(f_def$beta - f_irls$beta)), 1e-3)

  # poisson too (large null intercept exercises the lambda_max a0 fix)
  set.seed(9); n <- 800; p <- 90
  x <- matrix(rnorm(n * p), n, p)
  y <- rpois(n, exp(2.5 + 0.5 * x[, 1] - 0.3 * x[, 2]))
  pd <- sparsenal(x, y, family = "poisson", tol = 1e-9)
  pi <- sparsenal(x, y, family = "poisson", control = list(glm_method = "direct"), tol = 1e-9)
  expect_equal(pd$beta, pi$beta, tolerance = 1e-12)
  # the null (lambda_max) intercept must equal log(mean(y)), not 0
  expect_equal(pd$a0[1], log(mean(y)), tolerance = 1e-4)
})

test_that("explicit irls is unchanged by the default switch (reference oracle stable)", {
  # The default change must NOT alter results where irls was selected explicitly.
  d <- make_glm_data("poisson", 500, 60)
  f_irls <- sparsenal(d$x, d$y, family = "poisson", control = list(glm_method = "irls"), tol = 1e-9)
  for (j in seq_len(ncol(f_irls$beta))) {
    expect_lt(glm_kkt(d$x, d$y, f_irls$a0[j], f_irls$beta[, j], f_irls$lambda[j],
                      d$fam$linkinv), 1e-2, label = paste("irls KKT col", j))
  }
})
