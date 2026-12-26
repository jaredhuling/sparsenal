# GLM-lasso weighted-CD inner solve (glm_method = "cd") + default auto-routing
# (Task GLM-A3).
#
# "cd" solves each per-outer-step weighted-lasso subproblem by glmnet-style
# warm-started coordinate descent instead of the SSNAL inner solve, certifying
# the SAME relative GLM-KKT stop. The default ("direct") silently routes the
# inner solve to CD for the canonical binomial/logit and poisson/log families.
# These tests pin:
#   1. "cd" is KKT-clean and its per-lambda penalized objective matches the
#      certified "direct" path to ~1e-6 on small binomial + poisson.
#   2. the auto-routed default is objective-identical to explicit "cd" (and to
#      "direct", which routes to the same engine for these families).
# NOTE: this GLM path does not populate fit$kkt; correctness is asserted via an
# objective match to the certified path plus a recomputed relative GLM-KKT.

# relative GLM-KKT residual on the standardized scale (engine's stop metric):
# stationarity threshold is lambda * scale_j (population sd, 1/n convention).
glm_kkt_cd <- function(x, y, a0, beta, lambda, linkinv) {
  ctr <- colMeans(x); scale <- sqrt(colMeans(sweep(x, 2, ctr)^2))
  eta <- a0 + as.numeric(x %*% beta); mu <- linkinv(eta)
  g <- as.numeric(crossprod(x, mu - y)) / nrow(x)
  nz <- beta != 0
  r_nz <- if (any(nz)) max(abs(g[nz] + lambda * scale[nz] * sign(beta[nz]))) else 0
  r_z  <- if (any(!nz)) max(pmax(abs(g[!nz]) - lambda * scale[!nz], 0)) else 0
  max(r_nz, r_z) / (lambda * max(scale) + 1e-12)
}

# penalized deviance objective in glmnet's parametrization: (1/2n)*dev + lam*|b|.
pen_obj <- function(x, y, a0, beta, lambda, family) {
  eta <- a0 + as.numeric(x %*% beta)
  if (family == "binomial") {
    mu <- pmin(pmax(plogis(eta), 1e-12), 1 - 1e-12)
    dev <- -2 * sum(y * log(mu) + (1 - y) * log(1 - mu))
  } else {
    mu <- exp(pmin(eta, 30)); mu <- pmax(mu, 1e-12)
    yl <- ifelse(y > 0, y * log(y / mu), 0)
    dev <- 2 * sum(yl - (y - mu))
  }
  (1 / (2 * nrow(x))) * dev + lambda * sum(abs(beta))
}

make_cd_data <- function(family, n, p) {
  set.seed(13)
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

test_that("glm_method='cd' is KKT-clean and matches direct's objective per lambda", {
  skip_on_cran()
  for (family in c("binomial", "poisson")) {
    for (dims in list(c(n = 300, p = 60), c(n = 80, p = 200))) {
      d <- make_cd_data(family, dims["n"], dims["p"])
      lab <- sprintf("%s %dx%d", family, dims["n"], dims["p"])
      fd <- sparsenal(d$x, d$y, family = family, control = list(glm_method = "direct"), tol = 1e-9)
      lam <- fd$lambda
      fc <- sparsenal(d$x, d$y, family = family, control = list(glm_method = "cd"),
                      lambda = lam, tol = 1e-9)
      for (j in seq_along(lam)) {
        bc <- fc$beta[, j]; bd <- fd$beta[, j]
        expect_false(anyNA(bc), info = paste(lab, "cd NA at", j))
        expect_true(all(is.finite(bc)), info = paste(lab, "cd non-finite at", j))
        # CD path is KKT-clean (recomputed relative GLM-KKT, since fit$kkt is NA)
        expect_lt(glm_kkt_cd(d$x, d$y, fc$a0[j], bc, lam[j], d$fam$linkinv),
                  1e-2, label = paste(lab, "cd KKT col", j))
        # per-lambda penalized objective matches the certified direct path
        oc <- pen_obj(d$x, d$y, fc$a0[j], bc, lam[j], family)
        od <- pen_obj(d$x, d$y, fd$a0[j], bd, lam[j], family)
        expect_lt(abs(oc - od) / (1 + abs(od)), 1e-6,
                  label = paste(lab, "obj match col", j))
      }
    }
  }
})

test_that("glm_method='cd' is correct on a NON-CANONICAL link (probit + Gamma/log)", {
  skip_on_cran()
  # Non-canonical links use the tighter CD inner-forcing constant (0.001) and are
  # auto-routed to CD only for n >= 4*p (see fit.R GLM-A3b); here we pin that the
  # CD inner solve is itself CORRECT regardless of shape -- objective-matches the
  # certified SSNAL "direct" path and is KKT-clean -- on both a tall (n >> p) and
  # a wide config, for binomial/probit and Gamma/log.
  set.seed(21)
  cases <- list(
    list(fam = binomial(link = "probit"), gen = function(x, n) {
      rbinom(n, 1, binomial()$linkinv(0.3 + x[, 1] - 0.5 * x[, 2]))
    }),
    list(fam = Gamma(link = "log"), gen = function(x, n) {
      pmax(rgamma(n, 5, scale = exp(0.5 + 0.3 * x[, 1] - 0.2 * x[, 2]) / 5), 1e-3)
    })
  )
  for (cs in cases) {
    for (dims in list(c(n = 500, p = 60), c(n = 120, p = 200))) {
      n <- dims["n"]; p <- dims["p"]
      x <- matrix(rnorm(n * p), n, p)
      y <- cs$gen(x, n)
      lab <- sprintf("%s/%s %dx%d", cs$fam$family, cs$fam$link, n, p)
      fd <- sparsenal(x, y, family = cs$fam, control = list(glm_method = "direct"), tol = 1e-9)
      lam <- fd$lambda
      fc <- sparsenal(x, y, family = cs$fam, control = list(glm_method = "cd"),
                      lambda = lam, tol = 1e-9)
      for (j in seq_along(lam)) {
        bc <- fc$beta[, j]; bd <- fd$beta[, j]
        expect_false(anyNA(bc), info = paste(lab, "cd NA at", j))
        expect_true(all(is.finite(bc)), info = paste(lab, "cd non-finite at", j))
        # KKT-clean on fresh weights (col 1 is the marginal path head; skip it).
        # NON-canonical links carry the mu_eta/var factor in the loss gradient,
        # so the canonical glm_kkt_cd helper (factor 1) does not apply here.
        if (j > 1L) {
          ctr <- colMeans(x); scl <- sqrt(colMeans(sweep(x, 2, ctr)^2))
          eta <- fc$a0[j] + as.numeric(x %*% bc)
          mu <- cs$fam$linkinv(eta); me <- cs$fam$mu.eta(eta); v <- cs$fam$variance(mu)
          g <- as.numeric(crossprod(x, (mu - y) * me / v)) / n
          nz <- bc != 0
          r_nz <- if (any(nz)) max(abs(g[nz] + lam[j] * scl[nz] * sign(bc[nz]))) else 0
          r_z  <- if (any(!nz)) max(pmax(abs(g[!nz]) - lam[j] * scl[!nz], 0)) else 0
          expect_lt(max(r_nz, r_z) / (lam[j] * max(scl) + 1e-12),
                    1e-2, label = paste(lab, "cd KKT col", j))
        }
        # penalized deviance objective matches the certified direct path
        oc <- (1 / (2 * n)) *
          sum(cs$fam$dev.resids(y, cs$fam$linkinv(fc$a0[j] + x %*% bc), rep(1, n))) +
          lam[j] * sum(abs(bc))
        od <- (1 / (2 * n)) *
          sum(cs$fam$dev.resids(y, cs$fam$linkinv(fd$a0[j] + x %*% bd), rep(1, n))) +
          lam[j] * sum(abs(bd))
        expect_lt(abs(oc - od) / (1 + abs(od)), 1e-6,
                  label = paste(lab, "obj match col", j))
      }
    }
  }
})

test_that("auto-routed default is objective-identical to explicit cd and direct", {
  # binomial/logit and poisson/log both auto-route the default to the CD engine,
  # so default == explicit "cd" bit-for-bit, and == "direct" objective-wise.
  for (family in c("binomial", "poisson")) {
    d <- make_cd_data(family, 200, 50)
    f_def <- sparsenal(d$x, d$y, family = family, tol = 1e-9)
    lam <- f_def$lambda
    f_cd  <- sparsenal(d$x, d$y, family = family, control = list(glm_method = "cd"),
                       lambda = lam, tol = 1e-9)
    f_dir <- sparsenal(d$x, d$y, family = family, control = list(glm_method = "direct"),
                       lambda = lam, tol = 1e-9)
    # default routes to the SAME CD engine as explicit "cd": bit-for-bit equal
    expect_equal(f_def$beta, f_cd$beta, tolerance = 1e-12)
    expect_equal(f_def$a0,   f_cd$a0,   tolerance = 1e-12)
    # and objective-identical to the SSNAL "direct" path per lambda
    for (j in seq_along(lam)) {
      o_def <- pen_obj(d$x, d$y, f_def$a0[j], f_def$beta[, j], lam[j], family)
      o_dir <- pen_obj(d$x, d$y, f_dir$a0[j], f_dir$beta[, j], lam[j], family)
      expect_lt(abs(o_def - o_dir) / (1 + abs(o_dir)), 1e-6,
                label = paste(family, "default vs direct obj col", j))
    }
  }
})
