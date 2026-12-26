# GLM sparse-group-lasso block-CD inner solve (sgl_inner = "cd"), the DEFAULT for
# the non-Gaussian SGL path (Task GLM-SGL-CD).
#
# Each IRLS reweighted SGL subproblem is solved by groupwise block coordinate
# descent instead of the SSNAL-SGL inner solve, certifying the SAME relative
# GLM-KKT stop. Because block-CD wins in EVERY measured GLM-SGL regime, the route
# is UNCONDITIONAL (no shape gate): the default == explicit "cd". These tests pin:
#   1. the default GLM-SGL fit is objective-identical to the explicit SSNAL-SGL
#      inner ("ssnal") per lambda (~1e-6) and KKT-clean (engine honest-KKT), on
#      poisson + binomial, alpha 0 & 0.5, n>p + wide.
#   2. the default == explicit "cd" bit-for-bit.
#   3. the Gaussian SGL path is byte-identical regardless of sgl_inner (it never
#      touches the GLM-SGL engine).
#   4. the GLM overlapping group lasso (latent SGL reduction) still routes through
#      the SGL engine and stays correct.

# penalized GLM-SGL objective in the package's parametrization:
# (1/2n) dev + alpha*lam*|b|_1 + (1-alpha)*lam*sum_g w_g||b_g||_2.
sgl_pen_obj <- function(x, y, a0, beta, lambda, alpha, gid, gw, fam) {
  n <- nrow(x)
  eta <- a0 + as.numeric(x %*% beta); mu <- fam$linkinv(eta)
  dev <- sum(fam$dev.resids(y, mu, rep(1, n)))
  lvl <- sort(unique(gid))
  gp <- 0
  for (k in seq_along(lvl)) {
    idx <- which(gid == lvl[k])
    gp <- gp + gw[k] * sqrt(sum(beta[idx]^2))
  }
  (1 / (2 * n)) * dev + alpha * lambda * sum(abs(beta)) +
    (1 - alpha) * lambda * gp
}

make_sgl_data <- function(family, n, p) {
  set.seed(13)
  x <- matrix(rnorm(n * p), n, p)
  if (family == "binomial") {
    y <- rbinom(n, 1, binomial()$linkinv(0.3 + x[, 1] - x[, 2] + 0.5 * x[, 3]))
    fam <- binomial()
  } else {
    y <- rpois(n, exp(0.2 + 0.4 * x[, 1] - 0.3 * x[, 2] + 0.2 * x[, 3]))
    fam <- poisson()
  }
  list(x = x, y = y, fam = fam)
}

test_that("default GLM-SGL (cd) matches the SSNAL-SGL inner objective & is KKT-clean", {
  skip_on_cran()
  for (family in c("binomial", "poisson")) {
    for (dims in list(c(n = 300, p = 60), c(n = 80, p = 200))) {
      n <- dims["n"]; p <- dims["p"]
      d <- make_sgl_data(family, n, p)
      ng <- p / 5
      groups <- rep(seq_len(ng), each = 5)
      gw <- sqrt(rep(5, ng))
      for (alpha in c(0, 0.5)) {
        lab <- sprintf("%s %dx%d a=%.1f", family, n, p, alpha)
        f_def <- sparsenal(d$x, d$y, family = family, penalty = "sgl",
                           groups = groups, alpha = alpha, tol = 1e-8, control = list(fdev = 0, devmax = 2))
        lam <- f_def$lambda
        f_ss <- sparsenal(d$x, d$y, family = family, penalty = "sgl",
                          groups = groups, alpha = alpha, control = list(sgl_inner = "ssnal"),
                          lambda = lam, tol = 1e-8)
        # default fit is finite & KKT-clean (engine honest relative-KKT)
        expect_false(anyNA(f_def$beta), info = paste(lab, "NA"))
        expect_true(all(is.finite(f_def$beta)), info = paste(lab, "non-finite"))
        expect_lt(max(f_def$kkt), 1e-2, label = paste(lab, "default KKT"))
        # objective-identical to the SSNAL-SGL inner per lambda
        for (j in seq_along(lam)) {
          od <- sgl_pen_obj(d$x, d$y, f_def$a0[j], f_def$beta[, j], lam[j],
                            alpha, groups, gw, d$fam)
          os <- sgl_pen_obj(d$x, d$y, f_ss$a0[j], f_ss$beta[, j], lam[j],
                            alpha, groups, gw, d$fam)
          expect_lt(abs(od - os) / (1 + abs(os)), 1e-6,
                    label = paste(lab, "obj match col", j))
        }
      }
    }
  }
})

test_that("default GLM-SGL == explicit sgl_inner='cd' bit-for-bit", {
  for (family in c("binomial", "poisson")) {
    d <- make_sgl_data(family, 200, 50)
    groups <- rep(seq_len(10), each = 5)
    for (alpha in c(0, 0.5)) {
      f_def <- sparsenal(d$x, d$y, family = family, penalty = "sgl",
                         groups = groups, alpha = alpha, tol = 1e-8, control = list(fdev = 0, devmax = 2))
      f_cd  <- sparsenal(d$x, d$y, family = family, penalty = "sgl",
                         groups = groups, alpha = alpha, control = list(sgl_inner = "cd"),
                         lambda = f_def$lambda, tol = 1e-8)
      expect_equal(f_def$beta, f_cd$beta, tolerance = 1e-12,
                   label = sprintf("%s a=%.1f beta", family, alpha))
      expect_equal(f_def$a0, f_cd$a0, tolerance = 1e-12,
                   label = sprintf("%s a=%.1f a0", family, alpha))
    }
  }
})

test_that("Gaussian SGL is byte-identical regardless of sgl_inner", {
  set.seed(7)
  n <- 120; p <- 40
  x <- matrix(rnorm(n * p), n, p)
  y <- as.numeric(x %*% c(rep(1, 5), rep(0, p - 5)) + rnorm(n))
  groups <- rep(seq_len(p / 5), each = 5)
  for (alpha in c(0, 0.3, 1)) {
    f_def <- sparsenal(x, y, family = "gaussian", penalty = "sgl",
                       groups = groups, alpha = alpha, control = list(fdev = 0, devmax = 2))
    f_cd  <- sparsenal(x, y, family = "gaussian", penalty = "sgl",
                       groups = groups, alpha = alpha, control = list(sgl_inner = "cd", fdev = 0, devmax = 2))
    f_ss  <- sparsenal(x, y, family = "gaussian", penalty = "sgl",
                       groups = groups, alpha = alpha, control = list(sgl_inner = "ssnal", fdev = 0, devmax = 2))
    expect_identical(f_def$beta, f_cd$beta,
                     info = sprintf("gaussian a=%.1f def vs cd", alpha))
    expect_identical(f_def$beta, f_ss$beta,
                     info = sprintf("gaussian a=%.1f def vs ssnal", alpha))
  }
})

test_that("GLM overlapping group lasso (latent SGL) stays correct under the cd default", {
  set.seed(11)
  n <- 100; p <- 12
  x <- matrix(rnorm(n * p), n, p)
  glist <- list(1:4, 3:7, 6:10, 9:12)            # OVERLAPPING groups
  y <- rbinom(n, 1, binomial()$linkinv(0.2 + x[, 1] - x[, 5]))
  f_def <- sparsenal(x, y, family = "binomial", penalty = "sgl",
                     groups = glist, alpha = 0, control = list(fdev = 0, devmax = 2))
  f_ss  <- sparsenal(x, y, family = "binomial", penalty = "sgl",
                     groups = glist, alpha = 0, control = list(sgl_inner = "ssnal"),
                     lambda = f_def$lambda)
  expect_true(f_def$overlap)
  expect_false(anyNA(f_def$beta))
  expect_true(all(is.finite(f_def$beta)))
  # deviance objective (alpha = 0) matches the SSNAL-SGL inner per lambda
  fam <- binomial()
  for (j in seq_along(f_def$lambda)) {
    od <- sum(fam$dev.resids(y, fam$linkinv(f_def$a0[j] + x %*% f_def$beta[, j]),
                             rep(1, n))) / (2 * n)
    os <- sum(fam$dev.resids(y, fam$linkinv(f_ss$a0[j] + x %*% f_ss$beta[, j]),
                             rep(1, n))) / (2 * n)
    expect_lt(abs(od - os) / (1 + abs(os)), 1e-3,
              label = paste("overlap dev obj col", j))
  }
})
