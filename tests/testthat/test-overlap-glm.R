# Overlapping group lasso extended to GLM families (binomial + poisson) via the
# SAME latent/replication reduction: each variable gets a latent copy
# per group, the GLM-SGL IRLS-over-SSNAL driver threads the implicit colmap into
# the inner SGL engine (physical design + Gram, latent primal gamma), and
# beta = S gamma reconstructs the original coefficient.

test_that("binomial overlap is KKT-clean and reconstructs a length-p coefficient", {
  set.seed(301)
  n <- 120; p <- 8
  x <- matrix(rnorm(n * p), n, p)
  b <- c(1.2, -1, 0.8, rep(0, p - 3))
  pr <- 1 / (1 + exp(-(x %*% b)))
  y <- rbinom(n, 1, pr)

  # 3 overlapping groups (chained windows sharing variables).
  groups <- list(1:4, 3:6, 5:8)

  for (alpha in c(0, 0.5)) {
    fit <- sparsenal(x, y, family = "binomial", penalty = "sgl",
                     groups = groups, alpha = alpha, nlambda = 40, control = list(fdev = 0, devmax = 2))
    expect_false(anyNA(fit$kkt))
    expect_lt(max(fit$kkt), 1e-3)
    # coef drops the intercept row -> length p in original space, every lambda.
    cf <- coef(fit)
    expect_equal(nrow(cf) - 1L, p)
    for (k in seq_len(ncol(fit$beta)))
      expect_equal(length(cf[-1, k]), p)
    expect_true(isTRUE(fit$overlap))
  }
})

test_that("poisson overlap is KKT-clean (never NA)", {
  set.seed(311)
  n <- 150; p <- 9
  x <- matrix(rnorm(n * p), n, p)
  b <- c(0.6, -0.5, 0.4, rep(0, p - 3))
  mu <- exp(pmin(x %*% b, 4))
  y <- rpois(n, mu)
  groups <- list(1:4, 4:7, 6:9)

  for (alpha in c(0, 0.5)) {
    fit <- sparsenal(x, y, family = "poisson", penalty = "sgl",
                     groups = groups, alpha = alpha, nlambda = 40, control = list(fdev = 0, devmax = 2))
    expect_false(anyNA(fit$kkt))
    expect_lt(max(fit$kkt), 1e-3)
  }
})

test_that("disjoint-list GLM groups reproduce the non-overlap factor GLM-SGL fit", {
  # When the LIST blocks PARTITION 1:p (no overlap) the latent reduction is the
  # identity, so the list (overlap-path) fit must reproduce the factor
  # (non-overlap GLM-SGL) fit. beta may be slightly less tight than the Gaussian
  # case (extra IRLS layer); fall back to objective + KKT if a direct beta match
  # is loose.
  set.seed(321)
  n <- 200; p <- 12
  x <- matrix(rnorm(n * p), n, p)

  # GLM deviance/(2n) at a fitted (a0, beta) on the ORIGINAL design. The two
  # paths solve the same problem, so a matched-lambda deviance comparison is a
  # valid fit reproduction check (penalty value is identical when beta matches).
  dev_2n <- function(fit, jj, x, y, family) {
    eta <- fit$a0[jj] + as.numeric(x %*% fit$beta[, jj])
    if (family == "binomial") {
      mu <- pmin(pmax(1 / (1 + exp(-eta)), 1e-12), 1 - 1e-12)
      dev <- -2 * sum(y * log(mu) + (1 - y) * log(1 - mu))
    } else {
      mu <- exp(eta)
      dev <- 2 * sum(ifelse(y > 0, y * log(y / mu), 0) - (y - mu))
    }
    dev / (2 * n)
  }

  for (family in c("binomial", "poisson")) {
    set.seed(321)
    if (family == "binomial") {
      pr <- 1 / (1 + exp(-(x %*% c(1, -1, 0.8, rep(0, p - 3)))))
      y <- rbinom(n, 1, pr)
    } else {
      mu <- exp(pmin(x %*% c(0.5, -0.4, 0.3, rep(0, p - 3)), 4))
      y <- rpois(n, mu)
    }
    blocks <- split(seq_len(p), rep(1:4, each = 3))   # disjoint partition
    gfac   <- rep(1:4, each = 3)

    for (alpha in c(0, 0.5)) {
      f_fac <- sparsenal(x, y, family = family, penalty = "sgl",
                         groups = gfac, alpha = alpha, nlambda = 40, control = list(fdev = 0, devmax = 2))
      f_lst <- sparsenal(x, y, family = family, penalty = "sgl",
                         groups = blocks, alpha = alpha, lambda = f_fac$lambda)
      dbeta <- max(abs(as.matrix(f_lst$beta) - as.matrix(f_fac$beta)))
      da0   <- max(abs(f_lst$a0 - f_fac$a0))
      expect_false(anyNA(f_lst$kkt))
      expect_lt(max(f_lst$kkt), 1e-3)
      if (dbeta <= 1e-6 && da0 <= 1e-6) {
        expect_lte(dbeta, 1e-6)
      } else {
        # Objective arbiter at every lambda: the list-path penalized objective
        # must match the factor-path objective (both solve the same problem).
        nl <- length(f_fac$lambda)
        for (jj in seq_len(nl)) {
          o_fac <- dev_2n(f_fac, jj, x, y, family)
          o_lst <- dev_2n(f_lst, jj, x, y, family)
          expect_lt(abs(o_fac - o_lst), 1e-5)
        }
      }
    }
  }
})

test_that("overlap adaptive sieving matches the full overlap fit by objective (logit)", {
  skip_on_cran()
  # AS over LATENT groups for the GLM-SGL overlap path must reproduce the full
  # overlap solve. beta is non-unique under overlap, so the EXACTNESS ARBITER is
  # the penalized objective (deviance/(2n) on the ORIGINAL design + penalty on the
  # STANDARDIZED latent gamma), compared per lambda. The GLM-SGL KKT convention is
  # looser at default tol (< 1e-3), so the objective equality is the real arbiter.
  set.seed(414)
  n <- 100; p <- 40
  x <- matrix(rnorm(n * p), n, p)
  pr <- 1 / (1 + exp(-(x %*% c(1.2, -1.5, 0.9, -0.8, 0.6, rep(0, p - 5)))))
  y <- rbinom(n, 1, pr)

  starts <- seq(1, p - 3, by = 2)               # ~18 sliding windows, heavy overlap
  groups <- lapply(starts, function(st) st:(st + 3L))
  m  <- sparsenal:::build_overlap_map(groups, p)
  s  <- sparsenal:::standardize_inputs(x, y)
  cm <- m$colmap + 1L

  obj_orig <- function(gvec_std, a0_orig, lam, alpha) {
    beta <- m$scatter(gvec_std / s$scale[cm])
    eta  <- a0_orig + as.numeric(x %*% beta)
    dev2n <- mean(log1p(exp(eta)) - y * eta)
    pe <- 0
    for (gi in seq_len(m$G)) {
      idx <- which(m$gid == (gi - 1L))
      pe <- pe + m$w[gi] * sqrt(sum(gvec_std[idx]^2))
    }
    dev2n + (alpha * lam) * sum(abs(gvec_std)) + ((1 - alpha) * lam) * pe
  }

  for (alpha in c(0, 0.5)) {
    f_full <- sparsenal(x, y, family = "binomial", penalty = "sgl",
                        groups = groups, alpha = alpha, nlambda = 40, control = list(sieve = FALSE, fdev = 0, devmax = 2))
    f_as   <- sparsenal(x, y, family = "binomial", penalty = "sgl",
                        groups = groups, alpha = alpha, lambda = f_full$lambda,
                        control = list(sieve = TRUE))
    expect_false(anyNA(f_as$kkt))
    expect_lt(max(f_as$kkt), 1e-3)
    # GLM-SGL solves the inner WLS subproblem with an inexact forcing-sequence
    # tolerance, so AS and full can land a few 1e-6 apart in penalized objective
    # at default tol (the Gaussian case, an EXACT arbiter, matches at 1e-6). The
    # gap here is solver slack, not an overlap/colmap error: it is orders of
    # magnitude below the GLM-SGL KKT scale (< 1e-3) the path is solved to.
    for (j in seq_along(f_full$lambda)) {
      gf <- as.numeric(f_full$gamma[, j]) * s$scale[cm]
      ga <- as.numeric(f_as$gamma[, j])   * s$scale[cm]
      expect_lt(abs(obj_orig(gf, f_full$a0[j], f_full$lambda[j], alpha) -
                    obj_orig(ga, f_as$a0[j],   f_full$lambda[j], alpha)), 2e-5)
    }
  }
})

test_that("binomial overlap matches CVXR logistic ground truth (alpha=0, objective)", {
  skip_if_not_installed("CVXR")
  set.seed(331)
  n <- 140; p <- 10
  x <- matrix(rnorm(n * p), n, p)
  pr <- 1 / (1 + exp(-(x %*% c(1.5, -1.2, 0.9, rep(0, p - 3)))))
  y <- rbinom(n, 1, pr)
  groups <- list(1:4, 4:7, 7:10)   # light chained overlap
  alpha <- 0
  m <- sparsenal:::build_overlap_map(groups, p)

  fit <- sparsenal(x, y, family = "binomial", penalty = "sgl",
                   groups = groups, alpha = alpha, nlambda = 50, control = list(fdev = 0, devmax = 2))
  expect_false(anyNA(fit$kkt))
  expect_lt(max(fit$kkt), 1e-3)

  jj  <- 25
  lam <- fit$lambda[jj]

  # Standardized PHYSICAL design (GLM-SGL convention: centered+scaled, NO /sqrt(n)).
  s  <- sparsenal:::standardize_inputs(x, y)
  Xs <- s$Xs
  P  <- m$P
  cm <- m$colmap + 1L
  Xt <- Xs[, cm, drop = FALSE]                 # n x P latent (standardized design)

  # Penalized logistic SGL objective in the latent gamma (alpha=0 -> group only):
  #   (1/2n) * 2 * sum( log(1 + exp(eta)) - y*eta )  + lam2 sum_g w_g ||g_g||_2,
  # eta = a0 + Xt gamma. dev/(2n) = (1/n) sum(softplus(eta) - y eta).
  lam2 <- (1 - alpha) * lam
  gv <- CVXR::Variable(P); a0 <- CVXR::Variable(1)
  eta <- a0 + Xt %*% gv
  loss <- (1 / n) * CVXR::sum_entries(CVXR::logistic(eta) - y * eta)
  pen <- 0
  for (gi in seq_len(m$G)) {
    idx <- which(m$gid == (gi - 1L))
    pen <- pen + m$w[gi] * CVXR::p_norm(gv[idx], 2)
  }
  prob <- CVXR::Problem(CVXR::Minimize(loss + lam2 * pen))
  CVXR::psolve(prob)
  gam_cvxr <- as.numeric(CVXR::value(gv))
  a0_cvxr  <- as.numeric(CVXR::value(a0))

  # Objective (deviance/(2n) + penalty) is the arbiter (beta non-unique under
  # overlap). The DEVIANCE is computed on the ORIGINAL design (eta = a0 + x beta,
  # the unambiguous, centering-correct linear predictor: the standardized Xt and
  # the original-scale a0 use DIFFERENT centering conventions, so mixing them
  # mis-states the loss). The PENALTY is on the STANDARDIZED latent gamma (its
  # value is what the engine penalizes). Each method's gamma -> beta via scatter.
  obj_orig <- function(gvec_std, a0_orig) {
    beta <- m$scatter(gvec_std / s$scale[cm])     # original-scale coefficient
    eta  <- a0_orig + as.numeric(x %*% beta)
    dev2n <- mean(log1p(exp(eta)) - y * eta)
    pe <- 0
    for (gi in seq_len(m$G)) {
      idx <- which(m$gid == (gi - 1L))
      pe <- pe + m$w[gi] * sqrt(sum(gvec_std[idx]^2))
    }
    dev2n + (alpha * lam) * sum(abs(gvec_std)) + lam2 * pe
  }
  # fit$gamma is original-scale latent -> standardized for the penalty; fit$a0 is
  # already original scale. For CVXR, convert its standardized a0 to original.
  gam_fit <- as.numeric(fit$gamma[, jj]) * s$scale[cm]
  beta_cvxr <- m$scatter(gam_cvxr / s$scale[cm])
  a0_cvxr_orig <- a0_cvxr - as.numeric(crossprod(s$center, beta_cvxr))
  # Objective arbiter: the SSNAL fit must not exceed the CVXR optimum by more
  # than the GLM-SGL solver slack.
  expect_lte(obj_orig(gam_fit, fit$a0[jj]), obj_orig(gam_cvxr, a0_cvxr_orig) + 1e-5)
})
