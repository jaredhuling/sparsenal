# Overlapping group lasso via the latent/replication reduction.
# The list-of-index-vectors `groups` form triggers the reduction: each variable
# gets a latent copy per group, solved by the non-overlap SGL engine over an
# implicit expanded design, with beta = S gamma reconstructed afterward.

test_that("disjoint-list groups reproduce the non-overlap factor SGL fit", {
  # Strongest regression anchor: when the LIST blocks PARTITION 1:p (no overlap),
  # the latent reduction is the identity (each variable in exactly one group), so
  # the list fit must equal the factor fit bit-for-bit (to solver tolerance).
  set.seed(101)
  n <- 200; p <- 30
  x <- matrix(rnorm(n * p), n, p)
  b <- c(rep(c(1, -1, 0.5), 2), rep(0, p - 6))
  y <- as.numeric(x %*% b + 0.3 * rnorm(n))

  blocks <- split(seq_len(p), rep(1:10, each = 3))   # disjoint partition
  gfac   <- rep(1:10, each = 3)                       # same partition as a factor

  # Both fits run on the same engine in each comparison: by default the
  # alpha = 0 factor and list fits both take block coordinate descent
  # (gaussian_group_bcd.h; the list fit on the implicit expanded design), and
  # with SSNAL_SGL_BCD=0 both take SSNAL. Different engines agree only to
  # solver tolerance. alpha > 0 runs SSNAL on both routings.
  old_env <- Sys.getenv("SSNAL_SGL_BCD", unset = NA)
  on.exit(if (is.na(old_env)) Sys.unsetenv("SSNAL_SGL_BCD") else Sys.setenv(SSNAL_SGL_BCD = old_env))
  for (engine_env in c("default", "0")) {
    if (engine_env == "0") Sys.setenv(SSNAL_SGL_BCD = "0") else Sys.unsetenv("SSNAL_SGL_BCD")
    for (alpha in c(0, 0.5, 1)) {
      f_fac <- sparsenal(x, y, penalty = "sgl", groups = gfac, alpha = alpha,
                         nlambda = 50, control = list(fdev = 0, devmax = 2))
      f_lst <- sparsenal(x, y, penalty = "sgl", groups = blocks, alpha = alpha,
                         lambda = f_fac$lambda)
      expect_identical(f_lst$diagnostics$solver_route, f_fac$diagnostics$solver_route)
      expect_equal(as.matrix(f_lst$beta), as.matrix(f_fac$beta), tolerance = 1e-9)
      expect_true(all(f_lst$kkt < 1e-5))
    }
  }
})

test_that("overlapping group lasso matches CVXR ground truth (alpha=0)", {
  skip_if_not_installed("CVXR")
  set.seed(202)
  n <- 150; p <- 12
  x <- matrix(rnorm(n * p), n, p)
  b <- c(2, -1.5, 1, rep(0, p - 3))
  y <- as.numeric(x %*% b + 0.3 * rnorm(n))

  # Light, identified overlap: chained windows sharing one variable each.
  groups <- list(1:4, 4:7, 7:10, 10:12)
  m <- sparsenal:::build_overlap_map(groups, p)
  alpha <- 0

  fit <- sparsenal(x, y, penalty = "sgl", groups = groups, alpha = alpha,
                   nlambda = 60, control = list(fdev = 0, devmax = 2))
  expect_true(all(fit$kkt < 1e-5))

  # Mid-path lambda for the oracle comparison.
  jj  <- 30
  lam <- fit$lambda[jj]

  # Build the standardized expanded design X~ = Xs S (FOR THE ORACLE ONLY).
  s   <- sparsenal:::standardize_inputs(x, y)
  Xs  <- s$Xs; yc <- s$yc
  A   <- Xs / sqrt(n); bb <- yc / sqrt(n)
  P   <- m$P
  cm  <- m$colmap + 1L                       # 1-based expanded -> original
  Xt  <- A[, cm, drop = FALSE]               # n x P (latent, standardized, /sqrt(n))

  # Latent SGL in CVXR: min 1/2||A~ g - b||^2 + lam2 sum_g w_g ||g_g||_2
  # (alpha = 0 -> no L1 term). lam2 = (1 - alpha) * lam.
  lam2 <- (1 - alpha) * lam
  g    <- CVXR::Variable(P)
  pen  <- 0
  for (gi in seq_len(m$G)) {
    idx <- which(m$gid == (gi - 1L))
    pen <- pen + m$w[gi] * CVXR::p_norm(g[idx], 2)
  }
  obj  <- 0.5 * CVXR::sum_squares(Xt %*% g - bb) + lam2 * pen
  prob <- CVXR::Problem(CVXR::Minimize(obj))
  CVXR::psolve(prob)
  gam  <- as.numeric(CVXR::value(g))

  # Reconstruct beta in the standardized space then unstandardize: each latent
  # coord shares its original column's scale.
  gam_unstd <- gam / s$scale[cm]
  beta_cvxr <- m$scatter(gam_unstd)

  beta_fit <- as.numeric(fit$beta[, jj])

  # Light overlap is identified, so a direct beta match should hold; if not,
  # fall back to the penalized objective (the exactness arbiter).
  dbeta <- max(abs(beta_fit - beta_cvxr))
  if (dbeta <= 1e-4) {
    expect_lt(dbeta, 1e-4)
  } else {
    # Penalized objective on the ORIGINAL (standardized) scale at lam.
    pen_obj <- function(beta_orig) {
      g_std <- (beta_orig * s$scale)[cm]            # scatter not needed for obj on beta? use latent
      NA
    }
    # Objective comparison via the latent representation each method produced.
    lat_obj <- function(gvec) {
      r <- 0.5 * sum((Xt %*% gvec - bb)^2)
      pe <- 0
      for (gi in seq_len(m$G)) {
        idx <- which(m$gid == (gi - 1L))
        pe <- pe + m$w[gi] * sqrt(sum(gvec[idx]^2))
      }
      r + (alpha * lam) * sum(abs(gvec)) + lam2 * pe
    }
    gam_fit <- as.numeric(fit$gamma[, jj]) * s$scale[cm]  # back to standardized latent
    expect_lte(lat_obj(gam_fit), lat_obj(gam) + 1e-6)
  }
})

test_that("overlap adaptive sieving matches the full overlap fit by objective (gaussian)", {
  # AS over LATENT groups must reproduce the full overlap SGL solve. beta is
  # non-unique under overlap, so the EXACTNESS ARBITER is the penalized objective
  # on the latent gamma (standardized latent space), compared per lambda. Heavy
  # sliding-window overlap so many latent groups are active mid-path.
  set.seed(404)
  n <- 100; p <- 40
  x <- matrix(rnorm(n * p), n, p)
  b <- c(1.5, -2, 1, -1, 0.8, rep(0, p - 5))
  y <- as.numeric(x %*% b + 0.3 * rnorm(n))

  # ~18 sliding windows of width 4, stride 2 (heavy overlap).
  starts <- seq(1, p - 3, by = 2)
  groups <- lapply(starts, function(st) st:(st + 3L))
  m  <- sparsenal:::build_overlap_map(groups, p)

  # Standardized latent design (FOR THE OBJECTIVE ONLY).
  s  <- sparsenal:::standardize_inputs(x, y)
  A  <- s$Xs / sqrt(n); bb <- s$yc / sqrt(n)
  cm <- m$colmap + 1L
  Xt <- A[, cm, drop = FALSE]                  # n x P standardized latent design

  lat_obj <- function(gvec, lam, alpha) {
    r  <- 0.5 * sum((Xt %*% gvec - bb)^2)
    pe <- 0
    for (gi in seq_len(m$G)) {
      idx <- which(m$gid == (gi - 1L))
      pe  <- pe + m$w[gi] * sqrt(sum(gvec[idx]^2))
    }
    r + (alpha * lam) * sum(abs(gvec)) + ((1 - alpha) * lam) * pe
  }

  for (alpha in c(0, 0.5)) {
    f_full <- sparsenal(x, y, penalty = "sgl", groups = groups, alpha = alpha,
                        nlambda = 40, control = list(sieve = FALSE, fdev = 0, devmax = 2))
    f_as   <- sparsenal(x, y, penalty = "sgl", groups = groups, alpha = alpha,
                        lambda = f_full$lambda, control = list(sieve = TRUE))

    expect_false(anyNA(f_as$kkt))
    expect_lt(max(f_as$kkt), 1e-6)

    # Per-lambda penalized-objective gap on the standardized latent gamma.
    for (j in seq_along(f_full$lambda)) {
      gf <- as.numeric(f_full$gamma[, j]) * s$scale[cm]
      ga <- as.numeric(f_as$gamma[, j])   * s$scale[cm]
      expect_lt(abs(lat_obj(gf, f_full$lambda[j], alpha) -
                    lat_obj(ga, f_full$lambda[j], alpha)), 1e-6)
    }
  }
})
