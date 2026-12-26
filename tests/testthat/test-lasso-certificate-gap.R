# A certified lasso point must be within tol (relative) of the minimum.
# Before October 2026 the lasso certificate was the relative KKT residual
# alone; on near-collinear designs it passed points whose objective was up to
# 15 percent above the minimum (Tecator spectra; reproduced by the synthetic
# "spectra" design below, smallest singular value of the scaled design about
# 3e-5). The certificate now also requires the relative duality gap, and
# failing points are polished (inst/include/lasso_certificate.h,
# inst/include/glm_lasso_certificate.h).

spectra_design <- function(n = 60, p = 40, noise = 1e-4, seed = 20261101) {
  set.seed(seed)
  tt <- seq(0, 1, length.out = p)
  basis <- sapply(1:5, function(k) exp(-((tt - k / 6)^2) / 0.02))
  a <- matrix(rexp(n * 5), n, 5)
  x <- a %*% t(basis) + noise * matrix(rnorm(n * p), n, p)
  eta <- drop(a %*% c(1, -2, 0.5, 1.5, -1))
  list(x = x, y = eta + 0.1 * rnorm(n), eta = eta)
}

# The scaled Gaussian problem of the Technical details vignette.
scaled_problem <- function(x, y) {
  n <- nrow(x)
  s <- sqrt(colMeans(sweep(x, 2, colMeans(x))^2))
  list(A = scale(x, center = TRUE, scale = s) / sqrt(n), b = (y - mean(y)) / sqrt(n), s = s)
}

# Relative duality gap at the scaled residual (independent R recomputation).
r_relative_gap <- function(fit, sp, pf = rep(1, ncol(sp$A))) {
  t(vapply(seq_along(fit$lambda), function(k) {
    bt <- fit$beta[, k] * sp$s; lam <- fit$lambda[k]
    r <- drop(sp$A %*% bt) - sp$b; g <- drop(crossprod(sp$A, r))
    pen <- is.finite(pf) & pf > 0
    th <- min(1, lam * pf[pen] / abs(g[pen]))
    primal <- sum(r^2) / 2 + lam * sum((pf * abs(bt))[bt != 0])
    gap <- (1 - th)^2 * sum(r^2) / 2 + sum(pmax(lam * pf * abs(bt) + th * bt * g, 0)[bt != 0])
    c(relative_gap = gap / primal, primal = primal)
  }, numeric(2)))
}

lambda_grid <- function(x, y, ratio = 1e-6, n = 30, ...) {
  lmax <- max(sparsenal(x, y, nlambda = 2, ...)$lambda)
  lmax * exp(seq(0, log(ratio), length.out = n))
}

test_that("certified Gaussian lasso points have a duality gap within tol", {
  d <- spectra_design()
  fit <- suppressWarnings(sparsenal(d$x, d$y, lambda = lambda_grid(d$x, d$y)))
  sp <- scaled_problem(d$x, d$y)
  rg <- r_relative_gap(fit, sp)
  expect_true(sum(fit$certified) >= 25)
  expect_true(all(rg[fit$certified, "relative_gap"] <= 1e-6 * (1 + 1e-6)))
  expect_equal(unname(rg[, "primal"]), unname(fit$objective), tolerance = 1e-9)
  expect_equal(unname(fit$gap), unname(rg[, "relative_gap"]), tolerance = 1e-6)
  expect_identical(fit$diagnostics$relative_gap, fit$gap)
  expect_type(fit$polished, "logical")
  # the same certificate on the sparse-storage route
  xs <- methods::as(d$x, "CsparseMatrix")
  fs <- suppressWarnings(sparsenal(xs, d$y, lambda = fit$lambda))
  rs <- r_relative_gap(fs, sp)
  expect_true(all(rs[fs$certified, "relative_gap"] <= 1e-6 * (1 + 1e-6)))
})

test_that("certified Gaussian lasso points match an exact solver", {
  skip_on_cran()
  skip_if_not_installed("CVXR")
  d <- spectra_design()
  fit <- suppressWarnings(sparsenal(d$x, d$y, lambda = lambda_grid(d$x, d$y)))
  sp <- scaled_problem(d$x, d$y)
  ref <- vapply(seq_along(fit$lambda), function(k) {
    b <- CVXR::Variable(ncol(sp$A))
    pr <- CVXR::Problem(CVXR::Minimize(CVXR::sum_squares(sp$b - sp$A %*% b) / 2 +
                                         fit$lambda[k] * CVXR::p_norm(b, 1)))
    suppressWarnings(CVXR::psolve(pr, solver = "CLARABEL", tol_gap_abs = 1e-12,
                                  tol_gap_rel = 1e-12, tol_feas = 1e-12))
  }, numeric(1))
  excess <- (fit$objective - ref) / ref
  expect_true(all(excess[fit$certified] <= 1e-6))
})

test_that("penalty factors with zero and infinite entries keep the gap certificate", {
  d <- spectra_design()
  pf <- rep(1, ncol(d$x)); pf[3] <- 0; pf[7] <- Inf; pf[11] <- 2
  fit <- suppressWarnings(sparsenal(d$x, d$y, penalty.factor = pf,
                                    lambda = lambda_grid(d$x, d$y, penalty.factor = pf)))
  expect_true(all(fit$beta[7, ] == 0))
  expect_true(sum(fit$certified) >= 20)
  sp <- scaled_problem(d$x, d$y)
  # The gap with an unpenalized coordinate projects the residual off its
  # column; recompute it in R the same way.
  pfr <- fit$penalty.factor
  rel <- vapply(seq_along(fit$lambda), function(k) {
    bt <- fit$beta[, k] * sp$s; lam <- fit$lambda[k]
    r <- drop(sp$A %*% bt) - sp$b
    U <- which(pfr == 0)
    xi0 <- r - sp$A[, U, drop = FALSE] %*% qr.solve(sp$A[, U, drop = FALSE], r)
    h <- drop(crossprod(sp$A, xi0)); h[U] <- 0
    pen <- is.finite(pfr) & pfr > 0
    th <- min(1, lam * pfr[pen] / abs(h[pen]))
    nz <- bt != 0
    primal <- sum(r^2) / 2 + lam * sum(pfr[nz] * abs(bt[nz]))
    gap <- sum((r - th * xi0)^2) / 2 + sum(pmax(lam * pfr[nz] * abs(bt[nz]) + th * bt[nz] * h[nz], 0))
    gap / primal
  }, numeric(1))
  expect_true(all(rel[fit$certified] <= 1e-6 * (1 + 1e-6)))
})

test_that("certified binomial lasso points match an exact solver", {
  skip_on_cran()
  skip_if_not_installed("CVXR")
  d <- spectra_design()
  set.seed(20261102)
  yb <- rbinom(length(d$eta), 1, plogis(3 * (d$eta - mean(d$eta))))
  fit <- suppressWarnings(sparsenal(d$x, yb, family = "binomial",
    lambda = lambda_grid(d$x, yb, ratio = 1e-4, n = 15, family = "binomial")))
  expect_true(sum(fit$certified) >= 10)
  expect_true(all(fit$gap[fit$certified] <= 1e-6))
  n <- nrow(d$x); s <- sqrt(colMeans(sweep(d$x, 2, colMeans(d$x))^2))
  Xs <- scale(d$x, center = TRUE, scale = s)
  obj <- function(a0, bt, lam) {
    eta <- a0 + drop(Xs %*% bt); mean(log1p(exp(eta)) - yb * eta) + lam * sum(abs(bt))
  }
  for (k in which(fit$certified)) {
    bt <- fit$beta[, k] * s
    a0 <- fit$a0[k] + sum(colMeans(d$x) * fit$beta[, k])
    b <- CVXR::Variable(ncol(Xs)); a <- CVXR::Variable(1)
    eta <- a + Xs %*% b
    pr <- CVXR::Problem(CVXR::Minimize(sum(CVXR::logistic(eta) - yb * eta) / n +
                                         fit$lambda[k] * CVXR::p_norm(b, 1)))
    suppressWarnings(CVXR::psolve(pr, solver = "CLARABEL", tol_gap_abs = 1e-12,
                                  tol_gap_rel = 1e-12, tol_feas = 1e-12))
    ref <- obj(as.numeric(CVXR::value(a)), as.numeric(CVXR::value(b)), fit$lambda[k])
    expect_lte((obj(a0, bt, fit$lambda[k]) - ref) / ref, 1e-6)
  }
})

test_that("observation weights keep the Gaussian gap certificate", {
  skip_on_cran()
  skip_if_not_installed("CVXR")
  d <- spectra_design()
  set.seed(20261103)
  w <- rexp(nrow(d$x)); w <- w * length(w) / sum(w)
  lam <- lambda_grid(d$x, d$y, ratio = 1e-5, n = 12, weights = w, standardize = FALSE)
  fit <- suppressWarnings(sparsenal(d$x, d$y, weights = w, standardize = FALSE, lambda = lam))
  expect_true(sum(fit$certified) >= 8)
  expect_true(all(fit$gap[fit$certified] <= 1e-6))
  obj <- function(a0, b, l) sum(w * (d$y - a0 - drop(d$x %*% b))^2) / (2 * sum(w)) + l * sum(abs(b))
  # the objective convention used here is the fit's own
  expect_equal(vapply(seq_along(lam), function(k) obj(fit$a0[k], fit$beta[, k], fit$lambda[k]), 1),
               unname(fit$objective), tolerance = 1e-9)
  for (k in which(fit$certified)) {
    b <- CVXR::Variable(ncol(d$x)); a <- CVXR::Variable(1)
    # CVXR 1.8.2's quadratic path drops constant weights on elementwise squares
    # (sum(w * r^2) is solved as sum(r^2)); sum_squares(sqrt(w) * r) is exact.
    pr <- CVXR::Problem(CVXR::Minimize(CVXR::sum_squares(sqrt(w) * (d$y - a - d$x %*% b)) / (2 * sum(w)) +
                                         fit$lambda[k] * CVXR::p_norm(b, 1)))
    suppressWarnings(CVXR::psolve(pr, solver = "CLARABEL", tol_gap_abs = 1e-12,
                                  tol_gap_rel = 1e-12, tol_feas = 1e-12))
    ref <- obj(as.numeric(CVXR::value(a)), as.numeric(CVXR::value(b)), fit$lambda[k])
    expect_lte(abs(fit$objective[k] - ref) / ref, 1e-6)
  }
})

test_that("Poisson (log link) certified points match an exact solver", {
  skip_on_cran()
  skip_if_not_installed("CVXR")
  d <- spectra_design()
  set.seed(20261104)
  yp <- rpois(length(d$eta), exp(0.3 * (d$eta - mean(d$eta))))
  lam <- lambda_grid(d$x, yp, ratio = 1e-3, n = 10, family = "poisson", standardize = FALSE)
  fit <- suppressWarnings(sparsenal(d$x, yp, family = "poisson", standardize = FALSE, lambda = lam))
  expect_true(sum(fit$certified) >= 6)
  expect_true(all(fit$gap[fit$certified] <= 1e-6))
  obj <- function(a0, b, l) {
    eta <- a0 + drop(d$x %*% b); mean(exp(eta) - yp * eta) + l * sum(abs(b))
  }
  for (k in which(fit$certified)) {
    b <- CVXR::Variable(ncol(d$x)); a <- CVXR::Variable(1)
    eta <- a + d$x %*% b
    pr <- CVXR::Problem(CVXR::Minimize(sum(exp(eta) - yp * eta) / length(yp) +
                                         fit$lambda[k] * CVXR::p_norm(b, 1)))
    suppressWarnings(CVXR::psolve(pr, solver = "CLARABEL", tol_gap_abs = 1e-12,
                                  tol_gap_rel = 1e-12, tol_feas = 1e-12))
    ref <- obj(as.numeric(CVXR::value(a)), as.numeric(CVXR::value(b)), fit$lambda[k])
    # the objectives differ by the constant of the deviance; compare differences
    expect_lte(obj(fit$a0[k], fit$beta[, k], fit$lambda[k]) - ref, 1e-6 * abs(fit$objective[k]))
  }
})

test_that("a non-canonical link (probit) is certified by its gap", {
  d <- spectra_design()
  set.seed(20261105)
  yb <- rbinom(length(d$eta), 1, pnorm(d$eta - mean(d$eta)))
  lam <- lambda_grid(d$x, yb, ratio = 1e-3, n = 10, family = binomial("probit"))
  fit <- suppressWarnings(sparsenal(d$x, yb, family = binomial("probit"), lambda = lam))
  ref <- suppressWarnings(sparsenal(d$x, yb, family = binomial("probit"), lambda = lam, tol = 1e-10))
  expect_false(anyNA(fit$gap))
  expect_true(sum(fit$certified) >= 6)
  expect_true(all(fit$gap[fit$certified] <= 1e-6))
  both <- fit$certified & ref$certified
  expect_true(sum(both) >= 6)
  # the tol = 1e-10 fit is within 1e-10 of the minimum, so it is a reference
  expect_true(all((fit$objective[both] - ref$objective[both]) / ref$objective[both] <= 1e-6 + 1e-10))
})

test_that("closed-domain links keep the KKT-only certificate with gap NA", {
  skip_on_cran()
  d <- spectra_design()
  set.seed(20261106)
  yb <- rbinom(length(d$eta), 1, 0.3)
  fit <- suppressWarnings(sparsenal(d$x, yb, family = binomial("log"), nlambda = 8))
  expect_true(all(is.na(fit$gap) & !is.nan(fit$gap)))
  expect_true(all(is.na(fit$diagnostics$relative_gap)))
  expect_true(all(fit$kkt[fit$certified] <= fit$tol))
  expect_true(any(fit$certified))
})
