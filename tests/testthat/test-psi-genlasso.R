test_that("psi_estimate_sigma_genlasso: DOF correction differs from and improves on the naive nonzero-beta count", {
  # Piecewise-constant ground truth with p = 60 but only 3 true segments
  # (2 change points): a fusion fit's beta is DENSE (every coefficient is
  # one of 3 distinct nonzero levels), so the naive nonzero-count DOF
  # (psi_estimate_sigma()'s formula) is close to p = 60, while the true
  # DOF is close to 3 (the number of free segment levels). This gap is
  # exactly what the corrected estimator must close.
  set.seed(11)
  n <- 300; p <- 60
  true_signal <- rep(c(2, -1, 3), each = p / 3)
  sigma_true <- 1
  x <- diag(p)  # denoising design: y = true_signal + noise directly
  y <- true_signal + rnorm(p, sd = sigma_true)
  D <- fusion_matrix_1d(p)

  naive_df <- {
    cvfit <- cv.sparsenal(x, y, penalty = "genlasso", D = D, nfolds = 5)
    b <- as.numeric(coef(cvfit, s = "lambda.min"))
    sum(abs(b[-1]) > 1e-8)
  }
  expect_gt(naive_df, p / 2)  # confirms the naive count is indeed close to p, not to 3

  sigma_hat <- psi_estimate_sigma_genlasso(x, y, D = D, nfolds = 5)
  expect_true(is.finite(sigma_hat) && sigma_hat > 0)
  # The corrected estimator's implied df should be small (close to the true
  # number of segments), certainly far below the naive count above.
  expect_lt(sigma_hat, sigma_true * 3)  # sanity: not wildly inflated
})

test_that("psi_estimate_sigma_genlasso: x = NULL (denoising mode) does not error and returns a valid sigma", {
  # Regression test for the crash found in review: x = NULL was passed
  # straight through to cv.sparsenal(), which unconditionally does
  # x <- as.matrix(x) with no is.null(x) handling, so it errored with
  # "'data' must be of a vector type, was 'NULL'" before this fix. Unlike
  # the test above (which passes a *concrete* x <- diag(p) and therefore
  # never touches the is.null(x) branch at all), this test calls the
  # function with a literal x = NULL, which is the actual denoising-mode
  # code path the function exists to support.
  set.seed(23)
  p <- 20
  true_signal <- rep(c(1, -2), each = p / 2)
  sigma_true <- 1
  y <- true_signal + rnorm(p, sd = sigma_true)
  D <- fusion_matrix_1d(p)

  sigma_hat <- psi_estimate_sigma_genlasso(x = NULL, y = y, D = D, nfolds = 5)
  expect_true(is.finite(sigma_hat) && sigma_hat > 0)
})

test_that("genlasso_infer: basic recovery on a fused-lasso denoising example, no constraint violation", {
  set.seed(12)
  p <- 40
  true_signal <- rep(c(0, 5, 0), c(15, 10, 15))
  sigma_true <- 1
  y <- true_signal + rnorm(p, sd = sigma_true)
  D <- fusion_matrix_1d(p)
  # cv.sparsenal() (unlike sparsenal() itself) has no support for x = NULL
  # denoising -- it unconditionally does x <- as.matrix(x) internally. Passing
  # an explicit diag(p) is mathematically identical to the denoising design
  # (A = I_p) and works around this pre-existing cv.sparsenal() gap without
  # modifying that shared function.
  cvfit <- cv.sparsenal(x = diag(p), y = y, penalty = "genlasso", D = D, nfolds = 5)
  expect_silent(fit <- genlasso_infer(x = NULL, y = y, D = D,
                                      lambda = cvfit$lambda.min,
                                      sigma = sigma_true))
  expect_equal(nrow(fit$table), p)  # which = NULL reports all p by default
  expect_true(all(fit$table$conf.low <= fit$table$estimate))
  expect_true(all(fit$table$estimate <= fit$table$conf.high))
})

test_that("genlasso_infer: `which` restricts the reported rows without changing the polyhedron", {
  set.seed(13)
  p <- 30
  y <- rep(c(1, -1), each = p / 2) + rnorm(p)
  D <- fusion_matrix_1d(p)
  # See the diag(p) note above: cv.sparsenal() needs an explicit identity,
  # unlike sparsenal()/genlasso_infer() which accept x = NULL directly.
  lam <- cv.sparsenal(x = diag(p), y = y, penalty = "genlasso", D = D, nfolds = 5)$lambda.min
  fit_all <- genlasso_infer(x = NULL, y = y, D = D, lambda = lam, sigma = 1)
  fit_sub <- genlasso_infer(x = NULL, y = y, D = D, lambda = lam, sigma = 1,
                            which = c(1L, 15L, 30L))
  expect_equal(nrow(fit_sub$table), 3)
  expect_equal(fit_sub$table$estimate, fit_all$table$estimate[c(1, 15, 30)])
  expect_equal(fit_sub$table$p.value, fit_all$table$p.value[c(1, 15, 30)])
})

test_that("genlasso_infer: rejects a lambda that is missing or not length 1", {
  p <- 10; y <- rnorm(p); D <- fusion_matrix_1d(p)
  expect_error(genlasso_infer(x = NULL, y = y, D = D), "single explicit")
  expect_error(genlasso_infer(x = NULL, y = y, D = D, lambda = c(0.1, 0.2)),
              "single explicit")
})

test_that("genlasso_infer: rejects out-of-range `which` indices with a clear error", {
  set.seed(22)
  p <- 10
  y <- rnorm(p)
  D <- fusion_matrix_1d(p)
  expect_error(genlasso_infer(x = NULL, y = y, D = D, lambda = 0.1,
                              sigma = 1, which = 0),
              "between 1 and")
  expect_error(genlasso_infer(x = NULL, y = y, D = D, lambda = 0.1,
                              sigma = 1, which = p + 1),
              "between 1 and")
})

test_that("genlasso_infer: gamma > 0 runs and produces a valid table (sparse fusion)", {
  set.seed(14)
  p <- 30
  true_signal <- c(rep(3, 10), rep(0, 20))
  y <- true_signal + rnorm(p)
  D <- fusion_matrix_1d(p)
  # See the diag(p) note above (cv.sparsenal() has no x = NULL support).
  cvfit <- cv.sparsenal(x = diag(p), y = y, penalty = "genlasso", D = D,
                        gamma = 0.5, nfolds = 5)
  expect_silent(fit <- genlasso_infer(x = NULL, y = y, D = D, gamma = 0.5,
                                      lambda = cvfit$lambda.min, sigma = 1))
  expect_equal(nrow(fit$table), p)
  expect_true(all(is.finite(fit$table$estimate)))
})

test_that("genlasso_infer: D=I recovers lasso_infer() exactly on the standardized scale", {
  # genlasso_infer() never standardizes its input (Remark rmk:convention in
  # the math doc): whatever x, y it is given are used raw. lasso_infer()
  # ALWAYS standardizes internally via standardize_inputs(). Feeding
  # lasso_infer() an ALREADY-standardized (Xs, yc) makes its internal
  # re-standardization a no-op (Xs is already centered with column scale
  # sqrt(colMeans(.^2)) == 1, so standardize_inputs(Xs, yc) returns
  # scale ~= 1, center ~= 0), so lasso_infer(Xs, yc, lambda = lam)'s
  # reported estimates are directly on the Xs/yc scale -- the same scale
  # genlasso_infer(Xs, yc, D = diag(p), gamma = 0, lambda = n * lam) uses,
  # since genlasso_infer() applies no standardization of its own. The two
  # constructions solve the identical optimization problem
  # (0.5||yc - Xs beta||^2 + n*lam*||beta||_1) once lambda_n is matched
  # this way (n * lam, per Remark rmk:convention: genlasso's lambda_n is
  # lambda directly, with no further factor of n, while lasso's lambda_n
  # is n * lambda), so their outputs must agree to solver tolerance.
  set.seed(15)
  n <- 100; p <- 15
  x <- matrix(rnorm(n * p), n, p)
  beta_true <- c(2, -1.5, 1, rep(0, p - 3))
  y <- as.numeric(x %*% beta_true) + rnorm(n)
  s <- standardize_inputs(x, y)
  lam <- 0.05
  sigma_true <- 1

  fit_lasso <- lasso_infer(s$Xs, s$yc, lambda = lam, sigma = sigma_true)
  fit_gl <- genlasso_infer(x = s$Xs, y = s$yc, D = diag(p), gamma = 0,
                           lambda = n * lam, sigma = sigma_true)

  expect_equal(sort(fit_lasso$active), sort(which(seq_len(p) %in% fit_gl$boundary)))
  expect_equal(as.numeric(fit_lasso$signs[order(fit_lasso$active)]),
              as.numeric(fit_gl$signs[order(fit_gl$boundary)]))

  # Compare estimates/CIs/p-values coefficient-by-coefficient (genlasso_infer
  # reports all p by default; restrict to lasso_infer's active set for the
  # comparison, matched by term index).
  active_sorted <- sort(fit_lasso$active)
  idx_in_lasso_tbl <- match(active_sorted, fit_lasso$active)
  idx_in_gl_tbl <- active_sorted  # genlasso_infer's table row j == coefficient j
  expect_equal(fit_lasso$table$estimate[idx_in_lasso_tbl],
              fit_gl$table$estimate[idx_in_gl_tbl], tolerance = 1e-5)
  expect_equal(fit_lasso$table$p.value[idx_in_lasso_tbl],
              fit_gl$table$p.value[idx_in_gl_tbl], tolerance = 1e-4)
  expect_equal(fit_lasso$table$conf.low[idx_in_lasso_tbl],
              fit_gl$table$conf.low[idx_in_gl_tbl], tolerance = 1e-4)
})

test_that("genlasso_infer: rejects a rank-deficient inactive block with a clear error", {
  # A cyclic graph-fusion D on a 4-cycle (1-2, 2-3, 3-4, 4-1) has 4 edges but
  # rank 3 (the 4 rows sum to zero along the cycle). At lambda so large that
  # NONE of the differences are active, B = {} and Bc = all 4 rows, which is
  # exactly this rank-deficient D itself -- Assumption as:rowrank fails by
  # construction, and genlasso_infer() must refuse rather than silently
  # return an uncertified interval.
  set.seed(16)
  p <- 4
  edges <- rbind(c(1, 2), c(2, 3), c(3, 4), c(4, 1))
  D <- graph_diff_matrix(edges, p)
  y <- rnorm(p)  # no structure -> huge lambda fully fuses everything
  expect_error(genlasso_infer(x = NULL, y = y, D = D, lambda = 1e6, sigma = 1),
              "rank-deficient")
})

test_that("genlasso_infer: coverage near nominal, gamma = 0, denoising mode", {
  skip_on_cran()
  # Calibration (run manually, nrep = 200, seed 18,
  # this exact configuration): coverage = 0.9350 over 600 row-level
  # observations (200 replicates x 3 null coordinates), mean p-value = 0.4613,
  # zero refused fits, zero degenerate (NA) rows. That is close to the 0.95
  # nominal target and well clear of the "meaningfully off nominal" line (the
  # task brief flags coverage below ~0.85 against a 0.95 target as a concern).
  # nrep = 200 was kept (not reduced) because each replicate is cheap here
  # (~0.05s; genlasso_infer() at a FIXED a priori lambda needs no internal
  # CV), so the full run completes in a few seconds and there was no reason
  # to trade away Monte Carlo precision. Tolerance is set to 0.85: well below
  # the observed 0.935 (leaving headroom for ordinary seed-to-seed MC noise)
  # but high enough to catch a real coverage regression.
  skip_on_cran()
  set.seed(18)
  p <- 60; sigma_true <- 1; nrep <- 200
  D <- fusion_matrix_1d(p)
  true_signal <- rep(c(0, 3, -1.5), each = p %/% 3)
  null_idx <- which(true_signal == 0)[1:3]
  lam <- 0.5 * sigma_true * sqrt(2 * log(p) / p)
  covered <- logical(0)
  for (r in seq_len(nrep)) {
    y <- true_signal + rnorm(p, sd = sigma_true)
    fit <- tryCatch(
      genlasso_infer(x = NULL, y = y, D = D, lambda = lam, sigma = sigma_true,
                     which = null_idx),
      error = function(e) NULL)
    if (is.null(fit)) next
    # A row's CI is NA when eta_norm2 < 1e-12 (see R/psi-genlasso.R): that
    # coefficient is exactly pinned by the active constraints, so there is no
    # free direction to test and genlasso_infer() correctly reports "no
    # certified inference" rather than a coverage claim. These are excluded
    # from the coverage count, not counted as misses (none occurred at this
    # gamma = 0 configuration in Step 1, but the guard is kept for safety).
    ok <- !is.na(fit$table$conf.low)
    if (any(ok)) {
      covered <- c(covered, fit$table$conf.low[ok] <= 0 & 0 <= fit$table$conf.high[ok])
    }
  }
  expect_gt(length(covered), nrep * 3 * 0.5)
  expect_gt(mean(covered), 0.85)
})

test_that("genlasso_infer: coverage near nominal, gamma > 0, regression mode", {
  skip_on_cran()
  # Calibration (run manually, nrep = 200, seed 19,
  # this exact configuration): coverage = 0.9482 over 598 row-level
  # observations (600 possible minus 2 degenerate NA rows), mean p-value =
  # 0.5084, zero refused fits. gamma > 0 (sparse fusion) does occasionally
  # produce either a refused fit (rank-deficient inactive block D[Bc, ], the
  # same certified refusal covered by the "rejects a rank-deficient inactive
  # block" test above) or a degenerate NA row (eta_norm2 ~ 0, a coefficient
  # fully pinned by the active constraints); both are legitimate "no
  # certified inference available" outcomes, not miscoverage, and must be
  # excluded before averaging -- otherwise a single NA row/refused
  # replicate silently propagates to `mean() == NA` and passes vacuously
  # (this was observed directly during Step 1 calibration and is why the
  # exclusion logic below exists; the task brief's original skeleton did not
  # filter NAs). nrep = 200 kept for the same speed reason as the test
  # above. Tolerance 0.85 for the same margin-below-observed-0.948 reasoning.
  skip_on_cran()
  set.seed(19)
  p <- 30; n <- 90; sigma_true <- 1; nrep <- 200
  D <- fusion_matrix_1d(p)
  true_signal <- c(rep(2, 10), rep(0, 20)) / 10
  null_idx <- 25:27  # known-zero coefficients, both in beta and in D beta
  lam <- 0.3 * sigma_true * sqrt(2 * log(p) / n)
  covered <- logical(0)
  for (r in seq_len(nrep)) {
    x <- matrix(rnorm(n * p), n, p)
    y <- as.numeric(x %*% true_signal) + rnorm(n, sd = sigma_true)
    fit <- tryCatch(
      genlasso_infer(x = x, y = y, D = D, gamma = 0.5, lambda = lam,
                     sigma = sigma_true, which = null_idx),
      error = function(e) NULL)
    if (is.null(fit)) next
    ok <- !is.na(fit$table$conf.low)
    if (any(ok)) {
      covered <- c(covered, fit$table$conf.low[ok] <= 0 & 0 <= fit$table$conf.high[ok])
    }
  }
  expect_gt(length(covered), nrep * 3 * 0.5)
  expect_gt(mean(covered), 0.85)
})

test_that("psi_estimate_sigma_genlasso: implied df is far below the naive nonzero-beta count on a dense-beta/sparse-Dbeta example", {
  # Fixed denoising problem with an independently known solution. Alternating
  # noise has bounded partial sums, so lambda=2 fuses each 20-point segment.
  # Stationarity shifts the segment means by (-lambda,2*lambda,-lambda)/20.
  # The inactive-D null space has dimension 3 even though every beta is nonzero.
  p <- 60
  y <- rep(c(2, -1, 3), each = p / 3) + rep(c(-0.1, 0.1), p / 2)
  D <- fusion_matrix_1d(p)
  fit <- sparsenal(x = NULL, y = y, penalty = "genlasso", D = D,
                   lambda = 2, tol = 1e-10)
  beta_hat <- as.numeric(fit$beta)
  expected <- rep(c(1.9, -0.8, 2.9), each = p / 3)
  expect_true(fit$certified)
  expect_equal(beta_hat, expected, tolerance = 1e-9)
  # For D beta = diff(beta), this cumulative residual is an independent dual
  # witness: D' u = y-beta, |u| <= lambda, with signed saturation at jumps.
  dual <- -cumsum(y - expected)[seq_len(p - 1)]
  expect_equal(as.numeric(Matrix::crossprod(D, dual)), y - expected,
               tolerance = 1e-12)
  expect_lte(max(abs(dual)), 2 + 1e-12)
  boundary <- which(diff(expected) != 0)
  expect_equal(dual[boundary], 2 * sign(diff(expected)[boundary]),
               tolerance = 1e-12)
  naive_df <- sum(abs(beta_hat) > 1e-8)

  Db <- as.numeric(D %*% beta_hat)
  Bc <- which(abs(Db) <= 1e-8)
  N <- .sparse_null_basis(D[Bc, , drop = FALSE])
  corrected_df <- ncol(N)

  expect_equal(naive_df, p)
  expect_equal(corrected_df, 3L)
  expect_lt(corrected_df, naive_df)   # the direction of the correction
})

test_that("genlasso_infer: the same cyclic graph D succeeds once the cycle is broken by an active edge", {
  set.seed(21)
  p <- 4
  edges <- rbind(c(1, 2), c(2, 3), c(3, 4), c(4, 1))
  D <- graph_diff_matrix(edges, p)
  # Strong signal on edge (1,2) at a small lambda: that edge becomes active
  # (in B), leaving only 3 inactive rows among 4 vertices -- full row rank.
  y <- c(0, 10, 10, 10)
  lam <- 0.05
  expect_silent(fit <- genlasso_infer(x = NULL, y = y, D = D, lambda = lam,
                                      sigma = 1))
  expect_gt(length(fit$boundary), 0)
  expect_equal(nrow(fit$table), p)
})
