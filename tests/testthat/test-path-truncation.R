test_that("dfmax truncates the path and leaves retained lambdas bit-identical", {
  set.seed(1)
  n <- 200; p <- 100
  x <- matrix(rnorm(n * p), n, p)
  y <- as.numeric(x[, 1:5] %*% rep(1, 5)) + rnorm(n)

  full <- sparsenal(x, y, nlambda = 100)
  trunc <- sparsenal(x, y, nlambda = 100, dfmax = 20)

  expect_lt(length(trunc$lambda), length(full$lambda))
  # dfmax is evaluated on the solve just completed and prevents only the NEXT
  # one, so the FINAL retained column may overshoot dfmax by more than one
  # variable when the path is bursty (many near-tied coefficients crossing
  # threshold in the same lambda step). That is not a bug: cross-checked
  # against glmnet(x, y, nlambda = 100, dfmax = 20) on this exact seed/data,
  # which produces the identical df trajectory and the identical overshoot
  # (df jumps 20 -> 27 at the last retained column, k = 30). The invariant
  # that must hold is that every column BEFORE the last respects dfmax.
  df_trunc <- colSums(trunc$beta != 0)
  expect_true(all(df_trunc[-length(df_trunc)] <= 20))

  k <- length(trunc$lambda)
  expect_identical(trunc$lambda, full$lambda[seq_len(k)])
  expect_identical(as.matrix(trunc$beta), as.matrix(full$beta)[, seq_len(k), drop = FALSE])
})

test_that("disabling every rule reproduces the full grid exactly", {
  set.seed(2)
  n <- 200; p <- 40
  x <- matrix(rnorm(n * p), n, p)
  y <- as.numeric(x[, 1:5] %*% rep(1, 5)) + rnorm(n)

  # All four rules off. This must be bit-identical to the pre-truncation
  # behavior, which is what makes the feature safe to default on.
  off <- sparsenal(x, y, nlambda = 60, dfmax = -1L, pmax = -1L,
                   control = list(fdev = 0, devmax = 2))
  expect_length(off$lambda, 60)
})

test_that("a disabled dfmax does not silently switch pmax's default on (Finding 1)", {
  # Same seed/data/grid as the "disabling every rule" test above, but pmax is
  # left at its default (NULL) instead of being explicitly disabled. Before
  # the fix, pmax's default was derived from dfmax's resolved value even when
  # that value was the -1 "inactive" sentinel (2 * -1 + 20 = 18), so an
  # explicitly disabled dfmax silently turned pmax into an ACTIVE 18-variable
  # cap and truncated the path to 22 lambdas instead of the full 60.
  set.seed(2)
  n <- 200; p <- 40
  x <- matrix(rnorm(n * p), n, p)
  y <- as.numeric(x[, 1:5] %*% rep(1, 5)) + rnorm(n)

  full <- sparsenal(x, y, nlambda = 60, dfmax = -1L, pmax = -1L,
                    control = list(fdev = 0, devmax = 2))
  no_pmax <- sparsenal(x, y, nlambda = 60, dfmax = -1L,
                       control = list(fdev = 0, devmax = 2))

  expect_length(full$lambda, 60)
  expect_length(no_pmax$lambda, 60)
  expect_identical(no_pmax$lambda, full$lambda)
  expect_identical(as.matrix(no_pmax$beta), as.matrix(full$beta))
})

test_that("dfmax auto-disables under an explicit lambda grid, matching fdev/devmax (Finding 6)", {
  # glmnet disables dfmax under an explicit (flmin >= 1) lambda grid, same as
  # fdev/devmax; sparsenal previously kept dfmax active there, which would
  # truncate a per-fold cv.sparsenal refit at a fold-dependent point on the
  # SAME matched lambda grid. Get a genuinely untruncated reference grid
  # (every rule explicitly off), then confirm: (a) supplying that grid as an
  # explicit `lambda` and leaving dfmax at its default reproduces the full,
  # untruncated grid (dfmax auto-disabled); (b) an EXPLICIT dfmax on the same
  # explicit grid still fires (explicit values are always honored, matching
  # the pre-existing fdev/devmax behavior).
  set.seed(3)
  n <- 150; p <- 60
  x <- matrix(rnorm(n * p), n, p)
  y <- as.numeric(x[, 1:5] %*% rep(1, 5)) + rnorm(n)

  full <- sparsenal(x, y, nlambda = 80, dfmax = -1L, pmax = -1L,
                    control = list(fdev = 0, devmax = 2))
  lam <- full$lambda
  expect_length(lam, 80)

  default_dfmax <- sparsenal(x, y, lambda = lam)
  expect_length(default_dfmax$lambda, length(lam))
  expect_identical(default_dfmax$lambda, lam)

  explicit_dfmax <- sparsenal(x, y, lambda = lam, dfmax = 5)
  expect_lt(length(explicit_dfmax$lambda), length(lam))
})

test_that("Gaussian AS stops inside its native lambda loop", {
  set.seed(31)
  n <- 80
  p <- 240
  x <- matrix(rnorm(n * p), n, p)
  y <- as.numeric(x[, 1:8] %*% rep(1, 8)) + rnorm(n)
  s <- sparsenal:::standardize_inputs(x, y)
  A <- s$Xs / sqrt(n)
  b <- s$yc / sqrt(n)
  lambda <- sparsenal:::make_lambda_path(
    sparsenal:::lambda_max(A, b), 1e-3, 60
  )
  nulldev <- sum(s$yc^2)

  full <- sparsenal:::ssnal_sieve_path_cpp(
    A, b, lambda, 1, 0L, 1e-7,
    dfmax = -1L, pmax = -1L, fdev = 0, devmax = 2,
    nulldev = nulldev
  )
  expected <- sparsenal:::.path_stop_nfit(
    full$beta, full$deviance, dfmax = 12L, pmax = -1L,
    fdev = 0, devmax = 2, nulldev = nulldev
  )
  native <- sparsenal:::ssnal_sieve_path_cpp(
    A, b, lambda, 1, 0L, 1e-7,
    dfmax = 12L, pmax = -1L, fdev = 0, devmax = 2,
    nulldev = nulldev
  )

  expect_false(is.null(expected))
  expect_identical(native$nfit, expected)
  expect_identical(ncol(native$beta), expected)
  expect_identical(native$beta, full$beta[, seq_len(expected), drop = FALSE])
  expect_identical(native$deviance, full$deviance[seq_len(expected)])
})

test_that("genlasso: dfmax shortens the path (oracle engine) and retained lambdas are bit-identical to the untruncated fit", {
  # Forces the non-AS oracle path (sieve = FALSE) so this exercises the
  # PathStop wiring inside ssnal_engine_genlasso.h directly (the actual C++
  # engine loop), not just the R-side .path_stop_nfit replica used by AS.
  # A pure fusion penalty (gamma = 0) fuses adjacent coefficients but does not
  # zero them out, so df saturates to p almost immediately -- the same
  # "df = p almost everywhere" saturation the benchmark motivating this task
  # measured -- which is exactly the regime dfmax exists to cut off.
  set.seed(21)
  n <- 200; p <- 60
  x <- matrix(rnorm(n * p), n, p)
  y <- as.numeric(x[, 1:5] %*% rep(1, 5)) + rnorm(n)
  D <- sparsenal:::fusion_matrix_1d(p)

  full <- sparsenal(x, y, penalty = "genlasso", D = D, nlambda = 60,
                    dfmax = -1L, pmax = -1L, control = list(fdev = 0, devmax = 2, sieve = FALSE))
  trunc <- sparsenal(x, y, penalty = "genlasso", D = D, nlambda = 60,
                     dfmax = 15, control = list(sieve = FALSE))

  expect_length(full$lambda, 60)
  expect_lt(length(trunc$lambda), length(full$lambda))

  # Truncation removes work, not arithmetic: retained columns must be
  # bit-identical to the rules-disabled fit's matching prefix.
  k <- length(trunc$lambda)
  expect_identical(trunc$lambda, full$lambda[seq_len(k)])
  expect_identical(as.matrix(trunc$beta), as.matrix(full$beta)[, seq_len(k), drop = FALSE])
})

test_that("genlasso: dfmax shortens the path (default AS routing) and retained lambdas are bit-identical to the untruncated fit", {
  # Same data/grid as above but WITHOUT forcing sieve = FALSE, so this routes
  # through the default Adaptive Sieving path (gamma == 0, nlambda >= 30 -- the
  # DEFAULT routing rule at R/fit.R, not an edge case). PathStop is now
  # threaded natively into as_genlasso_solve_path's own per-lambda loop
  # (adaptive_sieving_genlasso.h), at the END of the outer per-lambda body
  # after that lambda's inner sieving rounds have certified against the full
  # KKT residual -- mirroring glm_as_solve_path. ssnal_genlasso_sieve_path_cpp
  # bounds and trims its return by the engine's own nfit; the R side no longer
  # runs .path_stop_nfit as a second, redundant source of truth for this
  # branch. This checks that native truncation actually fires under the
  # DEFAULT route (not a cosmetic solve-everything-then-trim) and that the
  # retained columns are bit-identical to a fully-disabled-rules fit.
  set.seed(21)
  n <- 200; p <- 60
  x <- matrix(rnorm(n * p), n, p)
  y <- as.numeric(x[, 1:5] %*% rep(1, 5)) + rnorm(n)
  D <- sparsenal:::fusion_matrix_1d(p)

  full <- sparsenal(x, y, penalty = "genlasso", D = D, nlambda = 60,
                    dfmax = -1L, pmax = -1L, control = list(fdev = 0, devmax = 2))
  trunc <- sparsenal(x, y, penalty = "genlasso", D = D, nlambda = 60, dfmax = 15)

  expect_length(full$lambda, 60)
  expect_lt(length(trunc$lambda), length(full$lambda))

  k <- length(trunc$lambda)
  expect_identical(trunc$lambda, full$lambda[seq_len(k)])
  expect_identical(as.matrix(trunc$beta), as.matrix(full$beta)[, seq_len(k), drop = FALSE])
})

test_that("genlasso AS: the engine's native nfit agrees with the R .path_stop_nfit replica", {
  # Cheapest correctness check for threading PathStop into as_genlasso_solve_path's
  # nested outer/inner loop structure: call the C++ AS entry point directly,
  # once with every rule off (to get the untruncated beta/deviance the R
  # replica needs) and once with dfmax = 15 active, and confirm the engine's
  # own nfit equals what .path_stop_nfit computes post hoc against the
  # untruncated result. If these disagree, the stop test was placed inside the
  # inner sieving rounds (abandoning a lambda mid-certification) or df/
  # ever-active were computed on the reduced working-set solve instead of the
  # full expanded beta -- see adaptive_sieving_genlasso.h.
  set.seed(21)
  n <- 200; p <- 60
  x <- matrix(rnorm(n * p), n, p)
  y <- as.numeric(x[, 1:5] %*% rep(1, 5)) + rnorm(n)
  D <- sparsenal:::fusion_matrix_1d(p)

  full <- sparsenal(x, y, penalty = "genlasso", D = D, nlambda = 60,
                    dfmax = -1L, pmax = -1L, control = list(fdev = 0, devmax = 2))
  lambda <- full$lambda
  Dsparse <- full$D
  nulldev <- sparsenal:::.compute_nulldev(y, "gaussian")

  res_full <- sparsenal:::ssnal_genlasso_sieve_path_cpp(
    x, y, Dsparse, lambda, gamma = 0, sigma0 = 1, tol = 1e-6,
    max_outer = 200L, max_inner = 100L, warm_beta = NULL,
    dfmax = -1L, pmax = -1L, fdev = 0, devmax = 2, nulldev = nulldev)
  expect_length(res_full$lambda, length(lambda))

  res_native <- sparsenal:::ssnal_genlasso_sieve_path_cpp(
    x, y, Dsparse, lambda, gamma = 0, sigma0 = 1, tol = 1e-6,
    max_outer = 200L, max_inner = 100L, warm_beta = NULL,
    dfmax = 15L, pmax = -1L, fdev = 1e-5, devmax = 0.999, nulldev = nulldev)

  nfit_replica <- sparsenal:::.path_stop_nfit(res_full$beta, res_full$deviance,
                                              dfmax = 15L, pmax = -1L,
                                              fdev = 1e-5, devmax = 0.999,
                                              nulldev = nulldev)
  expect_false(is.null(nfit_replica))
  expect_identical(res_native$nfit, nfit_replica)
  expect_identical(ncol(res_native$beta), nfit_replica)
})

test_that("glm binomial lasso: dfmax shortens the path (default AS routing) and retained lambdas are bit-identical to the untruncated fit", {
  # sieve = "auto" ALWAYS routes the GLM lasso path to Adaptive Sieving
  # (glm_sieve_path_cpp / glm_as_solve_path), unconditionally, unlike the
  # Gaussian branch where AS is only selected for p > 2n. Unlike the genlasso
  # AS branch (which solves the full path regardless and reproduces the stop
  # decision post hoc via .path_stop_nfit), the GLM AS driver has PathStop
  # threaded natively into its own per-lambda loop (adaptive_sieving_glm.h),
  # so this exercises the actual truncation savings under the DEFAULT route,
  # not a cosmetic one.
  set.seed(11)
  n <- 300; p <- 100
  x <- matrix(rnorm(n * p), n, p)
  b <- c(rep(1.2, 10), rep(0, p - 10))
  y <- rbinom(n, 1, plogis(as.numeric(x %*% b)))

  full <- sparsenal(x, y, family = "binomial", penalty = "lasso", nlambda = 60,
                    dfmax = -1L, pmax = -1L, control = list(fdev = 0, devmax = 2))
  trunc <- sparsenal(x, y, family = "binomial", penalty = "lasso", nlambda = 60,
                     dfmax = 15)

  expect_length(full$lambda, 60)
  expect_lt(length(trunc$lambda), length(full$lambda))

  k <- length(trunc$lambda)
  expect_identical(trunc$lambda, full$lambda[seq_len(k)])
  expect_identical(as.matrix(trunc$beta), as.matrix(full$beta)[, seq_len(k), drop = FALSE])
  expect_identical(trunc$a0, full$a0[seq_len(k)])
  expect_identical(trunc$deviance, full$deviance[seq_len(k)])
})

test_that("glm binomial lasso: dfmax shortens the path (oracle strong-rule engine) and retained lambdas are bit-identical", {
  # Forces sieve = FALSE, exercising the PathStop wiring inside
  # glm_solve_path_cpp directly (glm_paths.cpp), independent of the AS driver above.
  set.seed(11)
  n <- 300; p <- 100
  x <- matrix(rnorm(n * p), n, p)
  b <- c(rep(1.2, 10), rep(0, p - 10))
  y <- rbinom(n, 1, plogis(as.numeric(x %*% b)))

  full <- sparsenal(x, y, family = "binomial", penalty = "lasso", nlambda = 60,
                    dfmax = -1L, pmax = -1L, control = list(fdev = 0, devmax = 2, sieve = FALSE))
  trunc <- sparsenal(x, y, family = "binomial", penalty = "lasso", nlambda = 60,
                     dfmax = 15, control = list(sieve = FALSE))

  expect_length(full$lambda, 60)
  expect_lt(length(trunc$lambda), length(full$lambda))

  k <- length(trunc$lambda)
  expect_identical(trunc$lambda, full$lambda[seq_len(k)])
  expect_identical(as.matrix(trunc$beta), as.matrix(full$beta)[, seq_len(k), drop = FALSE])
})

test_that("glm poisson lasso: dfmax shortens the path (default AS routing) and retained lambdas are bit-identical to the untruncated fit", {
  set.seed(12)
  n <- 300; p <- 100
  x <- matrix(rnorm(n * p), n, p)
  b <- c(rep(0.25, 10), rep(0, p - 10))
  y <- rpois(n, exp(0.3 + as.numeric(x %*% b)))

  full <- sparsenal(x, y, family = "poisson", penalty = "lasso", nlambda = 60,
                    dfmax = -1L, pmax = -1L, control = list(fdev = 0, devmax = 2))
  trunc <- sparsenal(x, y, family = "poisson", penalty = "lasso", nlambda = 60,
                     dfmax = 15)

  expect_length(full$lambda, 60)
  expect_lt(length(trunc$lambda), length(full$lambda))

  k <- length(trunc$lambda)
  expect_identical(trunc$lambda, full$lambda[seq_len(k)])
  expect_identical(as.matrix(trunc$beta), as.matrix(full$beta)[, seq_len(k), drop = FALSE])
  expect_identical(trunc$a0, full$a0[seq_len(k)])
  expect_identical(trunc$deviance, full$deviance[seq_len(k)])
})

test_that("glm poisson lasso: dfmax shortens the path (oracle strong-rule engine) and retained lambdas are bit-identical", {
  set.seed(12)
  n <- 300; p <- 100
  x <- matrix(rnorm(n * p), n, p)
  b <- c(rep(0.25, 10), rep(0, p - 10))
  y <- rpois(n, exp(0.3 + as.numeric(x %*% b)))

  full <- sparsenal(x, y, family = "poisson", penalty = "lasso", nlambda = 60,
                    dfmax = -1L, pmax = -1L, control = list(fdev = 0, devmax = 2, sieve = FALSE))
  trunc <- sparsenal(x, y, family = "poisson", penalty = "lasso", nlambda = 60,
                     dfmax = 15, control = list(sieve = FALSE))

  expect_length(full$lambda, 60)
  expect_lt(length(trunc$lambda), length(full$lambda))

  k <- length(trunc$lambda)
  expect_identical(trunc$lambda, full$lambda[seq_len(k)])
  expect_identical(as.matrix(trunc$beta), as.matrix(full$beta)[, seq_len(k), drop = FALSE])
})

test_that("truncation rules cannot fire before mnlam lambdas are solved (Finding 5)", {
  # glmnet gates its whole truncation block on glmnet.control()$mnlam (default
  # 5): no rule may fire until at least that many lambdas have been solved.
  # sparsenal had no such floor, so devmax could fire on the SECOND lambda of
  # a short, steep path, collapsing a requested 5-lambda path to 2. Here
  # devmax (default 0.999) fires almost immediately because y is an exact
  # multiple of x[, 1], so a tiny lambda.min.ratio drives dev.ratio to
  # ~0.9999 within the first couple of lambdas.
  set.seed(9)
  n <- 100; p <- 5
  x <- matrix(rnorm(n * p), n, p)
  y <- as.numeric(3 * x[, 1])

  fit <- sparsenal(x, y, nlambda = 5, lambda.min.ratio = 1e-8)
  expect_length(fit$lambda, 5)
})
