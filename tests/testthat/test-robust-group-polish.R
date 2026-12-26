.robust_group_polish_case <- function(penalty, seed) {
  set.seed(seed)
  n <- 240; p <- 20
  x <- matrix(rnorm(n * p), n, p)
  b <- c(rep(c(1.2, -0.8), 5), rep(0, 10))
  y <- 0.5 + as.numeric(x %*% b) + rt(n, 3)
  bad <- sample(n, 24); y[bad] <- y[bad] + 12
  w <- rep(c(1, 0.5, 2, 0), length.out = n)
  args <- list(x = x, y = y, penalty = penalty, lambda = 20, delta = 1.2,
    weights = w)
  if (penalty == "group") args$groups <- ceiling(seq_len(p) / 4) else {
    args$D <- fusion_matrix_1d(p); args$d.groups <- ceiling(seq_len(p - 1) / 4)
  }
  fit <- do.call(fit_robust, args)
  spec <- sparsenal:::.robust_penalty_spec(x, penalty, args$D, args$groups,
    args$d.groups, NULL)
  aug <- sparsenal:::.robust_build_augmentation(x, y, spec$D, args$lambda,
    args$delta, w, TRUE)
  list(fit = fit, spec = spec, aug = aug, y = y, w = w,
    lambda = args$lambda, delta = args$delta)
}

.robust_group_polish_check <- function(cs, beta0, z0) {
  pol <- sparsenal:::.robust_group_polish(cs$aug, cs$y, beta0, z0, cs$w,
    cs$lambda, cs$delta, cs$spec)
  audit <- if (isTRUE(pol$ok)) sparsenal:::.robust_group_audit(cs$aug$X, cs$y,
    cs$aug$DF, pol$beta, pol$outlier, cs$w, cs$lambda, cs$delta, cs$spec,
    pol$z, 1e-6, 1000L) else NULL
  list(pol = pol, audit = audit)
}

test_that("group face polish restores a perturbed grouped Huber solution", {
  for (penalty in c("group", "groupfused")) {
    cs <- .robust_group_polish_case(penalty, 827101)
    fit <- cs$fit
    expect_identical(fit$status, "validated_numerically")
    beta <- fit$beta_full; z <- fit$audit$penalty_dual
    u <- as.numeric(cs$aug$DF %*% beta)
    norms <- sparsenal:::.robust_group_norms(u, cs$spec$id, length(cs$spec$sizes))
    zero <- norms <= 1e-8 * (1 + max(norms))
    # The design must exercise both zero and nonzero groups.
    expect_true(any(zero)); expect_true(any(!zero))
    # Perturb within the face: zero groups stay zero.
    set.seed(827102)
    face <- if (penalty == "group") c(TRUE, !zero[cs$spec$id]) else NULL
    delta_beta <- rnorm(length(beta), sd = 1e-4)
    if (penalty == "group") delta_beta[!face] <- 0 else {
      DZ <- as.matrix(cs$aug$DF[zero[cs$spec$id], , drop = FALSE])
      sv <- svd(DZ, nv = ncol(DZ)); rank <- sum(sv$d > 1e-10 * max(sv$d))
      V <- sv$v[, seq_len(rank), drop = FALSE]
      delta_beta <- delta_beta - as.numeric(V %*% crossprod(V, delta_beta))
    }
    z_perturbed <- z + rnorm(length(z), sd = 1e-4) * zero[cs$spec$id]
    out <- .robust_group_polish_check(cs, beta + delta_beta, z_perturbed)
    expect_true(out$pol$ok)
    expect_identical(out$pol$zero_groups, sum(zero))
    expect_true(out$audit$valid)
    expect_lte(out$audit$kkt, 1e-10)
    expect_equal(out$audit$objective, fit$audit$objective, tolerance = 1e-10)
    expect_equal(out$pol$beta, beta, tolerance = 1e-6)
    # The outlier block is the exact soft-threshold of the residuals.
    expect_lte(out$audit$outlier_soft_threshold_residual, 1e-14)
  }
})

test_that("group face polish on a wrong face does not pass the audit", {
  cs <- .robust_group_polish_case("group", 827101)
  beta <- cs$fit$beta_full
  norms <- sparsenal:::.robust_group_norms(beta[-1], cs$spec$id, length(cs$spec$sizes))
  active <- which(norms > 0)
  # Force one clearly active group to zero; its dual block must then leave the ball.
  g <- active[which.max(norms[active])]
  beta[-1][cs$spec$id == g] <- 0
  out <- .robust_group_polish_check(cs, beta, cs$fit$audit$penalty_dual)
  expect_true(out$pol$ok)
  expect_false(out$audit$valid)
  expect_gt(out$audit$ball, 1e-6)
})

test_that("group face polish declines dense faces above its size limit", {
  cs <- .robust_group_polish_case("group", 827101)
  pol <- sparsenal:::.robust_group_polish(cs$aug, cs$y, cs$fit$beta_full,
    cs$fit$audit$penalty_dual, cs$w, cs$lambda, cs$delta, cs$spec,
    max_dense = 100)
  expect_false(pol$ok)
  expect_identical(pol$reason, "dense_limit")
})

test_that("grouped solve accepts the face polish only through the original audit", {
  withr::local_envvar(SSNAL_ROBUST_REDUCED = "0")  # the routes behind the reduced one
  # Exercises the augmented solver's fallback sequence, which the direct
  # Newton route (R/robust-direct.R) would otherwise preempt.
  withr::local_options(list(sparsenal.robust_direct = FALSE))
  cs <- .robust_group_polish_case("groupfused", 827101)
  native_calls <- 0L
  real_native <- sparsenal:::.robust_group_native
  testthat::local_mocked_bindings(
    .robust_group_native = function(...) {
      native_calls <<- native_calls + 1L
      out <- real_native(...)
      # A coarse native solution fails the original-Huber audit.
      out$beta[, 1] <- out$beta[, 1] + 1e-4
      out
    }, .package = "sparsenal")
  fit <- sparsenal:::.robust_group_solve(cs$aug$X[, -1], cs$y, cs$spec$D,
    cs$lambda, cs$delta, cs$w, intercept = TRUE, group_spec = cs$spec)
  expect_identical(native_calls, 1L)
  expect_identical(fit$status, "validated_numerically")
  expect_identical(fit$solver_attempts$stabilization,
    c("upper_bound", "group_face_polish"))
  expect_false(fit$solver_attempts$huber_audit_passed[1])
  expect_true(fit$configuration$group_polish_accepted)
  expect_identical(fit$configuration$group_polish_result, "accepted")
  expect_identical(fit$solver_algorithms, c("ssnal_groupfused", "group_face_polish"))
  expect_lte(fit$audit$objective, fit$solver_attempts$objective[1])
  expect_equal(fit$audit$objective, cs$fit$audit$objective, tolerance = 1e-9)
  expect_equal(fit$audit$audit_seconds,
    sum(fit$solver_attempts$audit_seconds), tolerance = 1e-12)
})
