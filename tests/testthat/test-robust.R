test_that("explicit Huber fit audits the original weighted objective", {
  set.seed(712)
  x <- matrix(rnorm(48), 24, 2, dimnames = list(NULL, c("x1", "x2")))
  y <- 0.4 + x[, 1] - 0.6 * x[, 2] + rnorm(24, sd = 0.3)
  fit <- fit_robust(x, y, lambda = 0.25, delta = 0.8,
    solver_tol = 1e-8, audit_tol = 1e-5)
  expect_s3_class(fit, "sparsenal_robust_fit")
  expect_false(inherits(fit, "sparsenal"))
  expect_identical(fit$scale_mode, "explicit_raw")
  expect_identical(fit$status, "validated_numerically")
  expect_false(isTRUE(fit$inference$supported))
  if (identical(fit$status, "validated_numerically")) {
    residual <- y - fit$intercept - as.numeric(x %*% fit$beta)
    direct <- sum(ifelse(abs(residual) <= fit$delta,
      0.5 * residual^2, fit$delta * abs(residual) - 0.5 * fit$delta^2)) +
      fit$lambda * sum(abs(fit$D %*% fit$beta))
    expect_equal(fit$audit$objective, direct, tolerance = 1e-9)
    expect_equal(names(coef(fit)), c("(Intercept)", "x1", "x2"))
    expect_length(predict(fit, x[1:3, , drop = FALSE]), 3)
  }
  w <- rep(c(0, 0.5, 1.5, 2), length.out = length(y))
  weighted <- fit_robust(x, y, lambda = 0.25, delta = 0.8, weights = w,
    solver_tol = 1e-8, audit_tol = 1e-5)
  expect_s3_class(weighted, "sparsenal_robust_fit")
  expect_equal(weighted$weights, w)
  expect_identical(weighted$status, "validated_numerically")
  keep <- which(w > 0)
  reduced <- fit_robust(x[keep, , drop = FALSE], y[keep], lambda = 0.25,
    delta = 0.8, weights = w[keep], solver_tol = 1e-8, audit_tol = 1e-5)
  expect_identical(reduced$status, "validated_numerically")
  residual_w <- y - weighted$intercept - as.numeric(x %*% weighted$beta)
  direct_w <- sum(w * ifelse(abs(residual_w) <= weighted$delta,
    0.5 * residual_w^2,
    weighted$delta * abs(residual_w) - 0.5 * weighted$delta^2)) +
    weighted$lambda * sum(abs(weighted$D %*% weighted$beta))
  expect_equal(weighted$audit$objective, direct_w, tolerance = 1e-9)
  expect_equal(coef(weighted), coef(reduced), tolerance = 1e-5)
  expect_equal(weighted$audit$objective, reduced$audit$objective, tolerance = 1e-6)
})

test_that("the explicit Huber objective matches a tiny CVXR oracle when available", {
  skip_if_not_installed("CVXR")
  set.seed(713)
  x <- matrix(rnorm(36), 18, 2)
  y <- 0.3 + 0.8 * x[, 1] - 0.4 * x[, 2] + rnorm(18, sd = 0.2)
  lambda <- 0.4; delta <- 0.7
  fit <- fit_robust(x, y, lambda = lambda, delta = delta,
    solver_tol = 1e-8, audit_tol = 1e-5)
  expect_identical(fit$status, "validated_numerically")
  b <- CVXR::Variable(ncol(x)); a <- CVXR::Variable(1)
  resid <- y - a - x %*% b
  loss <- Reduce(`+`, lapply(seq_along(y), function(i)
    0.5 * CVXR::huber(resid[i], delta)))
  problem <- CVXR::Problem(CVXR::Minimize(loss + lambda * sum(abs(b))))
  reference <- CVXR::psolve(problem, solver = "CLARABEL", tol_gap_abs = 1e-9,
    tol_gap_rel = 1e-9, tol_feas = 1e-9)
  expect_true(CVXR::status(problem) %in% c("optimal", "optimal_inaccurate"))
  expect_equal(fit$audit$objective, as.numeric(reference), tolerance = 1e-5)
})

test_that("zero raw penalty uses a feasible Huber dual with penalty dual fixed at zero", {
  set.seed(718)
  x <- matrix(rnorm(48), 24, 2)
  y <- 0.4 + 0.7 * x[, 1] - 0.3 * x[, 2] + rnorm(24, sd = 0.25)
  fit <- fit_robust(x, y, lambda = 0, delta = 0.8,
    solver_tol = 1e-8, audit_tol = 1e-5)
  expect_identical(fit$status, "validated_numerically")
  expect_equal(fit$audit$penalty_dual, rep(0, nrow(fit$D)))
  expect_lt(abs(fit$audit$relative_dual_gap), 1e-5)
})

test_that("scale selection rejects weighted data and uses analysis-fold rows only", {
  set.seed(714)
  x <- matrix(rnorm(90), 30, 3, dimnames = list(NULL, paste0("x", 1:3)))
  y <- 0.2 + x[, 1] - 0.5 * x[, 2] + rnorm(30, sd = 0.4)
  expect_error(fit_robust(x, y, weights = rep(c(1, 2), 15)),
    "scale selection currently requires unit weights")

  foldid <- rep(1:3, each = 10)
  base <- cv_robust(x, y, level = 0.03, foldid = foldid, seed = 715)
  expect_identical(base$status, "validated_numerically")
  expect_true(all(base$ledger$huber_audit_passed))
  diagnostics <- sparsenal_diagnostics(base, folds = TRUE)
  fold_rows <- !is.na(diagnostics$fold)
  expect_true(all(is.finite(diagnostics$augmentation_identity_gap[fold_rows])))
  expect_true(all(!is.na(diagnostics$projection_converged[fold_rows])))
  expect_true(all(!is.na(diagnostics$gaussian_subsolver_certified[fold_rows])))
  k <- 1L; rows <- which(foldid == k)
  y_changed <- y; y_changed[rows] <- y_changed[rows] + rep(c(20, -30), length.out = length(rows))
  cy <- cv_robust(x, y_changed, level = 0.03, foldid = foldid, seed = 715)
  expect_identical(cy$status, "validated_numerically")
  expect_equal(base$scale_contracts[[k]]$scale, cy$scale_contracts[[k]]$scale,
    tolerance = 1e-12)
  expect_equal(base$fold_fits[[k]][[1]]$beta, cy$fold_fits[[k]][[1]]$beta,
    tolerance = 1e-12)
  expect_equal(base$ledger$lambda[base$ledger$fold == k],
    cy$ledger$lambda[cy$ledger$fold == k], tolerance = 1e-12)
  expect_gt(abs(base$ledger$validation_score[base$ledger$fold == k] -
    cy$ledger$validation_score[cy$ledger$fold == k]), 1e-8)

  x_changed <- x; x_changed[rows, 1] <- x_changed[rows, 1] + 12
  cx <- cv_robust(x_changed, y, level = 0.03, foldid = foldid, seed = 715)
  expect_identical(cx$status, "validated_numerically")
  expect_equal(base$scale_contracts[[k]]$scale, cx$scale_contracts[[k]]$scale,
    tolerance = 1e-12)
  expect_equal(base$fold_fits[[k]][[1]]$beta, cx$fold_fits[[k]][[1]]$beta,
    tolerance = 1e-12)
  expect_gt(abs(base$ledger$validation_score[base$ledger$fold == k] -
    cx$ledger$validation_score[cx$ledger$fold == k]), 1e-8)
})

test_that("one-column sparse designs and named predictions retain dimensions", {
  skip_if_not_installed("Matrix")
  set.seed(716)
  x <- Matrix::Matrix(matrix(rnorm(32), 32, 1,
    dimnames = list(NULL, "only")), sparse = TRUE)
  y <- 1 + 0.7 * as.numeric(x) + rnorm(32, sd = 0.25)
  fit <- fit_robust(x, y, lambda = 0.2, delta = 0.8)
  expect_identical(fit$status, "validated_numerically")
  expect_length(fit$beta, 1)
  expect_named(fit$beta, "only")
  expect_length(predict(fit, x[1:4, , drop = FALSE]), 4)
})

test_that("robust input validation requires an explicit raw pair", {
  x <- matrix(seq_len(30) / 10, 15, 2)
  y <- seq_len(15) / 3
  expect_error(fit_robust(x, y, lambda = 0.2), "supplied together")
  expect_error(fit_robust(x, y, delta = 1), "supplied together")
  expect_error(fit_robust(x, y, D = diag(2)), "supplied only")
  expect_error(fit_robust(x, y, penalty = "genlasso"), "D is required")
  expect_error(fit_robust(x, y[-1], lambda = 0.2, delta = 1),
    "one value per row")
  expect_error(fit_robust(x, y, lambda = -0.2, delta = 1), "lambda")
  expect_error(cv_robust(x, y, level = c(0.01, 0.01)), "distinct")
  expect_error(cv_robust(x, y, foldid = rep(1, length(y))), "at least two folds")
  expect_error(cv_robust(x, y, foldid = c(rep(1, 14), 2147483648), nfolds = 2),
    "integer range")
})

test_that("cross-validation leaves all alpha values ineligible after universal audit failure", {
  testthat::local_mocked_bindings(
    .robust_scale_contract = function(x, y, D, training, split, pilot_lambda,
      alpha, kappa, min_calibration, relative_floor, intercept) {
      list(scale = 1, delta = kappa, lambda = length(training) * alpha)
    },
    .robust_solve = function(x, y, ...) list(beta = rep(0, ncol(x)),
      intercept = 0, status = "numerical_failure", audit = list(valid = FALSE,
        objective = 1, kkt = 1, relative_dual_gap = 1)),
    .package = "sparsenal")
  x <- matrix(seq_len(60) / 20, 30, 2)
  y <- seq_len(30) / 10
  cv <- cv_robust(x, y, level = c(0.01, 0.1), foldid = rep(1:3, each = 10))
  expect_identical(cv$status, "no_eligible_alpha")
  expect_true(is.na(cv$selected_alpha))
  expect_null(cv$final_fit)
  expect_true(all(!cv$cv_table$eligible))
  expect_true(all(cv$ledger$status == "numerical_failure"))
})

test_that("CV diagnostics retain a failed full-training scale error", {
  testthat::local_mocked_bindings(
    .robust_scale_contract = function(x, y, D, training, split, pilot_lambda,
      alpha, kappa, min_calibration, relative_floor, intercept) {
      if (length(training) == length(y)) stop("full training scale failed")
      list(scale = 1, delta = kappa, lambda = length(training) * alpha)
    },
    .robust_solve = function(x, y, ...) list(beta = rep(0, ncol(x)),
      intercept = mean(y), status = "validated_numerically",
      gaussian_subsolver_certified = TRUE,
      audit = list(valid = TRUE, objective = 1, kkt = 0,
        relative_dual_gap = 0, augmentation_identity_gap = 0,
        outlier_soft_threshold_residual = 0, dual_equality_residual = 0,
        dual_box_residual = 0, projection_converged = TRUE,
        projection_reason = "residual_tolerance")),
    .package = "sparsenal")
  x <- matrix(seq_len(60) / 20, 30, 2)
  y <- seq_len(30) / 10
  cv <- cv_robust(x, y, level = 0.1, foldid = rep(1:3, each = 10))
  d <- sparsenal_diagnostics(cv)
  df <- sparsenal_diagnostics(cv, folds = TRUE)
  expect_identical(cv$status, "final_fit_failure")
  expect_null(cv$final_fit)
  expect_identical(cv$final_error, "full training scale failed")
  expect_identical(d$error[1], "full training scale failed")
  expect_identical(df$error[1], "full training scale failed")
  expect_identical(attr(d, "final_error"), "full training scale failed")
})

test_that("Huber inference methods fail explicitly for fit and CV objects", {
  set.seed(717)
  x <- matrix(rnorm(30), 15, 2)
  y <- 1 + x[, 1] + rnorm(15, sd = 0.2)
  fit <- fit_robust(x, y, lambda = 0.2, delta = 0.8)
  expect_error(infer(fit), "Huber inference is unavailable")
  expect_error(vcov(fit), "Huber inference is unavailable")
  expect_error(confint(fit), "Huber inference is unavailable")
  cv <- structure(list(final_fit = fit), class = "sparsenal_robust_cv")
  expect_error(infer(cv), "Huber inference is unavailable")
  expect_error(vcov(cv), "Huber inference is unavailable")
  expect_error(confint(cv), "Huber inference is unavailable")
})
