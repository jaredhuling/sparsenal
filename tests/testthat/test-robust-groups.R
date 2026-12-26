.robust_group_oracle <- function(x, y, lambda, delta, weights, penalty,
                                D = NULL, groups = NULL, d.groups = NULL,
                                group.weights = NULL, intercept = TRUE) {
  n <- length(y); p <- ncol(x)
  beta <- CVXR::Variable(p)
  a <- if (intercept) CVXR::Variable(1) else NULL
  eta <- if (intercept) a + x %*% beta else x %*% beta
  resid <- y - eta
  loss <- Reduce(`+`, lapply(seq_len(n), function(i)
    0.5 * weights[i] * CVXR::huber(resid[i], delta)))
  if (penalty == "group") {
    f <- factor(groups); lev <- levels(f)
    gw <- if (is.null(names(group.weights))) group.weights else group.weights[lev]
    pen <- Reduce(`+`, lapply(seq_along(lev), function(g) {
      idx <- which(f == lev[g])
      gw[g] * CVXR::p_norm(beta[idx], 2)
    }))
  } else {
    Dm <- as.matrix(D); f <- factor(d.groups); lev <- levels(f)
    gw <- if (is.null(names(group.weights))) group.weights else group.weights[lev]
    Db <- Dm %*% beta
    pen <- Reduce(`+`, lapply(seq_along(lev), function(g) {
      idx <- which(f == lev[g])
      gw[g] * CVXR::p_norm(Db[idx], 2)
    }))
  }
  problem <- CVXR::Problem(CVXR::Minimize(loss + lambda * pen))
  oracle <- CVXR::psolve(problem, solver = "CLARABEL", tol_gap_abs = 1e-9,
    tol_gap_rel = 1e-9, tol_feas = 1e-9)
  expect_true(CVXR::status(problem) %in% c("optimal", "optimal_inaccurate"))
  as.numeric(oracle)
}

.robust_group_D <- function() {
  # Duplicate and linearly dependent rows, with each block interleaved.
  rbind(c(1, -1, 0), c(0, 1, -1), c(1, -1, 0),
    c(1, 0, -1), c(0, 1, -1), c(1, 0, -1))
}

test_that("group Huber matches a weighted CVXR objective on dense and sparse designs", {
  skip_if_not_installed("CVXR")
  skip_if_not_installed("Matrix")
  set.seed(8101)
  x <- matrix(rnorm(42), 14, 3)
  y <- 0.4 + x %*% c(0.8, -0.5, 0.2) + rnorm(14, sd = 0.3)
  y[c(1, 3)] <- y[c(1, 3)] + c(6, -5)
  y <- as.numeric(y); w <- rep(c(0.5, 1, 2.5, 0), length.out = 14)
  groups <- c("right", "left", "right")
  gw <- c(right = 0.8, left = 1.2)
  for (xx in list(x, Matrix::Matrix(x, sparse = TRUE))) {
    fit <- fit_robust(xx, y, penalty = "group", groups = groups,
      group.weights = gw, lambda = 0.25, delta = 0.7, weights = w,
      solver_tol = 1e-8, audit_tol = 2e-5)
    expect_identical(fit$status, "validated_numerically")
    oracle <- .robust_group_oracle(as.matrix(x), y, 0.25, 0.7, w,
      "group", groups = groups, group.weights = gw)
    expect_equal(fit$audit$objective, oracle, tolerance = 2e-5)
    expect_true(fit$audit$dual_box_residual <= 2e-5)
    residual <- y - fit$intercept - as.numeric(x %*% fit$beta)
    expect_true(any(abs(residual[w > 0]) > fit$delta))
  }
})

test_that("groupfused Huber matches weighted CVXR with rank-deficient interleaved D", {
  skip_if_not_installed("CVXR")
  skip_if_not_installed("Matrix")
  set.seed(8102)
  x <- matrix(rnorm(42), 14, 3)
  y <- as.numeric(x %*% c(0.7, -0.2, 0.5) + rnorm(14, sd = 0.25))
  y[c(1, 4)] <- y[c(1, 4)] + c(7, -6)
  D <- .robust_group_D()
  dg <- c("B", "A", "B", "A", "B", "A")
  gw <- c(A = 0.7, B = 1.1)
  w <- rep(c(1, 0, 0.75, 2), length.out = 14)
  fit <- fit_robust(Matrix::Matrix(x, sparse = TRUE), y,
    penalty = "groupfused", D = Matrix::Matrix(D, sparse = TRUE),
    d.groups = dg, group.weights = gw, lambda = 0.3, delta = 0.8,
    weights = w, intercept = FALSE, solver_tol = 1e-8, audit_tol = 2e-5)
  expect_identical(fit$status, "validated_numerically")
  oracle <- .robust_group_oracle(x, y, 0.3, 0.8, w, "groupfused",
    D = D, d.groups = dg, group.weights = gw, intercept = FALSE)
  expect_equal(fit$audit$objective, oracle, tolerance = 2e-5)
  expect_equal(fit$audit$penalty_dual_source,
    "multipliers of the penalty rows; checked on original Huber objective")
  expect_lte(fit$audit$dual_equality_residual, 2e-5)
  residual <- y - as.numeric(x %*% fit$beta)
  expect_true(any(abs(residual[w > 0]) > fit$delta))
})

test_that("groupfused Huber supports an intercept and named block weights", {
  skip_if_not_installed("CVXR")
  set.seed(8103)
  x <- matrix(rnorm(36), 12, 3)
  y <- 1.1 + as.numeric(x %*% c(0.4, -0.6, 0.8)) + rnorm(12, sd = 0.2)
  D <- .robust_group_D(); dg <- c("z", "a", "z", "a", "z", "a")
  gw <- c(z = 1.2, a = 0.6)
  fit <- fit_robust(x, y, penalty = "groupfused", D = D, d.groups = dg,
    group.weights = gw, lambda = 0.2, delta = 0.6, solver_tol = 1e-8,
    audit_tol = 2e-5)
  expect_identical(fit$status, "validated_numerically")
  expect_named(fit$group.weights, c("a", "z"))
  oracle <- .robust_group_oracle(x, y, 0.2, 0.6, rep(1, 12), "groupfused",
    D = D, d.groups = dg, group.weights = gw, intercept = TRUE)
  expect_equal(fit$audit$objective, oracle, tolerance = 2e-5)
})

test_that("zero group weights and zero lambda reduce to the unpenalized Huber fit", {
  set.seed(8104)
  x <- matrix(rnorm(36), 12, 3)
  y <- 0.2 + as.numeric(x %*% c(0.5, -0.7, 0.3)) + rnorm(12, sd = 0.3)
  groups <- c("free", "pen", "pen")
  fit <- fit_robust(x, y, penalty = "group", groups = groups,
    group.weights = c(free = 0, pen = 1), lambda = 0.3, delta = 0.7,
    solver_tol = 1e-8, audit_tol = 2e-5)
  expect_identical(fit$status, "validated_numerically")
  expect_equal(fit$audit$penalty_dual[1], 0, tolerance = 1e-12)
  zero <- fit_robust(x, y, penalty = "group", groups = groups,
    group.weights = c(free = 0, pen = 1), lambda = 0, delta = 0.7,
    solver_tol = 1e-8, audit_tol = 2e-5)
  expect_identical(zero$status, "validated_numerically")
  expect_equal(zero$audit$penalty_dual, rep(0, ncol(x)), tolerance = 1e-12)
  expect_lt(abs(zero$audit$relative_dual_gap), 2e-5)
  allzero <- fit_robust(x, y, penalty = "group", groups = groups,
    group.weights = c(free = 0, pen = 0), lambda = 0.3, delta = 0.7,
    solver_tol = 1e-8, audit_tol = 2e-5)
  expect_identical(allzero$status, "validated_numerically")
  expect_equal(allzero$beta, zero$beta, tolerance = 2e-5)
  expect_equal(allzero$audit$objective, zero$audit$objective, tolerance = 2e-6)

  D <- .robust_group_D(); dg <- c("free", "pen", "free", "pen", "free", "pen")
  fused <- fit_robust(x, y, penalty = "groupfused", D = D, d.groups = dg,
    group.weights = c(free = 0, pen = 1), lambda = 0.25, delta = 0.7,
    solver_tol = 1e-8, audit_tol = 2e-5)
  expect_identical(fused$status, "validated_numerically")
  expect_equal(fused$audit$penalty_dual[which(dg == "free")],
    rep(0, sum(dg == "free")), tolerance = 1e-12)
  fused_zero <- fit_robust(x, y, penalty = "groupfused", D = D, d.groups = dg,
    group.weights = c(free = 0, pen = 1), lambda = 0, delta = 0.7,
    solver_tol = 1e-8, audit_tol = 2e-5)
  expect_identical(fused_zero$status, "validated_numerically")
  expect_equal(fused_zero$audit$penalty_dual, rep(0, nrow(D)), tolerance = 1e-12)
})

test_that("singleton group penalties match lasso and generalized lasso Huber fits", {
  set.seed(8105)
  x <- matrix(rnorm(48), 16, 3)
  y <- 0.3 + as.numeric(x %*% c(0.8, -0.2, 0.5)) + rnorm(16, sd = 0.25)
  args <- list(lambda = 0.22, delta = 0.65, solver_tol = 1e-8, audit_tol = 2e-5)
  lasso <- do.call(fit_robust, exported_args(c(list(x = x, y = y), args), robust = TRUE))
  group <- do.call(fit_robust, exported_args(c(list(x = x, y = y, penalty = "group",
    groups = c("a", "b", "c"), group.weights = c(a = 1, b = 1, c = 1)), args), robust = TRUE))
  expect_identical(group$status, "validated_numerically")
  expect_equal(group$beta, lasso$beta, tolerance = 2e-5)
  expect_equal(group$audit$objective, lasso$audit$objective, tolerance = 2e-6)

  D <- rbind(c(1, -1, 0), c(0, 1, -1), c(1, 0, 0))
  dg <- c("one", "two", "three")
  gen <- do.call(fit_robust, exported_args(c(list(x = x, y = y, penalty = "genlasso", D = D), args), robust = TRUE))
  fused <- do.call(fit_robust, exported_args(c(list(x = x, y = y, penalty = "groupfused", D = D,
    d.groups = dg, group.weights = c(one = 1, two = 1, three = 1)), args), robust = TRUE))
  expect_identical(fused$status, "validated_numerically")
  expect_equal(fused$beta, gen$beta, tolerance = 3e-5)
  expect_equal(fused$audit$objective, gen$audit$objective, tolerance = 2e-6)
})

test_that("group penalty validation checks labels, dimensions, and named weights", {
  x <- matrix(seq_len(24) / 10, 8, 3); y <- seq_len(8) / 5
  expect_error(fit_robust(x, y, penalty = "group", lambda = 0.2, delta = 1),
    "groups must label")
  expect_error(fit_robust(x, y, penalty = "group", groups = c(1, 1),
    lambda = 0.2, delta = 1), "groups must label")
  expect_error(fit_robust(x, y, penalty = "group", groups = c("a", NA, "b"),
    lambda = 0.2, delta = 1), "groups must label")
  expect_error(fit_robust(x, y, penalty = "group", groups = c("a", "b", "b"),
    group.weights = c(other = 1, b = 1), lambda = 0.2, delta = 1),
    "named group.weights must match")
  expect_error(fit_robust(x, y, penalty = "group", groups = c("a", "b", "b"),
    D = diag(3), lambda = 0.2, delta = 1), "uses D = I")
  expect_error(fit_robust(x, y, penalty = "groupfused", D = diag(2),
    d.groups = c("a", "b"), lambda = 0.2, delta = 1), "one column per predictor")
  expect_error(fit_robust(x, y, penalty = "groupfused", D = diag(3),
    groups = c("a", "b", "c"), d.groups = c("a", "b", "c"),
    lambda = 0.2, delta = 1), "uses d.groups")
})

test_that("original grouped-Huber audit rejects forged duals and coefficients", {
  set.seed(8106)
  x <- matrix(rnorm(36), 12, 3)
  y <- 0.5 + as.numeric(x %*% c(0.8, -0.4, 0.2)) + rnorm(12, sd = 0.2)
  fit <- fit_robust(x, y, penalty = "group", groups = c("a", "b", "b"),
    lambda = 0.25, delta = 0.7, solver_tol = 1e-8, audit_tol = 2e-5)
  aug <- sparsenal:::.robust_build_augmentation(x, y, fit$D, fit$lambda,
    fit$delta, fit$weights, TRUE)
  spec <- fit$penalty_spec
  z <- fit$audit$penalty_dual
  forged_z <- z; forged_z[1] <- forged_z[1] + 2
  bad_dual <- sparsenal:::.robust_group_audit(aug$X, y, aug$DF,
    fit$beta_full, fit$outlier, fit$weights, fit$lambda, fit$delta,
    spec, forged_z, 2e-5, 1000L)
  expect_false(bad_dual$valid)
  forged_beta <- fit$beta_full; forged_beta[2] <- forged_beta[2] + 0.5
  bad_beta <- sparsenal:::.robust_group_audit(aug$X, y, aug$DF,
    forged_beta, fit$outlier, fit$weights, fit$lambda, fit$delta,
    spec, z, 2e-5, 1000L)
  expect_false(bad_beta$valid)
})

test_that("one-step grouped solver budgets retain a numerical failure status", {
  withr::local_envvar(SSNAL_ROBUST_REDUCED = "0")  # the routes behind the reduced one
  set.seed(8107)
  x <- matrix(rnorm(60), 20, 3)
  y <- 1 + as.numeric(x %*% c(1, -0.5, 0.8)) + rnorm(20, sd = 0.2)
  args <- list(x, y, penalty = "group", groups = c("a", "b", "b"),
    lambda = 0.15, delta = 0.4, solver_tol = 1e-12, audit_tol = 1e-12,
    max_outer = 1L, max_inner = 1L)
  # The face polish can finish this fit; validation then rests on the audit.
  rescued <- do.call(fit_robust, exported_args(args, robust = TRUE))
  if (identical(rescued$status, "validated_numerically")) {
    expect_true(rescued$audit$valid)
    expect_lte(rescued$audit$kkt, 1e-12)
    expect_true("group_face_polish" %in% rescued$solver_algorithms)
  }
  testthat::local_mocked_bindings(
    .robust_group_polish = function(...) list(ok = FALSE, reason = "disabled",
      iterations = 0L), .package = "sparsenal")
  fit <- do.call(fit_robust, exported_args(args, robust = TRUE))
  expect_false(identical(fit$status, "validated_numerically"))
  expect_false(isTRUE(fit$audit$valid))
  expect_identical(fit$configuration$group_polish_result, "disabled")
  expect_error(predict(fit, x[1:2, , drop = FALSE]), "audit")
})

test_that("group Huber cross-validation excludes assessment rows from fold fits", {
  set.seed(8108)
  x <- matrix(rnorm(90), 30, 3)
  y <- 0.2 + as.numeric(x %*% c(0.6, -0.3, 0.4)) + rnorm(30, sd = 0.35)
  foldid <- rep(1:3, each = 10); k <- 2L; held <- which(foldid == k)
  args <- list(penalty = "group", groups = c("a", "b", "b"),
    alpha = 0.03, foldid = foldid, seed = 8109, solver_tol = 1e-8,
    audit_tol = 3e-5, min_calibration = 4L)
  base <- do.call(cv_robust, exported_args(c(list(x = x, y = y), args), robust = TRUE))
  expect_true(all(base$ledger$huber_audit_passed))
  y2 <- y; y2[held] <- y2[held] + rep(c(15, -20), length.out = length(held))
  changed <- do.call(cv_robust, exported_args(c(list(x = x, y = y2), args), robust = TRUE))
  expect_equal(base$scale_contracts[[k]]$scale,
    changed$scale_contracts[[k]]$scale, tolerance = 1e-12)
  expect_equal(base$fold_fits[[k]][[1]]$beta,
    changed$fold_fits[[k]][[1]]$beta, tolerance = 1e-10)
  expect_equal(base$ledger$lambda[base$ledger$fold == k],
    changed$ledger$lambda[changed$ledger$fold == k], tolerance = 1e-12)
  expect_gt(abs(base$ledger$validation_score[base$ledger$fold == k] -
    changed$ledger$validation_score[changed$ledger$fold == k]), 1e-8)
})

test_that("groupfused CV retains its specification and excludes assessment X and y", {
  set.seed(8110)
  x <- matrix(rnorm(90), 30, 3)
  y <- 0.15 + as.numeric(x %*% c(0.7, -0.4, 0.5)) + rnorm(30, sd = 0.3)
  D <- .robust_group_D()
  dg <- c("z", "a", "z", "a", "z", "a")
  gw <- c(z = 1.1, a = 0.7)
  foldid <- rep(1:3, each = 10); k <- 2L; held <- which(foldid == k)
  args <- list(penalty = "groupfused", D = D, d.groups = dg,
    group.weights = gw, alpha = 0.025, foldid = foldid, seed = 8111,
    solver_tol = 1e-8, audit_tol = 3e-5, min_calibration = 4L)
  base <- do.call(cv_robust, exported_args(c(list(x = x, y = y), args), robust = TRUE))
  expect_true(all(base$ledger$huber_audit_passed))
  expect_identical(base$d.groups, dg)
  expect_equal(base$group.weights, c(a = 0.7, z = 1.1))
  expect_identical(base$final_fit$d.groups, dg)
  expect_equal(base$final_fit$group.weights, c(a = 0.7, z = 1.1))

  x2 <- x; x2[held, ] <- x2[held, ] + matrix(rep(c(8, -6, 5), each = length(held)),
    nrow = length(held))
  y2 <- y; y2[held] <- y2[held] + rep(c(18, -22), length.out = length(held))
  changed <- do.call(cv_robust, exported_args(c(list(x = x2, y = y2), args), robust = TRUE))
  expect_equal(base$scale_contracts[[k]]$scale,
    changed$scale_contracts[[k]]$scale, tolerance = 1e-12)
  expect_equal(base$fold_fits[[k]][[1]]$beta,
    changed$fold_fits[[k]][[1]]$beta, tolerance = 1e-10)
  expect_equal(base$ledger$lambda[base$ledger$fold == k],
    changed$ledger$lambda[changed$ledger$fold == k], tolerance = 1e-12)
  expect_gt(abs(base$ledger$validation_score[base$ledger$fold == k] -
    changed$ledger$validation_score[changed$ledger$fold == k]), 1e-8)
})

test_that("grouped Huber refines surrogate precision within the original iteration budget", {
  set.seed(826400)
  x <- Matrix::rsparsematrix(2000, 200, density = .03)
  b <- rep(c(1, -.6, rep(0, 8)), length.out = 200)
  y <- 1 + as.numeric(x %*% b) + rnorm(2000, sd = .5)
  ii <- seq(3, 2000, by = 20); y[ii] <- y[ii] + 8
  D <- Matrix::bdiag(fusion_matrix_1d(100), fusion_matrix_1d(100))
  f <- fit_robust(x, y, penalty = "groupfused", D = D,
    d.groups = rep(1:99, 2), lambda = sqrt(2000) * .2, delta = 1,
    weights = rep(c(0, .5, 1, 2), length.out = 2000))
  expect_identical(f$status, "validated_numerically")
  expect_lte(sum(f$solver_attempts$outer_iterations), f$configuration$max_outer)
  expect_lte(nrow(f$solver_attempts), 2L)
  expect_lte(abs(f$audit$relative_dual_gap), f$audit$audit_tolerance)
  if (nrow(f$solver_attempts) == 2L) {
    expect_false(f$solver_attempts$huber_audit_passed[1])
    expect_true(f$solver_attempts$subsolver_certified[1])
  }
})

test_that("group Huber converts diagonal and triangular sparse native inputs", {
  x <- matrix(c(1, 0, 0, 1, 1, 1), 3, 2)
  for (xx in list(x, Matrix::Diagonal(3))) {
    f <- fit_robust(xx, c(1, 2, 2), penalty = "group", groups = seq_len(ncol(xx)),
      lambda = .2, delta = 1, intercept = FALSE)
    expect_identical(f$status, "validated_numerically")
    expect_true(all(is.finite(predict(f, xx))))
  }
})
