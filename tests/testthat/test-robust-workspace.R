test_that("robust native workspaces match cold sparse-z, dense-z and dense-y solves", {
  skip_if_not_installed("Matrix")

  cases <- list(
    sparse_z = {
      set.seed(20261024)
      a <- Matrix::rsparsematrix(8, 14, density = 0.08)
      list(A = a, b = rnorm(8), route = "sparse-z")
    },
    # A Huber augmentation of a design with n >= p0 columns has 2n >= p.
    dense_z = {
      set.seed(20261025)
      list(A = Matrix::Matrix(matrix(rnorm(5 * 8), 5, 8), sparse = TRUE),
        b = rnorm(5), route = "dense-z")
    },
    # A wide original design (p0 > n) keeps the y-form.
    dense_y = {
      set.seed(20261028)
      list(A = Matrix::Matrix(matrix(rnorm(4 * 10), 4, 10), sparse = TRUE),
        b = rnorm(4), route = "dense-y")
    }
  )

  for (case in cases) {
    p <- ncol(case$A)
    D <- Matrix::Diagonal(p)
    id <- seq_len(p)
    group_weights <- rep(1, p)
    workspace <- sparsenal:::.robust_workspace_create(
      sparsenal:::.as_dgC_matrix(case$A), case$b)
    cached <- sparsenal:::.robust_workspace_solve(workspace,
      sparsenal:::.as_dgC_matrix(D), as.integer(id - 1L), group_weights,
      tol = 1e-8, max_outer = 100L, max_inner = 100L,
      diagonal_bound = TRUE, strict_inner = FALSE)
    cold <- sparsenal:::.robust_group_native(case$A, case$b, D, id,
      group_weights, lambda = 1, tol = 1e-8, max_outer = 100L,
      max_inner = 100L, diagonal_bound = TRUE)

    expect_identical(cached$workspace_route, case$route)
    expect_equal(cached$beta, cold$beta, tolerance = 1e-7)
    expect_equal(cached$kkt, cold$kkt, tolerance = 1e-7)
  }
})

test_that("robust CV reuse agrees with cold CV for an unsorted alpha grid", {
  skip_if_not_installed("Matrix")
  set.seed(20261026)
  x <- matrix(rnorm(54), 18, 3)
  y <- 0.3 + as.numeric(x %*% c(0.6, -0.4, 0.2)) + rnorm(18, sd = 0.25)
  D <- Matrix::Diagonal(3)
  d.groups <- c("left", "right", "left")
  alpha <- c(0.06, 0.012, 0.03)
  args <- list(x = x, y = y, penalty = "groupfused", D = D,
    d.groups = d.groups, group.weights = c(left = 1, right = 0.8),
    alpha = alpha, foldid = rep(1:3, each = 6), seed = 20261027,
    min_calibration = 2L, intercept = TRUE, solver_tol = 1e-8,
    audit_tol = 2e-5, max_outer = 120L, max_inner = 120L)

  reused <- do.call(cv_robust, exported_args(c(args, list(reuse = TRUE)), robust = TRUE))
  cold <- do.call(cv_robust, exported_args(c(args, list(reuse = FALSE)), robust = TRUE))

  expect_identical(reused$alpha, alpha)
  expect_identical(reused$d.groups, d.groups)
  expect_equal(reused$group.weights, c(left = 1, right = 0.8))
  expect_true(all(reused$ledger$huber_audit_passed))
  expect_true(all(cold$ledger$huber_audit_passed))
  expect_equal(reused$ledger$validation_score, cold$ledger$validation_score,
    tolerance = 2e-5)
  expect_equal(reused$ledger$lambda, cold$ledger$lambda, tolerance = 1e-12)
  for (k in seq_along(reused$fold_fits)) {
    for (j in seq_along(alpha)) {
      expect_equal(reused$fold_fits[[k]][[j]]$beta,
        cold$fold_fits[[k]][[j]]$beta, tolerance = 2e-5)
      expect_identical(reused$fold_fits[[k]][[j]]$status,
        cold$fold_fits[[k]][[j]]$status)
      expect_identical(reused$fold_fits[[k]][[j]]$configuration$quadratic_reused,
        TRUE)
      expect_identical(reused$fold_fits[[k]][[j]]$configuration$warm_started,
        j > 1L)
    }
  }
})

test_that("robust CV workspaces and warm starts stay within analysis folds", {
  skip_if_not_installed("Matrix")
  set.seed(20261028)
  x <- matrix(rnorm(36), 18, 2)
  y <- 0.2 + as.numeric(x %*% c(0.5, -0.3)) + rnorm(18, sd = 0.3)
  foldid <- rep(1:3, each = 6)
  args <- list(penalty = "lasso", alpha = c(0.05, 0.015), foldid = foldid,
    seed = 20261029, min_calibration = 2L, solver_tol = 1e-8,
    audit_tol = 2e-5, max_outer = 120L, max_inner = 120L, reuse = TRUE)

  baseline <- do.call(cv_robust, exported_args(c(list(x = x, y = y), args), robust = TRUE))
  held <- which(foldid == 2L)
  changed_x <- x
  changed_y <- y
  changed_x[held, ] <- changed_x[held, ] + 10
  changed_y[held] <- changed_y[held] + rep(c(20, -15), length.out = length(held))
  changed <- do.call(cv_robust, exported_args(c(list(x = changed_x, y = changed_y), args), robust = TRUE))

  expect_equal(baseline$scale_contracts[[2]]$scale,
    changed$scale_contracts[[2]]$scale, tolerance = 1e-12)
  expect_equal(baseline$scale_contracts[[2]]$delta,
    changed$scale_contracts[[2]]$delta, tolerance = 1e-12)
  for (j in seq_along(args$alpha)) {
    expect_equal(baseline$fold_fits[[2]][[j]]$beta,
      changed$fold_fits[[2]][[j]]$beta, tolerance = 2e-7)
    expect_equal(baseline$fold_fits[[2]][[j]]$intercept,
      changed$fold_fits[[2]][[j]]$intercept, tolerance = 2e-7)
  }
})

test_that("robust CV start rejects a failed prior audit", {
  previous <- list(audit = list(valid = FALSE))
  workspace <- list(augmentation = list())
  expect_null(sparsenal:::.robust_cv_start(previous, workspace, lambda = 0.2))
  expect_null(sparsenal:::.robust_cv_start(NULL, workspace, lambda = 0.2))
})

test_that("serialized robust workspace external pointers fail visibly", {
  skip_if_not_installed("Matrix")
  a <- Matrix::Matrix(matrix(c(1, 0, 0, 1), 2, 2), sparse = TRUE)
  workspace <- sparsenal:::.robust_workspace_create(
    sparsenal:::.as_dgC_matrix(a), c(1, 2))
  restored <- unserialize(serialize(workspace, NULL))

  expect_error(sparsenal:::.robust_workspace_solve(restored,
    sparsenal:::.as_dgC_matrix(Matrix::Diagonal(2)), as.integer(0:1),
    c(1, 1), tol = 1e-8, max_outer = 10L, max_inner = 10L,
    diagonal_bound = TRUE, strict_inner = FALSE),
    "robust workspace is unavailable")
})

test_that("robust workspace wrapper reports validation failures after native return", {
  skip_if_not_installed("Matrix")
  a <- sparsenal:::.as_dgC_matrix(Matrix::Diagonal(2))
  expect_error(sparsenal:::.robust_workspace_create(a, c(1)),
    "Invalid robust workspace dimensions")

  workspace <- sparsenal:::.robust_workspace_create(a, c(1, 2))
  solve_workspace <- function(D = a, tol = 1e-8, max_outer = 10L,
                              primal = NULL, dual = NULL) {
    sparsenal:::.robust_workspace_solve(workspace,
      sparsenal:::.as_dgC_matrix(D), as.integer(0:1), c(1, 1), tol,
      max_outer, 10L, diagonal_bound = TRUE, strict_inner = FALSE,
      primal = primal, dual = dual)
  }
  expect_error(solve_workspace(D = Matrix::Diagonal(3)),
    "Invalid robust workspace penalty")
  expect_error(solve_workspace(tol = 0),
    "Invalid robust workspace penalty")
  expect_error(solve_workspace(max_outer = 0L),
    "Invalid robust workspace penalty")
  expect_error(solve_workspace(primal = 0),
    "Invalid robust warm-start dimensions or values")
  expect_error(solve_workspace(dual = c(0)),
    "Invalid robust warm-start dimensions or values")
})

test_that("an explicit native beta-form override keeps the existing dispatch", {
  withr::local_envvar(c(SSNAL_GF_BETA = "1"))
  expect_null(sparsenal:::.robust_cv_workspace(matrix(1, 3, 1), c(1, 2, 3),
    diag(1), delta = 1, intercept = TRUE))
})
