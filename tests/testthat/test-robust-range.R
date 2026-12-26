test_that("default and explicit alpha grids are distinguished", {
  defaults <- sparsenal:::.robust_cv_alpha_grid()
  expect_equal(defaults$alpha, c(0.001, 0.003, 0.01, 0.03, 0.1))
  expect_identical(defaults$source, "default")
  expect_true(defaults$auto_extend)

  supplied <- c(0.04, 0.002, 0.01)
  explicit <- sparsenal:::.robust_cv_alpha_grid(supplied)
  expect_identical(explicit$alpha, supplied)
  expect_identical(explicit$source, "explicit")
  expect_false(explicit$auto_extend)
})

test_that("unique boundary minima propose the specified expansion candidates", {
  alpha <- c(0.01, 0.1, 0.001, 0.03, 0.003)
  good <- rep("validated_numerically", length(alpha))
  lower <- sparsenal:::.robust_cv_alpha_extension(alpha,
    scores = c(2, 4, 1, 3, 2.5), eligible = rep(TRUE, 5), status = good,
    source = "default")
  expect_identical(lower$boundary, "lower")
  expect_identical(lower$stop_reason, "extension_proposed")
  expect_equal(lower$proposed_candidates, c(0.001 * 0.3, 0.001 * 0.1))
  expect_identical(lower$next_extension_count, 1L)

  upper <- sparsenal:::.robust_cv_alpha_extension(alpha,
    scores = c(3, 1, 4, 2, 2.5), eligible = rep(TRUE, 5), status = good,
    source = "default")
  expect_identical(upper$boundary, "upper")
  expect_equal(upper$proposed_candidates, c(0.1 * 3, 0.1 * 10))
})

test_that("extension stops for explicit grids, interior minima, and no eligible alpha", {
  alpha <- c(0.001, 0.01, 0.1)
  good <- rep("validated_numerically", 3)
  explicit <- sparsenal:::.robust_cv_alpha_extension(alpha,
    scores = c(1, 2, 3), eligible = rep(TRUE, 3), status = good)
  expect_identical(explicit$stop_reason, "explicit_grid_preserved")
  expect_length(explicit$proposed_candidates, 0)

  opt_in <- sparsenal:::.robust_cv_alpha_extension(alpha,
    scores = c(1, 2, 3), eligible = rep(TRUE, 3), status = good,
    extend_explicit = TRUE)
  expect_identical(opt_in$stop_reason, "extension_proposed")

  interior <- sparsenal:::.robust_cv_alpha_extension(alpha,
    scores = c(2, 1, 3), eligible = rep(TRUE, 3), status = good,
    source = "default")
  expect_identical(interior$boundary, "interior")
  expect_identical(interior$stop_reason, "interior_minimum")

  none <- sparsenal:::.robust_cv_alpha_extension(alpha,
    scores = c(NA_real_, NA_real_, NA_real_), eligible = rep(FALSE, 3),
    status = rep("numerical_failure", 3), source = "default")
  expect_identical(none$stop_reason, "no_eligible_alpha")
})

test_that("a failed search endpoint blocks claiming an interior bracket", {
  result <- sparsenal:::.robust_cv_alpha_extension(c(0.001, 0.01, 0.1),
    scores = c(NA_real_, 1, 2), eligible = c(FALSE, TRUE, TRUE),
    status = c("numerical_failure", "validated_numerically",
      "validated_numerically"), source = "default")
  expect_identical(result$boundary, "lower")
  expect_identical(result$stop_reason, "numerical_failure_endpoint")
  expect_equal(result$numerical_eligibility$endpoint_alpha, c(0.001, 0.1))
  expect_equal(result$numerical_eligibility$endpoint_usable, c(FALSE, TRUE))
  expect_length(result$proposed_candidates, 0)
})

test_that("exact score ties are deterministic and never extend", {
  alpha <- c(0.01, 0.001, 0.1, 0.03)
  flat <- sparsenal:::.robust_cv_alpha_extension(alpha,
    scores = rep(1, 4), eligible = rep(TRUE, 4),
    status = rep("validated_numerically", 4), source = "default")
  expect_true(flat$tie$tied)
  expect_equal(flat$selected_alpha, alpha[1L])
  expect_setequal(flat$tie$tied_alpha, alpha)
  expect_identical(flat$stop_reason, "tied_minimum")
  expect_length(flat$proposed_candidates, 0)

  endpoint_tie <- sparsenal:::.robust_cv_alpha_extension(c(0.001, 0.01, 0.1),
    scores = c(1, 2, 1), eligible = rep(TRUE, 3),
    status = rep("validated_numerically", 3), source = "default")
  expect_identical(endpoint_tie$boundary, "both")
  expect_equal(endpoint_tie$selected_alpha, 0.001)
  expect_identical(endpoint_tie$stop_reason, "tied_minimum")
})

test_that("extension rounds are bounded and numeric limits are handled", {
  exhausted <- sparsenal:::.robust_cv_alpha_extension(c(0.001, 0.01, 0.1),
    scores = c(1, 2, 3), eligible = rep(TRUE, 3),
    status = rep("validated_numerically", 3), source = "default",
    extension_count = 2L, max_extensions = 2L)
  expect_identical(exhausted$stop_reason, "max_extensions_exhausted")

  singleton <- sparsenal:::.robust_cv_alpha_extension(0.1,
    scores = 1, eligible = TRUE, status = "validated_numerically",
    source = "default")
  expect_identical(singleton$stop_reason,
    "insufficient_grid_for_boundary_check")

  expect_error(sparsenal:::.robust_cv_alpha_extension(c(1, 2), c(1),
    c(TRUE, TRUE), c("validated_numerically", "validated_numerically")),
    "one numeric value per alpha")
})

test_that("CV extends only new candidates and reuses its calibration splits", {
  scales <- 0L; fits <- 0L
  testthat::local_mocked_bindings(
    .robust_scale_contract = function(x, y, D, training, split, pilot_lambda,
      alpha, kappa, min_calibration, relative_floor, intercept) {
      scales <<- scales + 1L
      list(scale = 1, delta = kappa, lambda = length(training) * alpha)
    },
    .robust_solve = function(x, y, D, lambda, ...) {
      fits <<- fits + 1L
      list(beta = lambda / length(y), intercept = 0,
        status = "validated_numerically", audit = list(valid = TRUE))
    }, .package = "sparsenal")
  z <- cv_robust(matrix(1, 36, 1), rep(0, 36), foldid = rep(1:3, each = 12),
    min_calibration = 4, reuse = FALSE, extend = 2L)
  expect_length(z$alpha, 9L)
  expect_equal(z$range$extensions, 2L)
  expect_identical(z$range$stop_reason, "max_extensions_exhausted")
  expect_equal(z$selected_alpha, 1e-5)
  expect_equal(scales, 4L)
  expect_equal(fits, 28L)
  expect_equal(nrow(z$ledger), 27L)
  expect_equal(dim(z$predictions), c(36L, 9L))
  expect_true(all(vapply(z$scale_contracts, function(x)
    length(x$lambda_by_alpha) == 9L, logical(1))))
  fixed <- cv_robust(matrix(1, 36, 1), rep(0, 36),
    foldid = rep(1:3, each = 12), min_calibration = 4, reuse = FALSE)
  expect_length(fixed$alpha, 5L)
  expect_equal(fixed$range$extensions, 0L)
  expect_equal(fixed$selected_alpha, .001)

})

test_that("failed extension points remain visible and stop further extension", {
  testthat::local_mocked_bindings(
    .robust_scale_contract = function(x, y, D, training, split, pilot_lambda,
      alpha, kappa, min_calibration, relative_floor, intercept)
      list(scale = 1, delta = kappa, lambda = length(training) * alpha),
    .robust_solve = function(x, y, D, lambda, ...) {
      a <- lambda / length(y); good <- a >= .001
      list(beta = a, intercept = 0, status = if (good)
        "validated_numerically" else "numerical_failure", audit = list(valid = good))
    }, .package = "sparsenal")
  expect_warning(z <- cv_robust(matrix(1, 36, 1), rep(0, 36), foldid = rep(1:3, each = 12),
    min_calibration = 4, reuse = FALSE, extend = 2L), "adjacent to alpha 3e-04")
  expect_true(z$selection_check$adjacent_failed)
  expect_equal(z$selection_check$failed_neighbors, 3e-4)
  expect_output(print(z), "Selection: adjacent to alpha")
  expect_length(z$alpha, 7L)
  expect_equal(z$range$extensions, 1L)
  expect_identical(z$range$stop_reason, "numerical_failure_endpoint")
  expect_equal(z$selected_alpha, .001)
  expect_equal(sum(!z$ledger$huber_audit_passed), 6L)
  expect_true(all(is.na(z$predictions[, 6:7])))
})

test_that("a selection next to an audit-failed alpha is flagged on that side only", {
  alpha <- c(0.1, 3e-5, 1e-4, 1e-5, 0.01)            # unsorted on purpose
  eligible <- c(TRUE, TRUE, TRUE, FALSE, TRUE)
  chk <- sparsenal:::.robust_cv_failure_adjacency(alpha, eligible, 3e-5)
  expect_true(chk$adjacent_failed)
  expect_equal(chk$failed_neighbors, 1e-5)
  expect_match(sparsenal:::.robust_selection_label(chk), "failed the numerical audit")

  interior <- sparsenal:::.robust_cv_failure_adjacency(alpha, eligible, 1e-4)
  expect_false(interior$adjacent_failed)
  expect_length(interior$failed_neighbors, 0)
  expect_null(sparsenal:::.robust_selection_label(interior))

  both <- sparsenal:::.robust_cv_failure_adjacency(c(1, 2, 3), c(FALSE, TRUE, FALSE), 2)
  expect_equal(both$failed_neighbors, c(1, 3))

  none <- sparsenal:::.robust_cv_failure_adjacency(c(1, 2), c(FALSE, FALSE), NA_real_)
  expect_false(none$adjacent_failed)
})
