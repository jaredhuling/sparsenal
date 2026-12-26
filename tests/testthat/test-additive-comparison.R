comparison_data <- function(n = 64L) {
  x <- seq(-1, 1, length.out = n)
  z <- cos(seq_len(n) / 7)
  data.frame(y = 0.7 + 1.3 * x + 0.2 * z + 0.15 * sin(4 * x), x = x, z = z)
}

comparison_fit <- function(data, selection_rows = 1:48, foldid = rep(1:2, each = 24)) {
  fit_additive(y ~ x + z, data, inference = TRUE, selection_rows = selection_rows,
    foldid = foldid, interior = 0L, lambda_fraction = c(1, .1),
    curvature_fraction = 0, linear_candidate = TRUE, tol = 1e-5, maxit = 300L)
}

test_that("comparison scores fits and supplied references by hand", {
  d <- comparison_data()
  fit <- comparison_fit(d)
  test <- d[49:64, ]
  offset <- seq(-.3, .3, length.out = nrow(test))
  ref <- test$y + offset
  ans <- compare_additive(list(additive = fit), test,
    reference_predictions = list(reference = ref,
      constant = rep(mean(test$y), nrow(test)), poor = rep(0, nrow(test))))
  expect_s3_class(ans, "sparsenal_additive_comparison")
  expect_equal(ans$scores$n, rep(nrow(test), 4L))
  expect_equal(ans$scores$rmse[2], sqrt(mean(offset^2)))
  expect_equal(ans$scores$mae[2], mean(abs(offset)))
  sst <- sum((test$y - mean(test$y))^2)
  expect_equal(ans$scores$r_squared[2], 1 - sum(offset^2) / sst)
  expect_equal(ans$scores$r_squared[3], 0)
  expect_lt(ans$scores$r_squared[4], 0)
  expect_equal(ans$scores$rmse[1], sqrt(mean((predict(fit, test) - test$y)^2)))
  expect_true(all(is.finite(ans$scores$r_squared[2:4])))
  expect_equal(ans$predictions$additive, predict(fit, test))
  expect_identical(ans$fits$additive, fit)
  changed_outcomes <- test
  changed_outcomes$y <- changed_outcomes$y + 100
  changed <- compare_additive(list(additive = fit), changed_outcomes)
  expect_identical(changed$predictions$additive, ans$predictions$additive)
  expect_equal(changed$scores$rmse, sqrt(mean((ans$predictions$additive - changed_outcomes$y)^2)))
  expect_match(ans$scope, "provenance")
  expect_true(any(grepl("Prespecified additive comparison summary",
    capture.output(print(summary(ans))), fixed = TRUE)))
})

test_that("comparison does not refit and reports retained failures", {
  d <- comparison_data()
  fit <- comparison_fit(d)
  test <- d[49:64, ]
  err <- simpleError("selection failed")
  broken <- fit
  broken$selection$fit <- NULL
  ans <- compare_additive(list(good = fit, failed = err, broken = broken), test,
    reference_predictions = list(reference_error = simpleError("external failed")))
  expect_false(ans$scores$eligible[ans$scores$model == "failed"])
  expect_match(ans$scores$reason[ans$scores$model == "failed"], "selection failed")
  expect_false(ans$scores$eligible[ans$scores$model == "broken"])
  expect_false(ans$scores$eligible[ans$scores$model == "reference_error"])
  expect_true(is.numeric(ans$predictions$good))
  expect_s3_class(ans$predictions$failed, "error")
  expect_identical(ans$fits$good, fit)
})

test_that("comparison enforces shared training rows, folds, and valid references", {
  d <- comparison_data()
  first <- comparison_fit(d)
  different_rows <- comparison_fit(d, selection_rows = 9:56,
    foldid = rep(1:2, each = 24))
  expect_error(compare_additive(list(a = first, b = different_rows), d[49:64, ]),
    "equal selection_x")
  different_folds <- comparison_fit(d, foldid = rep(1:2, length.out = 48))
  # The same row values with different fold assignments must not be combined.
  expect_error(compare_additive(list(a = first, b = different_folds), d[49:64, ]),
    "equal selection_x values and selection foldid")
  expect_error(compare_additive(list(a = first), d[49:64, ],
    reference_predictions = list(a = rep(0, 16))), "names must be distinct")
  expect_error(compare_additive(list(a = first), d[49:64, ],
    reference_predictions = list(b = rep(0, 15))), "length nrow")
  bad <- d[49:64, ]; bad$y[1] <- Inf
  expect_error(compare_additive(list(a = first), bad), "finite numeric vector")
  expect_error(compare_additive(list(failure = simpleError("only failure")), d[49:64, ]),
    "at least one successful")
})

test_that("comparison has finite plot data and constant response R squared is undefined", {
  skip_on_cran()
  skip_if_not_installed("ggplot2", "3.5.0")
  d <- comparison_data()
  fit <- comparison_fit(d)
  test <- d[49:64, ]
  d2 <- d
  d2$y[1:48] <- d2$y[1:48] + 0.4
  fit2 <- comparison_fit(d2)
  ans <- compare_additive(list(additive_a = fit, additive_b = fit2,
      failed = simpleError("failed")), test,
    reference_predictions = list(constant_reference = rep(mean(test$y), nrow(test))))
  expect_true(all(is.finite(ans$scores$r_squared[ans$scores$model == "constant_reference"])))
  constant_observed <- test
  constant_observed$y <- 2
  constant_ans <- compare_additive(list(additive = fit), constant_observed)
  expect_true(is.na(constant_ans$scores$r_squared))

  expect_warning(performance <- plot(ans, type = "performance", response_label = "y (MPa)"), NA)
  expect_warning(effects <- plot(ans, type = "effects", terms = "x",
    labels = c(x = "x (m)"), response_label = "y (MPa)"), NA)
  expect_warning(selection <- plot(ans, type = "selection", terms = "x"), NA)
  expect_warning(residuals <- plot(ans, type = "residuals", response_label = "y (MPa)"), NA)
  expect_match(performance$labels$x, "y \\(MPa\\)")
  expect_true("point_label" %in% names(performance$layers[[2]]$data))
  expect_true(all(c("additive_a", "additive_b", "constant_reference") %in%
    unique(as.character(attr(residuals, "assessment_residuals")$model))))
  expect_true(all(attr(selection, "term_states")$state[as.character(
    attr(selection, "term_states")$model) == "failed"] == "unavailable"))
  expect_true(all(c("additive_a", "additive_b", "failed", "constant_reference") %in%
    attr(performance, "comparison_scores")$model))
  expect_true(all(is.finite(effects$data$estimate)))
  expect_true("constant_reference" %in% unique(as.character(
    attr(residuals, "assessment_residuals")$model)))
  for (p in list(performance, effects, selection, residuals)) {
    expect_warning(ggplot2::ggplot_gtable(ggplot2::ggplot_build(p)), NA)
  }
})
