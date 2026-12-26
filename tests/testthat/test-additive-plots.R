additive_plot_data <- function() {
  i <- seq_len(80L)
  dat <- data.frame(
    x = seq(-2, 2, length.out = length(i)),
    z = 10 + 20 * ((i * 37L) %% length(i)) / (length(i) - 1L)
  )
  dat$y <- 2 + 0.9 * dat$x - 0.07 * dat$z + 0.01 * sin(i * sqrt(2))
  dat
}

additive_plot_fit <- local({
  cache <- new.env(parent = emptyenv())
  function(inference = TRUE) {
    key <- as.character(inference)
    if (is.null(cache[[key]])) {
      cache[[key]] <- fit_additive(
        y ~ x + z, additive_plot_data(), inference = inference,
        interior = c(1L, 3L), nfolds = 2L,
        lambda_fraction = c(0.5, 0.15),
        curvature_fraction = c(0.2, 1), linear_candidate = TRUE,
        maxit = 200L, seed = 5L
      )
    }
    cache[[key]]
  }
})

test_that("prediction effects follow the public selection-fit prediction API", {
  fit <- additive_plot_fit(inference = FALSE)
  expect_null(fit$refit)
  grids <- list(x = c(-1.5, -0.25, 1.25), z = c(11, 18, 27))
  effects <- additive_effects(fit, values = grids, target = "prediction")
  expect_true(all(is.na(effects$lower) & is.na(effects$upper)))
  expect_true(all(!effects$outside_training_range))

  for (term in fit$predictors) {
    nd <- as.data.frame(fit$selection_x[rep(1L, length(grids[[term]])), , drop = FALSE])
    nd[[term]] <- grids[[term]]
    expected <- predict(fit, newdata = nd, type = "terms", target = "prediction")[, term]
    actual <- effects$estimate[effects$term == term]
    expect_equal(actual, as.numeric(expected), tolerance = 1e-12)
  }
})

test_that("simultaneous effect bands retain the full active-term family", {
  fit <- additive_plot_fit(inference = TRUE)
  expect_false(is.null(fit$refit))
  expect_length(fit$refit$term_groups, 2L)
  values <- list(x = seq(-1.5, 1.5, length.out = 9L),
    z = seq(12, 28, length.out = 7L))
  full <- additive_effects(fit, target = "inference", interval = "simultaneous",
    values = values)
  subset <- additive_effects(fit, terms = "x", target = "inference",
    interval = "simultaneous", values = values["x"], n = length(values$z))

  expect_equal(subset$estimate, full$estimate[full$term == "x"], tolerance = 1e-12)
  expect_equal(subset$lower, full$lower[full$term == "x"], tolerance = 1e-12)
  expect_equal(subset$upper, full$upper[full$term == "x"], tolerance = 1e-12)

  reference <- sparsenal:::.sam_row_components(fit$refit, values, level = fit$level)
  expect_equal(full$lower[full$term == "x"],
    reference$components$x$simultaneous_low, tolerance = 1e-12)
  expect_equal(full$upper[full$term == "x"],
    reference$components$x$simultaneous_high, tolerance = 1e-12)

  pointwise <- additive_effects(fit, terms = "x", target = "inference",
    interval = "pointwise", values = values["x"])
  expect_true(mean(pointwise$upper - pointwise$lower) <
    mean(subset$upper - subset$lower))
})

test_that("linear selected terms still receive full-spline inference curves", {
  skip_if_not_installed("ggplot2", "3.5.0")
  fit <- additive_plot_fit(inference = TRUE)
  expect_true(all(fit$selection$fit$states == "linear"))
  expect_true(all(lengths(fit$refit$term_groups) > 1L))

  curves <- additive_effects(fit, target = "inference", n = 11L)
  expect_true(all(is.finite(curves$lower)))
  expect_true(all(is.finite(curves$upper)))
  p <- plot.sparsenal_additive_fit(fit, target = "inference", n = 11L)
  expect_s3_class(p, "ggplot")
  built <- ggplot2::ggplot_build(p)
  expect_true(any(vapply(built$data, function(layer)
    all(is.finite(layer$y)), logical(1))))
})

test_that("all additive plot views build with predictor-specific x and shared y scales", {
  skip_if_not_installed("ggplot2", "3.5.0")
  fit <- additive_plot_fit(inference = TRUE)
  views <- list(
    effects = plot.sparsenal_additive_fit(fit, target = "inference", n = 9L),
    selection = plot.sparsenal_additive_fit(fit, type = "selection"),
    capacity = plot.sparsenal_additive_fit(fit, type = "capacity")
  )
  builds <- lapply(views, function(p) {
    expect_s3_class(p, "ggplot")
    expect_no_warning(ggplot2::ggplot_build(p))
  })

  effect_build <- builds$effects
  expect_length(effect_build$layout$panel_scales_x, 2L)
  expect_length(effect_build$layout$panel_scales_y, 1L)
  x_ranges <- lapply(effect_build$layout$panel_params, `[[`, "x.range")
  y_ranges <- lapply(effect_build$layout$panel_params, `[[`, "y.range")
  expect_false(isTRUE(all.equal(x_ranges[[1L]], x_ranges[[2L]])))
  expect_equal(y_ranges[[1L]], y_ranges[[2L]])

  for (built in builds) {
    expect_true(length(built$data) > 0L)
    has_y <- vapply(built$data, function(layer) "y" %in% names(layer), logical(1))
    expect_true(any(has_y))
    expect_true(all(vapply(built$data[has_y], function(layer)
      all(is.finite(layer$y)), logical(1))))
  }
})

test_that("one-call interval comparison preserves bounds and the full component family", {
  skip_if_not_installed("ggplot2", "3.5.0")
  fit <- additive_plot_fit(inference = TRUE)
  p <- plot(fit, terms = "x", target = "inference", interval = "both",
    level = 0.9, n = 9L, labels = c(x = "Temperature (C)"), response_label = "Yield (g)")
  expect_no_warning(ggplot2::ggplotGrob(p))
  ribbons <- Filter(function(layer) inherits(layer$geom, "GeomRibbon"), p$layers)
  expect_length(ribbons, 2L)
  simultaneous <- additive_effects(fit, target = "inference", interval = "simultaneous",
    level = 0.9, n = 9L)
  simultaneous <- simultaneous[simultaneous$term == "x", ]
  pointwise <- additive_effects(fit, terms = "x", target = "inference",
    interval = "pointwise", level = 0.9, n = 9L)
  expect_equal(ribbons[[1L]]$data[c("x", "estimate", "lower", "upper")],
    simultaneous[c("x", "estimate", "lower", "upper")])
  expect_equal(ribbons[[2L]]$data[c("x", "estimate", "lower", "upper")],
    pointwise[c("x", "estimate", "lower", "upper")])
  expect_true(all(ribbons[[1L]]$data$lower <= ribbons[[2L]]$data$lower))
  expect_true(all(ribbons[[1L]]$data$upper >= ribbons[[2L]]$data$upper))
  expect_identical(p$labels$x, "Temperature (C)")
  expect_identical(p$scales$get_scales("fill")$name, "90% intervals")
  expect_match(p$scales$get_scales("fill")$breaks[1L], "all selected components")

  both <- plot(fit, target = "inference", interval = "both", n = 9L)
  expect_no_warning(ggplot2::ggplotGrob(both))
  expect_length(unique(both$data$term), 2L)
  expect_error(plot(fit, target = "prediction", interval = "both"), "only for target")
  expect_error(plot(additive_plot_fit(FALSE), target = "inference", interval = "both"),
    "require the independent-row refit")
})

test_that("custom effect limits evaluate exact grids, keep simultaneous coverage, and trim rugs", {
  skip_if_not_installed("ggplot2", "3.5.0")
  fit <- additive_plot_fit(inference = TRUE)
  limits <- c(-0.65, 0.8)
  grid <- seq(limits[1], limits[2], length.out = 13L)
  p <- plot.sparsenal_additive_fit(fit, terms = "x", target = "inference",
    interval = "both", xlim = limits, n = length(grid))
  expect_no_warning(ggplot2::ggplotGrob(p))
  expect_equal(range(p$data$x), limits)
  expect_equal(sort(unique(p$data$x)), grid)
  built <- ggplot2::ggplot_build(p)
  expect_equal(built$layout$panel_params[[1L]]$x.range, limits)

  rug <- p$layers[[2L]]$data
  expected_rug <- fit$inference_x[, "x"]
  expected_rug <- expected_rug[expected_rug >= limits[1] & expected_rug <= limits[2]]
  expect_equal(sort(rug$x), sort(expected_rug))
  expect_match(p$labels$caption, "independent inference rows")

  expected <- additive_effects(fit, terms = "x", target = "inference",
    interval = "simultaneous", values = list(x = grid), n = length(grid))
  expect_equal(p$data[c("x", "estimate", "lower", "upper")],
    expected[c("x", "estimate", "lower", "upper")])
  family_values <- list(x = grid,
    z = seq(min(fit$selection_x[, "z"]), max(fit$selection_x[, "z"]),
      length.out = length(grid)))
  family <- sparsenal:::.sam_row_components(fit$refit, family_values,
    level = fit$level)$components$x
  expect_equal(p$data$lower, family$simultaneous_low, tolerance = 1e-12)
  expect_equal(p$data$upper, family$simultaneous_high, tolerance = 1e-12)
  ribbons <- Filter(function(layer) inherits(layer$geom, "GeomRibbon"), p$layers)
  expect_length(ribbons, 2L)
  expect_equal(ribbons[[1L]]$data$x, grid)
  expect_equal(ribbons[[2L]]$data$x, grid)
})

test_that("named custom limits can leave displayed terms on their default grids", {
  skip_if_not_installed("ggplot2", "3.5.0")
  fit <- additive_plot_fit(inference = FALSE)
  p <- plot.sparsenal_additive_fit(fit, xlim = list(x = c(-.5, .75)), n = 9L)
  expect_equal(range(p$data$x[p$data$term == "x"]), c(-.5, .75))
  expect_equal(length(unique(p$data$x[p$data$term == "x"])), 9L)
  expect_equal(range(p$data$x[p$data$term == "z"]), range(fit$selection_x[, "z"]))
  expect_equal(length(unique(p$data$x[p$data$term == "z"])), 9L)
  rug <- p$layers[[2L]]$data
  for (term in unique(rug$term)) {
    displayed <- p$data$x[p$data$term == term]
    marks <- rug$x[rug$term == term]
    expect_true(all(marks >= min(displayed)))
    expect_true(all(marks <= max(displayed)))
  }
  expect_match(p$labels$caption, "Rugs mark selection rows")
})

test_that("custom effect limits reject conflicts and malformed ranges", {
  skip_if_not_installed("ggplot2", "3.5.0")
  fit <- additive_plot_fit(inference = FALSE)
  expect_error(plot.sparsenal_additive_fit(fit, terms = "x", xlim = c(-1, 1),
    values = list(x = seq(-1, 1, length.out = 5L))), "cannot be combined with values")
  expect_error(plot.sparsenal_additive_fit(fit, terms = "x", xlim = c(1, -1)),
    "strictly increasing")
  expect_error(plot.sparsenal_additive_fit(fit, terms = "x", xlim = c(0, Inf)),
    "strictly increasing")
  expect_error(plot.sparsenal_additive_fit(fit, terms = "x", xlim = c(0, 1, 2)),
    "length two")
  expect_error(plot.sparsenal_additive_fit(fit, xlim = list(unknown = c(0, 1))),
    "named list of ranges")
  expect_error(plot.sparsenal_additive_fit(fit, xlim = list(x = c(0, 1), z = c(2, 2))),
    "each xlim list entry")
  expect_error(plot.sparsenal_additive_fit(fit, terms = "x", xlim = c(0, 1), n = 1),
    "n must be an integer")
  expect_error(plot.sparsenal_additive_fit(fit, type = "selection", xlim = c(0, 1)),
    "only for type = 'effects'")
})

test_that("an evaluation range without observed rug values still plots", {
  skip_if_not_installed("ggplot2", "3.5.0")
  fit <- additive_plot_fit(inference = TRUE)
  p <- plot(fit, terms = "x", target = "inference", interval = "both",
    xlim = c(3, 4))
  expect_equal(nrow(p$layers[[2L]]$data), 0L)
  expect_no_warning(ggplot2::ggplot_build(p))
  expect_true(all(p$data$outside_training_range))
})

test_that("interval comparison does not invent bands for excluded components", {
  skip_if_not_installed("ggplot2", "3.5.0")
  fit <- fit_additive(y ~ x + z, additive_plot_data(), interior = 1L,
    nfolds = 2L, lambda_fraction = 1, curvature_fraction = 0,
    linear_candidate = FALSE, seed = 5L)
  expect_true(all(fit$selection$fit$states == "absent"))
  p <- plot(fit, target = "inference", interval = "both", n = 9L)
  expect_no_warning(ggplot2::ggplotGrob(p))
  expect_false(any(vapply(p$layers, function(layer) inherits(layer$geom, "GeomRibbon"), logical(1))))
  expect_match(p$labels$subtitle, "excluded; no intervals")
})
