# Layer lookup by geom, so tests do not depend on the order of layers.
plot_layer <- function(p, geom) {
  which(vapply(p$layers, function(l) inherits(l$geom, geom), logical(1)))[1L]
}
plot_values <- function(p, geom) ggplot2::layer_data(p, plot_layer(p, geom))
top_axis <- function(p) p$scales$get_scales("x")$secondary.axis
expect_draws <- function(p) {
  file <- tempfile(fileext = ".pdf")
  grDevices::pdf(file)
  on.exit({ grDevices::dev.off(); unlink(file) }, add = TRUE)
  expect_no_warning(ggplot2::ggplotGrob(p))
}

stub_fit <- function(penalty = "lasso") {
  beta <- matrix(c(0, 1, 0, 2, 0, 0, 3, -1, 0), nrow = 3,
                 dimnames = list(c("a", "b", "c"), NULL))
  structure(list(beta = beta, a0 = c(0.5, 0.25, 0), lambda = c(1, 0.5, 0.1),
    df = c(1L, 1L, 2L), family = "gaussian", penalty = penalty,
    deviance = c(8, 6, 5), nulldev = 10), class = "sparsenal")
}
stub_cv <- function(fit = stub_fit(), method = "exact", name = "Mean-Squared Error") {
  structure(list(lambda = c(1, 0.5, 0.1), cvm = c(2, 1, 1.5), cvsd = c(0.2, 0.3, 0.4),
    cvup = c(2.2, 1.3, 1.9), cvlo = c(1.8, 0.7, 1.1), lambda.min = 0.5, lambda.1se = 1,
    index = c(min = 2L, `1se` = 1L), nzero = c(0L, 1L, 2L), name = name,
    type.measure = if (name == "AUC") "auc" else "mse", method = method,
    eligible = c(TRUE, TRUE, TRUE), sparsenal.fit = fit), class = "cv.sparsenal")
}
sharing_data <- function() {
  set.seed(101)
  d <- data.frame(site = rep(c("A", "B", "C"), each = 18), x1 = rnorm(54, 2), x2 = rnorm(54, -1))
  d$y <- d$x1 + .5 * d$x2 + rnorm(54, sd = .5)
  d
}
sharing_models <- function() {
  build <- function(mode, ...) sharing_model("y", c("x1", "x2"), "site", mode, ...)
  list(Pooled = build("pooled"), Separate = build("separate"), Sparse = build("sparse"),
       Adaptive = build("adaptive", edges = rbind(c("A", "B"), c("B", "C"))))
}
sharing_comparison <- local({
  cached <- NULL
  function() {
    if (is.null(cached)) cached <<- compare_sharing(sharing_models(), sharing_data(),
                                                    rep(1:3, 18), c(.08, .02))
    cached
  }
})

test_that("coefficient paths show each coefficient against each xvar", {
  skip_if_not_installed("ggplot2", "3.5.0")
  fit <- stub_fit()
  expected_x <- list(lambda = log(fit$lambda), norm = colSums(abs(fit$beta)),
                     dev = 1 - fit$deviance / fit$nulldev)
  titles <- c(lambda = "log(lambda)", norm = "Sum of absolute", dev = "Fraction of training")
  for (xvar in names(expected_x)) {
    p <- plot(fit, xvar = xvar)
    expect_s3_class(p, "ggplot")
    expect_draws(p)
    lines <- plot_values(p, "GeomPath")
    expect_equal(nrow(lines), 6L)
    expect_match(p$labels$x, titles[[xvar]], fixed = TRUE)
    for (coefficient in c("a", "b")) {
      rows <- p$data$coefficient == coefficient
      expect_equal(p$data$estimate[rows], unname(fit$beta[coefficient, ]))
      expect_equal(p$data$x[rows], unname(expected_x[[xvar]]))
    }
    # Layer rows stay in path order within each line.
    for (group in unique(lines$group)) {
      coefficient <- sort(unique(p$data$coefficient))[group]
      rows <- p$data$coefficient == coefficient
      expect_equal(lines$y[lines$group == group], p$data$estimate[rows])
      expect_equal(lines$x[lines$group == group], p$data$x[rows])
    }
  }
  # The always-zero coefficient lies on the zero line and has no line of its own.
  expect_false("c" %in% p$data$coefficient)
  expect_equal(plot_values(p, "GeomHline")$yintercept, 0)
})

test_that("coefficient paths join points in path order where x turns back", {
  skip_if_not_installed("ggplot2", "3.5.0")
  fit <- stub_fit()
  # The norm and the deviance both turn back along this path.
  fit$beta <- matrix(c(1, 3, 2, 1, 2, 4), nrow = 2, byrow = FALSE,
                     dimnames = list(c("a", "b"), NULL))
  fit$deviance <- c(8, 5, 6)
  for (xvar in c("norm", "dev")) {
    expected_x <- if (xvar == "norm") colSums(abs(fit$beta)) else 1 - fit$deviance / fit$nulldev
    expect_true(is.unsorted(expected_x))
    p <- plot(fit, xvar = xvar)
    lines <- plot_values(p, "GeomPath")
    for (group in 1:2) {
      coefficient <- c("a", "b")[group]
      expect_equal(lines$x[lines$group == group], unname(expected_x))
      expect_equal(lines$y[lines$group == group], unname(fit$beta[coefficient, ]))
    }
    # The layer itself keeps that order when drawn: geom_line() would sort it.
    expect_false(inherits(p$layers[[plot_layer(p, "GeomPath")]]$geom, "GeomLine"))
    expect_draws(p)
  }
})

test_that("coefficient paths carry their labels, top axis, and approved colors", {
  skip_if_not_installed("ggplot2", "3.5.0")
  fit <- stub_fit("groupmcp")
  p <- plot(fit)
  expect_identical(p$labels$title, "Coefficient paths: Group MCP, gaussian family")
  expect_identical(p$labels$caption, "One line per coefficient; intercept excluded.")
  expect_identical(p$labels$y, "Coefficient value (model scale)")
  axis <- top_axis(p)
  expect_equal(axis$breaks, sort(log(fit$lambda)))
  expect_identical(axis$labels, c("2", "1", "1"))
  expect_identical(axis$name, "Active coefficients")
  expect_true(all(plot_values(p, "GeomPath")$colour %in% sparsenal:::.sn_coefficient_colors))
  expect_length(unique(plot_values(p, "GeomPath")$colour), 2L)
  expect_identical(top_axis(plot(stub_fit("groupfused")))$name, "Active contrasts (rows of D beta)")
  expect_identical(plot(stub_fit("twin.b"))$labels$title, "Coefficient paths: TWIN, gaussian family")
  # penalty = "group" is stored as "sgl" with alpha = 0.
  group <- stub_fit("sgl"); group$alpha <- 0
  expect_identical(plot(group)$labels$title, "Coefficient paths: Group lasso, gaussian family")
  expect_identical(plot(stub_cv(group))$labels$title, "K-fold cross-validation: Group lasso, gaussian family")
  group$alpha <- 0.5
  expect_identical(plot(group)$labels$title, "Coefficient paths: Sparse-group lasso, gaussian family")
  # The theme is the shared one: the legend position and the hairline grid.
  expect_identical(p$theme$legend.position, "top")
})

test_that("coefficient labels mark the smallest tuning value on either side", {
  skip_if_not_installed("ggplot2", "3.5.0")
  fit <- stub_fit()
  p <- plot(fit, label = TRUE)
  expect_draws(p)
  text <- plot_values(p, "GeomText")
  expect_setequal(text$label, c("a", "b"))
  expect_equal(unique(text$x), log(0.1))
  expect_equal(text$y[match(c("a", "b"), text$label)], c(3, -1))
  expect_gt(text$hjust[1L], 1)
  right <- plot_values(plot(fit, xvar = "norm", label = TRUE), "GeomText")
  expect_equal(unique(right$x), 4)
  expect_lt(right$hjust[1L], 0)
  # Labels are text, not series marks, so they keep the text color.
  expect_identical(unique(text$colour), "grey30")
  unnamed <- fit
  rownames(unnamed$beta) <- NULL
  expect_setequal(plot_values(plot(unnamed, label = TRUE), "GeomText")$label, c("1", "2"))
})

test_that("coefficient paths accept overrides and reject base graphics arguments", {
  skip_if_not_installed("ggplot2", "3.5.0")
  fit <- stub_fit()
  p <- plot(fit, main = "T", sub = "S", xlab = "X", ylab = "Y", xlim = c(-2, 0), ylim = c(-3, 3))
  expect_identical(c(p$labels$title, p$labels$caption, p$labels$x, p$labels$y), c("T", "S", "X", "Y"))
  expect_equal(p$coordinates$limits$x, c(-2, 0))
  expect_equal(p$coordinates$limits$y, c(-3, 3))
  # Limits zoom: no data are dropped.
  expect_equal(nrow(plot_values(p, "GeomPath")), 6L)
  expect_null(plot(fit, main = NULL)$labels$title)
  expect_error(plot(fit, col = "red"), "Unused arguments: col")
  expect_error(plot(fit, xlim = c(1, -1)), "xlim must be")
  expect_error(plot(fit, xvar = "other"), "arg")
})

test_that("coefficient paths cover the degenerate paths", {
  skip_if_not_installed("ggplot2", "3.5.0")
  fit <- stub_fit()
  no_deviance <- fit
  no_deviance$deviance <- NULL
  expect_message(p <- plot(no_deviance, xvar = "dev"), "deviance not available")
  expect_equal(unique(p$data$x), log(fit$lambda))
  zero <- fit
  zero$beta[] <- 0
  p <- plot(zero)
  expect_draws(p)
  expect_identical(nrow(p$data), 0L)
  one <- fit
  one$beta <- fit$beta[, 3L, drop = FALSE]
  one$lambda <- 0.1; one$df <- 2L; one$deviance <- 5
  p <- plot(one)
  expect_draws(p)
  expect_equal(plot_values(p, "GeomPoint")$y[1:2], c(3, -1))
})

test_that("coefficient paths work on a real fit", {
  skip_if_not_installed("ggplot2", "3.5.0")
  set.seed(1)
  x <- matrix(rnorm(500), 50, 10)
  y <- x[, 1] - x[, 2] + rnorm(50)
  fit <- sparsenal(x, y, penalty = "lasso", nlambda = 12)
  for (xvar in c("lambda", "norm", "dev")) {
    p <- plot(fit, xvar = xvar, label = TRUE)
    expect_draws(p)
    expect_equal(nrow(p$data), sum(rowSums(as.matrix(fit$beta) != 0) > 0) * length(fit$lambda))
  }
})

test_that("the CV plot shows the stored measures, bars, selections, and counts", {
  skip_if_not_installed("ggplot2", "3.5.0")
  cv <- stub_cv()
  for (s in c(1, -1)) {
    p <- plot(cv, sign.lambda = s)
    expect_s3_class(p, "ggplot")
    expect_draws(p)
    dots <- plot_values(p, "GeomPoint")
    expect_equal(dots$x, s * log(cv$lambda))
    expect_equal(dots$y, cv$cvm)
    bars <- plot_values(p, "GeomLinerange")
    expect_equal(bars$ymin, cv$cvlo)
    expect_equal(bars$ymax, cv$cvup)
    v <- plot_values(p, "GeomVline")
    expect_equal(v$xintercept, s * log(c(cv$lambda.min, cv$lambda.1se)))
    expect_identical(as.character(v$linetype), c("solid", "dashed"))
    axis <- top_axis(p)
    ord <- order(s * log(cv$lambda))
    expect_equal(axis$breaks, (s * log(cv$lambda))[ord])
    expect_identical(axis$labels, as.character(cv$nzero)[ord])
  }
  expect_match(plot(cv, sign.lambda = -1)$labels$x, "smaller = stronger", fixed = TRUE)
  p <- plot(cv)
  expect_identical(p$labels$title, "K-fold cross-validation: Lasso, gaussian family")
  expect_match(p$labels$caption, "Bars: mean +/- 1 SE (across folds)", fixed = TRUE)
  expect_identical(p$labels$y, "Mean-Squared Error (lower is better)")
  expect_identical(p$scales$get_scales("linetype")$breaks, sparsenal:::.cv_selection_labels(cv))
  expect_match(p$scales$get_scales("linetype")$breaks[1L], "lambda.min", fixed = TRUE)
  expect_identical(plot_values(p, "GeomPoint")$colour[1L], "#0B5394")
  expect_identical(plot_values(plot(stub_cv(stub_fit("mcp"))), "GeomPoint")$colour[1L], "#B3261E")
  expect_identical(top_axis(p)$name, "Active coefficients")
})

test_that("the CV plot omits missing entries and marks a coincident selection", {
  skip_if_not_installed("ggplot2", "3.5.0")
  cv <- stub_cv()
  cv$cvm[1] <- cv$cvlo[1] <- cv$cvup[1] <- NA_real_
  cv$lambda.1se <- cv$lambda.min
  cv$index["1se"] <- cv$index["min"]
  before <- serialize(cv, NULL)
  p <- plot(cv)
  expect_draws(p)
  expect_identical(serialize(cv, NULL), before)
  expect_equal(nrow(p$data), 3L)
  expect_equal(plot_values(p, "GeomPoint")$y, cv$cvm[2:3])
  expect_equal(plot_values(p, "GeomLinerange")$ymax, cv$cvup[2:3])
  v <- plot_values(p, "GeomVline")
  expect_equal(nrow(v), 1L)
  expect_identical(as.character(v$linetype), "dotted")
  expect_match(p$scales$get_scales("linetype")$breaks, "same selected fit", fixed = TRUE)
  empty <- stub_cv()
  empty$cvm[] <- empty$cvlo[] <- empty$cvup[] <- NA_real_
  expect_error(plot(empty), "No finite validation measures")
})

test_that("the CV plot accepts overrides and validates arguments", {
  skip_if_not_installed("ggplot2", "3.5.0")
  cv <- stub_cv()
  p <- plot(cv, xlab = "X", ylab = "Y", main = "T", sub = "S", ylim = c(0, 4))
  expect_identical(c(p$labels$title, p$labels$caption, p$labels$x, p$labels$y), c("T", "S", "X", "Y"))
  expect_equal(p$coordinates$limits$y, c(0, 4))
  expect_error(plot(cv, sign.lambda = 0), "sign.lambda")
  expect_error(plot(cv, pch = 3), "Unused arguments: pch")
  alo <- stub_cv(method = "alo", name = "AUC")
  alo$cvsd[] <- 0
  alo$cvlo <- alo$cvup <- alo$cvm
  p <- plot(alo)
  expect_draws(p)
  expect_match(p$labels$title, "Approximate leave-one-out", fixed = TRUE)
  expect_match(p$labels$caption, "zero SE by convention", fixed = TRUE)
  expect_identical(p$labels$y, "AUC (higher is better)")
})

test_that("the sharing coefficient plot shows each model's selected slopes", {
  skip_if_not_installed("ggplot2", "3.5.0")
  r <- sharing_comparison()
  p <- plot(r, term = "x1")
  expect_s3_class(p, "ggplot")
  expect_draws(p)
  dots <- plot_values(p, "GeomPoint")
  expect_equal(nrow(dots), 12L)
  styles <- sparsenal:::.sn_methods
  expected <- c(Pooled = "pooled_least_squares", Separate = "separate_least_squares",
                Sparse = "lasso", Adaptive = "sparse_fused_lasso")
  offsets <- stats::setNames(seq(-.2, .2, length.out = 4L), names(expected))
  for (id in names(expected)) {
    rows <- p$data$candidate == id
    estimates <- as.numeric(coef(r, model = id)[paste0(c("A", "B", "C"), "::x1"), 1])
    expect_equal(p$data$estimate[rows], estimates)
    expect_equal(p$data$position[rows], 1:3 + offsets[[id]])
    drawn <- dots[dots$x %in% (1:3 + offsets[[id]]), ]
    expect_equal(drawn$y, estimates)
    expect_identical(unique(drawn$colour), styles[expected[[id]], "color"])
    expect_identical(unique(drawn$shape), styles[expected[[id]], "shape"])
  }
  expect_identical(p$labels$title, "Predictor x1")
  expect_identical(p$labels$x, "Population")
  expect_match(p$labels$y, "Slope", fixed = TRUE)
  expect_identical(p$scales$get_scales("colour")$breaks, names(expected))
  expect_identical(p$scales$get_scales("x")$labels, c("A", "B", "C"))
  expect_equal(plot_values(p, "GeomHline")$yintercept, 0)
  chosen <- plot(r, term = "x1", models = c("Sparse", "Pooled"), xlab = "X", ylab = "Y",
                 main = "T", sub = "S", ylim = c(-1, 3))
  expect_identical(c(chosen$labels$title, chosen$labels$caption, chosen$labels$x, chosen$labels$y),
                   c("T", "S", "X", "Y"))
  expect_equal(chosen$coordinates$limits$y, c(-1, 3))
  expect_setequal(chosen$data$candidate, c("Sparse", "Pooled"))
  expect_error(plot(r), "term must name")
  expect_error(plot(r, term = "x1", models = "None"), "models must name")
  expect_error(plot(r, term = "x1", col = 2), "Unused arguments: col")
})

test_that("the sharing CV plot shows paths and unpenalized baselines", {
  skip_if_not_installed("ggplot2", "3.5.0")
  r <- sharing_comparison()
  p <- plot(r, type = "cv")
  expect_s3_class(p, "ggplot")
  expect_draws(p)
  expect_equal(nrow(p$data), nrow(r$scores))
  flat <- plot_values(p, "GeomHline")
  baselines <- r$scores[r$scores$candidate %in% c("Pooled", "Separate"), ]
  expect_equal(sort(flat$yintercept), sort(baselines$cv_mse))
  expect_setequal(flat$colour, c("#595959", "#949494"))
  dots <- plot_values(p, "GeomPoint")
  paths <- r$scores[r$scores$candidate %in% c("Sparse", "Adaptive"), ]
  expect_equal(sort(dots$y), sort(paths$cv_mse))
  expect_equal(sort(10^dots$x), sort(paths$lambda))
  expect_setequal(dots$colour, c("#0B5394", "#C657CD"))
  expect_setequal(plot_values(p, "GeomLine")$linetype, c("solid", "1343"))
  expect_equal(p$coordinates$limits$y, range(r$scores$cv_mse[r$scores$eligible]))
  # One legend names every model, with penalized and baseline models together.
  grob <- ggplot2::ggplotGrob(p)
  box <- grob$grobs[[which(grob$layout$name == "guide-box-top")]]
  expect_equal(sum(box$layout$name == "guides"), 1L)
  for (aesthetic in c("colour", "linetype", "shape"))
    expect_identical(p$scales$get_scales(aesthetic)$limits, r$selected$candidate)
  expect_identical(p$labels$x, "Regularization strength (log scale)")
  expect_identical(p$labels$y, "Cross-validation mean squared error")
  expect_null(p$labels$title)
  # A finite score that is not eligible does not set the range.
  excluded <- r
  high <- which(excluded$scores$candidate == "Sparse")[1L]
  excluded$scores$cv_mse[high] <- 99
  excluded$scores$eligible[high] <- FALSE
  expect_equal(plot(excluded, type = "cv")$coordinates$limits$y,
               range(excluded$scores$cv_mse[excluded$scores$eligible]))
  expect_lt(plot(excluded, type = "cv")$coordinates$limits$y[2L], 99)
  zoom <- plot(r, type = "cv", xlim = c(.01, .1), ylim = c(0, 1), main = "T")
  expect_equal(zoom$coordinates$limits$x, c(-2, -1))
  expect_equal(zoom$coordinates$limits$y, c(0, 1))
  expect_identical(zoom$labels$title, "T")
  expect_error(plot(r, type = "cv", xlim = c(0, 1)), "positive")
  expect_error(plot(r, type = "cv", models = c("Pooled", "Separate")), "at least one penalized")
  only <- plot(r, type = "cv", models = c("Sparse", "Pooled"))
  expect_draws(only)
  expect_setequal(only$data$candidate, c("Sparse", "Pooled"))
})

test_that("the sharing CV plot leaves a gap at an excluded point", {
  skip_if_not_installed("ggplot2", "3.5.0")
  r <- compare_sharing(sharing_models()["Sparse"], sharing_data(), rep(1:3, 18), c(.08, .04, .02))
  worst <- which(r$scores$lambda == .04)
  r$scores$cv_mse[worst] <- Inf
  r$scores$eligible[worst] <- FALSE
  p <- plot(r, type = "cv")
  expect_draws(p)
  expect_equal(nrow(p$data), 3L)
  expect_equal(nrow(plot_values(p, "GeomPoint")), 3L)
  lines <- plot_values(p, "GeomLine")
  expect_equal(sum(is.na(lines$y)), 1L)
  expect_true(is.na(lines$y[order(lines$x)][2L]))
})

test_that("the sharing fit plot shows slopes in the color of its model", {
  skip_if_not_installed("ggplot2", "3.5.0")
  d <- sharing_data(); models <- sharing_models()
  f <- fit_sharing(models$Sparse, d, c(.08, .02))
  expect_error(plot(f, term = "x1"), "Select one")
  expect_error(plot(f, s = .02), "term must name")
  p <- plot(f, term = "x1", s = .02)
  expect_s3_class(p, "ggplot")
  expect_draws(p)
  expected <- as.numeric(coef(f, s = .02)[paste0(c("A", "B", "C"), "::x1"), 1])
  dots <- plot_values(p, "GeomPoint")
  expect_equal(dots$y, expected)
  expect_equal(dots$x, 1:3)
  expect_equal(p$data$estimate, expected)
  expect_identical(p$data$population, c("A", "B", "C"))
  expect_identical(dots$colour[1L], "#0B5394")
  expect_identical(p$scales$get_scales("x")$labels, c("A", "B", "C"))
  expect_identical(p$labels$title, "Predictor x1")
  named <- plot(f, term = "x1", s = .02, xlab = "X", ylab = "Y", main = "T", sub = "S", ylim = c(-1, 3))
  expect_identical(c(named$labels$title, named$labels$caption, named$labels$x, named$labels$y),
                   c("T", "S", "X", "Y"))
  expect_equal(named$coordinates$limits$y, c(-1, 3))
  expect_error(plot(f, term = "x1", s = .02, pch = 2), "Unused arguments: pch")
  adaptive <- fit_sharing(models$Adaptive, d, c(.08, .02))
  expect_identical(plot_values(plot(adaptive, term = "x2", s = .02), "GeomPoint")$colour[1L], "#C657CD")
  pooled <- fit_sharing(models$Pooled, d)
  expect_identical(plot_values(plot(pooled, term = "x2"), "GeomPoint")$colour[1L], "#595959")
  failed <- f
  failed$fit$certified[] <- FALSE
  if (identical(sparsenal:::.sharing_selection(failed, s = .02)$fit$certified[2L], FALSE))
    expect_warning(plot(failed, term = "x1", s = .02), "failed numerical checks")
})

test_that("the ggplot2 version is checked on a loaded namespace", {
  skip_if_not_installed("ggplot2")
  fit <- stub_fit(); cv <- stub_cv()
  # Loaded here, which requireNamespace(versionCheck =) does not check.
  expect_true(isNamespaceLoaded("ggplot2") || requireNamespace("ggplot2", quietly = TRUE))
  testthat::local_mocked_bindings(.plot_ggplot2_version = function() package_version("3.4.4"),
                                  .package = "sparsenal")
  expect_false(sparsenal:::.plot_has_ggplot2())
  expect_error(plot(fit), "version 3.5.0 or later")
  expect_error(plot(cv), "version 3.5.0 or later")
  testthat::local_mocked_bindings(.plot_ggplot2_version = function() package_version("3.5.0"),
                                  .package = "sparsenal")
  expect_true(sparsenal:::.plot_has_ggplot2())
})

test_that("top axis counts that would overlap are dropped", {
  skip_if_not_installed("ggplot2", "3.5.0")
  checks_overlap <- function(grob) {
    if (inherits(grob, "text")) return(isTRUE(grob$check.overlap))
    children <- c(if (inherits(grob, "gtable")) grob$grobs, grob$children)
    any(vapply(children, checks_overlap, logical(1)))
  }
  file <- tempfile(fileext = ".pdf")
  grDevices::pdf(file)
  on.exit({ grDevices::dev.off(); unlink(file) }, add = TRUE)
  for (p in list(plot(stub_fit()), plot(stub_cv()))) {
    grob <- ggplot2::ggplotGrob(p)
    expect_true(checks_overlap(grob$grobs[[which(grob$layout$name == "axis-t")]]))
    # The bottom axis is unaffected.
    expect_false(checks_overlap(grob$grobs[[which(grob$layout$name == "axis-b")]]))
  }
})

test_that("every plot method explains a missing ggplot2", {
  fit <- stub_fit(); cv <- stub_cv()
  testthat::local_mocked_bindings(.plot_has_ggplot2 = function() FALSE, .package = "sparsenal")
  expect_error(plot(fit), "plotting sparsenal fits requires the optional ggplot2 package")
  expect_error(plot(cv), "plotting cross-validation results requires the optional ggplot2")
  expect_error(plot(structure(list(), class = "sparsenal_sharing_fit")),
               "plotting sharing fits requires the optional ggplot2")
  expect_error(plot(structure(list(), class = "sparsenal_sharing_comparison")),
               "plotting sharing comparisons requires the optional ggplot2")
  expect_error(plot(structure(list(), class = "sparsenal_additive_fit")),
               "plotting additive fits requires the optional ggplot2")
  expect_error(plot(structure(list(), class = "sparsenal_additive_comparison")),
               "plotting additive fits requires the optional ggplot2")
  expect_error(plot(structure(list(), class = "sparsenal_robust_fit")),
               "plotting robust fits requires the optional ggplot2")
  expect_error(plot(structure(list(), class = "sparsenal_robust_cv")),
               "version 3.5.0 or later")
})

caption_lines <- function(p) {
  text <- c(p$labels$caption, p$labels$subtitle)
  unlist(strsplit(text, "\n", fixed = TRUE))
}
subtitle_lines <- function(p) {
  if (is.character(p$labels$subtitle)) strsplit(p$labels$subtitle, "\n", fixed = TRUE)[[1L]] else character()
}
expect_shared_theme <- function(p) {
  expect_identical(p$theme$legend.position, "top")
  expect_identical(p$theme$plot.title$face, "plain")
  expect_true(all(nchar(caption_lines(p)) <= 100L), info = paste(caption_lines(p), collapse = " | "))
  expect_true(all(nchar(subtitle_lines(p)) <= 85L))
  expect_draws(p)
}
# One signal x and one noise predictor z, which every penalty here excludes.
additive_data <- function() {
  set.seed(205)
  d <- data.frame(x = seq(-2, 2, length.out = 200), z = rnorm(200))
  d$y <- sin(d$x) + rnorm(200, sd = .2)
  d
}
method_additive <- local({
  cache <- list()
  function(penalty = "lasso", inference = TRUE) {
    key <- paste(penalty, inference)
    if (is.null(cache[[key]])) {
      d <- additive_data()
      cache[[key]] <<- fit_additive(y ~ x + z, d, penalty = penalty, inference = inference,
        interior = c(1L, 3L), nfolds = 2L, lambda_fraction = c(.5, .15),
        curvature_fraction = c(.2, 1), linear_candidate = TRUE, maxit = 200L, seed = 5L)
    }
    cache[[key]]
  }
})

test_that("robust plots take the color of the fit's penalty", {
  skip_if_not_installed("ggplot2", "3.5.0")
  set.seed(901)
  x <- matrix(rnorm(90), 30, 3)
  y <- x[, 1] + rnorm(30, sd = .3)
  y[1] <- y[1] + 5
  fit <- fit_robust(x, y, lambda = .3, delta = .7)
  p <- plot(fit)
  points <- plot_values(p, "GeomPoint")
  expect_setequal(points$colour, "#0B5394")
  expect_setequal(points$shape, c(16, 17))
  expect_identical(unique(ggplot2::layer_data(p, 2L)$colour), "#595959")
  expect_identical(p$labels$title, "Residuals and the Huber threshold: Huber lasso")
  expect_shared_theme(p)
  expect_shared_theme(plot(fit, type = "score"))
  omitted <- fit
  omitted$weights[2L] <- 0
  dots <- plot_values(plot(omitted), "GeomPoint")
  expect_setequal(dots$colour, c("#0B5394", "#767676"))
  expect_true(4 %in% dots$shape)
  mcp <- fit_robust(x, y, penalty = "mcp", lambda = .3, delta = .7)
  expect_setequal(plot_values(plot(mcp), "GeomPoint")$colour, "#B3261E")
  cv <- cv_robust(x, y, level = c(.01, .1), nfolds = 3)
  q <- plot(cv)
  expect_identical(plot_values(q, "GeomLine")$colour[1L], "#0B5394")
  expect_identical(plot_values(q, "GeomVline")$colour[1L], "#595959")
  expect_identical(q$labels$title, "Cross-validation: Huber lasso")
  expect_shared_theme(q)
})

test_that("additive fit plots take the color of the fit's penalty in every view", {
  skip_on_cran()
  skip_if_not_installed("ggplot2", "3.5.0")
  colors <- c(lasso = "#0B5394", mcp = "#B3261E", twin.b = "#18987F")
  titles <- c(lasso = "Group lasso", mcp = "Group MCP", twin.b = "Group TWIN")
  for (penalty in names(colors)) {
    fit <- method_additive(penalty)
    color <- colors[[penalty]]
    tints <- vapply(c(.14, .36), function(a) sparsenal:::.sn_tint(color, a), character(1))
    for (target in c("prediction", "inference")) {
      p <- plot(fit, target = target, n = 9L)
      lines <- plot_values(p, "GeomLine")
      # Selected terms take the method color and excluded terms are gray.
      terms <- sort(unique(p$data$term))
      state <- p$data$state[match(terms, p$data$term)]
      expect_true("absent" %in% state && any(state != "absent"), info = "needs both kinds")
      for (i in seq_along(terms))
        expect_identical(unique(lines$colour[lines$group == i]),
                         if (state[i] == "absent") "#767676" else color)
      expect_match(p$labels$title, titles[[penalty]], fixed = TRUE)
      expect_shared_theme(p)
    }
    both <- plot(fit, target = "inference", interval = "both", n = 9L)
    ribbons <- which(vapply(both$layers, function(l) inherits(l$geom, "GeomRibbon"), logical(1)))
    expect_identical(ggplot2::layer_data(both, ribbons[1L])$fill[1L], tints[1L])
    expect_identical(ggplot2::layer_data(both, ribbons[2L])$fill[1L], tints[2L])
    expect_shared_theme(both)
    selection <- plot(fit, type = "selection")
    dots <- plot_values(selection, "GeomPoint")
    states <- attr(selection, "selection_summary")$state
    expect_equal(sort(dots$colour), sort(ifelse(states %in% c("linear", "nonlinear"), color, "#767676")))
    expect_true(any(states == "absent"), info = "needs an absent term")
    expect_shared_theme(selection)
    capacity <- plot(fit, type = "capacity")
    chosen <- ggplot2::layer_data(capacity, max(which(vapply(capacity$layers,
      function(l) inherits(l$geom, "GeomPoint"), logical(1)))))
    expect_identical(chosen$colour, color)
    expect_identical(chosen$fill, tints[2L])
    expect_false(grepl("[Oo]range|[Bb]lue", capacity$labels$caption))
    expect_shared_theme(capacity)
  }
  effects <- plot(method_additive(), n = 9L)
  expect_false(grepl("[Oo]range", effects$labels$subtitle))
  expect_match(effects$labels$caption, "Rugs mark selection rows", fixed = TRUE)
  rug <- plot_values(effects, "GeomRug")
  expect_identical(unique(rug$colour), "#949494")
})

test_that("a linear additive fit is labeled as the linear method", {
  skip_if_not_installed("ggplot2", "3.5.0")
  d <- additive_data()
  linear <- function(penalty) fit_additive(y ~ x + z, d, penalty = penalty, interior = 0L,
    curvature_fraction = 0, linear_candidate = FALSE, nfolds = 2L,
    lambda_fraction = c(.5, .15), maxit = 300L, seed = 5L, inference = FALSE)
  lasso <- linear("lasso"); mcp <- linear("mcp")
  expect_identical(plot(lasso, type = "selection")$labels$title, "Selected predictor contributions: Linear lasso")
  expect_identical(plot(mcp, type = "selection")$labels$title, "Selected predictor contributions: MCP")
  expect_identical(plot_values(plot(mcp, type = "selection"), "GeomPoint")$colour[1L], "#B3261E")
  # In a comparison it takes the linear method's row, not the group lasso's.
  r <- compare_additive(list(Linear = lasso, Spline = method_additive("lasso", inference = FALSE)), d)
  lines <- plot_values(plot(r, type = "effects"), "GeomLine")
  styles <- sparsenal:::.sn_methods
  expect_setequal(as.character(lines$linetype), c(styles["linear_lasso", "linetype"], styles["group_lasso", "linetype"]))
})

test_that("sharing and comparison plots keep many models of one method apart", {
  skip_if_not_installed("ggplot2", "3.5.0")
  d <- sharing_data()
  edges <- rbind(c("A", "B"), c("B", "C"))
  models <- stats::setNames(lapply(1:6, function(i) sharing_model("y", "x1", "site", edges = edges,
    sparsity = i / 3)), paste0("A", 1:6))
  r <- compare_sharing(models, d, rep(1:3, 18), c(.08, .02))
  dots <- plot_values(plot(r, term = "x1"), "GeomPoint")
  styles <- unique(dots[, c("group", "colour", "shape")])
  expect_equal(nrow(styles), 6L)
  expect_length(unique(styles$colour), 1L)
  expect_length(unique(styles$shape), 6L)
  lines <- plot_values(plot(r, type = "cv"), "GeomLine")
  expect_length(unique(as.character(lines$linetype)), 6L)
  fit <- method_additive("lasso")
  many <- compare_additive(stats::setNames(rep(list(fit), 7L), paste0("L", 1:7)), additive_data())
  lines <- plot_values(plot(many, type = "effects"), "GeomLine")
  expect_length(unique(as.character(lines$linetype)), 7L)
  expect_setequal(lines$colour, "#0B5394")
})

test_that("additive comparison views keep each method's color", {
  skip_if_not_installed("ggplot2", "3.5.0")
  d <- additive_data()
  fits <- list(first = method_additive("lasso"), second = method_additive("lasso"),
               third = method_additive("mcp"),
               failed = simpleError("did not converge"))
  r <- compare_additive(fits, d, reference_predictions = list(reference = rep(mean(d$y), nrow(d))))
  performance <- plot(r)
  dots <- plot_values(performance, "GeomPoint")
  expect_setequal(dots$colour, c("#0B5394", "#B3261E", "#767676"))
  expect_shared_theme(performance)
  effects <- plot(r, type = "effects")
  lines <- plot_values(effects, "GeomLine")
  expect_setequal(lines$colour, c("#0B5394", "#B3261E"))
  # Two fits of one method share its color and differ by linetype.
  styles <- sparsenal:::.sn_methods
  expect_setequal(as.character(lines$linetype),
    c(styles["group_lasso", "linetype"], styles["lasso", "linetype"], styles["group_mcp", "linetype"]))
  expect_shared_theme(effects)
  residuals <- plot(r, type = "residuals")
  expect_setequal(plot_values(residuals, "GeomPoint")$colour, c("#0B5394", "#B3261E", "#767676"))
  expect_shared_theme(residuals)
  selection <- plot(r, type = "selection")
  expect_true(inherits(selection$layers[[1L]]$geom, "GeomPoint"))
  expect_false(any(vapply(selection$layers, function(l) inherits(l$geom, "GeomTile"), logical(1))))
  dots <- plot_values(selection, "GeomPoint")
  states <- attr(selection, "term_states")
  expect_equal(nrow(dots), nrow(states))
  shapes <- c(Absent = 1, Linear = 16, Nonlinear = 17, Unavailable = 4)
  expect_equal(sort(dots$shape), sort(unname(shapes[as.character(states$state_label)])))
  picked <- states$state %in% c("linear", "nonlinear")
  expect_true(all(states$dot_color[!picked] == "#767676"))
  expect_true(all(states$dot_color[picked & states$model == "third"] == "#B3261E"))
  expect_true(all(states$dot_color[picked & states$model == "first"] == "#0B5394"))
  expect_true("Unavailable" %in% states$state_label[states$model == "failed"])
  # The legend has a key for every state, including states no term has.
  keys <- ggplot2::get_guide_data(selection, "shape")
  expect_setequal(keys$.label, names(shapes))
  expect_shared_theme(selection)
})
