utils::globalVariables(".data")

#' Extract fitted additive component curves
#'
#' Curves are evaluated over each predictor's selection-sample range. This
#' avoids presenting extrapolated spline tails as observed support. For
#' `target = "prediction"`, the estimates are term contributions from the
#' regularized selection fit, without uncertainty bands. For `target = "inference"`,
#' intervals describe the fixed finite-basis projection under the model's
#' stated inference assumptions. Simultaneous component bands use the package's
#' Bonferroni family over every active term, including terms omitted from
#' `terms`.
#'
#' @param object A `sparsenal_additive_fit` object.
#' @param terms Optional character vector of predictor names.
#' @param values Optional named list of predictor grids. Unspecified terms use
#'   an equally spaced grid over their selection-sample range.
#' @param target `"prediction"` for fitted contributions, or `"inference"`
#'   for inference-refit contributions and intervals.
#' @param interval For inference curves, `"simultaneous"`, `"pointwise"`, or
#'   `"none"`. The default is simultaneous for inference and none for
#'   prediction. Simultaneous bands preserve the package's full active-term
#'   component family when `terms` selects only a subset.
#' @param level Confidence level for inference intervals.
#' @param n Number of grid points per term when `values` is not supplied.
#'
#' @return A data frame with one row per term and grid value. Attributes record
#'   curve centering, support, and inference scope.
#' @examples
#' set.seed(24)
#' d <- data.frame(x = runif(80), z = rnorm(80))
#' d$y <- sin(2*pi*d$x) + rnorm(80, sd = 0.2)
#' fit <- fit_additive(y ~ x + z, d, interior = c(1, 3),
#'   lambda_fraction = c(1, .2, .05), curvature_fraction = c(0, 1))
#' head(additive_effects(fit, terms = "x", n = 5))
#' @export
additive_effects <- function(object, terms = NULL, values = NULL,
                             target = c("prediction", "inference"),
                             interval = NULL, level = object$level,
                             n = 101L) {
  if (!inherits(object, "sparsenal_additive_fit"))
    stop("object must be a sparsenal_additive_fit", call. = FALSE)
  target <- match.arg(target)
  interval_was_supplied <- !is.null(interval)
  if (is.null(interval)) interval <- if (target == "inference") "simultaneous" else "none"
  interval <- match.arg(interval, c("simultaneous", "pointwise", "none"))
  if (target == "prediction" && interval_was_supplied && interval != "none")
    stop("intervals are available only for target = 'inference'", call. = FALSE)
  if (length(level) != 1L || !is.numeric(level) || is.complex(level) || !is.null(dim(level)) || !is.finite(level) ||
      level <= 0 || level >= 1) stop("level must be in (0, 1)", call. = FALSE)
  if (length(n) != 1L || !is.numeric(n) || is.complex(n) || !is.null(dim(n)) ||
      !is.finite(n) || n < 2 || n > .Machine$integer.max || n != floor(n))
    stop("n must be an integer of at least 2", call. = FALSE)
  predictors <- object$predictors
  if (is.null(predictors) || !length(predictors)) stop("fit has no predictor names", call. = FALSE)
  if (is.null(terms)) terms <- predictors
  if (!is.character(terms) || !length(terms) || anyNA(terms) || anyDuplicated(terms) ||
      any(!terms %in% predictors)) stop("terms must be distinct predictor names in the fit", call. = FALSE)
  if (!is.null(values) && (!is.list(values) || is.null(names(values)) ||
      anyNA(names(values)) || any(!nzchar(names(values))) || anyDuplicated(names(values)) ||
      any(!names(values) %in% terms)))
    stop("values must be a named list with names among terms", call. = FALSE)
  if (target == "inference" && is.null(object$refit))
    stop("inference curves require the independent-row refit", call. = FALSE)

  refit <- object$refit
  selection <- object$selection
  states <- selection$fit$states
  if (is.null(states)) states <- selection$states
  if (is.null(names(states))) names(states) <- predictors
  active <- names(refit$term_groups)
  if (is.null(active)) active <- predictors[selection$active]
  if (is.null(active)) active <- predictors[states[predictors] != "absent"]
  basis_fun <- get(".additive_basis_predict", mode = "function", inherits = TRUE)
  if (target == "inference" && interval == "simultaneous" && length(active)) {
    all_values <- lapply(active, function(term) {
      if (!is.null(values) && term %in% names(values)) values[[term]] else {
        r <- range(object$selection_x[, term])
        seq(r[1], r[2], length.out = as.integer(n))
      }
    })
    names(all_values) <- active
    simultaneous <- .sam_row_components(refit, all_values, level = level)$components
  } else simultaneous <- list()
  rows <- lapply(terms, function(term) {
    xj <- object$selection_x[, term]
    xr <- range(xj[is.finite(xj)])
    grid <- if (!is.null(values) && term %in% names(values)) values[[term]] else
      seq(xr[1], xr[2], length.out = as.integer(n))
    if (!is.numeric(grid) || is.complex(grid) || !is.null(dim(grid)) || !length(grid) || any(!is.finite(grid)))
      stop("each values entry must be a nonempty finite numeric vector", call. = FALSE)
    state <- unname(states[term])
    if (is.na(state)) state <- "unavailable"
    is_active <- term %in% active
    estimate <- rep(0, length(grid))
    lower <- upper <- rep(NA_real_, length(grid))
    if (is_active && target == "prediction") {
      nd <- as.data.frame(object$selection_x[rep(1L, length(grid)), , drop = FALSE])
      nd[[term]] <- grid
      pred <- predict.sparsenal_additive_fit(object, nd, type = "terms",
        target = "prediction")
      estimate <- as.numeric(pred[, term])
    } else if (is_active) {
      j <- match(term, refit$prepared$predictor_names)
      basis <- basis_fun(refit$prepared$bases[[j]], grid)
      idx <- refit$term_groups[[term]]
      theta <- refit$theta[idx]
      estimate <- drop(basis %*% theta)
      if (target == "inference" && interval != "none") {
        ci <- if (interval == "simultaneous") simultaneous[[term]] else
          .sam_row_component(refit, term, grid, level = level, simultaneous = FALSE)
        lower <- if (interval == "simultaneous") ci$simultaneous_low else ci$low
        upper <- if (interval == "simultaneous") ci$simultaneous_high else ci$high
      }
    }
    data.frame(term = term, x = as.numeric(grid), estimate = estimate,
      lower = lower, upper = upper, state = state, target = target,
      interval = if (target == "inference" && is_active) interval else "none",
      outside_training_range = grid < xr[1L] | grid > xr[2L],
      stringsAsFactors = FALSE)
  })
  out <- do.call(rbind, rows)
  rownames(out) <- NULL
  attr(out, "response") <- object$response
  attr(out, "centering") <- "Contributions average zero on selection rows; the intercept is omitted."
  ranges <- lapply(terms, function(term) range(object$selection_x[, term]))
  names(ranges) <- terms
  attr(out, "selection_ranges") <- ranges
  attr(out, "inference_scope") <- if (target == "inference") refit$inference_scope else
    "Fitted component contributions; no uncertainty interval is implied."
  if (target == "inference" && interval == "simultaneous")
    attr(out, "band_scope") <- "Bonferroni simultaneous bands across every active component curve."
  else if (target == "inference" && interval == "pointwise")
    attr(out, "band_scope") <- "Pointwise t intervals for fixed-basis projection components."
  attr(out, "capacity_rule") <- object$capacity_rule
  out
}

.additive_plot_require_ggplot2 <- function() {
  .plot_require_ggplot2("additive fits")
}

.additive_plot_or <- function(value, fallback) {
  if (is.null(value) || !length(value) || is.na(value[1L])) fallback else value
}

#' Plot a Gaussian sparse additive fit
#'
#' The default effects view draws readable component curves in response units.
#' `type = "selection"` summarizes each selected term's root mean square
#' contribution on selection rows; `type = "capacity"` displays the retained
#' capacity-wise selection CV results and the chosen capacity.
#' With `target = "inference"`, use `interval = "both"` to compare pointwise
#' and simultaneous bands around the same independent-refit curve. The
#' simultaneous bands retain all selected components in their coverage family,
#' even when `terms` displays a subset. Excluded terms have no intervals.
#' Curves and selected terms take the color of the fit's method, the same color
#' that method has in the package's other figures; grays mark excluded terms,
#' rugs, and reference lines.
#'
#' @param x A `sparsenal_additive_fit` object.
#' @param type Plot type: component `"effects"`, term `"selection"`, or
#'   `"capacity"`.
#' @param target Component target for the effects view.
#' @param terms Optional predictor names for the effects view.
#' @param interval Interval type for inference effects: `"simultaneous"`
#'   (the default), `"pointwise"`, `"both"`, or `"none"`. `"both"` draws
#'   nested ribbons with an explicit coverage legend. Prediction effects
#'   allow only `"none"`, which is their default.
#' @param level Confidence level.
#' @param scales Keep a common response axis with predictor-specific x scales
#'   (`"fixed"`), or allow each panel to vary both axes (`"free_y"`).
#' @param xlim Optional evaluation range for displayed effect curves. Supply a
#'   finite increasing numeric vector of length two when displaying one term,
#'   or a named list of such vectors when displaying multiple terms. Unspecified
#'   terms in a list retain their default selection-range grids. Curves are
#'   evaluated on the requested ranges; rug marks are trimmed to those ranges.
#'   Inference plots mark independent inference rows, while prediction plots
#'   mark selection rows. Cannot be combined with `values` in `...`.
#' @param labels Optional named character vector of display labels for predictor
#'   columns, including units when available. Column names remain unchanged in
#'   the returned plot data.
#' @param response_label Optional display label for the response and its units.
#' @param ... Further arguments passed to [additive_effects()].
#' @return A ggplot object.
#' @export
plot.sparsenal_additive_fit <- function(x,
    type = c("effects", "selection", "capacity"),
    target = c("prediction", "inference"), terms = NULL,
    interval = NULL, level = x$level, scales = c("fixed", "free_y"),
    labels = NULL, response_label = NULL, xlim = NULL, ...) {
  .additive_plot_require_ggplot2()
  type <- match.arg(type)
  method_color <- .sn_method_color(x)
  if (type != "effects" && !is.null(xlim))
    stop("xlim is available only for type = 'effects'", call. = FALSE)
  display <- stats::setNames(x$predictors, x$predictors)
  if (!is.null(labels)) {
    if (!is.character(labels) || is.null(names(labels)) || anyNA(labels) ||
        anyNA(names(labels)) || any(!nzchar(labels)) || anyDuplicated(names(labels)) ||
        any(!names(labels) %in% x$predictors))
      stop("labels must be a named character vector for fitted predictors", call. = FALSE)
    display[names(labels)] <- labels
  }
  if (!is.null(response_label) && (!is.character(response_label) ||
      length(response_label) != 1L || is.na(response_label) || !nzchar(response_label)))
    stop("response_label must be one nonempty character value", call. = FALSE)
  outcome <- if (is.null(response_label)) paste0(x$response, " (response units)") else response_label
  if (type == "effects") {
    target <- match.arg(target)
    scales <- match.arg(scales)
    if (!is.null(interval))
      interval <- match.arg(interval, c("simultaneous", "pointwise", "both", "none"))
    compare_intervals <- identical(interval, "both")
    if (compare_intervals && target != "inference")
      stop("intervals are available only for target = 'inference'", call. = FALSE)
    effect_args <- list(...)
    if (!is.null(xlim)) {
      if ("values" %in% names(effect_args))
        stop("xlim cannot be combined with values in ...", call. = FALSE)
      displayed_terms <- if (is.null(terms)) x$predictors else terms
      if (!is.character(displayed_terms) || !length(displayed_terms) || anyNA(displayed_terms) ||
          anyDuplicated(displayed_terms) || any(!displayed_terms %in% x$predictors))
        stop("terms must be distinct predictor names in the fit when xlim is supplied", call. = FALSE)
      if (length(displayed_terms) == 1L) {
        if (!is.numeric(xlim) || is.complex(xlim) || !is.null(dim(xlim)) ||
            length(xlim) != 2L || any(!is.finite(xlim)) || xlim[1L] >= xlim[2L])
          stop("xlim must be a finite, strictly increasing numeric vector of length two for one displayed term", call. = FALSE)
        ranges <- stats::setNames(list(as.numeric(xlim)), displayed_terms)
      } else {
        if (!is.list(xlim) || !length(xlim) || is.null(names(xlim)) ||
            anyNA(names(xlim)) || any(!nzchar(names(xlim))) || anyDuplicated(names(xlim)) ||
            any(!names(xlim) %in% displayed_terms))
          stop("xlim must be a named list of ranges for displayed terms", call. = FALSE)
        valid_ranges <- vapply(xlim, function(r) is.numeric(r) && !is.complex(r) &&
          is.null(dim(r)) && length(r) == 2L && all(is.finite(r)) && r[1L] < r[2L], logical(1))
        if (any(!valid_ranges))
          stop("each xlim list entry must be a finite, strictly increasing numeric vector of length two", call. = FALSE)
        ranges <- lapply(xlim, as.numeric)
      }
      n_grid <- if ("n" %in% names(effect_args)) effect_args[["n"]] else 101L
      if (!is.numeric(n_grid) || is.complex(n_grid) || !is.null(dim(n_grid)) ||
          length(n_grid) != 1L || !is.finite(n_grid) || n_grid < 2 ||
          n_grid > .Machine$integer.max || n_grid != floor(n_grid))
        stop("n must be an integer of at least 2", call. = FALSE)
      effect_args$values <- lapply(ranges, function(r)
        seq(r[1L], r[2L], length.out = as.integer(n_grid)))
    }
    make_effects <- function(interval_value) do.call(additive_effects,
      c(list(object = x, terms = terms, target = target,
        interval = interval_value, level = level), effect_args))
    dat <- make_effects(if (compare_intervals) "simultaneous" else interval)
    state_labs <- c(absent = "Excluded", linear = "Linear", nonlinear = "Nonlinear")
    dat$state_label <- unname(state_labs[dat$state])
    dat$state_label[is.na(dat$state_label)] <- dat$state[is.na(dat$state_label)]
    dat$term_label <- paste0(unname(display[dat$term]), "\n",
      if (target == "inference") "Prediction: " else "", dat$state_label,
      ifelse(target == "inference" & dat$state == "absent", "; no interval", ""))
    dat$curve <- ifelse(dat$state == "absent", "excluded", "included")
    rug_source <- if (target == "inference") x$inference_x else x$selection_x
    rug <- do.call(rbind, lapply(unique(dat$term), function(term) {
      term_range <- range(dat$x[dat$term == term])
      values <- rug_source[, term]
      values <- values[is.finite(values) & values >= term_range[1L] & values <= term_range[2L]]
      data.frame(term = rep(term, length(values)), x = values)
    }))
    rug$term_label <- dat$term_label[match(rug$term, dat$term)]
    p <- ggplot2::ggplot(dat, ggplot2::aes(x = .data$x, y = .data$estimate,
      group = .data$term)) +
      ggplot2::geom_hline(yintercept = 0, colour = .sn_plot_colors[["neutral"]], linewidth = .45) +
      ggplot2::geom_rug(data = rug,
        ggplot2::aes(x = .data$x), sides = "b", inherit.aes = FALSE,
        colour = .sn_plot_colors[["neutral_light"]], alpha = .55, length = grid::unit(1.5, "mm"))
    has_band <- target == "inference" && any(is.finite(dat$lower))
    if (compare_intervals && has_band) {
      pointwise <- make_effects("pointwise")
      pointwise$term_label <- dat$term_label
      band_data <- dat[is.finite(dat$lower), , drop = FALSE]
      pointwise <- pointwise[is.finite(pointwise$lower), , drop = FALSE]
      band_data$coverage <- "Simultaneous across all selected components"
      pointwise$coverage <- "Pointwise at a prespecified value"
      p <- p +
        ggplot2::geom_ribbon(data = band_data, ggplot2::aes(ymin = .data$lower,
          ymax = .data$upper, fill = .data$coverage), colour = NA) +
        ggplot2::geom_ribbon(data = pointwise, ggplot2::aes(ymin = .data$lower,
          ymax = .data$upper, fill = .data$coverage), colour = NA) +
        ggplot2::scale_fill_manual(name = paste0(format(100*level, trim = TRUE), "% intervals"),
          values = c("Simultaneous across all selected components" = .sn_tint(method_color, 0.14),
            "Pointwise at a prespecified value" = .sn_tint(method_color, 0.36)),
          breaks = c("Simultaneous across all selected components", "Pointwise at a prespecified value"))
    } else if (has_band) {
      p <- p + ggplot2::geom_ribbon(data = dat[is.finite(dat$lower), , drop = FALSE],
        ggplot2::aes(ymin = .data$lower, ymax = .data$upper),
        fill = .sn_tint(method_color, 0.2), colour = NA)
    }
    subtitle <- if (compare_intervals && has_band)
      "Both ribbons describe the same independent-row projection estimate" else if (has_band) paste0(format(100 * level, trim = TRUE),
      "% ", dat$interval[which(is.finite(dat$lower))[1L]], " intervals; full-spline refit on independent rows") else if
      (target == "inference" && all(dat$state == "absent")) "Displayed components were excluded; no intervals" else if
      (target == "inference") "Independent-row projection curves; no bands requested" else
      "Curves show fitted contributions; no uncertainty bands are implied"
    p <- p + ggplot2::geom_line(ggplot2::aes(colour = .data$curve,
        linetype = .data$curve), linewidth = 1.05) +
      ggplot2::scale_colour_manual(guide = "none",
        values = c(included = method_color, excluded = .sn_plot_colors[["neutral"]])) +
      ggplot2::scale_linetype_manual(guide = "none",
        values = c(included = "solid", excluded = "dashed")) +
      ggplot2::facet_wrap(~term_label, scales = if (scales == "fixed") "free_x" else "free",
        ncol = 2) +
      ggplot2::labs(title = .sn_method_title(if (compare_intervals) "Pointwise and simultaneous intervals" else if
        (target == "inference") "Inference-refit component curves" else
        "Fitted additive components", x),
        subtitle = .sn_wrap_text(subtitle, width = 85L),
        x = if (length(unique(dat$term)) == 1L) unname(display[dat$term[1L]]) else
          "Predictor value (original units)",
        y = paste0("Centered contribution: ", outcome),
        caption = .sn_wrap_text(c(attr(dat, "centering"),
          if (target == "inference") "Rugs mark independent inference rows within each displayed range." else
            "Rugs mark selection rows within each displayed range.",
          if (any(dat$outside_training_range)) "Values outside training support use natural-spline continuation.",
          if (target == "inference") attr(dat, "band_scope"),
          if (target == "inference") "Target: selected finite-design projection under independent constant-variance Gaussian errors."))) +
      .sn_plot_theme()
    if (!is.null(xlim)) p <- p + ggplot2::scale_x_continuous(expand = ggplot2::expansion(mult = 0))
    if (compare_intervals && has_band)
      p <- p + ggplot2::guides(fill = ggplot2::guide_legend(ncol = 1,
        theme = ggplot2::theme(legend.title.position = "top")))
    attr(p, "additive_effects") <- dat
    return(p)
  }

  selection <- x$selection
  .additive_no_dots(...)
  states <- selection$fit$states
  if (is.null(states)) states <- selection$states
  if (type == "selection") {
    terms <- x$predictors
    terms_fit <- predict.sparsenal_additive_fit(x,
      as.data.frame(x$selection_x), type = "terms", target = "prediction")
    contributions <- terms_fit[, terms, drop = FALSE]
    scores <- sqrt(colMeans(contributions^2))
    d <- data.frame(term = terms, rms = scores,
      state = unname(states[terms]), stringsAsFactors = FALSE)
    d$state[is.na(d$state)] <- "unavailable"
    d$term <- factor(d$term, levels = d$term[order(d$rms)])
    d$label <- paste0(unname(display[as.character(d$term)]), "  \u00b7  ", d$state)
    d$label <- factor(d$label, levels = d$label[order(d$rms)])
    p <- ggplot2::ggplot(d, ggplot2::aes(y = .data$label, x = .data$rms,
      colour = .data$state, shape = .data$state)) +
      ggplot2::geom_segment(ggplot2::aes(x = 0, xend = .data$rms,
        yend = .data$label), colour = .sn_plot_colors[["rule"]], linewidth = 1.1) +
      ggplot2::geom_point(size = 4, stroke = 1.1) +
      ggplot2::scale_colour_manual(guide = "none", values = c(absent = .sn_plot_colors[["neutral"]],
        linear = method_color, nonlinear = method_color,
        unavailable = .sn_plot_colors[["neutral"]]), drop = FALSE) +
      ggplot2::scale_shape_manual(guide = "none", values = c(absent = 1, linear = 16, nonlinear = 17,
        unavailable = 4), drop = FALSE) +
      ggplot2::labs(title = .sn_method_title("Selected predictor contributions", x),
        subtitle = "Root mean square fitted contribution, evaluated on selection rows",
        x = paste0("RMS contribution: ", outcome), y = NULL,
        caption = "State labels describe the selected representation, not statistical significance.") +
      .sn_plot_theme()
    attr(p, "selection_summary") <- d
    return(p)
  }

  candidates <- selection$capacity_selection$table
  if (is.null(candidates) || !nrow(candidates))
    stop("this fit did not retain capacity-wise selection results", call. = FALSE)
  d <- candidates
  d$capacity <- factor(d$basis_size, levels = d$basis_size)
  rule <- selection$capacity_selection$rule
  d$status <- ifelse(!d$eligible, "Unavailable", ifelse(d$chosen, "Chosen",
    ifelse(d$rule_eligible, "Rule eligible", "Eligible, outside rule")))
  threshold <- NULL
  if (identical(rule, "one_se")) {
    winner <- which(d$eligible & d$cv_mean == min(d$cv_mean[d$eligible]))[1L]
    if ("one_se_scale" %in% names(d) && length(winner) &&
        is.finite(d$one_se_scale[winner]))
      threshold <- d$cv_mean[winner] + d$one_se_scale[winner]
  }
  caption <- if (identical(rule, "paired_one_se"))
    paste("Large marker: chosen capacity. Solid marker: passes its paired-loss criterion.",
      "Each capacity has its own paired cutoff. Fold scales are selection heuristics, not risk intervals.", sep = "\n")
  else if (!is.null(threshold))
    paste("Dashed line is the minimum CV MSE plus its one-SE heuristic scale.",
      "Large marker: chosen capacity. Fold scales are selection heuristics, not risk intervals.", sep = "\n")
  else "Large marker: chosen capacity. Lower selection CV error is better."
  unavailable <- !d$eligible
  missing_y <- min(d$cv_mean[d$eligible & is.finite(d$cv_mean)])
  delta <- d$cv_mean - missing_y
  d$loss_label <- if (missing_y > 0) paste0(format(signif(d$cv_mean, 5), trim = TRUE),
    "\n", ifelse(d$chosen, "Chosen", paste0("+", format(signif(100*delta/missing_y, 3), trim = TRUE), "%"))) else
    paste0(format(signif(d$cv_mean, 5), trim = TRUE), "\n", ifelse(d$chosen, "Chosen", "Candidate"))
  if (any(unavailable)) caption <- paste(caption,
    "Unavailable capacities appear as crosses at the plot baseline; they have no CV score.", sep = "\n")
  p <- ggplot2::ggplot(d, ggplot2::aes(x = .data$capacity, y = .data$cv_mean,
    group = 1)) +
    ggplot2::geom_line(data = d[d$eligible, , drop = FALSE],
      colour = .sn_plot_colors[["neutral"]], linewidth = .65) +
    ggplot2::geom_point(data = d[d$eligible & !d$chosen, , drop = FALSE],
      ggplot2::aes(colour = .data$status, shape = .data$status), size = 3) +
    ggplot2::scale_colour_manual(guide = "none", values = c("Chosen" = method_color,
      "Rule eligible" = method_color, "Eligible, outside rule" = .sn_plot_colors[["neutral_light"]],
      "Unavailable" = .sn_plot_colors[["neutral"]]), drop = FALSE) +
    ggplot2::scale_shape_manual(guide = "none", values = c("Chosen" = 21, "Rule eligible" = 16,
      "Eligible, outside rule" = 1, "Unavailable" = 4), drop = FALSE) +
    { if (!is.null(threshold)) ggplot2::geom_hline(yintercept = threshold,
        linetype = "dashed", colour = .sn_plot_colors[["neutral_dark"]], linewidth = .75) } +
    ggplot2::geom_point(data = d[d$chosen, , drop = FALSE],
      colour = method_color, shape = 21, fill = .sn_tint(method_color, 0.36), stroke = 1.4, size = 4.5) +
    ggplot2::geom_text(data = d[d$eligible, , drop = FALSE],
      ggplot2::aes(label = .data$loss_label), vjust = -0.65, size = 3.4,
      colour = .sn_plot_colors[["ink_muted"]], lineheight = .95) +
    ggplot2::scale_y_continuous(expand = ggplot2::expansion(mult = c(.08, .25))) +
    ggplot2::geom_text(data = d[!d$eligible, , drop = FALSE],
      ggplot2::aes(y = missing_y, label = "x"), colour = .sn_plot_colors[["neutral"]], size = 6) +
    ggplot2::labs(title = .sn_method_title("Spline capacity selection", x),
      subtitle = paste0("Per-capacity minimum CV MSE; selected by ",
        .additive_plot_or(rule, "stored parsimony rule")),
      x = "Number of interior knots per predictor",
      y = paste0("Selection CV MSE (", x$response, " units squared)"),
      caption = .sn_wrap_text(caption)) +
    .sn_plot_theme()
  attr(p, "capacity_candidates") <- candidates
  p
}

