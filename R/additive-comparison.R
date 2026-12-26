#' Compare fixed additive fits on prespecified assessment data
#'
#' Scores supplied additive fits and optional prediction vectors on the same
#' assessment rows. This function never fits or tunes a model. The caller is
#' responsible for choosing assessment data without using it to select the
#' compared models. The function cannot verify the provenance of supplied
#' reference predictions. Additive fits must share response, predictors,
#' selection rows, and selection folds, so fitted component curves share their
#' centering and training support.
#'
#' @param fits A nonempty named list of sparsenal_additive_fit objects or error
#'   conditions retained in place of failed fits.
#' @param newdata A data frame containing finite numeric response and predictor
#'   columns for the prespecified assessment rows.
#' @param response Optional response column name. Defaults to the response in
#'   the first successful fit.
#' @param reference_predictions Optional named list of finite numeric vectors
#'   of predictions, each of length nrow(newdata), or error conditions. Names
#'   must be distinct from all fit names.
#' @return An object of class sparsenal_additive_comparison, containing the
#'   supplied fits, assessment data, predictions, scores, term states, and an
#'   explicit scope statement. Scores include RMSE, MAE, predictive R-squared,
#'   selected-term counts, eligibility, and any failure reason. Predictive
#'   R-squared is 1 minus assessment SSE divided by observed assessment SST;
#'   it may be negative and is NA for a constant observed response.
#' @details Scores describe only supplied assessment rows. They provide no
#'   uncertainty estimates, establish no benchmark validity, and identify no
#'   automatic winner.
#' @examples
#' set.seed(24)
#' d <- data.frame(x = runif(80), z = rnorm(80))
#' d$y <- sin(2*pi*d$x) + rnorm(80, sd = 0.2)
#' fit <- fit_additive(y ~ x + z, d, interior = c(1, 3),
#'   lambda_fraction = c(1, .2, .05), curvature_fraction = c(0, 1))
#' fit_mcp <- fit_additive(y ~ x + z, d, penalty = "mcp", interior = c(1, 3),
#'   lambda_fraction = c(1, .2, .05), curvature_fraction = c(0, 1))
#' new <- data.frame(x = runif(40), z = rnorm(40))
#' new$y <- sin(2*pi*new$x) + rnorm(40, sd = 0.2)
#' compare_additive(list(lasso = fit, mcp = fit_mcp), newdata = new)
#' @export
compare_additive <- function(fits, newdata, response = NULL,
                             reference_predictions = NULL) {
  if (!is.list(fits) || !length(fits) || is.null(names(fits)) ||
      anyNA(names(fits)) || any(!nzchar(names(fits))) || anyDuplicated(names(fits)))
    stop("fits must be a nonempty named list with distinct nonempty names", call. = FALSE)
  if (!is.data.frame(newdata) || !nrow(newdata) || anyDuplicated(names(newdata)) ||
      is.null(names(newdata)))
    stop("newdata must be a nonempty data frame with distinct column names", call. = FALSE)

  is_fit <- vapply(fits, inherits, logical(1), what = "sparsenal_additive_fit")
  is_condition <- vapply(fits, inherits, logical(1), what = "error")
  if (any(!is_fit & !is_condition))
    stop("each fit entry must be a sparsenal_additive_fit or an error condition", call. = FALSE)
  successful <- which(is_fit)
  if (!length(successful)) stop("at least one successful additive fit is required", call. = FALSE)
  first <- fits[[successful[1L]]]
  if (is.null(response)) response <- first$response
  if (!is.character(response) || length(response) != 1L || is.na(response) || !nzchar(response))
    stop("response must be one nonempty column name", call. = FALSE)
  if (!identical(response, first$response))
    stop("response must match the successful additive fits", call. = FALSE)
  predictors <- first$predictors
  if (!is.character(predictors) || !length(predictors) || anyNA(predictors) || anyDuplicated(predictors))
    stop("successful fit has invalid predictor names", call. = FALSE)

  reference_names <- character()
  if (!is.null(reference_predictions)) {
    if (!is.list(reference_predictions) || !length(reference_predictions) ||
        is.null(names(reference_predictions)) || anyNA(names(reference_predictions)) ||
        any(!nzchar(names(reference_predictions))) || anyDuplicated(names(reference_predictions)))
      stop("reference_predictions must be a nonempty named list with distinct nonempty names", call. = FALSE)
    reference_names <- names(reference_predictions)
    if (any(reference_names %in% names(fits)))
      stop("fit and reference names must be distinct", call. = FALSE)
  }
  if (any(!c(response, predictors) %in% names(newdata)))
    stop("newdata must contain the response and every fitted predictor", call. = FALSE)
  y <- .additive_comparison_numeric(newdata[[response]], paste0("newdata response `", response, "`"))
  xcols <- lapply(predictors, function(nm)
    .additive_comparison_numeric(newdata[[nm]], paste0("newdata predictor `", nm, "`")))
  if (any(vapply(xcols, length, integer(1)) != length(y)))
    stop("newdata response and predictor columns must have equal lengths", call. = FALSE)

  common_x <- NULL
  common_foldid <- NULL
  states <- list()
  for (i in successful) {
    fit <- fits[[i]]
    if (!identical(fit$response, response) || !identical(fit$predictors, predictors))
      stop("successful fits must have consistent response and predictor names", call. = FALSE)
    sx <- fit$selection_x
    fold <- fit$selection$foldid
    if (is.null(sx) || is.null(dim(sx)) || !identical(colnames(sx), predictors) ||
        is.null(fold) || length(fold) != nrow(sx))
      stop("successful fits must retain selection_x and selection foldid", call. = FALSE)
    if (is.null(common_x)) {
      common_x <- sx
      common_foldid <- fold
    } else if (!isTRUE(all.equal(unname(sx), unname(common_x), tolerance = 0)) ||
               !identical(as.numeric(fold), as.numeric(common_foldid))) {
      stop("successful fits must use equal selection_x values and selection foldid", call. = FALSE)
    }
    s <- fit$selection$fit$states
    if (is.null(s)) s <- fit$selection$states
    if (is.null(s) || length(s) != length(predictors))
      s <- stats::setNames(rep("unavailable", length(predictors)), predictors)
    else s <- stats::setNames(as.character(s[predictors]), predictors)
    s[is.na(s)] <- "unavailable"
    states[[names(fits)[i]]] <- s
  }
  newdata_copy <- newdata[, c(response, predictors), drop = FALSE]
  newdata_copy[[response]] <- y
  for (j in seq_along(predictors)) newdata_copy[[predictors[j]]] <- xcols[[j]]

  all_names <- c(names(fits), reference_names)
  predictions <- stats::setNames(vector("list", length(all_names)), all_names)
  rows <- vector("list", length(all_names))
  for (i in seq_along(fits)) {
    nm <- names(fits)[i]
    fit <- fits[[i]]
    pred <- if (is_fit[i]) tryCatch(as.numeric(stats::predict(fit, newdata_copy)), error = identity) else fit
    predictions[[nm]] <- pred
    rows[[i]] <- .additive_comparison_score(nm, "fit", pred, y,
      states = states[[nm]], original_error = if (is_condition[i]) fit else NULL)
  }
  if (length(reference_names)) for (j in seq_along(reference_names)) {
    nm <- reference_names[j]
    pred <- reference_predictions[[j]]
    if (!inherits(pred, "error")) {
      if (!is.numeric(pred) || is.complex(pred) || !is.null(dim(pred)) ||
          length(pred) != length(y) || any(!is.finite(pred)))
        stop("each reference prediction must be a finite numeric vector of length nrow(newdata), or an error condition", call. = FALSE)
      pred <- as.numeric(pred)
    }
    predictions[[nm]] <- pred
    rows[[length(fits) + j]] <- .additive_comparison_score(nm, "reference", pred, y)
  }
  score_table <- do.call(rbind, rows)
  rownames(score_table) <- NULL
  structure(list(fits = fits, reference_predictions = reference_predictions,
    response = response, predictors = predictors, newdata = newdata_copy,
    observed = y, predictions = predictions, scores = score_table,
    term_states = states,
    scope = paste("Prespecified assessment rows only. No model fitting or tuning was performed.",
      "Benchmark validity is the caller's responsibility; provenance of supplied predictions cannot be verified.",
      "Scores are descriptive and do not provide inference or an automatic winner.")),
    class = "sparsenal_additive_comparison")
}

.additive_comparison_numeric <- function(x, name) {
  if (!is.numeric(x) || is.complex(x) || !is.null(dim(x)) || !length(x) || any(!is.finite(x)))
    stop(name, " must be a nonempty finite numeric vector", call. = FALSE)
  as.numeric(x)
}

.additive_comparison_score <- function(name, source, pred, observed, states = NULL,
                                       original_error = NULL) {
  failure <- if (!is.null(original_error)) original_error else if (inherits(pred, "error")) pred else NULL
  if (is.null(failure) && (!is.numeric(pred) || length(pred) != length(observed) || any(!is.finite(pred))))
    failure <- simpleError("prediction must be finite and have one value per assessment row")
  eligible <- is.null(failure)
  if (eligible) {
    err <- as.numeric(pred) - observed
    rmse <- sqrt(mean(err^2))
    mae <- mean(abs(err))
    sst <- sum((observed - mean(observed))^2)
    r_squared <- if (sst == 0) NA_real_ else 1 - sum(err^2) / sst
  } else rmse <- mae <- r_squared <- NA_real_
  selected <- nonlinear <- NA_integer_
  if (!is.null(states)) {
    selected <- sum(states != "absent" & states != "unavailable")
    nonlinear <- sum(states == "nonlinear")
  }
  reason <- if (eligible) "Scored on the supplied assessment rows." else conditionMessage(failure)
  data.frame(model = name, source = source, n = length(observed), rmse = rmse,
    mae = mae, r_squared = r_squared, n_selected = selected,
    n_nonlinear = nonlinear, eligible = eligible, reason = reason,
    stringsAsFactors = FALSE)
}

#' Summarize a fixed additive comparison
#'
#' @param x,object A result of [compare_additive()].
#' @param ... Unused; supplied for S3 compatibility.
#' @return The print methods return their input invisibly. The summary method
#'   returns assessment scores, term states, and the comparison scope.
#' @name additive_comparison_methods
NULL

#' @rdname additive_comparison_methods
#' @export
print.sparsenal_additive_comparison <- function(x, ...) {
  .additive_no_dots(...)
  cat("Prespecified additive comparison\n")
  cat("  Response: ", x$response, "; assessment rows: ", length(x$observed), "\n", sep = "")
  print(x$scores, row.names = FALSE)
  cat("  ", x$scope, "\n", sep = "")
  invisible(x)
}

#' @rdname additive_comparison_methods
#' @export
summary.sparsenal_additive_comparison <- function(object, ...) {
  .additive_no_dots(...)
  structure(list(response = object$response, predictors = object$predictors,
    n = length(object$observed), scores = object$scores,
    term_states = object$term_states, scope = object$scope),
    class = "summary.sparsenal_additive_comparison")
}

#' @rdname additive_comparison_methods
#' @export
print.summary.sparsenal_additive_comparison <- function(x, ...) {
  .additive_no_dots(...)
  cat("Prespecified additive comparison summary\n")
  cat("Response: ", x$response, "; predictors: ", paste(x$predictors, collapse = ", "),
    "; assessment rows: ", x$n, "\n", sep = "")
  print(x$scores, row.names = FALSE)
  cat(x$scope, "\n")
  invisible(x)
}

.additive_comparison_labels <- function(labels, predictors) {
  display <- stats::setNames(predictors, predictors)
  if (!is.null(labels)) {
    if (!is.character(labels) || is.null(names(labels)) || anyNA(labels) ||
        anyNA(names(labels)) || any(!nzchar(names(labels))) || anyDuplicated(names(labels)) ||
        any(!names(labels) %in% predictors))
      stop("labels must be a named character vector for fitted predictors", call. = FALSE)
    display[names(labels)] <- labels
  }
  display
}

#' Plot an additive model comparison
#'
#' @param x A sparsenal_additive_comparison object.
#' @param type Plot type: performance, effects, selection, or residuals.
#' @param metric Metric shown by the performance plot.
#' @param terms Optional predictor names to show in effects or selection views.
#' @param labels Optional named display labels for predictors, including units.
#' @param response_label Optional response display label, including units.
#' @param ... Unused; included for S3 compatibility.
#' @details Fits take the color of their method, and references and failed fits
#'   are gray. In the effects view, fits with the same method differ by linetype.
#'   The selection view is a matrix of points whose shape gives the term state.
#' @return A ggplot object.
#' @export
plot.sparsenal_additive_comparison <- function(x,
    type = c("performance", "effects", "selection", "residuals"),
    metric = c("rmse", "mae"), terms = NULL, labels = NULL,
    response_label = NULL, ...) {
  .additive_plot_require_ggplot2()
  .additive_no_dots(...)
  type <- match.arg(type)
  metric <- match.arg(metric)
  display <- .additive_comparison_labels(labels, x$predictors)
  if (!is.null(response_label) && (!is.character(response_label) ||
      length(response_label) != 1L || is.na(response_label) || !nzchar(response_label)))
    stop("response_label must be one nonempty character value", call. = FALSE)
  outcome <- if (is.null(response_label)) paste0(x$response, " (response units)") else response_label
  if (is.null(terms)) terms <- x$predictors
  if (!is.character(terms) || !length(terms) || anyNA(terms) || anyDuplicated(terms) ||
      any(!terms %in% x$predictors))
    stop("terms must be distinct predictor names in the comparison", call. = FALSE)
  scores <- x$scores
  # A fit takes its method's color; a reference or a failed fit is gray.
  model_colors <- stats::setNames(vapply(scores$model, function(model)
    .sn_method_color(x$fits[[model]]), character(1)), scores$model)
  model_scale <- ggplot2::scale_colour_manual(values = model_colors, guide = "none")
  if (type == "performance") {
    d <- scores
    d$model <- factor(d$model, levels = rev(d$model))
    failures <- d[!d$eligible, , drop = FALSE]
    successes <- d[d$eligible, , drop = FALSE]
    successes$point_label <- format(signif(successes[[metric]], 4), trim = TRUE)
    caption <- .sn_wrap_text(x$scope)
    p <- ggplot2::ggplot(d, ggplot2::aes(y = .data$model, x = .data[[metric]])) +
      ggplot2::geom_point(data = successes, ggplot2::aes(colour = .data$model), size = 3.5) +
      ggplot2::geom_text(data = successes, ggplot2::aes(label = .data$point_label),
        hjust = -0.25, vjust = 0.4, colour = .sn_plot_colors[["ink"]], size = 3.1) +
      ggplot2::geom_text(data = failures, ggplot2::aes(x = 0, label = .data$reason),
        hjust = 0, colour = .sn_plot_colors[["ink_muted"]], size = 3.2) +
      ggplot2::labs(title = "Prediction error on assessment rows",
        subtitle = paste("Lower", toupper(metric), "is better; all entries are scored on the same supplied rows"),
        x = paste0(toupper(metric), ": ", outcome), y = NULL, caption = caption) +
      ggplot2::scale_x_continuous(expand = ggplot2::expansion(mult = c(.04, .18))) +
      model_scale + .sn_plot_theme()
    attr(p, "comparison_scores") <- scores
    return(p)
  }
  fit_names <- names(x$fits)[vapply(x$fits, inherits, logical(1), what = "sparsenal_additive_fit")]
  if (type == "selection") {
    d <- do.call(rbind, lapply(names(x$fits), function(model) data.frame(
      model = model, term = terms,
      state = if (model %in% names(x$term_states)) unname(x$term_states[[model]][terms]) else
        rep("unavailable", length(terms)), stringsAsFactors = FALSE)))
    d$state[is.na(d$state)] <- "unavailable"
    d$model <- factor(d$model, levels = names(x$fits))
    d$term <- factor(d$term, levels = rev(terms))
    d$state_label <- factor(d$state, levels = c("absent", "linear", "nonlinear", "unavailable"),
      labels = c("Absent", "Linear", "Nonlinear", "Unavailable"))
    # A selected term takes its model's color; the other states are gray. The
    # point shape names the state, with the same shapes as the fit's selection view.
    selected <- d$state %in% c("linear", "nonlinear")
    d$dot_color <- ifelse(selected, unname(model_colors[as.character(d$model)]),
                          .sn_plot_colors[["neutral"]])
    p <- ggplot2::ggplot(d, ggplot2::aes(x = .data$model, y = .data$term,
      shape = .data$state_label, colour = .data$dot_color)) +
      ggplot2::geom_point(size = 3.6, stroke = 1, show.legend = TRUE) +
      ggplot2::scale_colour_identity(guide = "none") +
      ggplot2::scale_shape_manual(drop = FALSE,
        values = c(Absent = 1, Linear = 16, Nonlinear = 17, Unavailable = 4),
        guide = ggplot2::guide_legend(override.aes = list(colour = .sn_plot_colors[["ink_muted"]]))) +
      ggplot2::scale_y_discrete(labels = display) +
      ggplot2::labs(title = "Selected additive term states",
        subtitle = "Representation states describe model selection, not statistical significance",
        x = NULL, y = NULL, shape = "Term state",
        caption = .sn_wrap_text("Failed fits appear as Unavailable. References are omitted because no term states were supplied.")) +
      .sn_plot_theme()
    attr(p, "term_states") <- d
    return(p)
  }
  if (type == "effects") {
    models <- fit_names[vapply(fit_names, function(nm) isTRUE(scores$eligible[match(nm, scores$model)]), logical(1))]
    if (!length(models)) stop("no successful fit has assessment predictions for effects", call. = FALSE)
    effects <- lapply(terms, function(term) {
      xr <- range(x$fits[[models[1L]]]$selection_x[, term])
      grid <- seq(xr[1L], xr[2L], length.out = 101L)
      do.call(rbind, lapply(models, function(model) {
        dat <- additive_effects(x$fits[[model]], terms = term, values = stats::setNames(list(grid), term),
          target = "prediction")
        dat$model <- model
        dat
      }))
    })
    d <- do.call(rbind, effects)
    d$model <- factor(d$model, levels = models)
    d$term_label <- unname(display[d$term])
    d$state_label <- ifelse(d$state == "absent", "Absent: zero contribution",
      ifelse(d$state == "linear", "Linear", ifelse(d$state == "nonlinear", "Nonlinear", "Unavailable")))
    rug <- do.call(rbind, lapply(terms, function(term) data.frame(
      term_label = unname(display[term]), x = x$fits[[models[1L]]]$selection_x[, term])))
    # Each model keeps its method's color and line, so fits of one method differ
    # by linetype alone. The curve at zero shows that a term was excluded.
    styles <- .sn_model_styles(vapply(x$fits[models], .sn_method_key, character(1)))
    p <- ggplot2::ggplot(d, ggplot2::aes(x = .data$x, y = .data$estimate,
      colour = .data$model, linetype = .data$model, group = .data$model)) +
      ggplot2::geom_hline(yintercept = 0, colour = .sn_plot_colors[["neutral"]], linewidth = .4) +
      ggplot2::geom_rug(data = rug, ggplot2::aes(x = .data$x), inherit.aes = FALSE,
        sides = "b", colour = .sn_plot_colors[["neutral_light"]], alpha = .45, linewidth = .25) +
      ggplot2::geom_line(linewidth = 0.85) +
      ggplot2::scale_colour_manual(name = NULL, breaks = models, labels = models,
        values = stats::setNames(styles$color, models)) +
      ggplot2::scale_linetype_manual(name = NULL, breaks = models, labels = models,
        values = stats::setNames(styles$linetype, models)) +
      ggplot2::facet_wrap(~term_label, scales = "free_x", ncol = 2) +
      ggplot2::labs(title = "Fitted additive prediction curves",
        subtitle = .sn_wrap_text("Centered contributions on common selection training ranges; no uncertainty intervals", width = 85L),
        x = "Predictor value (original units)", y = paste0("Centered contribution: ", outcome),
        caption = "Rugs mark selection rows. A curve at zero marks an excluded term.") +
      .sn_plot_theme()
    attr(p, "additive_effects") <- d
    return(p)
  }
  models <- scores$model[scores$eligible]
  if (!length(models)) stop("no successful fit has assessment predictions for residuals", call. = FALSE)
  d <- do.call(rbind, lapply(models, function(model) data.frame(
    model = model, fitted = x$predictions[[model]], residual = x$observed - x$predictions[[model]])))
  d$model <- factor(d$model, levels = models)
  p <- ggplot2::ggplot(d, ggplot2::aes(x = .data$fitted, y = .data$residual)) +
    ggplot2::geom_hline(yintercept = 0, colour = .sn_plot_colors[["neutral"]], linewidth = .5) +
    ggplot2::geom_point(ggplot2::aes(colour = .data$model), alpha = .75, size = 1.8) +
    model_scale +
    ggplot2::facet_wrap(~model, scales = "fixed") +
    ggplot2::labs(title = "Assessment residuals",
      subtitle = "Residual = observed minus fitted; all panels share the same axes",
      x = paste0("Fitted: ", outcome), y = paste0("Residual: ", outcome),
      caption = .sn_wrap_text("Includes every eligible fit and supplied reference prediction. Residuals use assessment rows and provide no inferential calibration.")) +
    .sn_plot_theme()
  attr(p, "assessment_residuals") <- d
  p
}
