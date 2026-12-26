#' Declare coefficient sharing across observed populations
#'
#' Specify a Gaussian regression with population-specific intercepts and
#' pooled, separate, sparse, or adaptively shared slopes. The declaration
#' contains column names and structural assumptions; it does not read data.
#'
#' @param response Name of the numeric response column.
#' @param predictors Distinct names of numeric predictor columns.
#' @param population Name of the column identifying observed populations.
#' @param mode `"adaptive"` penalizes predictor-specific slope differences;
#'   `"pooled"` constrains slopes to be common; `"separate"` fits separate
#'   unpenalized regressions; `"sparse"` uses separate lasso coefficients.
#'   Pooled and separate fits use weighted least squares directly.
#' @param edges For adaptive sharing, a two-column character matrix of
#'   population names. Each row declares a pair whose slopes are compared,
#'   separately for each predictor. Required for `mode = "adaptive"`.
#' @param sparsity Nonnegative multiplier for absolute slopes. `NULL` resolves
#'   to one for adaptive/sparse models and zero for unpenalized baselines.
#' @param fusion Nonnegative multiplier for absolute slope differences.
#'   `NULL` resolves to one for adaptive models and zero otherwise.
#' @param population_levels Optional declared population names and order.
#'   Otherwise, sorted names are learned from the training rows. Every declared
#'   population needs positive-weight observations in each training fold.
#' @param standardize Numerically center and scale predictors using training
#'   observations only. Penalties and reported coefficients retain the original
#'   predictor units. This does not make differently measured predictors have
#'   the same effective penalty.
#' @param intercept Include a separate, unpenalized intercept per population.
#' @param weight,offset Optional names of observation-weight and offset columns.
#'   Weights must be nonnegative with positive finite training mass.
#' @return A `sparsenal_sharing_model` declaration for [fit_sharing()] or
#'   [compare_sharing()].
#' @details
#' For adaptive models the objective is
#' \deqn{\frac{\sum_i w_i(y_i-a_{g_i}-x_i^T b_{g_i}-o_i)^2}{2\sum_i w_i}
#' + \lambda s\sum_{g,j}|b_{gj}|
#' + \lambda f\sum_{(g,h)\in E}\sum_j|b_{gj}-b_{hj}|.}
#' Here `s` is `sparsity`, `f` is `fusion`, and `E` contains the declared
#' edges. Duplicate edges contribute repeatedly. Intercepts are not fused.
#' Sparse models omit the fusion term. This is scalar fusion for each
#' predictor; it does not require entire coefficient vectors to coincide.
#'
#' Only Gaussian identity models with numeric predictors are supported here.
#' Prediction is defined for observed populations. Rank-deficient unpenalized
#' baselines fail explicitly. Statistical inference for this complete workflow
#' is not implemented; numerical certification does not provide inference for
#' selected equalities or model choices.
#' @seealso [fit_sharing()], [compare_sharing()], [sparsenal_diagnostics()]
#' @examples
#' edges <- rbind(c("A", "B"), c("B", "C"))
#' model <- sharing_model("y", c("x1", "x2"), "site", edges = edges)
#' model
#' @export
sharing_model <- function(response, predictors, population,
                          mode = c("adaptive", "pooled", "separate", "sparse"),
                          edges = NULL, sparsity = NULL, fusion = NULL,
                          population_levels = NULL, standardize = TRUE,
                          intercept = TRUE, weight = NULL, offset = NULL) {
  mode <- match.arg(mode)
  .model_names(population, "population", TRUE)
  if (is.null(sparsity)) sparsity <- if (mode %in% c("adaptive", "sparse")) 1 else 0
  if (is.null(fusion)) fusion <- if (mode == "adaptive") 1 else 0
  .model_number(sparsity, "sparsity"); .model_number(fusion, "fusion")
  if (mode != "adaptive" && (!is.null(edges) || fusion != 0))
    stop("edges and positive fusion apply only to adaptive models", call. = FALSE)
  if (mode %in% c("pooled", "separate") && sparsity != 0)
    stop("Pooled and separate baselines are unpenalized; sparsity must be zero", call. = FALSE)
  if (mode == "adaptive" && is.null(edges))
    stop("Declare population pairs in edges for an adaptive model", call. = FALSE)
  spec <- .structured_spec(response, predictors, population, population_levels,
    fusion = if (mode == "adaptive") .model_fusion(edges, "population", weights = fusion) else list(),
    sparsity = sparsity, standardize = standardize, intercept = intercept,
    weight = weight, offset = offset,
    sharing = if (mode %in% c("pooled", "separate")) mode else "adaptive")
  spec$mode <- mode
  class(spec) <- c("sparsenal_sharing_model", class(spec))
  spec
}

#' Fit a declared Gaussian sharing model
#'
#' Prepare predictors using the supplied training data and fit the declared
#' path. Coefficients and predictions use the original predictor units.
#' @param model A declaration from [sharing_model()].
#' @param data Training data frame containing the declared columns.
#' @param lambda Distinct finite positive tuning values for a penalized model.
#'   Required for adaptive/sparse fits. An unpenalized baseline uses the single
#'   value zero; `NULL` selects zero for those baselines.
#' @param tol Positive numerical tolerance, default `1e-8`.
#' @return A `sparsenal_sharing_fit` with `fit` (the underlying numerical fit),
#'   `model`, `lambda`, `coefficient_map`, and training sample size `nobs`.
#'   Use `coef()`, `predict()`, `summary()`, and [sparsenal_diagnostics()] on
#'   this object to retain the population and scaling context. Coefficient
#'   inspection is allowed even for points that fail numerical checks.
#' @seealso [compare_sharing()], [sharing_model()]
#' @examples
#' set.seed(12)
#' d <- data.frame(site = rep(c("A", "B"), each = 12), x = rnorm(24))
#' d$y <- d$x + rnorm(24)
#' fit <- fit_sharing(sharing_model("y", "x", "site", mode = "pooled"), d)
#' coef(fit)
#' predict(fit, d[1:3, c("site", "x")])
#' @export
fit_sharing <- function(model, data, lambda = NULL, tol = 1e-8) {
  if (!inherits(model, "sparsenal_sharing_model"))
    stop("model must be declared with sharing_model()", call. = FALSE)
  if (is.null(lambda) && model$mode %in% c("pooled", "separate")) lambda <- 0
  if (is.null(lambda)) stop("Supply an explicit lambda grid for a penalized model", call. = FALSE)
  prepared <- .prepare_structured_model(model, data)
  fit <- .fit_structured_model(prepared, lambda, tol)
  if (!is.numeric(fit$lambda) || is.complex(fit$lambda) || !is.null(dim(fit$lambda)) ||
      !length(fit$lambda) || any(!is.finite(fit$lambda)) || any(diff(fit$lambda) >= 0))
    stop("Native lambda values must remain distinct and decreasing; use a more separated grid", call. = FALSE)
  requested <- sort(lambda, decreasing = TRUE)
  if (length(fit$lambda) != length(requested) ||
      any(abs(fit$lambda-requested) > 8*.Machine$double.eps*abs(requested)) ||
      (model$mode %in% c("adaptive", "sparse") && any(fit$lambda <= 0)))
    stop("Native lambda path does not preserve the requested grid", call. = FALSE)
  structure(list(fit = fit, model = model, lambda = fit$lambda,
    coefficient_map = prepared$coefficient_map, nobs = nrow(data), call = match.call()),
    class = "sparsenal_sharing_fit")
}

#' Compare Gaussian sharing assumptions on common validation folds
#'
#' Compare declared models using observation-weighted validation mean squared
#' error. Each fold learns its own predictor transformations. Final test data
#' should be reserved for assessment after the entire model choice.
#' @param models Named list of declarations from [sharing_model()]. All models
#'   must use the same response and observation-weight column.
#' @param data Training data frame.
#' @param foldid One explicit fold label per row, with at least two folds.
#'   Each training fold must represent all required populations. For prediction
#'   in observed populations, stratify folds within populations. Group repeated
#'   observations from the same independent sampling unit when appropriate.
#' @param lambda Common grid of distinct positive tuning values for penalized
#'   models. Baselines are each evaluated once at zero. `NULL` is allowed when
#'   the comparison contains only baselines.
#' @param tol Positive numerical tolerance for all fits.
#' @param keep_folds Retain fold fit objects and prepared designs? Default
#'   `FALSE` retains full fits and the complete diagnostic ledger.
#' @return A `sparsenal_sharing_comparison`. `scores` contains each declared
#'   model/tuning combination; `selected` contains each model's best eligible
#'   point; `winner` names the model with minimum eligible CV error. `ledger`
#'   retains every attempted point, including errors and exclusions. `fits`
#'   retains the underlying full fits. `diagnostics` contains numerical results.
#'   In diagnostics, `certified` records the numerical certificate;
#'   `check_passed` also requires finite fitting and validation results, and
#'   `eligible` requires those checks across every fold and the full fit.
#' @details
#' A point is eligible only when every training fold and the full fit pass their
#' numerical check and have finite coefficients and objectives. The full-data
#' loss is not used to rank models. Ties within a model favor larger lambda;
#' ties across models favor their supplied order. If no point is eligible,
#' `winner` is `NA`, and coefficient/prediction requests fail with an explanation.
#'
#' CV scores used to select the whole workflow are selection scores, not an
#' unbiased estimate of the selected workflow's future error. Use independent
#' test data or nested validation for that assessment. Weights determine the
#' observation-level target; equal population weighting is not automatic.
#' Standardization preserves penalties in original coefficient units.
#' @examples
#' set.seed(12)
#' d <- data.frame(site = rep(c("A", "B"), each = 12), x = rnorm(24))
#' d$y <- d$x + rnorm(24)
#' models <- list(
#'   pooled = sharing_model("y", "x", "site", mode = "pooled"),
#'   separate = sharing_model("y", "x", "site", mode = "separate"),
#'   fused = sharing_model("y", "x", "site", edges = rbind(c("A", "B"))))
#' comparison <- compare_sharing(models, d, foldid = rep(1:3, 8),
#'                               lambda = c(.1, .01))
#' comparison
#' coef(comparison)
#' predict(comparison, d[1:3, c("site", "x")])
#' @export
compare_sharing <- function(models, data, foldid, lambda = NULL, tol = 1e-8,
                            keep_folds = FALSE) {
  if (!is.list(models) || !length(models) ||
      !all(vapply(models, inherits, logical(1), "sparsenal_sharing_model")))
    stop("models must be a named list of sharing_model() declarations", call. = FALSE)
  .model_data(data, character())
  .model_number(tol, "tol", TRUE)
  if (!is.logical(keep_folds) || length(keep_folds) != 1L || is.na(keep_folds))
    stop("keep_folds must be a single logical value", call. = FALSE)
  result <- .compare_structured_models(data, models, foldid, lambda,
    fit_fun = function(prepared, grid) .fit_structured_model(prepared, grid, tol))
  result$diagnostics <- .sharing_comparison_diagnostics(result)
  if (!keep_folds) {
    result$fits <- lapply(result$fits, function(f) f[intersect(names(f), ".full")])
    result$preparations <- NULL
  }
  result$call <- match.call()
  result$keep_folds <- keep_folds
  class(result) <- c("sparsenal_sharing_comparison", class(result))
  result
}

.sharing_no_dots <- function(...) {
  if (length(list(...))) stop("Unused arguments; see the sharing method's help", call. = FALSE)
}

.sharing_exact_s <- function(fit, s) {
  if (is.null(s)) return(fit$lambda)
  if (!is.numeric(s) || is.complex(s) || !is.null(dim(s)) || !length(s) ||
      any(!is.finite(s)) || any(s < 0)) stop("s must contain fitted numeric lambda values", call. = FALSE)
  vapply(s, function(value) {
    matches <- which(abs(fit$lambda - value) <= 8 * .Machine$double.eps * abs(value))
    exact <- which(fit$lambda == value)
    if (length(exact) == 1L) matches <- exact
    if (length(matches) != 1L) stop("s must match a fitted lambda; interpolation is not supported", call. = FALSE)
    fit$lambda[matches]
  }, numeric(1))
}

.sharing_selection <- function(object, model = NULL, s = NULL) {
  if (inherits(object, "sparsenal_sharing_fit")) {
    if (!is.null(model)) stop("model selection applies only to a comparison", call. = FALSE)
    return(list(fit = object$fit, s = .sharing_exact_s(object$fit, s)))
  }
  if (is.null(model)) model <- object$winner
  if (!is.character(model) || length(model) != 1L || is.na(model) ||
      !model %in% names(object$candidates))
    stop("Select a named model with eligible tuning values; inspect scores and diagnostics", call. = FALSE)
  rows <- object$scores[object$scores$candidate == model, , drop = FALSE]
  if (is.null(s)) {
    chosen <- object$selected[object$selected$candidate == model, , drop = FALSE]
    if (!nrow(chosen)) stop("This model has no eligible tuning values; inspect scores and diagnostics", call. = FALSE)
    s <- chosen$lambda
  }
  # Check against requested values before reading a possibly failed full fit.
  requested <- .sharing_exact_s(list(lambda = rows$lambda), s)
  if (any(!rows$eligible[match(requested, rows$lambda)]))
    stop("Requested model/lambda is ineligible; inspect scores and diagnostics", call. = FALSE)
  fit <- object$fits[[model]][[".full"]]
  list(fit = fit, s = .sharing_exact_s(fit, requested))
}

#' Methods for Gaussian coefficient-sharing fits and comparisons
#'
#' @param object,x A result of [fit_sharing()] or [compare_sharing()].
#' @param s Numeric fitted tuning values. `NULL` returns the entire path for a
#'   direct fit and the model's selected point for a comparison. Values must
#'   match the fitted grid, allowing only relative floating-point roundoff.
#'   There is no interpolation or nearest-grid substitution. For a direct-fit
#'   coefficient plot, select one value if the path has several points.
#' @param model For a comparison, the name of a candidate model. `NULL` uses
#'   the CV winner. Requests for ineligible points fail explicitly.
#' @param newdata Data frame with predictor, population and, if declared,
#'   offset columns. Response and weight columns are not needed.
#' @param ... For `plot()`, optional `sub` (shown as the caption), `xlim`, and
#'   `ylim`, the last two in the units of the data, increasing, and zooming
#'   without removing data. Add `ggplot2` layers, scales, or a theme to change
#'   anything else. All methods reject other arguments.
#' @param digits Printed significant digits.
#' @param type Plot selected `"coefficients"` or `"cv"` scores.
#' @param term One predictor name for a coefficient plot. Required if more
#'   than one predictor is available.
#' @param models Optional candidate names for plotting; defaults to all
#'   candidates with eligible points. Selected coefficients use each model's
#'   own CV minimum. Population names must match across plotted models.
#' @param xlab,ylab,main Optional plot labels.
#' @return `coef()` and `predict()` return numeric matrices, one column per
#'   requested lambda. Coefficient rows use `population::term` labels and
#'   include population intercepts, with a full map in the `coefficient_map`
#'   attribute. Both matrices record their resolved `lambda` attribute.
#'   Coefficient matrices have a print method that shows the estimates without
#'   repeating their mapping metadata.
#'   `summary()` returns a data frame of numerical or comparison results.
#'   `plot()` returns a `ggplot` object, whose `data` holds the displayed values;
#'   a coefficient plot places populations at positions 1, 2, ... with small
#'   offsets by model, stored in the column `position`. Plotting requires the
#'   optional ggplot2 package. Like any `ggplot` object, the result draws when
#'   printed, so inside a loop or a function it needs an explicit `print()`.
#'   Candidates keep the names given to them, and each takes the color, line, and
#'   point of its kind of model: models with a fusion penalty share the fusion
#'   family, models with only a sparsity penalty the lasso family, and the
#'   unpenalized baselines the grays.
#'   No confidence intervals are implied. Statistical inference for these
#'   workflow objects is not currently supported.
#' @name sharing_methods
NULL

#' @rdname sharing_methods
#' @export
coef.sparsenal_sharing_fit <- function(object, s = NULL, ...) {
  .sharing_no_dots(...)
  selected <- .sharing_selection(object, s = s)
  b <- .coef_structured_model(selected$fit, selected$s)
  colnames(b) <- format(selected$s, digits = 17, trim = TRUE)
  attr(b, "lambda") <- selected$s
  attr(b, "coefficient_map") <- .structured_context(selected$fit)$coefficient_map
  class(b) <- c("sparsenal_sharing_coefficients", "matrix", "array")
  b
}

#' @rdname sharing_methods
#' @export
print.sparsenal_sharing_coefficients <- function(x, digits = 4, ...) {
  .sharing_no_dots(...)
  shown <- x
  attributes(shown) <- attributes(x)[c("dim", "dimnames")]
  print(shown, digits = digits)
  invisible(x)
}

#' @rdname sharing_methods
#' @export
coef.sparsenal_sharing_comparison <- function(object, model = NULL, s = NULL, ...) {
  .sharing_no_dots(...)
  selected <- .sharing_selection(object, model, s)
  coef.sparsenal_sharing_fit(structure(list(fit = selected$fit), class = "sparsenal_sharing_fit"), s = selected$s)
}

#' @rdname sharing_methods
#' @export
predict.sparsenal_sharing_fit <- function(object, newdata, s = NULL, ...) {
  .sharing_no_dots(...)
  selected <- .sharing_selection(object, s = s)
  prediction <- as.matrix(.predict_structured_model(selected$fit, newdata, selected$s))
  colnames(prediction) <- format(selected$s, digits = 17, trim = TRUE)
  attr(prediction, "lambda") <- selected$s
  prediction
}

#' @rdname sharing_methods
#' @export
predict.sparsenal_sharing_comparison <- function(object, newdata, model = NULL, s = NULL, ...) {
  .sharing_no_dots(...)
  selected <- .sharing_selection(object, model, s)
  predict.sparsenal_sharing_fit(structure(list(fit = selected$fit), class = "sparsenal_sharing_fit"),
    newdata, selected$s)
}

.sharing_fit_diagnostics <- function(fit) {
  if (!inherits(fit, "sparsenal_sharing_baseline")) return(sparsenal_diagnostics(fit))
  data.frame(sample = "full", lambda = 0, objective = fit$objective,
    residual = fit$audit$relative_stationarity, tolerance = fit$audit$tolerance,
    residual_type = "unpenalized weighted stationarity", certified = fit$certified,
    solver_route = "weighted QR", stringsAsFactors = FALSE)
}

.sharing_comparison_diagnostics <- function(object) {
  out <- object$ledger
  out$sample <- ifelse(out$stage == "full", "full", paste0("fold-", out$fold))
  out$check_passed <- out$certified_finite
  out$certified <- FALSE
  out$residual <- out$tolerance <- out$objective <- NA_real_
  out$residual_type <- out$solver_route <- NA_character_
  out$eligible <- FALSE
  for (id in names(object$candidates)) {
    scores <- object$scores[object$scores$candidate == id, ]
    rows <- which(out$candidate == id)
    out$eligible[rows] <- scores$eligible[match(out$lambda[rows], scores$lambda)]
    for (stage in unique(c(object$folds, ".full"))) {
      fit <- object$fits[[id]][[stage]]
      if (is.null(fit)) next
      d <- .sharing_fit_diagnostics(fit)
      rows <- which(out$candidate == id & if (stage == ".full") out$stage == "full" else
        out$stage == "fold" & !is.na(out$fold) & out$fold == stage)
      index <- match(out$native_lambda[rows], d$lambda)
      out$certified[rows] <- d$certified[index]
      for (column in c("residual", "tolerance", "objective", "residual_type", "solver_route"))
        out[[column]][rows] <- d[[column]][index]
    }
  }
  out
}

#' @rdname sharing_methods
#' @export
print.sparsenal_sharing_model <- function(x, ...) {
  .sharing_no_dots(...)
  cat("Gaussian sharing model:", x$mode, "\n")
  cat("Response:", x$response, "| Population:", x$population, "\n")
  cat("Predictors:", paste(x$predictors, collapse = ", "), "\n")
  cat(if (x$intercept) "Separate unpenalized intercepts\n" else "No intercepts\n")
  if (x$mode == "adaptive") cat(nrow(x$fusion[[1]]$edges), "declared population pairs; predictor-specific fusion\n")
  invisible(x)
}

#' @rdname sharing_methods
#' @export
summary.sparsenal_sharing_fit <- function(object, ...) {
  .sharing_no_dots(...)
  .sharing_fit_diagnostics(object$fit)
}

#' @rdname sharing_methods
#' @export
summary.sparsenal_sharing_comparison <- function(object, ...) {
  .sharing_no_dots(...)
  # Include models whose entire path failed, preserving their failure reasons.
  do.call(rbind, lapply(names(object$candidates), function(id) {
    row <- object$selected[object$selected$candidate == id, , drop = FALSE]
    if (!nrow(row)) {
      rows <- object$scores[object$scores$candidate == id, , drop = FALSE]
      row <- rows[1L, , drop = FALSE]
      row$lambda <- NA_real_
      row$failure_reason <- paste(unique(rows$failure_reason[nzchar(rows$failure_reason)]), collapse = "; ")
    }
    row$selected_model <- identical(id, object$winner)
    row
  }))
}

#' @rdname sharing_methods
#' @export
print.sparsenal_sharing_fit <- function(x, digits = 4, ...) {
  .sharing_no_dots(...)
  cat("Gaussian", x$model$mode, "fit |", x$nobs, "training observations\n")
  d <- summary(x)
  cat(sum(d$certified), "of", nrow(d), "points pass numerical checks\n")
  print(d[, c("lambda", "objective", "residual", "tolerance", "certified")], digits = digits, row.names = FALSE)
  invisible(x)
}

#' @rdname sharing_methods
#' @export
print.sparsenal_sharing_comparison <- function(x, digits = 4, ...) {
  .sharing_no_dots(...)
  cat("Gaussian sharing comparison |", length(unique(x$folds)), "common folds\n")
  cat("Selected model:", if (is.na(x$winner)) "none (no eligible point)" else x$winner, "\n")
  print(summary(x)[, c("candidate", "lambda", "cv_mse", "eligible", "selected_model")],
    digits = digits, row.names = FALSE)
  cat(sum(!x$ledger$certified_finite), "of", nrow(x$ledger), "fit checks excluded; inspect sparsenal_diagnostics(x, folds = TRUE)\n")
  cat("CV scores select the workflow; use independent assessment for its prediction error.\n")
  invisible(x)
}

#' @rdname sharing_methods
#' @export
infer.sparsenal_sharing_fit <- function(object, ...) {
  stop("Inference for the sharing workflow is not implemented; numerical checks do not establish uncertainty for selected models or groupings", call. = FALSE)
}

#' @rdname sharing_methods
#' @export
infer.sparsenal_sharing_comparison <- infer.sparsenal_sharing_fit

#' @rdname sharing_methods
#' @export
plot.sparsenal_sharing_fit <- function(x, s = NULL, term = NULL,
                                     xlab = NULL, ylab = NULL, main = NULL, ...) {
  .plot_require_ggplot2("sharing fits")
  selected <- .sharing_selection(x, s = s)
  if (length(selected$s) != 1L)
    stop("Select one fitted lambda with s for a coefficient plot", call. = FALSE)
  context <- .structured_context(selected$fit)
  if (is.null(term) && length(context$spec$predictors) == 1L) term <- context$spec$predictors
  if (!is.character(term) || length(term) != 1L || is.na(term) || !term %in% context$spec$predictors)
    stop("term must name one predictor", call. = FALSE)
  options <- .sn_plot_options(list(...))
  b <- coef(x, s = selected$s); map <- attr(b, "coefficient_map")
  rows <- which(map$term == term)
  d <- data.frame(population = map$population[rows], term = term, estimate = b[rows, 1],
                  position = seq_along(rows), row.names = NULL)
  j <- match(selected$s, selected$fit$lambda)
  if (!isTRUE(selected$fit$certified[j]))
    warning("This fitted point failed numerical checks; inspect sparsenal_diagnostics(x)", call. = FALSE)
  style <- .sn_methods[.sn_method_key(x$model), ]
  options$xlab <- if (is.null(xlab)) "Population" else xlab
  options$ylab <- if (is.null(ylab)) "Slope (response units / predictor unit)" else ylab
  options$main <- if (is.null(main)) paste("Predictor", term) else main
  ggplot2::ggplot(d, ggplot2::aes(x = .data$position, y = .data$estimate)) +
    ggplot2::geom_hline(yintercept = 0, colour = .sn_plot_colors[["rule"]], linetype = 3) +
    ggplot2::geom_point(colour = style$color, shape = style$shape, size = 2.4, na.rm = TRUE) +
    ggplot2::scale_x_continuous(breaks = d$position, labels = d$population,
      limits = c(0.5, nrow(d) + 0.5), minor_breaks = NULL) +
    .sn_plot_labs(options) + .sn_plot_limits(options) + .sn_plot_theme()
}

#' @rdname sharing_methods
#' @export
plot.sparsenal_sharing_comparison <- function(x, type = c("coefficients", "cv"),
                                            term = NULL, models = NULL,
                                            xlab = NULL, ylab = NULL, main = NULL, ...) {
  .plot_require_ggplot2("sharing comparisons")
  type <- match.arg(type)
  if (is.null(models)) models <- x$selected$candidate
  if (!is.character(models) || !length(models) || anyNA(models) || anyDuplicated(models) ||
      any(!models %in% x$selected$candidate))
    stop("models must name candidates with eligible tuning values", call. = FALSE)
  options <- .sn_plot_options(list(...))
  styles <- .sn_model_styles(vapply(x$candidates[models], .sn_method_key, character(1)))
  # Common limits merge the scales into one legend, although not every layer
  # shows every model.
  scale_args <- function(column) list(name = NULL, limits = models, breaks = models,
    values = stats::setNames(styles[[column]], models))
  color_scale <- do.call(ggplot2::scale_colour_manual, scale_args("color"))
  shape_scale <- do.call(ggplot2::scale_shape_manual, scale_args("shape"))
  if (type == "cv") {
    d <- x$scores[x$scores$candidate %in% models, , drop = FALSE]
    positive <- d$lambda[d$lambda > 0]
    if (!length(positive)) stop("A CV path plot needs at least one penalized model", call. = FALSE)
    if (!is.null(options$xlim) && any(options$xlim <= 0))
      stop("xlim must be positive on this logarithmic axis", call. = FALSE)
    # A nonfinite score stays as a gap: excluded points are not bridged by a line.
    shown <- d
    shown$cv_mse[!is.finite(shown$cv_mse)] <- NA_real_
    baseline <- vapply(split(d$lambda, d$candidate), function(l) all(l == 0), logical(1))
    flat <- shown[shown$candidate %in% names(baseline)[baseline], , drop = FALSE]
    path <- shown[shown$lambda > 0, , drop = FALSE]
    path <- path[order(path$candidate, path$lambda), , drop = FALSE]
    options$xlab <- if (is.null(xlab)) "Regularization strength (log scale)" else xlab
    options$ylab <- if (is.null(ylab)) "Cross-validation mean squared error" else ylab
    options$main <- main
    ylim <- if (is.null(options$ylim)) range(d$cv_mse[d$eligible]) else options$ylim
    xlim <- if (is.null(options$xlim)) NULL else log10(options$xlim)
    p <- ggplot2::ggplot(d, ggplot2::aes(x = .data$lambda, y = .data$cv_mse,
        colour = .data$candidate, linetype = .data$candidate)) +
      ggplot2::geom_line(data = path, linewidth = 0.85, na.rm = TRUE) +
      ggplot2::geom_point(data = path, ggplot2::aes(shape = .data$candidate),
        size = 2, na.rm = TRUE)
    if (nrow(flat))
      p <- p + ggplot2::geom_hline(data = flat, ggplot2::aes(yintercept = .data$cv_mse,
        colour = .data$candidate, linetype = .data$candidate),
        linewidth = 0.55, na.rm = TRUE)
    return(p + ggplot2::scale_x_log10() + color_scale + shape_scale +
      do.call(ggplot2::scale_linetype_manual, scale_args("linetype")) +
      .sn_plot_labs(options) + ggplot2::coord_cartesian(xlim = xlim, ylim = ylim) +
      .sn_plot_theme())
  }
  predictors <- Reduce(intersect, lapply(x$candidates[models], `[[`, "predictors"))
  if (is.null(term) && length(predictors) == 1L) term <- predictors
  if (!is.character(term) || length(term) != 1L || is.na(term) || !term %in% predictors)
    stop("term must name one predictor common to the plotted models", call. = FALSE)
  contexts <- lapply(models, function(id) .structured_context(x$fits[[id]][[".full"]]))
  populations <- contexts[[1]]$levels
  if (!all(vapply(contexts, function(c) setequal(c$levels, populations), logical(1))))
    stop("Plotted models must use the same population names", call. = FALSE)
  offsets <- if (length(models) == 1L) 0 else seq(-.2, .2, length.out = length(models))
  d <- do.call(rbind, lapply(seq_along(models), function(i) {
    b <- coef(x, model = models[i]); map <- attr(b, "coefficient_map")
    rows <- which(map$term == term); rows <- rows[match(populations, map$population[rows])]
    data.frame(candidate = models[i], population = populations, term = term,
               estimate = b[rows, 1], position = seq_along(populations) + offsets[i],
               row.names = NULL)
  }))
  options$xlab <- if (is.null(xlab)) "Population" else xlab
  options$ylab <- if (is.null(ylab)) "Slope (response units / predictor unit)" else ylab
  options$main <- if (is.null(main)) paste("Predictor", term) else main
  ggplot2::ggplot(d, ggplot2::aes(x = .data$position, y = .data$estimate,
      colour = .data$candidate, shape = .data$candidate)) +
    ggplot2::geom_hline(yintercept = 0, colour = .sn_plot_colors[["rule"]], linetype = 3) +
    ggplot2::geom_point(size = 2.4, na.rm = TRUE) +
    ggplot2::scale_x_continuous(breaks = seq_along(populations), labels = populations,
      limits = c(0.5, length(populations) + 0.5), minor_breaks = NULL) +
    color_scale + shape_scale +
    .sn_plot_labs(options) + .sn_plot_limits(options) + .sn_plot_theme()
}
