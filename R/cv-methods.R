# S3 methods for `cv.sparsenal` objects produced by `cv.sparsenal()`.
#
# All four methods resolve a tuning value `s` (either the character labels
# "lambda.1se"/"lambda.min", or a numeric lambda) to a concrete lambda value
# and then delegate to the corresponding `sparsenal` method on the stored
# full-data fit (`object$sparsenal.fit`). Prediction/coefficient extraction is
# never reimplemented here.

# Resolve `s` to a numeric lambda. Character "lambda.min"/"lambda.1se" map to
# the stored selected values; numeric is used as-is (nearest-column matching is
# handled downstream by predict.sparsenal/coef.sparsenal).
cv_resolve_s <- function(object, s) {
  if (is.character(s)) {
    s <- match.arg(s, c("lambda.1se", "lambda.min"))
    return(object[[s]])
  }
  as.numeric(s)
}

#' Extract coefficients from a cross-validated sparsenal fit
#'
#' @param object a `cv.sparsenal` object.
#' @param s the value of `lambda` at which coefficients are extracted. Either a
#'   character label, `"lambda.1se"` (default) or `"lambda.min"`, or a numeric
#'   lambda value.
#' @param ... passed to [coef.sparsenal()].
#' @return a one-column coefficient matrix with rows `(Intercept)` and
#'   predictors.
#' @export
coef.cv.sparsenal <- function(object, s = c("lambda.1se", "lambda.min"), ...) {
  lam <- cv_resolve_s(object, s)
  stats::coef(object$sparsenal.fit, s = lam, ...)
}

#' Predict from a cross-validated sparsenal fit
#'
#' @param object a `cv.sparsenal` object.
#' @param newx,newdata new design matrix or, for a model fitted with a formula, a
#'   data frame, given as either argument; see [predict.sparsenal()].
#' @param s the value of `lambda` at which predictions are made. Either a
#'   character label, `"lambda.1se"` (default) or `"lambda.min"`, or a numeric
#'   lambda value.
#' @param ... passed to [predict.sparsenal()] (e.g. `type`).
#' @return matrix of predictions.
#' @export
predict.cv.sparsenal <- function(object, newx,
                                 s = c("lambda.1se", "lambda.min"), newdata = NULL, ...) {
  if (!is.null(newdata)) newx <- newdata
  lam <- cv_resolve_s(object, s)
  stats::predict(object$sparsenal.fit, newx, s = lam, ...)
}

#' Print a cross-validated sparsenal fit
#'
#' @param x a `cv.sparsenal` object.
#' @param ... ignored.
#' @details Identifies the validation method, measure direction, and the
#'   standard-error calculation. `lambda.min` is the best eligible mean measure
#'   (maximum for AUC); `lambda.1se` is the largest tuning value within one
#'   standard error of the best, using the SE at the best point. SSL's tuning
#'   value is `lambda0`. The stored selections and activity counts are retained.
#'   K-fold SEs describe variation across held-out folds; ALO SEs use variation
#'   across observations. ALO AUC stores zero SE by convention, not as an
#'   uncertainty estimate. These SEs are not confidence intervals.
#' @return The CV object, invisibly.
#' @method print cv.sparsenal
#' @export
print.cv.sparsenal <- function(x, ...) {
  info <- .cv_display_info(x)
  activity <- .fit_activity_info(x$sparsenal.fit)
  cat(info$title, " for sparsenal (", x$sparsenal.fit$family, " / ",
      if (is.null(x$sparsenal.fit$terms)) x$sparsenal.fit$penalty %||% "lasso" else .terms_label(x$sparsenal.fit), .ridge_label(x$sparsenal.fit), ")\n", sep = "")
  .formula_line(x$sparsenal.fit)
  cat("Measure: ", x$name, " (", info$direction, ")\n", sep = "")
  idx <- as.integer(x$index[c("min", "1se")])
  tab <- data.frame(signif(c(x$lambda.min, x$lambda.1se), 4), check.names = FALSE)
  names(tab) <- info$tuning
  tab[["Path point"]] <- idx
  tab[["Mean measure"]] <- signif(x$cvm[idx], 4)
  tab[[info$se_label]] <- signif(x$cvsd[idx], 4)
  tab[[activity$label]] <- x$nzero[idx]
  rownames(tab) <- c("lambda.min", "lambda.1se")
  print(tab)
  cat("  lambda.min: best eligible mean measure (", info$direction, ").\n", sep = "")
  cat("  lambda.1se: largest ", info$tuning,
      " within 1 SE of the best, using the SE at lambda.min.\n", sep = "")
  if (isTRUE(x$lambda.min == x$lambda.1se))
    cat("  Both rules select the same fitted path point.\n")
  cat(" ", info$se_note, "\n", sep = "")
  if (!(identical(x$method, "alo") && identical(x$type.measure, "auc")))
    cat("  Mean +/- 1 SE is not a confidence interval.\n")
  cat(" ", activity$note, "\n", sep = "")
  if (!is.null(x$eligible))
    cat(sprintf("  Eligible for selection: %d/%d path points.\n",
                sum(x$eligible %in% TRUE), length(x$lambda)))
  fs <- x$workflow_spec$fold_stop
  if (isTRUE(fs$stopped))
    cat(sprintf("  Training folds fitted on the first %d of %d path points (fold.stop); later points have no fold estimate.\n",
                as.integer(fs$fitted), length(x$lambda)))
  invisible(x)
}

#' Plot a cross-validation curve for a sparsenal fit
#'
#' @param x a `cv.sparsenal` object.
#' @param sign.lambda either `1` (default) or `-1`; multiplies the natural log
#'   of the tuning value on the x-axis. SSL uses `lambda0`.
#' @param term one term of the model, to plot its effect in place of the curve:
#'   the text of the term, such as `"fuse(age)"`, the name of its variable, or
#'   its position. See [plot_terms].
#' @param s the value of lambda for `term`, `"lambda.1se"` (default),
#'   `"lambda.min"` or a number.
#' @param map,by for a `fuse()` term with regions as levels, a map and the name
#'   of its column with the levels. See [plot_terms].
#' @param ... overrides for `main`, `sub` (shown as the caption), `xlab`, `ylab`,
#'   `xlim`, and `ylim`. Limits zoom without removing data and must be
#'   increasing. Other arguments are rejected; change anything else by adding
#'   `ggplot2` layers, scales, or a theme to the returned object.
#' @details Points are the stored mean validation measures; bars use the stored
#'   mean plus/minus one SE. The caption identifies the SE basis and explicitly
#'   identifies the fixed-zero convention for ALO AUC. Solid and dashed vertical
#'   lines mark `lambda.min` and `lambda.1se`; a single dotted line marks a
#'   coincident selection. The legend identifies the selected values.
#'   The top axis labels the stored activity count as defined by
#'   [print.sparsenal()]. Missing curve entries are omitted without interpolation.
#'   No fit or selection is recomputed.
#' @return A `ggplot` object, whose `data` holds one row per path point, including
#'   points with missing measures. Plotting requires the optional ggplot2 package.
#'   Like any `ggplot` object, the result draws when printed, so inside a loop or a
#'   function it needs an explicit `print()`.
#' @examples
#' set.seed(1)
#' x <- matrix(rnorm(300), 50, 6)
#' y <- x[, 1] - x[, 2] + rnorm(50)
#' cvfit <- cv.sparsenal(x, y, penalty = "lasso", nfolds = 3, nlambda = 10)
#' if (requireNamespace("ggplot2", quietly = TRUE) &&
#'     utils::packageVersion("ggplot2") >= "3.5.0") plot(cvfit)
#' @method plot cv.sparsenal
#' @export
plot.cv.sparsenal <- function(x, sign.lambda = 1, term = NULL, s = c("lambda.1se", "lambda.min"),
                              map = NULL, by = NULL, ...) {
  .plot_require_ggplot2("cross-validation results")
  if (.plot_one_term(term, s, map, by)) return(.plot_cv_term(x, s, term, map, by, list(...)))
  if (!is.numeric(sign.lambda) || length(sign.lambda) != 1L ||
      is.na(sign.lambda) || !sign.lambda %in% c(-1, 1))
    stop("sign.lambda must be 1 or -1", call. = FALSE)
  info <- .cv_display_info(x)
  loglam <- sign.lambda * log(x$lambda)
  finite_limits <- c(x$cvlo, x$cvup, x$cvm)
  finite_limits <- finite_limits[is.finite(finite_limits)]
  if (!length(finite_limits)) stop("No finite validation measures to plot", call. = FALSE)
  fit <- x$sparsenal.fit
  xlab <- paste0(if (sign.lambda < 0) "-" else "", "log(", info$tuning,
                ") (natural log; ", if (sign.lambda > 0) "larger" else "smaller", " = stronger penalty)")
  options <- .sn_plot_options(list(...), list(
    main = paste0(info$title, ": ", .sn_fit_description(fit)),
    sub = info$error_note, xlab = xlab,
    ylab = paste0(x$name, " (", info$direction, ")")))

  d <- data.frame(lambda = x$lambda, x = loglam, cvm = x$cvm, cvlo = x$cvlo,
                  cvup = x$cvup, nzero = as.numeric(x$nzero))
  bars <- d[is.finite(d$x) & is.finite(d$cvlo) & is.finite(d$cvup), , drop = FALSE]
  dots <- d[is.finite(d$x) & is.finite(d$cvm), , drop = FALSE]
  labels <- .cv_selection_labels(x)
  same <- length(labels) == 1L
  values <- if (same) x$lambda.min else c(x$lambda.min, x$lambda.1se)
  selections <- data.frame(x = sign.lambda * log(values),
                           selection = factor(labels, levels = labels))
  penalty_color <- .sn_method_color(fit)
  nl <- length(x$lambda)
  at <- unique(round(seq.int(1, nl, length.out = min(nl, 5))))
  ggplot2::ggplot(d, ggplot2::aes(x = .data$x)) +
    ggplot2::geom_linerange(data = bars, ggplot2::aes(ymin = .data$cvlo, ymax = .data$cvup),
      colour = .sn_plot_colors[["neutral_light"]], linewidth = 0.4) +
    ggplot2::geom_point(data = dots, ggplot2::aes(y = .data$cvm),
      colour = penalty_color, size = 1.5) +
    ggplot2::geom_vline(data = selections, ggplot2::aes(xintercept = .data$x,
      linetype = .data$selection), colour = .sn_plot_colors[["ink"]], linewidth = 0.6,
      na.rm = TRUE) +
    ggplot2::scale_linetype_manual(name = NULL, breaks = labels,
      values = stats::setNames(if (same) "dotted" else c("solid", "dashed"), labels),
      guide = ggplot2::guide_legend(ncol = 1)) +
    ggplot2::scale_x_continuous(sec.axis = .sn_top_axis(loglam[at], x$nzero[at],
      .fit_activity_info(fit)$axis_label)) +
    .sn_top_axis_guide() + .sn_plot_labs(options) + .sn_plot_limits(options) + .sn_plot_theme()
}
