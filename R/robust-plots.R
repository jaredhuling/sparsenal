#' Plot Huber tuning and residual diagnostics
#'
#' The cross-validation plot shows the normalized heldout Huber loss for each
#' eligible alpha. Its caption records candidates excluded by numerical checks.
#' Residual plots show the original response residuals and the Huber thresholds.
#' Residuals outside the thresholds still contribute to the fit, with a bounded
#' residual score. They are not classified as contaminated observations.
#' Points and curves take the color of the fit's penalty; point shapes separate
#' the loss regions, and grays mark omitted rows and reference lines.
#'
#' @param x A `sparsenal_robust_fit` or `sparsenal_robust_cv` object.
#' @param type For a fit, `"residuals"` plots residuals against fitted values and
#'   `"score"` plots the unweighted Huber score against residuals. For a CV
#'   object, `"cv"` plots tuning scores; the other choices use its final fit.
#' @param response_label Response name with units, used in axis labels.
#' @param ... Reserved; unused arguments are rejected.
#' @return A `ggplot2` object. Plotting requires the optional ggplot2 package.
#' @details The score plot displays `clip(residual, -delta, delta)` before
#'   observation weights are applied. Zero-weight rows are labeled as omitted.
#'   No confidence intervals or inferential outlier classifications are provided.
#' @examples
#' set.seed(3)
#' x <- matrix(rnorm(90), 30, 3)
#' y <- x[, 1] + rnorm(30, sd = 0.3)
#' fit <- fit_robust(x, y, lambda = 0.3, delta = 0.8)
#' if (requireNamespace("ggplot2", quietly = TRUE) &&
#'     utils::packageVersion("ggplot2") >= "3.5.0") plot(fit)
#' @name robust_plots
NULL

.robust_plot_dependency <- function() {
  .plot_require_ggplot2("robust fits")
}

.robust_response_label <- function(x) {
  if (!is.character(x) || length(x) != 1L || is.na(x) || !nzchar(x))
    stop("response_label must be one nonempty string", call. = FALSE)
  x
}

#' @rdname robust_plots
#' @export
plot.sparsenal_robust_fit <- function(x, type = c("residuals", "score"),
                                     response_label = "Response", ...) {
  .robust_no_dots(...)
  .robust_plot_dependency()
  type <- match.arg(type)
  response_label <- .robust_response_label(response_label)
  if (!identical(x$status, "validated_numerically"))
    stop("plotting is blocked because the original-Huber audit did not pass", call. = FALSE)
  if (is.null(x$residual)) stop("refit to obtain stored residual diagnostics", call. = FALSE)
  d <- data.frame(fitted = x$fitted, residual = x$residual,
    score = pmax(-x$delta, pmin(x$delta, x$residual)),
    contribution = ifelse(x$weights == 0, "Omitted: zero weight",
      ifelse(abs(x$residual) > x$delta, "Bounded residual score", "Quadratic loss region")))
  # Both loss regions belong to the fit's method; the point shape separates them.
  method_color <- .sn_method_color(x)
  colors <- c("Quadratic loss region" = method_color,
    "Bounded residual score" = method_color,
    "Omitted: zero weight" = .sn_plot_colors[["neutral"]])
  shapes <- c("Quadratic loss region" = 16, "Bounded residual score" = 17,
    "Omitted: zero weight" = 4)
  threshold <- sprintf("Dashed lines: Huber thresholds at +/- %.3g response units.", x$delta)
  if (type == "residuals") {
    p <- ggplot2::ggplot(d, ggplot2::aes(.data$fitted, .data$residual)) +
      ggplot2::geom_hline(yintercept = 0, colour = .sn_plot_colors[["neutral_light"]]) +
      ggplot2::geom_hline(yintercept = c(-x$delta, x$delta),
        linetype = 2, colour = .sn_plot_colors[["neutral_dark"]]) +
      ggplot2::geom_point(ggplot2::aes(colour = .data$contribution,
        shape = .data$contribution), alpha = 0.75, size = 2) +
      ggplot2::labs(title = .sn_method_title("Residuals and the Huber threshold", x),
        x = paste0("Fitted ", response_label),
        y = paste0("Observed minus fitted ", response_label),
        caption = .sn_wrap_text(c(threshold, "Large residuals retain bounded contributions; these labels are not outlier tests.")))
  } else {
    p <- ggplot2::ggplot(d, ggplot2::aes(.data$residual, .data$score)) +
      ggplot2::geom_abline(intercept = 0, slope = 1, colour = .sn_plot_colors[["rule"]], linetype = 3) +
      ggplot2::geom_hline(yintercept = c(-x$delta, x$delta),
        linetype = 2, colour = .sn_plot_colors[["neutral_dark"]]) +
      ggplot2::geom_point(ggplot2::aes(colour = .data$contribution,
        shape = .data$contribution), alpha = 0.75, size = 2) +
      ggplot2::labs(title = .sn_method_title("The residual contribution is bounded", x),
        x = paste0("Observed minus fitted ", response_label),
        y = "Huber residual score (response units, before weights)",
        caption = .sn_wrap_text(c(threshold, "Dotted diagonal: the squared-loss residual score. Predictor magnitude can still amplify influence.")))
  }
  p + ggplot2::scale_colour_manual(values = colors) + ggplot2::scale_shape_manual(values = shapes) +
    ggplot2::labs(colour = NULL, shape = NULL) + .sn_plot_theme()
}

#' @rdname robust_plots
#' @export
plot.sparsenal_robust_cv <- function(x, type = c("cv", "residuals", "score"),
                                    response_label = "Response", ...) {
  .robust_no_dots(...)
  .robust_plot_dependency()
  type <- match.arg(type)
  if (type != "cv") {
    if (is.null(x$final_fit)) stop("no final robust fit is available", call. = FALSE)
    return(plot.sparsenal_robust_fit(x$final_fit, type, response_label))
  }
  d <- x$cv_table
  d <- d[order(d$alpha), , drop = FALSE]
  n_failed <- sum(!d$eligible)
  if (!any(d$eligible))
    stop("no alpha passed every fold; inspect sparsenal_diagnostics(x, folds = TRUE)", call. = FALSE)
  # Keep NA scores in the line data so excluded intermediate candidates are
  # not silently bridged as if they had been evaluated successfully.
  method_color <- .sn_method_color(x)
  p <- ggplot2::ggplot(d, ggplot2::aes(.data$alpha, .data$mean_normalized_huber)) +
    ggplot2::geom_line(colour = method_color, linewidth = 0.85, na.rm = TRUE) +
    ggplot2::geom_point(colour = method_color, size = 2.4, na.rm = TRUE) +
    ggplot2::scale_x_log10() +
    ggplot2::labs(title = .sn_method_title("Cross-validation", x),
      subtitle = "Smaller heldout loss is better; larger alpha means stronger regularization",
      x = "Scale-normalized penalty fraction alpha (log scale)",
      y = "Mean normalized Huber loss on heldout rows",
      caption = .sn_wrap_text(sprintf(paste0("%d of %d candidates failed at least one fold and are excluded.\n",
        "Each fold estimates its scale using only its training rows; kappa = %.3g is fixed."),
        n_failed, nrow(d), x$kappa))) +
    .sn_plot_theme()
  if (is.finite(x$selected_alpha))
    p <- p + ggplot2::geom_vline(xintercept = x$selected_alpha,
      linetype = 2, colour = .sn_plot_colors[["neutral_dark"]]) +
      ggplot2::labs(subtitle = paste0("Selected alpha = ", format(x$selected_alpha),
        "; smaller heldout loss is better"))
  if (!is.null(x$range))
    p <- p + ggplot2::labs(caption = .sn_wrap_text(c(p$labels$caption,
      paste0("Tuning range: ", .robust_range_label(x$range), "."))))
  p
}
