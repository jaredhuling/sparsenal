# Path columns for s by nearest match to the fitted lambda; s must be finite
# and nonnegative, since a nearest match would otherwise accept any value.
.lambda_columns <- function(object, s) {
  if (is.null(s)) return(seq_along(object$lambda))
  if (!is.numeric(s) || !length(s) || any(!is.finite(s)) || any(s < 0))
    stop("s must be finite nonnegative lambda value(s).", call. = FALSE)
  .nearest_lambda(object$lambda, s)
}

# Index of the fitted lambda nearest each value of s. A value farther than
# 1e-8 (relative) from every fitted lambda is matched to the nearest one with
# a warning that names the value used; values on the path (lambda.min,
# lambda.1se, or object$lambda itself) match silently.
.nearest_lambda <- function(lambda, s) {
  k <- vapply(as.numeric(s), function(v) which.min(abs(lambda - v)), integer(1))
  off <- abs(lambda[k] - s) > 1e-8 * pmax(abs(s), .Machine$double.xmin)
  if (any(off))
    warning(sprintf("s = %s %s not on the fitted path; using the nearest fitted lambda %s",
      paste(format(s[off], digits = 6), collapse = ", "), if (sum(off) > 1L) "are" else "is",
      paste(format(lambda[k[off]], digits = 6), collapse = ", ")), call. = FALSE)
  k
}

#' Extract coefficients from a sparsenal fit
#' @param object a `sparsenal` object.
#' @param s optional lambda value(s) to select columns. Each value is matched to
#'   the nearest fitted lambda, with a warning when it is not on the path.
#' @param ... ignored.
#' @return a matrix with rows `(Intercept)` and predictors.
#' @export
coef.sparsenal <- function(object, s = NULL, ...) {
  cols <- .lambda_columns(object, s)
  out <- rbind(object$a0[cols], object$beta[, cols, drop = FALSE])
  rownames(out) <- c("(Intercept)",
                     if (!is.null(rownames(object$beta))) rownames(object$beta)
                     else paste0("V", seq_len(nrow(object$beta))))
  out
}

#' Predict from a sparsenal fit
#' @param object a `sparsenal` object.
#' @param newx,newdata new design matrix or, for a model fitted with a formula, a
#'   data frame with its variables, given as either argument. Predictions are
#'   missing for rows with missing values, and a level of a factor that is not
#'   in the training data is an error. Required for `type = "link"`, `"response"`,
#'   and `"class"`; ignored (and may be omitted) for `"coefficients"` and
#'   `"nonzero"`.
#'   Sparse designs use sparse multiplication; only the resulting prediction
#'   matrix is materialized. Zero-row designs return a zero-row matrix.
#' @param s optional lambda value(s); defaults to the whole path. Columns are
#'   selected by nearest match to the fitted `lambda`.
#' @param newoffset optional offset vector for the prediction rows. Required to
#'   reproduce fitted linear predictors for a model trained with an offset;
#'   the default is zero.
#' @param type one of `"link"` (default, linear predictor), `"response"`
#'   (inverse-link / mean scale; identical to `"link"` for Gaussian fits),
#'   `"coefficients"` (the coefficient matrix at the selected lambda(s), as from
#'   [coef.sparsenal]), `"nonzero"` (a list, one element per selected lambda, of
#'   the indices of the nonzero predictors), or `"class"` (binomial fits only:
#'   the 0/1 label from thresholding the response at 0.5).
#' @param ... ignored.
#' @return For `"link"`, `"response"`, and `"class"`: a numeric matrix
#'   (`nrow(newx)` x number of selected lambda). For `"coefficients"`: a matrix
#'   with an `(Intercept)` row over the predictor rows. For `"nonzero"`: a named
#'   list of integer index vectors, one per selected lambda.
#' @export
predict.sparsenal <- function(object, newx, s = NULL, newoffset = NULL,
                              type = c("link", "response",
                                       "coefficients", "nonzero", "class"), newdata = NULL, ...) {
  type <- match.arg(type)
  cols <- .lambda_columns(object, s)

  if (type == "coefficients") return(coef(object, s = s))
  if (type == "nonzero") {
    nz <- lapply(cols, function(j) which(object$beta[, j] != 0))
    names(nz) <- as.character(object$lambda[cols])
    return(nz)
  }

  if (!is.null(object$fit_spec$capability))
    .require_capability(object$fit_spec$capability,"predict")
  if (!is.null(newdata)) newx <- newdata
  if (is.data.frame(newx) && !is.null(object$design))
    return(.formula_predict(object, newx, newoffset, function(x, offset)
      predict.sparsenal(object, x, s = s, newoffset = offset, type = type)))

  newx <- .validate_x(newx, preserve_sparse = TRUE, allow_empty_rows = TRUE)
  if (ncol(newx) != nrow(object$beta))
    stop(sprintf("newx has %d columns but the model was fit on %d predictors",
                 ncol(newx), nrow(object$beta)), call. = FALSE)
  # Materialize only the n_new x selected-lambda result, never a dense n_new x p
  # copy of the input. Keep the public prediction return type a base matrix.
  eta <- if (isTRUE(object$fit_spec$free_recovery))
    .free_predict(newx, object$beta[, cols, drop = FALSE], object$a0[cols]) else
    .sweep_cols(.xbeta(newx, object$beta[, cols, drop = FALSE]), object$a0[cols], "+")
  if (!is.null(newoffset)) {
    newoffset <- as.numeric(newoffset)
    if (length(newoffset) != nrow(newx))
      stop(sprintf("newoffset has length %d but newx has %d rows",
                   length(newoffset), nrow(newx)), call. = FALSE)
    eta <- eta + newoffset
  }

  # Family check for "class" MUST precede any linkinv computation: a Gaussian
  # fit has object$link == NULL, so fam_fun(object$link) would be gaussian(NULL)
  # and raise an opaque "NULL link" error instead of the intended message.
  if (type == "class" && !identical(object$family, "binomial"))
    stop("type = 'class' is only available for binomial family fits")

  if (type == "link" || (type == "response" && is.null(object$link)))
    return(eta)

  fam <- object$fit_spec$family %||% get(object$family,envir=asNamespace("stats"))(object$link)
  mu <- fam$linkinv(eta)
  if (type == "response") return(mu)

  1 * (mu > 0.5)   # type == "class", family already verified binomial
}

`%||%` <- function(a, b) if (is.null(a)) b else a

#' Deviance of a sparsenal fit
#' @param object a `sparsenal` object.
#' @param ... ignored.
#' @return the per-lambda deviance evaluated at the returned coefficients.
#'   Older fits may lack this field and return NA with a warning.
#' @export
deviance.sparsenal <- function(object, ...) {
  if (is.null(object$deviance)) {
    warning(sprintf(
      "deviance is not available for penalty '%s' fits yet; returning NA.",
      object$penalty %||% "unknown"), call. = FALSE)
    return(rep(NA_real_, length(object$lambda)))
  }
  object$deviance
}

#' Print a sparsenal fit
#' @param x a `sparsenal` object.
#' @param digits significant digits for lambda.
#' @param ... ignored.
#' @details Activity counts retain the stored `df` values. For group-fused
#'   fits these count active rows of `D %*% beta`, except when every row of
#'   `D` has a single nonzero entry (as for [overlap_group_matrix()]), where
#'   they count active coefficients; other supported penalties
#'   report active coefficients, excluding the intercept. Numerical activity
#'   cutoffs depend on the fitting route. These are not effective degrees of
#'   freedom. Training deviance explained is `100 * (1 - deviance / nulldev)`;
#'   it is not held-out predictive performance. Numerical certificates and
#'   unavailable diagnostics are reported separately.
#' @return The fitted object, invisibly.
#' @method print sparsenal
#' @export
print.sparsenal <- function(x, digits = 4, ...) {
  activity <- .fit_activity_info(x)
  cat(sprintf("sparsenal fit: family = %s, penalty = %s%s\n", x$family, if (is.null(x$terms)) x$penalty %||% "lasso" else .terms_label(x),
              if (identical(x$overlap, "direct")) ", overlap = direct" else .ridge_label(x)))
  .formula_line(x)
  cat(sprintf("  %d coefficients (excluding intercept), %d fitted path points\n",
              nrow(x$beta), length(x$lambda)))
  tab <- data.frame(signif(x$lambda, digits), check.names = FALSE)
  names(tab) <- .fit_tuning_name(x)
  tab[[activity$label]] <- x$df
  pd <- .fit_training_deviance(x)
  if (!is.null(pd)) tab[["Training deviance explained (%)"]] <- round(pd, 2)
  print(tab, row.names = FALSE)
  cat(" ", activity$note, "\n", sep = "")
  if (!is.null(pd))
    cat("  Training deviance explained compares this fit with the null model on the training data.\n")
  .print_fit_certificate(x)
  invisible(x)
}

#' Summarize a sparsenal fit
#' @param object a `sparsenal` or `sparsenal_cox` object.
#' @param s optional value of lambda. The default describes the whole path; with
#'   `s`, the result is the summary of the model at that value, as for
#'   [summary.cv.sparsenal()].
#' @param ... ignored.
#' @details Uses the activity-count and training-deviance definitions in
#'   [print.sparsenal()]. Numerical certification is distinct from statistical
#'   uncertainty and out-of-sample predictive accuracy.
#' @return the object, invisibly, or with `s` an object of class
#'   `sparsenal_model_summary`.
#' @method summary sparsenal
#' @export
summary.sparsenal <- function(object, s = NULL, ...) {
  if (!is.null(s)) return(.model_summary(object, s))
  activity <- .fit_activity_info(object)
  cat(sprintf("sparsenal fit: family = %s, penalty = %s%s\n", object$family, if (is.null(object$terms)) object$penalty %||% "lasso" else .terms_label(object),
              if (identical(object$overlap, "direct")) ", overlap = direct" else .ridge_label(object)))
  .formula_line(object)
  cat(sprintf("  %d coefficients x %d path points; %s in [%.4g, %.4g]\n",
              nrow(object$beta), length(object$lambda), .fit_tuning_name(object),
              min(object$lambda), max(object$lambda)))
  cat(sprintf("  %s in [%d, %d]\n", activity$label, min(object$df), max(object$df)))
  cat(" ", activity$note, "\n", sep = "")
  pd <- .fit_training_deviance(object)
  if (!is.null(pd) && any(is.finite(pd)))
    cat(sprintf("  Training deviance explained (%% of null deviance): [%.1f, %.1f]\n",
                min(pd, na.rm = TRUE), max(pd, na.rm = TRUE)))
  .print_fit_certificate(object)
  if (length(object$certified) && any(object$certified %in% FALSE)) {
    reasons <- object$stopping_reason[object$certified %in% FALSE]
    if (length(reasons)) {
      cat("  Stopping reasons for path points without a passed certificate:\n")
      print(table(reasons, useNA = "ifany"))
    }
  }
  invisible(object)
}

#' @rdname summary.sparsenal
#' @method summary sparsenal_cox
#' @export
summary.sparsenal_cox <- function(object, s = NULL, ...) {
  if (!is.null(s)) return(.model_summary(object, s))
  print(object)
}

#' Plot coefficient paths of a sparsenal fit
#' @param x a `sparsenal` object.
#' @param xvar the x-axis: `"lambda"` (natural log of the tuning parameter),
#'   `"norm"` (sum of absolute coefficients), or `"dev"` (fraction of training
#'   null deviance explained).
#' @param label if `TRUE`, label coefficients nonzero at the smallest fitted
#'   tuning value, at that path point. Uses coefficient names when available,
#'   otherwise indices. This also handles increasing SSL grids.
#' @param term one term of the model, to plot its effect in place of the paths:
#'   the text of the term, such as `"fuse(age)"`, the name of its variable, or
#'   its position. See [plot_terms].
#' @param s the value of lambda for `term`.
#' @param map,by for a `fuse()` term with regions as levels, a map and the name
#'   of its column with the levels. See [plot_terms].
#' @param ... overrides for `main`, `sub` (shown as the caption), `xlab`, `ylab`,
#'   `xlim`, and `ylim`. Limits zoom without removing data and must be
#'   increasing. Other arguments are rejected; change anything else by adding
#'   `ggplot2` layers, scales, or a theme to the returned object.
#' @details Each line is one coefficient on its returned model scale; the
#'   intercept is omitted. A coefficient that is zero along the whole path has no
#'   line of its own and lies on the horizontal line at zero. Colors and line
#'   types separate crossing lines, and `label = TRUE` writes the names of the
#'   coefficients at the ends of the lines. The colors come from a palette
#'   that no method uses, so they say nothing about the method. The labeled top axis uses
#'   the activity-count definition in [print.sparsenal()]. SSL uses `lambda0` as
#'   its tuning parameter. No fit or tuning selection is recomputed.
#' @return A `ggplot` object, whose `data` holds one row per path point for each
#'   coefficient that is nonzero somewhere on the path. Lines join points in path
#'   order, so a line can turn back where `xvar` does not change monotonically
#'   along the path. Plotting requires the optional ggplot2 package. Like any `ggplot`
#'   object, the result draws when printed, so inside a loop or a function it
#'   needs an explicit `print()`.
#' @examples
#' set.seed(1)
#' x <- matrix(rnorm(300), 50, 6)
#' y <- x[, 1] - x[, 2] + rnorm(50)
#' fit <- sparsenal(x, y, penalty = "lasso", nlambda = 20)
#' if (requireNamespace("ggplot2", quietly = TRUE) &&
#'     utils::packageVersion("ggplot2") >= "3.5.0") plot(fit, label = TRUE)
#' @export
plot.sparsenal <- function(x, xvar = c("lambda", "norm", "dev"),
                           label = FALSE, term = NULL, s = NULL, map = NULL, by = NULL, ...) {
  .plot_require_ggplot2("sparsenal fits")
  if (.plot_one_term(term, s, map, by)) return(.plot_model_term(x, s, term, map, by, list(...)))
  xvar <- match.arg(xvar)
  tuning <- .fit_tuning_name(x)
  log_label <- paste0("log(", tuning, ") (natural log; larger = stronger penalty)")
  beta <- as.matrix(x$beta)
  if (xvar == "norm") {
    xv <- colSums(abs(beta)); xlab <- "Sum of absolute coefficients (intercept excluded)"
  } else if (xvar == "dev") {
    pd <- .fit_training_deviance(x)
    if (is.null(pd)) {
      message("deviance not available; plotting against log(", tuning, ") instead.")
      xv <- log(x$lambda); xlab <- log_label
    } else { xv <- pd / 100; xlab <- "Fraction of training null deviance explained" }
  } else { xv <- log(x$lambda); xlab <- log_label }
  xv <- as.numeric(xv)
  options <- .sn_plot_options(list(...), list(
    main = paste0("Coefficient paths: ", .sn_fit_description(x)),
    sub = "One line per coefficient; intercept excluded.",
    xlab = xlab, ylab = "Coefficient value (model scale)"))

  names_beta <- rownames(beta)
  if (is.null(names_beta)) names_beta <- as.character(seq_len(nrow(beta)))
  active <- which(rowSums(beta != 0, na.rm = TRUE) > 0L)
  points_on_path <- ncol(beta)
  styles <- .sn_coefficient_styles(length(active))
  d <- data.frame(
    coefficient = rep(names_beta[active], each = points_on_path),
    path_point = rep(seq_len(points_on_path), times = length(active)),
    lambda = rep(x$lambda, times = length(active)),
    x = rep(xv, times = length(active)),
    estimate = as.vector(t(beta[active, , drop = FALSE])),
    shade = rep(styles$shade, each = points_on_path),
    line = rep(styles$line, each = points_on_path),
    stringsAsFactors = FALSE)

  labels_data <- NULL
  label_side <- 0
  if (label) {
    labs <- .coefficient_label_data(x, xv)
    if (length(labs$x) && all(is.finite(labs$x))) {
      label_side <- if (labs$x[1L] >= mean(range(xv, finite = TRUE))) 1 else -1
      labels_data <- data.frame(x = labs$x, estimate = labs$y, coefficient = labs$labels,
                                stringsAsFactors = FALSE)
    }
  }
  expand <- ggplot2::expansion(mult = c(if (label_side < 0) 0.12 else 0.05,
                                        if (label_side > 0) 0.12 else 0.05))

  activity <- .fit_activity_info(x)
  idx <- unique(round(seq(1, length(xv), length.out = min(6, length(xv)))))
  idx <- idx[!duplicated(xv[idx])]
  p <- ggplot2::ggplot(d, ggplot2::aes(x = .data$x, y = .data$estimate,
      group = .data$coefficient, colour = .data$shade, linetype = .data$line)) +
    ggplot2::geom_blank(data = data.frame(x = xv[is.finite(xv)]),
      ggplot2::aes(x = .data$x), inherit.aes = FALSE) +
    ggplot2::geom_hline(yintercept = 0, colour = .sn_plot_colors[["rule"]], linewidth = 0.3)
  p <- p + if (points_on_path == 1L) ggplot2::geom_point(size = 1.8, na.rm = TRUE) else
    ggplot2::geom_path(linewidth = 0.55, na.rm = TRUE)
  if (!is.null(labels_data))
    p <- p + ggplot2::geom_text(data = labels_data, ggplot2::aes(label = .data$coefficient, linetype = NULL),
      colour = .sn_plot_colors[["ink_muted"]], size = 2.6, na.rm = TRUE,
      hjust = if (label_side > 0) -0.15 else 1.15, show.legend = FALSE)
  p + ggplot2::scale_x_continuous(expand = expand,
      sec.axis = .sn_top_axis(xv[idx], x$df[idx], activity$axis_label)) +
    .sn_coefficient_scales() +
    .sn_top_axis_guide() + .sn_plot_labs(options) + .sn_plot_limits(options) + .sn_plot_theme()
}
