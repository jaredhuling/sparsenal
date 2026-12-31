# Penalty paths for fit_robust() and the folds of cv_robust().
#
# A path solves the same Huber objective at a decreasing sequence of penalties.
# Each point starts from the last point that passed its original-Huber audit,
# in the coordinates of the route that solves it: the direct proximal Newton
# route (R/robust-direct.R) from (intercept, beta), the separable route
# (R/robust-separable.R) from (intercept, beta, outliers), and the native
# augmented engine from its primal and dual (.robust_cv_start). A start changes
# where a solver begins, not the problem, its tolerances or the audit, so every
# point is accepted or rejected exactly as a cold fit at that penalty would be.
# The augmentation is built once per path (.robust_cv_workspace).

# A path of penalty values: distinct, finite, nonnegative (positive with
# strict = TRUE), and strictly decreasing.
.robust_path_values <- function(x, name, strict = FALSE) {
  if (!is.numeric(x) || is.complex(x) || !is.null(dim(x)) || length(x) < 2L ||
      anyNA(x) || any(!is.finite(x)) || any(if (strict) x <= 0 else x < 0))
    stop(name, " must be ", if (strict) "positive" else "nonnegative",
      " and finite", call. = FALSE)
  x <- as.numeric(x)
  if (any(diff(x) >= 0))
    stop("a vector ", name, " must be strictly decreasing (largest penalty first)", call. = FALSE)
  x
}

# Convex fits at lambdas (in the order given), each started from the last
# validated fit before it (or from previous, a validated fit at another
# penalty of the same problem). Returns a list of fits and error conditions.
.robust_convex_path <- function(solve, x, y, D, lambdas, delta, weights, intercept,
                                controls, workspace = NULL, previous = NULL) {
  fits <- vector("list", length(lambdas))
  if (!is.null(workspace)) {
    old <- .robust_memo_begin(workspace$augmentation)
    on.exit(.robust_memo_end(old), add = TRUE)
  }
  points <- if (!is.null(workspace) && identical(solve, .robust_solve))
    .robust_path_points(workspace, y, lambdas, delta, weights, intercept, previous,
      if (length(controls)) controls[[1L]] else 1e-9)
  for (j in seq_along(lambdas)) {
    args <- c(list(x, y, D, lambdas[j], delta, weights, intercept), unname(controls))
    if (!is.null(workspace)) {
      args$workspace <- workspace
      args$start <- .robust_cv_start(previous, workspace, lambdas[j])
      if (j <= length(points)) args$start$point <- points[[j]]
    }
    fit <- tryCatch(do.call(solve, args), error = function(e) e)
    fits[j] <- list(fit)
    if (!inherits(fit, "error") && isTRUE(fit$audit$valid)) previous <- fit
  }
  fits
}

# Nonconvex fits at the decreasing lambdas. The first point follows the fixed
# stage path of a single fit (lambdas[1] * first_ratios, largest first, ending
# at ratio 1), so it equals fit_robust() at that penalty; each later point
# starts from the previous point's fit when that fit passed its checks, and
# from zero otherwise.
.robust_nonconvex_lambda_path <- function(x, y, D, lambdas, first_ratios, delta, weights,
                                          intercept, controls, solver, solver_args) {
  fits <- vector("list", length(lambdas)); previous <- NULL; path <- numeric()
  run <- function(lambda) {
    start <- if (!is.null(previous) && identical(previous$status, "validated_numerically"))
      previous else NULL
    fit <- tryCatch(do.call(solver, c(list(x, y, D, lambda, delta, weights, intercept),
      controls, solver_args, list(start = start))), error = function(e) e)
    path <<- c(path, lambda)
    if (inherits(fit, "error")) previous <<- NULL else {
      fit$nonconvex$path_lambda <- path
      previous <<- fit
    }
    fit
  }
  for (lambda in lambdas[1L] * first_ratios) {
    fit <- run(lambda)
    if (inherits(fit, "error")) break
  }
  fits[1L] <- list(fit)
  for (k in seq_along(lambdas)[-1L]) fits[k] <- list(run(lambdas[k]))
  fits
}

# The fit object of path point k (a sparsenal_robust_fit).
.robust_path_point <- function(object, k) object$fits[[k]]

# Path points selected by s: NULL is every point; otherwise each value is
# matched to the nearest fitted lambda, with a warning when it is not on the
# path (.nearest_lambda, shared with coef.sparsenal). No interpolation.
.robust_path_index <- function(object, s) {
  if (is.null(s)) return(seq_along(object$lambda))
  if (!is.numeric(s) || is.complex(s) || !length(s) || anyNA(s) || any(!is.finite(s)) || any(s < 0))
    stop("s must be finite nonnegative lambda value(s)", call. = FALSE)
  .nearest_lambda(object$lambda, s)
}

.robust_path_names <- function(lambda) make.unique(format(lambda, digits = 8, trim = TRUE))

#' Methods for sparse Huber penalty paths
#'
#' A call to [fit_robust()] with a vector `lambda` (explicit mode) or a vector
#' `alpha` (scale mode) returns a `sparsenal_robust_path`, one Huber fit for each
#' penalty. These methods extract coefficients and predictions at chosen
#' points of the path, print and summarize it, and plot the residual diagnostics
#' of one point.
#'
#' @param object,x A `sparsenal_robust_path` object.
#' @param s Raw penalty value(s) `lambda` selecting path points. Each value is
#'   matched to the nearest fitted `lambda`, as for [coef.sparsenal()], with a
#'   warning naming the value used when it is not on the path (relative
#'   tolerance `1e-8`); there is no interpolation between points. In scale mode
#'   the fitted values are `object$lambda`, which correspond to `object$alpha`.
#'   The default `NULL` selects every point (for `plot()`, `s` must select
#'   exactly one point).
#' @param newx A matrix of new predictor values, as for a single fit.
#' @param type,response_label Passed to the plot of a single fit; see
#'   [robust_plots].
#' @param ... Reserved; unused arguments are rejected.
#' @return `coef()` returns a matrix with an `(Intercept)` row over the predictor
#'   rows and one column per selected point; `predict()` returns a matrix with
#'   one row per row of `newx` and one column per selected point. Columns of
#'   points whose original-Huber audit did not pass are `NA`, with a warning,
#'   when `s` is `NULL`; selecting such a point explicitly is an error, as
#'   `coef()` of a single fit is. `summary()` returns a table with one row per
#'   point. `plot()` returns the `ggplot2` object of the selected point.
#' @name robust_path_methods
NULL

.robust_path_blocked <- function(object, cols, s) {
  ok <- object$status[cols] == "validated_numerically"
  if (!all(ok)) {
    if (!is.null(s)) stop(sprintf(paste0("the original-Huber audit did not pass at lambda = %s; ",
      "its coefficients and predictions are unavailable"),
      paste(format(object$lambda[cols][!ok]), collapse = ", ")), call. = FALSE)
    warning(sprintf("%d of %d path points did not pass the original-Huber audit; their columns are NA",
      sum(!ok), length(ok)), call. = FALSE)
  }
  ok
}

#' @rdname robust_path_methods
#' @export
coef.sparsenal_robust_path <- function(object, s = NULL, ...) {
  .robust_no_dots(...)
  cols <- .robust_path_index(object, s)
  ok <- .robust_path_blocked(object, cols, s)
  out <- rbind(object$intercept[cols], object$beta[, cols, drop = FALSE])
  out[, !ok] <- NA_real_
  rownames(out) <- c("(Intercept)", rownames(object$beta))
  colnames(out) <- colnames(object$beta)[cols]
  out
}

#' @rdname robust_path_methods
#' @export
predict.sparsenal_robust_path <- function(object, newx, s = NULL, ...) {
  .robust_no_dots(...)
  cols <- .robust_path_index(object, s)
  ok <- .robust_path_blocked(object, cols, s)
  newx <- .robust_newx(list(beta = object$beta[, 1L], x_names = object$x_names), newx)
  beta <- object$beta[, cols, drop = FALSE]; beta[, !ok] <- 0
  out <- if (isTRUE(object$free_recovery)) .free_predict(newx, beta, object$intercept[cols]) else
    sweep(as.matrix(newx %*% beta), 2L, object$intercept[cols], "+")
  out[, !ok] <- NA_real_
  colnames(out) <- colnames(object$beta)[cols]
  out
}

#' @rdname robust_path_methods
#' @export
summary.sparsenal_robust_path <- function(object, ...) {
  .robust_no_dots(...)
  table <- data.frame(lambda = object$lambda,
    alpha = if (is.null(object$alpha)) NA_real_ else object$alpha,
    nonzero = colSums(object$beta != 0 & !is.na(object$beta)),
    objective = object$objective, huber_kkt = vapply(object$audit, function(a)
      if (is.null(a$kkt)) NA_real_ else a$kkt, numeric(1)),
    status = object$status, solver = vapply(object$fits, function(f)
      paste(f$solver_algorithms, collapse = "+"), character(1)),
    seconds = object$seconds, stringsAsFactors = FALSE)
  rownames(table) <- NULL
  structure(list(call = object$call, penalty = object$penalty, delta = object$delta,
    scale = if (is.null(object$scale_contract)) NA_real_ else object$scale_contract$scale,
    table = table, inference = object$inference), class = "summary.sparsenal_robust_path")
}

#' @export
print.sparsenal_robust_path <- function(x, ...) {
  .robust_no_dots(...)
  cat("Sparse Huber penalty path\n")
  cat("  Penalty: ", x$penalty, "; ", length(x$lambda), " points; delta: ",
    format(x$delta), "\n", sep = "")
  cat("  Raw lambda: ", format(max(x$lambda)), " to ", format(min(x$lambda)), "\n", sep = "")
  if (!is.null(x$alpha))
    cat("  Alpha: ", format(max(x$alpha)), " to ", format(min(x$alpha)), "\n", sep = "")
  cat("  Original-Huber audit passed: ", sum(x$status == "validated_numerically"), " of ",
    length(x$status), "\n", sep = "")
  cat("  Inference: unsupported\n")
  invisible(x)
}

#' @export
print.summary.sparsenal_robust_path <- function(x, ...) {
  .robust_no_dots(...)
  cat("Sparse Huber penalty path summary\n")
  cat("  Penalty: ", x$penalty, "; delta: ", format(x$delta), "\n", sep = "")
  print(x$table, row.names = FALSE)
  cat("  Inference: unsupported\n")
  invisible(x)
}

#' @rdname robust_path_methods
#' @export
plot.sparsenal_robust_path <- function(x, s = NULL, type = c("residuals", "score"),
                                      response_label = "Response", ...) {
  .robust_no_dots(...)
  if (is.null(s) || length(s) != 1L)
    stop("plot() of a robust path needs s, one fitted lambda; plot one point at a time", call. = FALSE)
  plot.sparsenal_robust_fit(.robust_path_point(x, .robust_path_index(x, s)), type = type,
    response_label = response_label)
}

#' @rdname robust_inference
#' @method infer sparsenal_robust_path
#' @export
infer.sparsenal_robust_path <- function(object, ...) .robust_inference_error()

#' @rdname robust_inference
#' @export
vcov.sparsenal_robust_path <- function(object, ...) .robust_inference_error()

#' @rdname robust_inference
#' @export
confint.sparsenal_robust_path <- function(object, parm, level = 0.95, ...)
  .robust_inference_error()
