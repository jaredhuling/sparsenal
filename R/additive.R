#' Fit a sparse Gaussian additive model
#'
#' Selects predictor terms and spline capacity using only the selection rows,
#' then optionally refits every basis column for selected terms on an independent
#' inference sample. The refit targets the finite-design least-squares projection
#' of the held-out Gaussian mean onto that fixed additive basis. Under iid Gaussian
#' errors with constant variance, the reported t and F calibration is exact when
#' the conditional mean lies in the refit span and conservative for the projection
#' under arbitrary mean misspecification. It makes no claim about the underlying
#' function or a global optimum of the nonconvex selection objective.
#'
#' Spline knots, normalization, centering, and extrapolation are determined from
#' training rows only. Prediction outside a predictor's training range uses the
#' natural cubic basis continuation. Explicit transformations, interactions,
#' factors, missing values, and weights are not supported.
#'
#' @param formula A formula with one bare numeric response and one or more bare
#'   numeric predictor columns. The formula must include an intercept and contain
#'   no transformations or interactions.
#' @param data A data frame containing the formula variables.
#' @param penalty Block penalty: `"lasso"`, `"mcp"`, or `"twin.b"`.
#' @param interior Nonnegative integer vector of candidate interior-knot counts.
#' @param capacity_rule Rule used to choose among capacity-specific CV winners.
#' @param inference Whether to reserve an independent row sample for refitting.
#' @param selection_rows Optional unique integer row indices used for selection.
#'   The complement is used for inference. When `NULL`, a seeded half-split is
#'   used. This argument is unavailable when `inference = FALSE`.
#' @param foldid Optional integer fold identifiers for selection rows.
#'   Identifiers correspond to the selection rows in ascending row-index order.
#' @param nfolds Number of folds generated when `foldid` is `NULL`.
#' @param seed Nonnegative integer seed used for the row split and generated folds.
#' @param lambda_fraction Positive decreasing fractions of the path-head lambda.
#' @param curvature_fraction Nonnegative curvature-penalty fractions.
#' @param linear_candidate Whether to include a linear-only candidate.
#' @param gamma MCP shape parameter, greater than one. Ignored by the other penalties.
#' @param tau TWIN-b scale parameter.
#' @param tol Positive solver tolerance.
#' @param maxit Positive integer coordinate-sweep limit for each solver start.
#'   Uncertified linear-lasso, MCP and TWIN starts can receive the separate
#'   `maxit_rescue` budget. Other uncertified starts remain ineligible for
#'   selection.
#' @param maxit_rescue Nonnegative integer rescue budget for a start that
#'   reaches `maxit`; zero disables rescue. For a linear-lasso start it counts
#'   SSNAL outer iterations, each using at most 50 Newton iterations. For an MCP
#'   or TWIN start it counts Newton steps on the nonzero blocks, each followed
#'   by at most 10 block sweeps. Rescue retains the same objective and final
#'   acceptance tolerance and is skipped if its allocation estimate exceeds the
#'   internal memory budget. It does not apply to the group lasso with nonlinear
#'   blocks.
#' @param level Confidence level for the independent projection refit.
#'
#' @return An object of class `sparsenal_additive_fit`. Numerical candidate
#'   failures are retained in `selection` when at least one candidate is usable.
#'   If every candidate fails, a `sparsenal_additive_selection_error` condition
#'   retains the available `ledger`, `candidates`, and failure reasons for
#'   inspection with `tryCatch()`.
#'   If the independent refit is rank deficient or lacks residual degrees of
#'   freedom, the selection fit is still returned with `refit = NULL` and a
#'   diagnostic `inference_status`. `selection$capacity_status` records, for
#'   each requested capacity, its status (`"eligible"`,
#'   `"no_eligible_candidate"` or `"not_evaluated"`) and the reason, and
#'   `selection$basis_reduction` records each spline basis built with fewer
#'   knots than requested, and `selection$basis_knots` records the knots each
#'   predictor uses in each training sample (see Details).
#' @details
#' `capacity_rule = "minimum"` minimizes pooled selection-fold mean squared
#' error across eligible capacities and tuning candidates. Exact ties favor
#' smaller capacities. The two alternatives compare each capacity's own
#' minimum-CV candidate and choose the smallest acceptable capacity.
#' `"one_se"` permits an increase equal to the minimum's weighted fold-loss
#' scale; `"paired_one_se"` uses the scale of paired fold-loss differences.
#' These are simplicity preferences. Overlapping training folds and selection
#' on the same folds prevent treating either scale as a risk confidence interval.
#'
#' Interior knots are placed at empirical quantiles of a predictor's training
#' rows. Coincident quantiles, which arise when the predictor has tied values,
#' are merged, so a basis can have fewer knots than its capacity requests. A
#' long-tailed (strongly skewed) predictor crowds the quantile knots into a
#' small part of its normalized range, and ties or a point mass make this
#' worse. Its whitened spline block is then numerically rank deficient, or it
#' cannot be made orthonormal to the precision the block solver requires (a
#' weighted Gram error of at most 1e-7). For such a predictor and training
#' sample, the basis uses the largest smaller number of quantile knots that
#' meets this requirement, down to the linear term alone. Bases that meet the
#' requirement at the requested number of knots are unchanged. A capacity is
#' therefore an upper bound on the number of interior knots, and the number
#' used can differ across training samples. The rule is applied within each
#' training sample, so cross-validation assesses the whole procedure, including
#' this choice, and every sample is feasible by construction.
#' `selection$basis_reduction` records each reduction, with one row per
#' capacity, training sample (`fold = 0` for the whole selection sample) and
#' predictor; `selection$basis_knots` gives the knots used by every predictor
#' in every sample; and a single warning names the predictors affected. A
#' capacity that cannot be evaluated, or whose candidates were all fitted but
#' none was eligible, is reported by a warning that gives the reason, and the
#' fit continues with the remaining capacities.
#'
#' The sparsity penalty acts on the empirical training-row norm of each whole
#' function. A separate convex curvature penalty is the square root of its
#' integrated squared second derivative on the training-normalized predictor
#' domain `[0, 1]`. It is not integrated curvature in the predictor's original
#' measurement units. The curvature control
#' can remove nonlinear directions while retaining a linear term. Responses
#' are standardized inside each training fold; returned predictions and
#' component curves are in original response units. Numerical checks describe
#' the standardized selection objective. Compiled block-coordinate routines
#' choose between residual and cached cross-product updates using matrix size,
#' observed iteration cost, remaining tuning work, and an allocation estimate.
#' The original-data audit must accept convergence in either case. Caches are
#' local to a training path and are cleared before it returns. The R reference
#' solver is retained when the compiled allocation estimate exceeds its budget.
#' The implementation currently uses dense spline blocks.
#' Linear-lasso starts that reach the coordinate limit can use the existing
#' semismooth Newton augmented Lagrangian solver (SSNAL). Diagnostics distinguish
#' coordinate convergence from the rescue status and count SSNAL iterations
#' separately. A rescued candidate is eligible only after the original-data
#' audit accepts it. Rescuing previously excluded candidates can change the
#' selected tuning parameters and model.
#'
#' For MCP and TWIN-B, each candidate has two requested starts. The warm
#' start uses the preceding solution at the same curvature and basis size.
#' The other start sets every coefficient to zero. When the warm start is
#' itself zero, an audited solution can serve both starts if the numerical
#' method is unchanged. The zero-start row in [sparsenal_diagnostics()] then
#' records `reused_from = "warm"` and zero additional iterations. A failed
#' warm start or any nonzero initial coefficient requires a separate solve.
#'
#' At small lambda most MCP or TWIN blocks can lie past the penalty's knot, where
#' the objective is close to least squares on correlated spline columns. Block
#' sweeps then converge linearly at a rate set by the small singular values of
#' those columns, which can require far more sweeps than `maxit`. An MCP or TWIN
#' start that reaches `maxit` therefore alternates a line-searched Newton step on
#' its nonzero blocks with exact block sweeps. Both moves lower the objective,
#' and only a sweep can pass the acceptance check, which is the same check at the
#' same `tol`. Starts that pass within `maxit` are unchanged. A later candidate
#' can change because the warm start it receives from the preceding candidate can
#' differ; a rescued start is a stationary point of the same objective and
#' is not necessarily the one that further sweeps would reach. Selection compares
#' the candidates' cross-validation error, so it can change as well.
#'
#' Selection rows, predictors, penalty, capacity grid, tuning choices and folds
#' must be fixed without using inference outcomes. Each row must represent an
#' independent observation for the stated inference. Revising these choices
#' after inspecting the independent-refit results invalidates that separation.
#' No automatic complete-case filtering occurs.
#' @examples
#' set.seed(24)
#' d <- data.frame(x = runif(80), z = rnorm(80))
#' d$y <- sin(2*pi*d$x) + rnorm(80, sd = 0.2)
#' fit <- fit_additive(y ~ x + z, d, interior = c(1, 3),
#'   lambda_fraction = c(1, .2, .05), curvature_fraction = c(0, 1))
#' predict(fit, d[1:3, ])
#' summary(fit)
#' if (requireNamespace("ggplot2", quietly = TRUE) &&
#'     utils::packageVersion("ggplot2") >= "3.5.0") plot(fit)
#' @export
fit_additive <- function(formula, data, penalty = c("lasso", "mcp", "twin.b"),
                         interior = c(3L, 7L, 15L),
                         capacity_rule = c("minimum", "one_se", "paired_one_se"),
                         inference = TRUE, selection_rows = NULL, foldid = NULL,
                         nfolds = 3L, seed = 1L,
                         lambda_fraction = exp(seq(0, log(0.02), length.out = 8L)),
                         curvature_fraction = c(0, 0.25, 1, 4),
                         linear_candidate = TRUE, gamma = 3, tau = 1,
                         tol = 1e-7, maxit = 2000L, level = 0.95,
                         maxit_rescue = 200L) {
  penalty <- match.arg(penalty)
  capacity_rule <- match.arg(capacity_rule)
  if (!is.logical(inference) || length(inference) != 1L || is.na(inference))
    stop("inference must be TRUE or FALSE", call. = FALSE)
  level <- .sam_level(level)
  seed <- .additive_integer(seed, "seed", lower = 0L)
  if (seed >= .Machine$integer.max)
    stop("seed must leave room for seed + 1 when generating folds", call. = FALSE)
  nfolds <- .additive_integer(nfolds, "nfolds", lower = 2L)
  maxit <- .additive_integer(maxit, "maxit", lower = 1L)
  maxit_rescue <- .additive_integer(maxit_rescue, "maxit_rescue", lower = 0L)
  tol <- .sam_validate_scalar(tol, "tol", 0, strict = TRUE)
  gamma <- .sam_validate_scalar(gamma, "gamma", 1, strict = TRUE)
  tau <- .sam_validate_scalar(tau, "tau", 0, strict = TRUE)
  if (!is.logical(linear_candidate) || length(linear_candidate) != 1L || is.na(linear_candidate))
    stop("linear_candidate must be TRUE or FALSE", call. = FALSE)
  interior <- .sam_validate_interior_grid(interior)
  if (!is.numeric(lambda_fraction) || is.complex(lambda_fraction) ||
      !is.null(dim(lambda_fraction)) || length(lambda_fraction) < 1L ||
      any(!is.finite(lambda_fraction)) || any(lambda_fraction <= 0) ||
      any(lambda_fraction > 1) || (length(lambda_fraction) > 1L && any(diff(lambda_fraction) >= 0)))
    stop("lambda_fraction must be positive, at most one, and strictly decreasing", call. = FALSE)
  if (!is.numeric(curvature_fraction) || is.complex(curvature_fraction) ||
      !is.null(dim(curvature_fraction)) || length(curvature_fraction) < 1L ||
      any(!is.finite(curvature_fraction)) || any(curvature_fraction < 0) ||
      anyDuplicated(curvature_fraction))
    stop("curvature_fraction must contain distinct finite nonnegative values", call. = FALSE)
  lambda_fraction <- as.numeric(lambda_fraction)
  curvature_fraction <- as.numeric(curvature_fraction)

  parsed <- .additive_validate_formula(formula, data)
  x <- parsed$x
  y <- parsed$y
  n <- nrow(x)
  if (inference) {
    if (is.null(selection_rows)) {
      partition <- .sam_row_partition(n, seed)
    } else {
      selection_rows <- .additive_row_indices(selection_rows, n, "selection_rows")
      inference_rows <- setdiff(seq_len(n), selection_rows)
      if (length(selection_rows) < 8L || length(inference_rows) < 4L)
        stop("selection_rows and its complement must each have at least four rows, and selection needs at least eight", call. = FALSE)
      partition <- list(selection = selection_rows, inference = inference_rows, seed = seed)
    }
    selection_index <- partition$selection
    inference_index <- partition$inference
  } else {
    if (!is.null(selection_rows))
      stop("selection_rows is only valid when inference = TRUE", call. = FALSE)
    partition <- list(selection = seq_len(n), inference = integer(0), seed = seed)
    selection_index <- seq_len(n)
    inference_index <- integer(0)
  }
  if (length(selection_index) < 4L)
    stop("at least four selection rows are required", call. = FALSE)
  if (is.null(foldid)) {
    if (nfolds > floor(length(selection_index) / 2L))
      stop("nfolds cannot exceed floor(selection sample size / 2)", call. = FALSE)
    foldid <- .sam_local_seed(seed + 1L, function() {
      sample(rep(seq_len(nfolds), length.out = length(selection_index)))
    })
  } else {
    foldid <- .additive_validate_foldid(foldid, length(selection_index))
  }
  config <- list(interior = interior[1L], lambda_fraction = lambda_fraction,
    curvature_fraction = curvature_fraction, linear_candidate = linear_candidate,
    gamma = gamma, tau = tau, tol = tol, maxit = maxit, maxit_rescue = maxit_rescue)
  selection <- .sam_select_basis(x[selection_index, , drop = FALSE], y[selection_index],
    foldid, penalty = penalty, interior_grid = interior, config = config)
  selection <- .sam_choose_capacity(selection, y[selection_index], capacity_rule)
  selection <- .sam_compact_selection(selection)
  .additive_capacity_warnings(selection)
  control <- config
  control$interior <- interior

  refit <- NULL
  if (inference) {
    refit <- tryCatch(.sam_row_refit(selection$prepared,
      x[inference_index, , drop = FALSE], y[inference_index], selection$active, level),
      error = function(e) e)
    if (inherits(refit, "error")) {
      inference_status <- list(ok = FALSE, message = conditionMessage(refit),
                               code = .additive_inference_failure_code(conditionMessage(refit)))
      refit <- NULL
    } else {
      inference_status <- list(ok = TRUE, message = "Independent projection refit completed.", code = "ok")
    }
  } else {
    inference_status <- list(ok = FALSE, message = "Inference was disabled.", code = "disabled")
  }
  structure(list(selection = selection, refit = refit, partition = partition,
    selection_x = x[selection_index, , drop = FALSE],
    inference_x = if (inference) x[inference_index, , drop = FALSE] else NULL,
    response = parsed$response, predictors = parsed$predictors,
    formula = formula, call = match.call(), inference_status = inference_status,
    level = level, control = control, capacity_rule = capacity_rule),
    class = "sparsenal_additive_fit")
}

.additive_integer <- function(x, name, lower) {
  if (!is.numeric(x) || is.complex(x) || !is.null(dim(x)) || length(x) != 1L || !is.finite(x) ||
      x != floor(x) || x < lower || x > .Machine$integer.max)
    stop(name, " must be a finite integer >= ", lower, call. = FALSE)
  as.integer(x)
}

.additive_validate_formula <- function(formula, data) {
  if (!inherits(formula, "formula") || length(formula) != 3L)
    stop("formula must be a two-sided formula", call. = FALSE)
  if (!is.data.frame(data)) stop("data must be a data frame", call. = FALSE)
  if (anyDuplicated(names(data))) stop("data must have distinct column names", call. = FALSE)
  if (nrow(data) < 8L) stop("data must contain at least eight rows", call. = FALSE)
  lhs <- formula[[2L]]
  if (!is.name(lhs)) stop("response must be a bare column name", call. = FALSE)
  if (is.null(attr(stats::terms(formula), "intercept")) || attr(stats::terms(formula), "intercept") != 1L)
    stop("formula must include an intercept", call. = FALSE)
  rhs_terms <- .additive_rhs_names(formula[[3L]])
  if (!length(rhs_terms) || anyDuplicated(rhs_terms))
    stop("formula must contain one or more distinct bare predictor names", call. = FALSE)
  response <- as.character(lhs)
  predictors <- rhs_terms
  if (response %in% predictors)
    stop("the response column cannot also appear as a predictor", call. = FALSE)
  vars <- c(response, predictors)
  if (any(!vars %in% names(data)))
    stop("all response and predictor names must be columns of data", call. = FALSE)
  y <- data[[response]]
  .additive_validate_x(y, paste0("response `", response, "`"))
  xcols <- lapply(predictors, function(nm) {
    z <- data[[nm]]
    .additive_validate_x(z, paste0("predictor `", nm, "`"))
  })
  if (any(vapply(xcols, length, integer(1)) != length(y)))
    stop("response and predictor columns must have equal lengths", call. = FALSE)
  x <- do.call(cbind, xcols)
  colnames(x) <- predictors
  list(response = response, predictors = predictors, x = x, y = as.numeric(y))
}

.additive_rhs_names <- function(rhs) {
  if (is.name(rhs)) return(as.character(rhs))
  if (is.numeric(rhs) && length(rhs) == 1L && rhs == 1) return(character())
  if (is.call(rhs) && identical(rhs[[1L]], as.name("+")) && length(rhs) == 2L)
    return(.additive_rhs_names(rhs[[2L]]))
  if (is.call(rhs) && identical(rhs[[1L]], as.name("+")) && length(rhs) == 3L)
    return(c(.additive_rhs_names(rhs[[2L]]), .additive_rhs_names(rhs[[3L]])))
  stop("right-hand side must be an intercept plus bare numeric columns joined by +", call. = FALSE)
}

.additive_row_indices <- function(x, n, name) {
  if (!is.numeric(x) || is.complex(x) || !is.null(dim(x)) || !length(x) ||
      any(!is.finite(x)) || any(x != floor(x)) || any(x < 1L | x > n) || anyDuplicated(x))
    stop(name, " must contain distinct valid integer row indices", call. = FALSE)
  sort(as.integer(x))
}

.additive_validate_foldid <- function(foldid, n) {
  if (!is.numeric(foldid) || is.complex(foldid) || !is.null(dim(foldid)) ||
      length(foldid) != n || any(!is.finite(foldid)) || any(foldid != floor(foldid)) ||
      any(abs(foldid) > .Machine$integer.max))
    stop("foldid must contain one finite integer identifier per selection row", call. = FALSE)
  foldid <- as.integer(foldid)
  sizes <- table(factor(foldid, levels = unique(foldid)))
  if (length(sizes) < 2L || any(sizes < 2L))
    stop("foldid must define at least two folds with at least two rows each", call. = FALSE)
  foldid
}

.additive_inference_failure_code <- function(message) {
  if (grepl("rank deficient", message, fixed = TRUE)) return("rank_deficient")
  if (grepl("residual degrees of freedom", message, fixed = TRUE)) return("no_residual_df")
  if (grepl("residual sum of squares", message, fixed = TRUE)) return("zero_residual_variance")
  "refit_failed"
}

.sam_config <- function() list(interior = 3L,
  lambda_fraction = exp(seq(0, log(0.02), length.out = 8L)),
  curvature_fraction = c(0, 0.25, 1, 4), linear_candidate = TRUE,
  gamma = 3, tau = 1, tol = 1e-7, maxit = 2000L, maxit_rescue = 200L)

# One warning for capacities that could not be evaluated and one for spline
# bases built with fewer interior knots than requested because the requested
# knot set fails the numerical requirements. Both name what was affected.
.additive_capacity_warnings <- function(selection) {
  status <- selection$capacity_status
  if (!is.null(status) && !is.null(status$status)) {
    bad <- status[status$status != "eligible", , drop = FALSE]
    if (nrow(bad))
      warning("fit_additive(): ", paste0("capacity ", bad$basis_size, " (interior knots) ",
        ifelse(bad$status == "not_evaluated", "was not evaluated: ",
          "was evaluated, but no tuning candidate was eligible: "), bad$error, collapse = "; "),
        call. = FALSE)
  }
  r <- selection$basis_reduction
  kn <- selection$basis_knots
  if (!is.null(r) && nrow(r)) {
    key <- unique(r[, c("predictor", "basis_size")])
    key <- key[order(key$predictor, key$basis_size), , drop = FALSE]
    span <- function(v) if (min(v) == max(v)) as.character(min(v)) else paste(min(v), "to", max(v))
    lines <- vapply(seq_len(nrow(key)), function(i) {
      z <- kn[kn$predictor == key$predictor[i] & kn$basis_size == key$basis_size[i], , drop = FALSE]
      full <- z[z$fold == 0, , drop = FALSE]
      folds <- z[z$fold != 0, , drop = FALSE]
      paste0("predictor `", key$predictor[i], "`, capacity ", key$basis_size[i], ": ",
        if (nrow(full)) paste0(full$interior_used, " interior knots in the selection sample",
          if (full$reduced) " (reduced)" else " (not reduced)") else "selection sample not prepared",
        if (nrow(folds)) paste0(", ", span(folds$interior_used), " across ", nrow(folds),
          " training folds (", sum(folds$reduced), " reduced)") else "")
    }, character(1))
    warning("fit_additive(): for some predictors the requested spline basis cannot be built to the ",
      "solver's numerical precision in some training samples, so fewer interior knots were used there ",
      "(see `selection$basis_reduction` and `selection$basis_knots`): ",
      paste(lines, collapse = "; "), call. = FALSE)
  }
  invisible(NULL)
}

.sam_compact_selection <- function(selection) {
  selection$basis_dimensions <- NULL
  selection$basis_fixed_3_baseline <- NULL
  if (!is.null(selection$basis_selection)) selection$basis_selection$dimensions <- NULL
  selection
}

#' Methods for sparse additive fits
#'
#' Coefficient and prediction methods use the selection fit by default.
#' Prediction can explicitly target the independent full-basis projection
#' refit with `target = "inference"`.
#'
#' @param object,x A fitted additive model, its summary, or a result of
#'   `infer()` as appropriate for the method.
#' @param newdata Data frame or named numeric matrix with the fitted predictor
#'   columns. The response is unnecessary. Columns are matched by name.
#' @param target Use the regularized selection fit (`"prediction"`) or the
#'   independent full-spline projection refit (`"inference"`).
#' @param type Return response predictions or a matrix of additive terms,
#'   including an explicitly named intercept column. Row sums of the term
#'   matrix equal response predictions.
#' @param ... Unused arguments are rejected.
#' @param parm Coefficient names or indices for an inference interval matrix.
#'   `NULL` includes every coefficient.
#' @param level Confidence level for coefficient intervals.
#' @param simultaneous Use the full-coefficient F ellipsoid to cover all
#'   coefficient contrasts simultaneously? Default `FALSE` gives individual t
#'   intervals. Selecting `parm` does not reduce the simultaneous family.
#' @return `coef()` returns coefficients in the stored centered basis; these
#'   are not original-unit slopes except through the associated basis map.
#'   `predict()` returns a vector or term matrix. `summary()` reports predictive
#'   term states, selected capacity and inference availability. `vcov()` on an
#'   inference result returns the projection coefficient covariance estimate.
#'   `confint()` on that result returns individual t intervals or intervals
#'   induced by the full-coefficient F ellipsoid, in the stored basis units.
#'
#' @name additive_methods
#' @aliases coef.sparsenal_additive_fit predict.sparsenal_additive_fit
#'   summary.sparsenal_additive_fit print.sparsenal_additive_fit
#'   print.summary.sparsenal_additive_fit print.sparsenal_additive_inference
#'   coef.sparsenal_additive_inference vcov.sparsenal_additive_inference
#'   confint.sparsenal_additive_inference
NULL

.additive_no_dots <- function(...) {
  if (length(list(...))) stop("Unused arguments; see the additive method's help", call. = FALSE)
}

#' @rdname additive_methods
#' @export
coef.sparsenal_additive_fit <- function(object, target = c("prediction", "inference"), ...) {
  .additive_no_dots(...)
  target <- match.arg(target)
  if (target == "inference") {
    if (is.null(object$refit))
      stop("inference coefficients are unavailable: ", object$inference_status$message, call. = FALSE)
    return(object$refit$theta)
  }
  fit <- object$selection$fit
  values <- c("(Intercept)" = object$selection$center + object$selection$response_scale * fit$intercept)
  for (j in seq_along(object$predictors)) {
    ii <- fit$prepared$groups[[j]]
    values <- c(values, object$selection$response_scale * fit$theta[ii])
    names(values)[(length(values) - length(ii) + 1L):length(values)] <-
      paste0(object$predictors[j], ".", colnames(fit$prepared$bases[[j]]$Z))
  }
  values
}

#' @rdname additive_methods
#' @export
predict.sparsenal_additive_fit <- function(object, newdata,
    type = c("response", "terms"), target = c("prediction", "inference"), ...) {
  .additive_no_dots(...)
  type <- match.arg(type)
  target <- match.arg(target)
  x <- .additive_newdata_matrix(object, newdata)
  if (target == "inference") {
    if (is.null(object$refit))
      stop("inference prediction is unavailable: ", object$inference_status$message, call. = FALSE)
    d <- .sam_design(object$selection$prepared, x, object$selection$active)
    beta <- object$refit$theta
    eta <- drop(d$X %*% beta)
    if (type == "response") return(eta)
    terms <- matrix(0, nrow(x), length(object$predictors),
                    dimnames = list(NULL, object$predictors))
    for (nm in names(object$refit$term_groups))
      terms[, nm] <- drop(d$X[, object$refit$term_groups[[nm]], drop = FALSE] %*%
                            beta[object$refit$term_groups[[nm]]])
    return(cbind(`(Intercept)` = beta[1L], terms))
  }
  fit <- object$selection$fit
  terms <- .additive_predict(fit, x, components = TRUE) * object$selection$response_scale
  intercept <- object$selection$center + object$selection$response_scale * fit$intercept
  colnames(terms) <- object$predictors
  if (type == "response") return(intercept + rowSums(terms))
  cbind(`(Intercept)` = rep(intercept, nrow(x)), terms)
}

.additive_newdata_matrix <- function(object, newdata) {
  if (is.matrix(newdata)) {
    if (!is.numeric(newdata) || is.complex(newdata) || is.null(colnames(newdata)) ||
        anyDuplicated(colnames(newdata)) || any(!object$predictors %in% colnames(newdata)))
      stop("newdata matrix must have distinct names for every fitted predictor", call. = FALSE)
    x <- newdata[, object$predictors, drop = FALSE]
    if (any(!is.finite(x))) stop("newdata predictors must be finite", call. = FALSE)
    return(x)
  }
  if (!is.data.frame(newdata)) stop("newdata must be a data frame or named numeric matrix", call. = FALSE)
  if (anyDuplicated(names(newdata))) stop("newdata must have distinct column names", call. = FALSE)
  if (any(!object$predictors %in% names(newdata)))
    stop("newdata must contain every fitted predictor column", call. = FALSE)
  cols <- lapply(object$predictors, function(nm)
    .additive_validate_x(newdata[[nm]], paste0("newdata predictor `", nm, "`")))
  x <- do.call(cbind, cols)
  colnames(x) <- object$predictors
  x
}

#' @rdname additive_methods
#' @export
summary.sparsenal_additive_fit <- function(object, ...) {
  .additive_no_dots(...)
  states <- object$selection$fit$states
  names(states) <- object$predictors
  structure(list(call = object$call, formula = object$formula,
    response = object$response, predictors = object$predictors,
    states = states,
    selected_basis_size = object$selection$selected_basis_size,
    basis_reduction = .additive_selected_reduction(object),
    selected_candidate = object$selection$selected_candidate,
    capacity_rule = object$capacity_rule, penalty = object$selection$penalty,
    inference_status = object$inference_status, refit_rank = if (is.null(object$refit)) NA_integer_ else object$refit$rank,
    residual_df = if (is.null(object$refit)) NA_integer_ else object$refit$residual_df,
    sigma_hat = if (is.null(object$refit)) NA_real_ else object$refit$sigma_hat,
    level = object$level), class = "summary.sparsenal_additive_fit")
}

.additive_selected_reduction <- function(object) {
  r <- object$selection$basis_reduction
  if (is.null(r) || !nrow(r)) return(NULL)
  r <- r[r$fold == 0 & r$basis_size == object$selection$selected_basis_size,
    c("predictor", "interior_requested", "interior_used"), drop = FALSE]
  rownames(r) <- NULL
  if (nrow(r)) r else NULL
}

#' @rdname additive_methods
#' @export
print.sparsenal_additive_fit <- function(x, ...) {
  .additive_no_dots(...)
  s <- summary.sparsenal_additive_fit(x)
  cat("Sparse Gaussian additive fit\n")
  cat("  Formula: ", paste(deparse(s$formula), collapse = ""), "\n", sep = "")
  cat("  Penalty: ", s$penalty, "; capacity: ", s$selected_basis_size,
      " interior knots (", s$capacity_rule, ")\n", sep = "")
  cat("  States: ", paste(names(s$states), s$states, sep = " = ", collapse = ", "), "\n", sep = "")
  cat("  Inference: ", s$inference_status$message, "\n", sep = "")
  invisible(x)
}

#' @rdname additive_methods
#' @export
print.summary.sparsenal_additive_fit <- function(x, ...) {
  .additive_no_dots(...)
  cat("Sparse Gaussian additive fit summary\n")
  print(x$states)
  cat("Selected capacity: ", x$selected_basis_size, " interior knots\n", sep = "")
  if (NROW(x$basis_reduction))
    cat("Reduced bases at this capacity (selection sample): ", paste0(x$basis_reduction$predictor,
      " = ", x$basis_reduction$interior_used, " knots", collapse = ", "), "\n", sep = "")
  cat("Inference: ", x$inference_status$message, "\n", sep = "")
  invisible(x)
}

#' Inference for an additive fit
#'
#' Tests and covariances of the selected terms of an additive model, from the
#' rows that were not used to select them.
#'
#' @param object A fit returned by [fit_additive()].
#' @param ... Not used. Additional arguments are an error.
#' @seealso [infer()] for the other models, [fit_additive()]
#' @method infer sparsenal_additive_fit
#' @return A compact `sparsenal_additive_inference` result with coefficient
#'   covariance, term tests, residual degrees of freedom, and the finite-design
#'   projection scope.
#' @export
infer.sparsenal_additive_fit <- function(object, ...) {
  if (length(list(...))) stop("infer() does not accept additional arguments for additive fits", call. = FALSE)
  if (is.null(object$refit))
    stop("inference is unavailable: ", object$inference_status$message, call. = FALSE)
  refit <- object$refit
  structure(list(coefficients = refit$theta, vcov = refit$vcov,
    vcov_unit = refit$vcov_unit, sigma_hat = refit$sigma_hat,
    sigma2_hat = refit$sigma2_hat, tests = refit$tests,
    test_family = refit$test_family, term_groups = refit$term_groups,
    nonlinear_groups = refit$nonlinear_groups, rank = refit$rank,
    residual_df = refit$residual_df, level = refit$level,
    inference_scope = refit$inference_scope),
    class = "sparsenal_additive_inference")
}

#' @rdname additive_methods
#' @export
print.sparsenal_additive_inference <- function(x, ...) {
  .additive_no_dots(...)
  cat("Independent Gaussian additive projection refit\n")
  cat("  Rank: ", x$rank, "; residual degrees of freedom: ", x$residual_df,
      "; sigma estimate: ", signif(x$sigma_hat, 4), "\n", sep = "")
  if (length(x$tests)) print(data.frame(test = names(x$tests),
    statistic = vapply(x$tests, `[[`, numeric(1), "statistic"),
    p_value = vapply(x$tests, `[[`, numeric(1), "p_value"),
    p_holm = vapply(x$tests, `[[`, numeric(1), "p_holm"), row.names = NULL))
  invisible(x)
}

#' @rdname additive_methods
#' @export
coef.sparsenal_additive_inference <- function(object, ...) {
  .additive_no_dots(...)
  object$coefficients
}

#' @rdname additive_methods
#' @export
vcov.sparsenal_additive_inference <- function(object, ...) {
  .additive_no_dots(...)
  object$vcov
}

#' @rdname additive_methods
#' @export
confint.sparsenal_additive_inference <- function(object, parm = NULL,
    level = object$level, simultaneous = FALSE, ...) {
  .additive_no_dots(...)
  level <- .sam_level(level)
  if (!is.logical(simultaneous) || length(simultaneous) != 1L || is.na(simultaneous))
    stop("simultaneous must be TRUE or FALSE", call. = FALSE)
  beta <- object$coefficients
  if (is.null(parm)) parm <- seq_along(beta)
  if (is.character(parm)) parm <- match(parm, names(beta))
  if (!is.numeric(parm) || is.complex(parm) || !is.null(dim(parm)) ||
      !length(parm) || any(!is.finite(parm)) || any(parm != floor(parm)) ||
      any(parm < 1 | parm > length(beta)) || anyDuplicated(parm))
    stop("parm must contain distinct fitted coefficient names or indices", call. = FALSE)
  multiplier <- if (simultaneous)
    sqrt(object$rank * stats::qf(level, object$rank, object$residual_df)) else
    stats::qt((1 + level)/2, object$residual_df)
  se <- sqrt(pmax(0, diag(object$vcov)))[parm]
  out <- cbind(beta[parm] - multiplier*se, beta[parm] + multiplier*se)
  colnames(out) <- paste0(format(100*c((1-level)/2,(1+level)/2), trim = TRUE), "%")
  attr(out, "scope") <- if (simultaneous) "Full-coefficient projection ellipsoid; all coefficient contrasts" else
    "Individual pointwise t intervals for projection coefficients"
  out
}

#' Contrast two values of an additive component
#'
#' Computes a pointwise t interval for the change in the fixed-basis projection
#' component between two predictor values, conditional on the independent
#' selection sample. Exactness and conservativeness follow the projection
#' contract documented for [fit_additive()].
#'
#' @param object A fit returned by [fit_additive()].
#' @param term Name of an active predictor.
#' @param from,to Finite scalar predictor values.
#' @param level Confidence level.
#' @return A one-row data frame with estimate, standard error, interval,
#'   p-value, and extrapolation metadata.
#' @examples
#' set.seed(24)
#' d <- data.frame(x = runif(80), z = rnorm(80))
#' d$y <- sin(2*pi*d$x) + rnorm(80, sd = 0.2)
#' fit <- fit_additive(y ~ x + z, d, interior = c(1, 3),
#'   lambda_fraction = c(1, .2, .05), curvature_fraction = c(0, 1))
#' additive_contrast(fit, "x", from = 0.25, to = 0.75)
#' @export
additive_contrast <- function(object, term, from, to, level = object$level) {
  if (!inherits(object, "sparsenal_additive_fit"))
    stop("object must be returned by fit_additive()", call. = FALSE)
  if (is.null(object$refit))
    stop("inference is unavailable: ", object$inference_status$message, call. = FALSE)
  z <- .sam_row_contrast(object$refit, predictor = term, from = from, to = to, level = level)
  data.frame(term = term, from = from, to = to, estimate = z$estimate,
    se = z$se, low = z$low, high = z$high, level = z$level,
    t = z$t, p_value = z$p_value,
    outside_training_range = any(z$outside_training_range),
    stringsAsFactors = FALSE)
}

#' Numerical diagnostics for a sparse additive fit
#'
#' @param object A fit returned by [fit_additive()].
#' @param folds Include per-fold selection loss diagnostics.
#' @return A data frame with one row per requested start. `eligible` is
#'   the basis-size/candidate-level selection eligibility, repeated across its
#'   starts; it is distinct from `converged`, which describes that attempt.
#'   Selected-fit and refit diagnostics are attached as attributes.
#'   `iterations` counts coordinate sweeps up to the sweep limit;
#'   `ssnal_iterations` counts the separate SSNAL rescue outer iterations of a
#'   linear-lasso start; and `newton_iterations` and `rescue_sweeps` count the
#'   Newton steps and block sweeps of the rescue of an MCP or TWIN start.
#'   `coordinate_converged`, `rescue_attempted`, `rescue_status`, and
#'   `rescue_error` describe that stage. For an MCP or TWIN start `rescue_status`
#'   is `"not_needed"` when the start passed within the sweep limit. Otherwise it
#'   is `"certified"`, `"iteration_limit"`, `"no_progress"`,
#'   `"allocation_budget"`, `"material_artifact"`, `"final_audit_failed"` or
#'   `"error"`, or `"disabled"` when `maxit_rescue = 0`. A fit made by the R
#'   reference solver reports `"reference_engine"`. When `reused_from` is
#'   `"warm"`, `rescue_status` is `"reused"` and the row reports the warm
#'   solution's audit. No additional coordinate or rescue iterations were run.
#' @keywords internal
.additive_diagnostics <- function(object, folds = FALSE) {
  if (!inherits(object, "sparsenal_additive_fit"))
    stop("object must be returned by fit_additive()", call. = FALSE)
  if (!is.logical(folds) || length(folds) != 1L || is.na(folds))
    stop("folds must be TRUE or FALSE", call. = FALSE)
  selection <- object$selection
  ans <- selection$basis_ledger
  ans$sample <- ifelse(is.na(ans$fold), "preparation",
    ifelse(ans$fold == 0, "full", paste0("fold-", ans$fold)))
  candidate <- selection$basis_candidates
  key <- paste(candidate$basis_size, candidate$candidate, sep = "\r")
  ans$eligible <- candidate$eligible[match(paste(ans$basis_size, ans$candidate, sep = "\r"), key)]
  ans$selected <- ans$basis_size == selection$selected_basis_size &
    ans$candidate == selection$selected_candidate
  ans$selected[is.na(ans$selected)] <- FALSE
  # Older serialized fits have no rescue fields.
  missing <- list(reused_from = NA_character_, coordinate_converged = NA, rescue_attempted = NA,
    ssnal_iterations = NA_integer_, newton_iterations = NA_integer_, rescue_sweeps = NA_integer_,
    rescue_status = "not_recorded", rescue_error = "")
  for (name in names(missing)) if (!name %in% names(ans)) ans[[name]] <- missing[[name]]
  ans <- ans[, c("sample", "basis_size", "candidate", "start", "converged", "eligible",
    "selected", "objective", "fixed_point", "relative_gap", "block_improvement", "iterations",
    "coordinate_converged", "rescue_attempted", "ssnal_iterations", "newton_iterations", "rescue_sweeps",
    "rescue_status", "rescue_error", "error", "reused_from")]
  if (!folds) ans <- ans[ans$sample %in% c("full", "preparation"), , drop = FALSE]
  rownames(ans) <- NULL
  attr(ans, "selected_fit") <- selection$fit$audit
  attr(ans, "capacity_selection") <- selection$capacity_selection
  attr(ans, "capacity_status") <- selection$capacity_status
  attr(ans, "basis_reduction") <- selection$basis_reduction
  attr(ans, "basis_knots") <- selection$basis_knots
  attr(ans, "inference_status") <- object$inference_status
  attr(ans, "refit") <- if (is.null(object$refit)) NULL else list(rank = object$refit$rank,
    residual_df = object$refit$residual_df, rcond = object$refit$rcond,
    normal_equation_residual = object$refit$normal_equation_residual)
  ans
}
