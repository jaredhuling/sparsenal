# Run a full-training continuation within one shared outer-iteration budget.
# An unstarted path is represented by initial = NULL; a failed cold target can
# also be recovered when its first solve has already consumed only part of the
# budget. Intermediate fits are warm starts only after their full-data Huber
# audits pass. Only the selected-alpha target is eligible to be returned.
.robust_final_recover <- function(initial, solve, x, y, D, alpha, selected_alpha,
                                 scale, intercept, solver_tol, audit_tol,
                                 max_outer, max_inner, dual_maxit,
                                 projection_maxit) {
  if (!is.null(initial) && !is.list(initial))
    stop("initial must be NULL or a fit list", call. = FALSE)
  if (!is.function(solve)) stop("solve must be a function", call. = FALSE)
  if (!is.numeric(y) || is.complex(y) || !is.null(dim(y)) ||
      length(y) != nrow(x) || !length(y))
    stop("y must have one value per row of x", call. = FALSE)
  if (!is.numeric(alpha) || is.complex(alpha) || !is.null(dim(alpha)) ||
      !length(alpha) || anyNA(alpha) || any(!is.finite(alpha)) ||
      any(alpha <= 0) || anyDuplicated(alpha))
    stop("alpha must contain distinct positive finite values", call. = FALSE)
  selected_alpha <- .robust_scalar(selected_alpha, "selected_alpha", 0, strict = TRUE)
  if (!is.list(scale) || !is.numeric(scale$scale) || length(scale$scale) != 1L ||
      !is.finite(scale$scale) || scale$scale <= 0 ||
      !is.numeric(scale$delta) || length(scale$delta) != 1L ||
      !is.finite(scale$delta) || scale$delta <= 0)
    stop("scale must contain positive finite scale and delta values", call. = FALSE)
  if (!is.logical(intercept) || length(intercept) != 1L || is.na(intercept))
    stop("intercept must be TRUE or FALSE", call. = FALSE)
  max_outer <- .robust_integer(max_outer, "max_outer")
  max_inner <- .robust_integer(max_inner, "max_inner")
  dual_maxit <- .robust_integer(dual_maxit, "dual_maxit")
  projection_maxit <- .robust_integer(projection_maxit, "projection_maxit")
  solver_tol <- .robust_scalar(solver_tol, "solver_tol", 0, strict = TRUE)
  audit_tol <- .robust_scalar(audit_tol, "audit_tol", 0, strict = TRUE)

  is_valid <- function(fit) !inherits(fit, "error") &&
    identical(fit$status, "validated_numerically") && isTRUE(fit$audit$valid)
  initial_state <- if (is.null(initial)) "unstarted" else "attempted"
  if (is.null(initial)) {
    initial_usage <- list(actual = 0, unknown = FALSE, over_budget = FALSE)
    initial_charge <- 0
    initial_valid <- FALSE
    fits <- list()
    tried_alpha <- numeric()
    allocated_by_attempt <- actual_by_attempt <- charged_by_attempt <- numeric()
    unknown_by_attempt <- over_by_attempt <- logical()
  } else {
    initial_usage <- .robust_final_outer_usage(initial, max_outer)
    # Unknown usage is charged its full allocation; observed overages remain
    # unmodified so they cannot be hidden by budget clamping.
    initial_charge <- if (initial_usage$unknown) max_outer else initial_usage$actual
    initial_valid <- is_valid(initial) && !initial_usage$unknown &&
      !initial_usage$over_budget
    fits <- list(initial)
    tried_alpha <- selected_alpha
    allocated_by_attempt <- max_outer
    actual_by_attempt <- initial_usage$actual
    unknown_by_attempt <- initial_usage$unknown
    over_by_attempt <- initial_usage$over_budget
    charged_by_attempt <- initial_charge
  }
  if (initial_valid) return(list(fit = initial, fits = fits, alpha = tried_alpha,
    outer_budget = max_outer, outer_used = initial_charge,
    outer_used_by_attempt = actual_by_attempt,
    outer_allocated_by_attempt = allocated_by_attempt,
    outer_usage_unknown_by_attempt = unknown_by_attempt,
    outer_over_budget_by_attempt = over_by_attempt,
    outer_charged_by_attempt = charged_by_attempt,
    initial_state = initial_state, reason = "initial_fit_valid"))

  if (!is.null(initial) && (initial_usage$unknown || initial_usage$over_budget)) {
    reason <- if (initial_usage$unknown) "initial_outer_usage_unknown" else
      "initial_over_budget"
    return(list(fit = initial, fits = fits, alpha = tried_alpha,
      outer_budget = max_outer, outer_used = initial_charge,
      outer_used_by_attempt = actual_by_attempt,
      outer_allocated_by_attempt = allocated_by_attempt,
      outer_usage_unknown_by_attempt = unknown_by_attempt,
      outer_over_budget_by_attempt = over_by_attempt,
      outer_charged_by_attempt = charged_by_attempt,
      initial_state = initial_state, reason = reason, workspace_error = NULL))
  }

  remaining <- max(0, max_outer - initial_charge)
  if (remaining < 1L)
    return(list(fit = initial, fits = fits, alpha = tried_alpha,
      outer_budget = max_outer, outer_used = initial_charge,
      outer_used_by_attempt = actual_by_attempt,
      outer_allocated_by_attempt = allocated_by_attempt,
      outer_usage_unknown_by_attempt = unknown_by_attempt,
      outer_over_budget_by_attempt = over_by_attempt,
      outer_charged_by_attempt = charged_by_attempt,
      initial_state = initial_state,
      reason = "target_not_attempted_budget_exhausted", workspace_error = NULL))

  workspace <- tryCatch(.robust_cv_workspace(x, y, D, scale$delta, intercept),
    error = function(e) e)
  workspace_error <- if (inherits(workspace, "error")) workspace else NULL
  if (!is.null(workspace_error)) workspace <- NULL

  # Keep the whole searched path when it is modest. For unusually large grids,
  # retain at most 32 log-spaced continuation knots and always leave one outer
  # iteration available for the selected-alpha target.
  intermediates <- sort(unique(alpha[alpha > selected_alpha]), decreasing = TRUE)
  path_cap <- min(32L, max(0L, as.integer(remaining) - 1L))
  intermediates <- .robust_final_path_alphas(intermediates, path_cap)
  schedule <- c(intermediates, selected_alpha)
  previous <- NULL
  reason <- "target_not_attempted_budget_exhausted"
  target_fit <- NULL

  for (j in seq_along(schedule)) {
    points_left <- length(schedule) - j + 1L
    allocation <- floor(remaining / points_left)
    current_alpha <- schedule[j]
    is_target <- isTRUE(current_alpha == selected_alpha)
    if (allocation < 1L) {
      if (is_target) reason <- "target_not_attempted_budget_exhausted"
      next
    }
    lambda <- length(y) * scale$scale * current_alpha
    start <- if (is.null(workspace)) NULL else
      .robust_cv_start(previous, workspace, lambda)
    args <- list(x, y, D, lambda, scale$delta, rep(1, length(y)), intercept,
      solver_tol, audit_tol, allocation, max_inner, dual_maxit, projection_maxit)
    if (!is.null(workspace)) {
      args$workspace <- workspace
      args$start <- start
    }
    attempt <- tryCatch(do.call(solve, args), error = function(e) e)
    fits[[length(fits) + 1L]] <- attempt
    tried_alpha <- c(tried_alpha, current_alpha)
    usage <- .robust_final_outer_usage(attempt, allocation)
    charge <- if (usage$unknown) allocation else usage$actual
    actual_by_attempt <- c(actual_by_attempt, usage$actual)
    allocated_by_attempt <- c(allocated_by_attempt, allocation)
    unknown_by_attempt <- c(unknown_by_attempt, usage$unknown)
    over_by_attempt <- c(over_by_attempt, usage$over_budget)
    charged_by_attempt <- c(charged_by_attempt, charge)
    remaining <- max(0, remaining - charge)

    if (is_target) {
      target_fit <- attempt
      reason <- if (usage$over_budget) "target_over_budget" else
        if (inherits(attempt, "error")) "target_solver_error" else
          if (usage$unknown) "target_outer_usage_unknown" else
          if (is_valid(attempt)) "target_validated" else "target_audit_failed"
      break
    }
    if (usage$over_budget) {
      reason <- "intermediate_over_budget"
      break
    }
    previous <- if (is_valid(attempt) && !usage$unknown) attempt else NULL
  }

  target_index <- length(fits)
  target_usable <- !is.null(target_fit) &&
    isTRUE(tried_alpha[target_index] == selected_alpha) &&
    !unknown_by_attempt[target_index] && !over_by_attempt[target_index] &&
    is_valid(target_fit)
  # With an unstarted path, retain an observed target for diagnostics when its
  # audit fails, but never expose a target whose budget accounting is unknown
  # or over allocation. Solver errors are retained so the caller can report
  # their message. Rejected fits remain available in `fits`.
  target_usage_observed <- !is.null(target_fit) &&
    !unknown_by_attempt[target_index] && !over_by_attempt[target_index]
  final_fit <- if (target_usable) target_fit else if (!is.null(initial)) initial else
    if (inherits(target_fit, "error")) target_fit else
      if (target_usage_observed) target_fit else NULL
  list(fit = final_fit, fits = fits, alpha = tried_alpha,
    outer_budget = max_outer,
    outer_used = sum(charged_by_attempt),
    outer_used_by_attempt = actual_by_attempt,
    outer_allocated_by_attempt = allocated_by_attempt,
    outer_usage_unknown_by_attempt = unknown_by_attempt,
    outer_over_budget_by_attempt = over_by_attempt,
    outer_charged_by_attempt = charged_by_attempt,
    initial_state = initial_state, reason = reason,
    workspace_error = workspace_error)
}

.robust_final_path_alphas <- function(alpha, max_points) {
  if (!length(alpha) || max_points < 1L) return(numeric())
  if (length(alpha) <= max_points) return(alpha)
  if (max_points == 1L) return(alpha[length(alpha)])
  targets <- seq(log(alpha[1L]), log(alpha[length(alpha)]),
    length.out = max_points)
  index <- vapply(targets, function(z) which.min(abs(log(alpha) - z)), integer(1))
  alpha[unique(index)]
}

.robust_final_outer_usage <- function(fit, allocation) {
  # Missing or malformed telemetry is unknown, not zero. The caller charges
  # that attempt's full allocation to preserve the total-budget guarantee.
  unknown <- list(actual = NA_real_, unknown = TRUE, over_budget = FALSE)
  if (inherits(fit, "error") || is.null(fit$solver_attempts) ||
      !is.data.frame(fit$solver_attempts) ||
      !"outer_iterations" %in% names(fit$solver_attempts)) return(unknown)
  iterations <- fit$solver_attempts$outer_iterations
  if (!is.numeric(iterations) || !length(iterations) || anyNA(iterations) ||
      any(!is.finite(iterations)) || any(iterations < 0) ||
      any(iterations != floor(iterations))) return(unknown)
  actual <- sum(as.numeric(iterations))
  if (!is.finite(actual)) return(unknown)
  list(actual = actual, unknown = FALSE, over_budget = actual > allocation)
}
