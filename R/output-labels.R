# Presentation metadata only: retain the stored activity counts and selections.
.fit_activity_info <- function(fit) {
  if (!is.null(fit$penalty) && fit$penalty %in% c("groupfused", "groupfusedmcp", "groupfusedtwin.a", "groupfusedtwin.b") &&
      !is.null(fit$D) && .groupfused_selection_D(fit$D))
    return(list(label = "Active coefficients", axis_label = "Active coefficients",
      note = if (identical(fit$penalty, "groupfused"))
        "Active coefficients count nonzero coefficients (D selects coefficients, as for the direct overlapping group lasso)." else
        "Active coefficients count coefficients with absolute value > 1e-8 (D selects coefficients, as for the direct overlapping group lasso)."))
  if (is.null(fit$terms) && !is.null(fit$penalty) && fit$penalty %in% c("groupfused", "groupfusedmcp", "gentwin.a", "gentwin.b",
                                                       "groupfusedtwin.a", "groupfusedtwin.b"))
    return(list(label = "Active contrasts", axis_label = "Active contrasts (rows of D beta)",
      note = "Active contrasts count rows of D %*% beta with absolute value > 1e-8; not groups or effective degrees of freedom."))
  list(label = "Active coefficients", axis_label = "Active coefficients",
    note = "Active coefficients use the fit's numerical activity cutoff, exclude the intercept, and are not a general degrees-of-freedom estimate.")
}

.fit_tuning_name <- function(fit) {
  if (identical(fit$penalty, "ssl")) "lambda0" else "lambda"
}

.fit_training_deviance <- function(fit) {
  # nulldev is one value, or one per lambda (family = "negbin": the null
  # deviance at each lambda's theta).
  if (is.null(fit$deviance) || !length(fit$nulldev) ||
      !length(fit$nulldev) %in% c(1L, length(fit$deviance)) ||
      any(!is.finite(fit$nulldev)) || any(fit$nulldev <= 0)) return(NULL)
  # Clamped at 0, so roundoff at the null model does not print -0.00.
  pmax(0, 100 * (1 - fit$deviance / fit$nulldev))
}

.print_fit_certificate <- function(fit) {
  n <- length(fit$lambda)
  certified <- rep(NA, n)
  if (length(fit$certified)) certified[seq_len(min(n, length(fit$certified)))] <-
    utils::head(fit$certified, n)
  unavailable <- is.na(certified)
  if (length(fit$certificate_valid) == n)
    unavailable <- unavailable | is.na(fit$certificate_valid) | !fit$certificate_valid
  cat(sprintf("  Numerical certificate: %d/%d passed; %d not passed; %d unavailable.\n",
    sum(certified %in% TRUE & !unavailable), n,
    sum(certified %in% FALSE & !unavailable), sum(unavailable)))
  residual <- fit$kkt
  if (length(residual) && any(!is.na(residual))) {
    cat(sprintf("  Largest optimization residual (%s): %s\n",
      fit$residual_type %||% "type unavailable",
      format(max(residual, na.rm = TRUE), scientific = TRUE, digits = 3)))
  } else cat("  Optimization residual: unavailable.\n")
  if (length(fit$tol) == 1L && is.finite(fit$tol))
    cat(sprintf("  Requested optimization tolerance: %.2e\n", fit$tol))
  if (identical(fit$residual_type, "stationarity"))
    cat("  Stationarity does not establish a global nonconvex optimum.\n")
  if (identical(fit$penalty, "ssl") && !is.null(fit$theta_converged) &&
      is.null(fit$fit_spec$theta))
    cat("  Adaptive SSL certification also requires theta convergence.\n")
  # Binomial MCP points on a separating ray, when their warning is off
  # (policy "B" of .mcp_descent_warning_policy, R/fit-spec.R).
  nd <- sum(fit$stopping_reason %in% "unbounded_descent")
  if (nd && identical(fit$penalty, "mcp") && identical(.mcp_descent_warning_policy(), "B"))
    cat(sprintf("  %d path point(s) are not local minimizers: the classes are separated and the objective has no minimizer there (stopping_reason 'unbounded_descent').\n", nd))
  cat("  Certificates concern numerical optimization, not predictive accuracy.\n")
}

.coefficient_label_data <- function(fit, xv) {
  j <- which.min(fit$lambda)
  active <- which(fit$beta[, j] != 0)
  labels <- rownames(fit$beta)
  if (is.null(labels)) labels <- as.character(seq_len(nrow(fit$beta)))
  list(x = rep(xv[j], length(active)), y = unname(fit$beta[active, j]),
       labels = labels[active])
}

.cv_display_info <- function(x) {
  alo <- identical(x$method, "alo")
  auc <- identical(x$type.measure, "auc") ||
    (is.null(x$type.measure) && identical(x$name, "AUC"))
  title <- if (alo) "Approximate leave-one-out" else
    if (identical(x$method, "alo->exact-fallback")) "K-fold cross-validation (ALO fallback)" else
      "K-fold cross-validation"
  se_note <- if (alo && auc)
    "ALO AUC uses zero SE by convention; this is not an uncertainty estimate." else if (alo)
      "SE is computed across observations using approximate leave-one-out losses." else
        "SE is computed across held-out folds, accounting for fold weights."
  list(title = title, direction = if (auc) "higher is better" else "lower is better",
       se_label = if (alo && auc) "SE (fixed zero)" else if (alo) "SE across observations" else "SE across folds",
       se_note = se_note, tuning = .fit_tuning_name(x$sparsenal.fit),
       error_note = if (alo && auc) se_note else
         paste0("Bars: mean +/- 1 SE (", if (alo) "across observations" else "across folds",
                "); not confidence intervals."))
}

.cv_selection_labels <- function(x) {
  tuning <- .fit_tuning_name(x$sparsenal.fit)
  value <- function(z) format(signif(z, 4), trim = TRUE)
  if (isTRUE(x$lambda.min == x$lambda.1se))
    return(paste0("lambda.min = lambda.1se: ", tuning, " = ", value(x$lambda.min), " (same selected fit)"))
  c(paste0("lambda.min: ", tuning, " = ", value(x$lambda.min), " (best mean measure)"),
    paste0("lambda.1se: ", tuning, " = ", value(x$lambda.1se), " (1-SE rule)"))
}

# TRUE when every row of D has exactly one nonzero entry, so that D beta
# selects (multiples of) coefficients, as the operator of
# overlap_group_matrix() does.
.groupfused_selection_D <- function(D) {
  nrow(D) > 0L && !is.null(.selection_columns(D))
}

# df of group fused fits. For a selection D (.groupfused_selection_D), the
# number of coefficients counted once each: with `exact = TRUE` (the convex
# group fused lasso, whose zero blocks are set exactly to zero) the
# coefficients that are not exactly zero, otherwise (group fused MCP and TWIN,
# not zeroed) those above 1e-8 in absolute value. For any other D, the rows of
# D beta above 1e-8 in absolute value (active contrasts); zeroed difference
# rows are exactly zero, and rows of other forms keep the solver's accuracy,
# so the cutoff stays.
.groupfused_df <- function(D, beta, exact = FALSE) {
  if (.groupfused_selection_D(D))
    return(colSums(if (exact) as.matrix(beta) != 0 else abs(as.matrix(beta)) > 1e-8))
  Matrix::colSums(abs(D %*% beta) > 1e-8)
}
