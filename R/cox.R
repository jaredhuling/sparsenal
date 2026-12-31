# Cox proportional hazards, family = "cox".
#
# Objective, on the standardized design As (weighted centering and scaling,
# weights v rescaled to sum to n):
#
#   (l(eta) - c_sat) / n + lambda P(beta),   eta = As beta + offset,
#
# with l the negative log partial likelihood (Efron or Breslow ties, case
# weights, strata) and c_sat its infimum: sum_k W_k log W_k for Breslow ties
# (W_k the death weight of the k-th distinct event time), plus
# sum_k (W_k / d_k) (log d_k! - d_k log d_k) for Efron ties (d_k the number of
# deaths of positive weight at that time). This is the objective of glmnet, ncvsurv and grpsurv
# (lambda_max agrees to all digits). There is no intercept: l is invariant to a
# constant shift of eta within a stratum, so the centering of x leaves the fit
# unchanged and only the scaling is undone on output. The C++ side
# (src/cox.cpp, inst/include/cox_loss.h, inst/include/eta_solve.h) runs the
# proximal Newton driver with the exact Hessian factor; the diagonal
# majorizer diag(h) - h h'/1'h replaces it under
# SPARSENAL_NO_COX_EXACT_HESSIAN=1.

# Response: a survival::Surv object of type "right", or a two-column numeric
# matrix (time, status), with columns named "time" and "status" or in that
# order.
.cox_response <- function(y, n = NULL) {
  if (inherits(y, "Surv")) {
    type <- attr(y, "type")
    if (!identical(type, "right"))
      stop(sprintf(paste0("family = 'cox' supports right-censored data only (Surv type \"right\"); ",
                          "got type \"%s\". Counting-process (start, stop] data are not yet supported."),
                   type), call. = FALSE)
    time <- as.numeric(y[, "time"]); status <- as.numeric(y[, "status"])
  } else {
    if (is.data.frame(y)) y <- as.matrix(y)
    if (!is.matrix(y) || !is.numeric(y) || ncol(y) != 2L)
      stop("family = 'cox' requires y to be a survival::Surv object or a two-column matrix (time, status)",
           call. = FALSE)
    cn <- colnames(y)
    if (!is.null(cn) && all(c("time", "status") %in% cn)) {
      time <- as.numeric(y[, "time"]); status <- as.numeric(y[, "status"])
    } else {
      time <- as.numeric(y[, 1L]); status <- as.numeric(y[, 2L])
    }
  }
  if (!is.null(n) && length(time) != n)
    stop(sprintf("y has %d observations but x has %d rows", length(time), n), call. = FALSE)
  if (anyNA(time) || anyNA(status)) stop("y must not contain missing values", call. = FALSE)
  if (any(!is.finite(time)) || any(time <= 0)) stop("survival times must be finite and positive (time 0 is not allowed)", call. = FALSE)
  if (any(!status %in% c(0, 1))) stop("status must be 0 (censored) or 1 (event)", call. = FALSE)
  if (sum(status) < 1) stop("family = 'cox' needs at least one event", call. = FALSE)
  # Times that differ only by rounding error are ties, as in survival::coxph().
  time <- as.numeric(survival::aeqSurv(survival::Surv(time, status))[, "time"])
  list(time = time, status = status)
}

.cox_strata <- function(strata, n) {
  if (is.null(strata)) return(rep(0L, n))
  if (length(strata) != n) stop(sprintf("strata must have length n = %d", n), call. = FALSE)
  if (anyNA(strata)) stop("strata must not contain missing values", call. = FALSE)
  as.integer(factor(strata)) - 1L
}

.cox_ties <- function(ties = NULL) {
  ties <- ties %||% "efron"
  if (!is.character(ties) || length(ties) != 1L || !ties %in% c("efron", "breslow"))
    stop("ties must be \"efron\" or \"breslow\"", call. = FALSE)
  ties
}

# Inner solver of the Cox driver: "cd" (coordinate descent, default) or
# "direct" (SSNAL on a working set).
.cox_inner_code <- function(glm_method) {
  if (is.null(glm_method)) return(2L)
  switch(glm_method, cd = 2L, direct = 1L,
         stop("family = 'cox' supports glm_method = 'cd' or 'direct'", call. = FALSE))
}

# Validated inputs shared by the fit and cross-validation.
.cox_inputs <- function(x, y, weights = NULL, offset = NULL, strata = NULL, ties = NULL) {
  ties <- .cox_ties(ties)
  if (is.null(x)) stop("family = 'cox' requires a design matrix x", call. = FALSE)
  if (methods::is(x, "sparseMatrix"))
    stop("family = 'cox' supports a dense x only; convert with as.matrix(x)", call. = FALSE)
  if (is.data.frame(x)) x <- as.matrix(x)
  if (!is.matrix(x) || !is.numeric(x)) stop("x must be a numeric matrix", call. = FALSE)
  if (!is.double(x)) storage.mode(x) <- "double"
  if (!dense_all_finite_cpp(x)) stop("x must not contain missing or infinite values", call. = FALSE)
  n <- nrow(x)
  yy <- .cox_response(y, n)
  if (is.null(weights)) weights <- rep(1, n)
  weights <- as.numeric(weights)
  if (length(weights) != n || anyNA(weights) || any(!is.finite(weights)) || any(weights < 0))
    stop("weights must be finite, nonnegative, with one entry per observation", call. = FALSE)
  if (sum(weights * yy$status) <= 0) stop("the events carry zero total weight", call. = FALSE)
  if (is.null(offset)) offset <- rep(0, n)
  offset <- as.numeric(offset)
  if (length(offset) != n || any(!is.finite(offset)))
    stop("offset must be finite with one entry per observation", call. = FALSE)
  list(x = x, n = n, time = yy$time, status = yy$status, weights = weights, offset = offset,
       strata = .cox_strata(strata, n), ties = ties, efron = identical(ties, "efron"))
}

# Groups of the Cox group lasso / sparse group lasso: a vector of
# length p partitioning the columns (as the GLM sparse group lasso), recoded
# to 0-based contiguous ids, and the group weights (default sqrt(group size)).
.cox_groups <- function(groups, group.weights, alpha, p, label = "'sgl' (or 'group')") {
  if (is.null(groups)) stop(sprintf("penalty = %s with family = 'cox' requires 'groups'", label), call. = FALSE)
  if (length(groups) != p)
    stop(sprintf("length(groups) = %d must equal ncol(x) = %d", length(groups), p), call. = FALSE)
  if (anyNA(groups)) stop("groups must not contain missing values", call. = FALSE)
  if (length(alpha) != 1L || !is.numeric(alpha) || is.na(alpha) || alpha < 0 || alpha > 1)
    stop("alpha must be a single value in [0, 1]", call. = FALSE)
  gfac <- factor(groups)
  gid <- as.integer(gfac) - 1L
  ng <- nlevels(gfac)
  gsizes <- tabulate(gid + 1L, nbins = ng)
  if (is.null(group.weights)) {
    gw <- sqrt(gsizes)
  } else {
    if (length(group.weights) != ng)
      stop(sprintf("group.weights must have length #groups = %d", ng), call. = FALSE)
    gw <- as.numeric(group.weights)
    if (anyNA(gw) || any(!is.finite(gw)) || any(gw < 0))
      stop("group.weights must be finite and nonnegative", call. = FALSE)
  }
  list(gid = gid, gw = gw, alpha = as.numeric(alpha), levels = levels(gfac))
}

# The column of x of each entry of a list of (possibly overlapping) groups.
.cox_group_copies <- function(groups, p) {
  if (!length(groups) || any(lengths(groups) == 0L)) stop("each group must contain at least one column", call. = FALSE)
  copies <- unlist(groups, use.names = FALSE)
  if (!is.numeric(copies) || anyNA(copies) || any(copies != round(copies)) || any(copies < 1) || any(copies > p))
    stop("groups must contain column indices of x", call. = FALSE)
  if (any(vapply(groups, anyDuplicated, 0L) > 0L)) stop("a group must not repeat a column", call. = FALSE)
  if (!all(seq_len(p) %in% copies)) stop("each column of x must belong to at least one group", call. = FALSE)
  as.integer(copies)
}

.sparsenal_cox <- function(x, y, weights = NULL, offset = NULL, strata = NULL, lambda = NULL,
                           nlambda = 100, lambda.min.ratio = NULL, standardize = TRUE,
                           penalty = "lasso", gamma = NULL, penalty.factor = NULL, tol = 1e-6,
                           dfmax = NULL, pmax = NULL, fdev = NULL, devmax = NULL,
                           glm_method = NULL, control = list(), call = NULL, .rows = NULL,
                           groups = NULL, alpha = 0, group.weights = NULL, tau = 0.15, .act_gate = -1L,
                           .x_start = NULL, D = NULL, d.weights = NULL, d.groups = NULL, overlap = "latent",
                           terms = NULL, other = NULL, ties = NULL, .free_checked = FALSE) {
  # .rows (internal, cross-validation): fit on x[.rows, ] without copying
  # those rows; y, weights, offset and strata then refer to the rows used.
  # .x_start (internal, multi-start checks of the nonconvex penalties): a
  # p x length(lambda) matrix of standardized starting points, rows in the
  # column order passed to cox_path_cpp (keep), each lambda started there
  # without continuation.
  if (identical(penalty, "group")) penalty <- "sgl"
  if (!is.null(terms)) {
    unused <- list(D = D, d.groups = d.groups, d.weights = d.weights, groups = groups, group.weights = group.weights,
                   penalty.factor = penalty.factor)
    unused <- names(unused)[!vapply(unused, is.null, NA)]
    if (length(unused)) stop(sprintf("terms do not support the argument(s) %s", paste(unused, collapse = ", ")), call. = FALSE)
    penalty <- switch(.terms_penalty(penalty), groupfused = "lasso", "mcp")
  }
  gamma <- gamma %||% (if (identical(penalty, "genlasso")) 0 else 3)
  # twin.a: the same driver left default paths uncertified from their
  # second point (n = 300, p = 40: certificate residual 0.20 with a lower
  # single-coordinate move on the true loss), so it needs the jump repairs of
  # the GLM TWIN paths, which are not ported; it is refused.
  if (identical(penalty, "twin.a"))
    stop("family = 'cox' supports penalty = 'twin.b' but not 'twin.a'", call. = FALSE)
  is_structured <- penalty %in% .cox_structured_penalties
  direct <- .is_direct_overlap(overlap, groups, penalty)
  if (!is_structured && !penalty %in% c("lasso", "mcp", "sgl", "twin.b", "groupmcp"))
    stop("family = 'cox' supports penalty = 'lasso', 'mcp', 'sgl', 'group', 'groupmcp', 'twin.b', ",
         "'genlasso', 'genmcp', 'groupfused' or 'groupfusedmcp'", call. = FALSE)
  if (!is_structured && !(is.null(D) && is.null(d.weights) && is.null(d.groups)))
    stop(sprintf("D, d.groups and d.weights do not apply to penalty = '%s'", penalty), call. = FALSE)
  # group MCP: MCP of the group norms with gamma, groups and
  # group.weights as the GLM group MCP; it shares the group plumbing of the
  # sparse group lasso (is_grp) but not its alpha
  is_gmcp <- identical(penalty, "groupmcp")
  is_sgl <- identical(penalty, "sgl")
  is_grp <- is_sgl || is_gmcp
  # TWIN: the twin.b shape and tau of the GLM fits, on the
  # standardized scale
  is_twin <- identical(penalty, "twin.b")
  if (is_structured && !is.null(penalty.factor))
    stop(sprintf("penalty.factor is not supported for penalty = '%s'; use d.weights or group.weights", penalty),
         call. = FALSE)
  if (is_twin && identical(glm_method, "direct"))
    stop("penalty = 'twin.b' with family = 'cox' uses coordinate descent (glm_method = 'cd'); 'direct' is not offered",
         call. = FALSE)
  if (is_twin && (!is.numeric(tau) || length(tau) != 1L || is.na(tau) || !is.finite(tau) || tau <= 0))
    stop("penalty = 'twin.*' requires a single numeric tau > 0 (the shape parameter)", call. = FALSE)
  if (!is_grp && !is.null(groups))
    stop(sprintf("family = 'cox' does not support 'groups' with penalty = '%s'; use penalty = 'group', 'sgl' or 'groupmcp'", penalty),
         call. = FALSE)
  if (is_grp && !is.null(penalty.factor))
    stop(sprintf("penalty.factor is not supported for penalty = '%s' with family = 'cox'; the group penalties take group.weights",
                 if (is_gmcp) "groupmcp" else "sgl' or 'group"), call. = FALSE)
  if (!is.logical(standardize) || length(standardize) != 1L || is.na(standardize))
    stop("standardize must be TRUE or FALSE", call. = FALSE)
  if ((identical(penalty, "mcp") || is_gmcp) && (length(gamma) != 1L || !is.numeric(gamma) || !is.finite(gamma) || gamma <= 1))
    stop(sprintf("penalty = '%s' with family = 'cox' requires a single gamma > 1", penalty), call. = FALSE)
  if (!is.numeric(tol) || length(tol) != 1L || !is.finite(tol) || tol <= 0)
    stop("tol must be a positive number", call. = FALSE)
  if (is.null(.rows)) {
    inp <- .cox_inputs(x, y, weights, offset, strata, ties)
  } else {
    # x was validated by the caller; the other inputs are those of the rows used
    inp <- .cox_inputs(matrix(0, length(.rows), 0L), y, weights, offset, strata, ties)
    inp$x <- x
  }
  x <- inp$x; n <- inp$n; p <- ncol(x)
  if (p < 1L) stop("x must have at least one column", call. = FALSE)
  if (!is.null(terms))
    return(.cox_terms(if (is.null(.rows)) x else x[.rows, , drop = FALSE], inp, terms, other, penalty,
      if (!is.null(lambda)) sort(as.numeric(lambda), decreasing = TRUE), nlambda,
      lambda.min.ratio %||% (if (n > p) 1e-4 else 1e-2), gamma, standardize, tol,
      if (is.null(dfmax) || !is.null(lambda)) -1L else as.integer(dfmax), if (is.null(pmax)) -1L else as.integer(pmax),
      fdev %||% (if (is.null(lambda) && penalty == "lasso") 1e-5 else 0), devmax %||% (if (is.null(lambda)) 0.999 else 2),
      as.integer(control$max_irls %||% 100L), call))
  if (!.free_checked && !direct && is.null(.x_start) && !is.list(groups) &&
      (is_structured || isTRUE(any(penalty.factor == 0)) || isTRUE(any(group.weights == 0)))) {
    original <- if (is.null(.rows)) x else x[.rows, , drop = FALSE]
    m <- .free_design(original, penalty, D, gamma, d.weights, penalty.factor, groups, group.weights,
                      if (is_gmcp) 0 else alpha, TRUE, inp$weights, NULL, d.groups)
    if (!is.null(m)) {
      supplied <- setdiff(names(match.call())[-1L], c("", "x", ".rows"))
      args <- mget(supplied, envir = environment(), inherits = FALSE)
      result <- .free_cox_fit(m, args, original, inp, gamma, penalty)
      if (!is.null(result)) return(result)
    }
  }
  if (is_structured) {
    auto <- is.null(lambda)
    if (!auto && (!is.numeric(lambda) || !length(lambda) || any(!is.finite(lambda)) || any(lambda <= 0)))
      stop(sprintf("lambda must be finite positive values for penalty = '%s' with family = 'cox'", penalty), call. = FALSE)
    if (!is.null(fdev) && (!is.numeric(fdev) || length(fdev) != 1L || !is.finite(fdev) || fdev < 0))
      stop("fdev must be a single finite number >= 0", call. = FALSE)
    return(.cox_structured(x, inp, penalty, if (auto) NULL else sort(as.numeric(lambda), decreasing = TRUE),
      nlambda, lambda.min.ratio %||% (if (n > p) 1e-4 else 1e-2), gamma, D, d.weights, d.groups, group.weights,
      tol, if (is.null(dfmax) || !auto) -1L else as.integer(dfmax), if (is.null(pmax)) -1L else as.integer(pmax),
      fdev %||% (if (auto && penalty %in% c("genlasso", "groupfused")) 1e-5 else 0),
      devmax %||% (if (auto) 0.999 else 2), as.integer(control$max_irls %||% 100L), .rows, call))
  }
  if (direct)
    return(.cox_direct_overlap(if (is.null(.rows)) x else x[.rows, , drop = FALSE], inp, penalty,
      if (!is.null(lambda)) sort(as.numeric(lambda), decreasing = TRUE), nlambda,
      lambda.min.ratio %||% (if (n > p) 1e-4 else 1e-2), gamma, groups, group.weights, alpha, standardize, tol,
      if (is.null(dfmax) || !is.null(lambda)) -1L else as.integer(dfmax), if (is.null(pmax)) -1L else as.integer(pmax),
      fdev %||% (if (is.null(lambda) && is_sgl) 1e-5 else 0), devmax %||% (if (is.null(lambda)) 0.999 else 2),
      as.integer(control$max_irls %||% 100L), call))
  # weights rescaled to sum to n (the GLM convention; the objective is invariant)
  w <- inp$weights * n / sum(inp$weights)
  # group MCP has no l1 part; the GLM group MCP ignores alpha silently, the Cox
  # route says so
  if (is_gmcp && !(is.numeric(alpha) && length(alpha) == 1L && isTRUE(alpha == 0)))
    warning("alpha is not used by penalty = 'groupmcp' (group MCP has no lasso part) and is ignored", call. = FALSE)
  # overlapping groups (a list): each group penalizes its own copy of its
  # coefficients, and beta is the sum of the copies (Jacob, Obozinski and Vert
  # 2009). The copies are repeated column indices, so x is not duplicated.
  copies <- NULL
  if (is_grp && is.list(groups)) {
    copies <- .cox_group_copies(groups, p)
    grp <- .cox_groups(rep(seq_along(groups), lengths(groups)), group.weights, if (is_gmcp) 0 else alpha,
                       length(copies), if (is_gmcp) "'groupmcp'" else "'sgl' (or 'group')")
  } else grp <- if (is_sgl) .cox_groups(groups, group.weights, alpha, p) else
    if (is_gmcp) .cox_groups(groups, group.weights, 0, p, "'groupmcp'") else NULL
  pf <- .resolve_penalty_factor(penalty.factor, p) %||% rep(1, p)
  if ((identical(penalty, "mcp") || is_twin) && any(!is.finite(pf)))
    stop(sprintf("penalty.factor must be finite for penalty = '%s'; drop excluded columns from x instead", penalty),
         call. = FALSE)
  keep <- which(is.finite(pf))                # infinite factor: excluded (coefficient 0)
  # group MCP: the block coordinate descent needs each group's columns
  # contiguous, so the columns are passed ordered by group (keep is any column
  # order; beta[keep, ] below undoes it)
  if (is_gmcp) keep <- order(grp$gid)
  if (!is.null(copies)) keep <- copies

  auto <- is.null(lambda)
  if (!auto && (!is.numeric(lambda) || !length(lambda) || any(!is.finite(lambda)) || any(lambda < 0)))
    stop("lambda must be finite nonnegative values", call. = FALSE)
  lam_in <- if (auto) numeric(0) else sort(as.numeric(lambda), decreasing = TRUE)
  ratio <- lambda.min.ratio %||% (if (n > p) 1e-4 else 1e-2)
  # fdev by default only for the convex penalties (lasso, sparse group and
  # group lasso), as for the GLM families. The nonconvex ones apply it only
  # when supplied: TWIN (the GLM TWIN paths), where below the
  # true-loss head the fit can stay at zero for several lambdas; group MCP
  # (the GLM group MCP rule) and MCP, where past a knot consecutive
  # lambdas can give the same fit while further coefficients still enter
  # (measured: survival::pbc, n 276, p 20, 111 deaths, the MCP path ended
  # after 5 of 100 points with log bilirubin alone past its knot).
  if (!is.null(fdev) && (!is.numeric(fdev) || length(fdev) != 1L || !is.finite(fdev) || fdev < 0))
    stop("fdev must be a single finite number >= 0", call. = FALSE)
  if (is.null(fdev)) fdev <- if (auto && penalty %in% c("lasso", "sgl")) 1e-5 else 0
  if (is.null(devmax)) devmax <- if (auto) 0.999 else 2
  dfmax <- if (is.null(dfmax) || !auto) -1L else as.integer(dfmax)
  pmax <- if (is.null(pmax)) -1L else as.integer(pmax)
  # standardized (weights w), sorted design formed in C++ from x directly
  res <- cox_path_cpp(x, as.integer(keep - 1L), if (is.null(.rows)) integer(0) else as.integer(.rows - 1L),
                      standardize, inp$time, inp$status, w, inp$strata, inp$offset, lam_in,
                      as.integer(nlambda), ratio, switch(penalty, lasso = 0L, mcp = 1L, sgl = 2L, twin.b = 3L,
                                                         groupmcp = 4L),
                      as.double(gamma), if (is_grp) numeric(0) else pf[keep], tol, .cox_inner_code(glm_method),
                      as.integer(control$max_irls %||% 100L), fdev, devmax, dfmax, pmax,
                      -1L, !identical(control$freeze, FALSE), !identical(control$sieve, FALSE),
                      TRUE, 0.001, TRUE,
                      if (!is_grp) integer(0) else if (is.null(copies)) grp$gid[keep] else grp$gid, if (is_grp) grp$gw else numeric(0),
                      if (is_sgl) grp$alpha else 0,
                      1L, as.double(tau), .x_start, as.integer(.act_gate), inp$efron)
  if (auto && !(res$lambda_max > 0))
    stop("the partial likelihood carries no information about beta (lambda_max = 0: every risk set with an event holds a single subject); no path can be fitted", call. = FALSE)
  L <- length(res$lambda)
  beta <- matrix(0, p, L, dimnames = list(colnames(x), NULL))
  if (is.null(copies)) beta[keep, ] <- res$beta / res$scale
  else {
    latent <- res$beta / res$scale
    sums <- rowsum(latent, copies)
    beta[as.integer(rownames(sums)), ] <- sums
  }
  df <- as.integer(colSums(beta != 0))
  # The C++ deviances use the weights rescaled to sum to n; 2 (l - c_sat) is
  # homogeneous of degree one in the weights, so sum(w) / n returns them to
  # the user's weight scale (coxph, glmnet). dev.ratio is scale free.
  wscale <- sum(inp$weights) / n
  nulldev <- res$nulldev * wscale
  fit <- list(beta = beta, lambda = res$lambda, df = df, dim = c(p, L),
              dev.ratio = 1 - res$dev / res$nulldev, nulldev = nulldev, deviance = res$dev * wscale,
              npasses = as.integer(res$iter), kkt = res$kkt,
              converged = as.logical(res$converged), certified = as.logical(res$certified),
              objective = res$objective, lambda_max = res$lambda_max,
              family = "cox", penalty = penalty, gamma = if (identical(penalty, "mcp") || is_gmcp) gamma else NULL,
              ties = inp$ties, standardize = standardize,
              penalty.factor = if (is_grp) NULL else pf, tol = tol,
              n = n, nevent = sum(inp$status), offset = any(inp$offset != 0),
              strata = length(unique(inp$strata)) > 1L,
              hessian = if (isTRUE(res$exact)) "exact" else "diagonal",
              refresh = as.integer(res$refresh), call = call)
  if (is_sgl) {
    fit$groups <- groups; fit$group.weights <- grp$gw; fit$alpha <- grp$alpha
  }
  if (is_gmcp) {
    fit$groups <- groups; fit$group.weights <- grp$gw
  }
  if (!is.null(copies)) fit$latent <- latent
  if (is_twin) fit$tau <- tau
  nonconvex <- penalty %in% c("mcp", "twin.b", "groupmcp")
  if (nonconvex) fit$local_gap <- res$gap else fit$gap <- res$gap
  # solver diagnostics: outer steps that fell back to the diagonal Hessian
  # model per point (the exact factor loses rows when single subjects
  # dominate their risk sets by about exp(700)), and frozen-curvature
  # replacements inside a solve (always 0; tests); Newton steps on the support
  # per point (SPARSENAL_NO_COX_SUPPORT_NEWTON=1 switches them off)
  fit$diagnostics <- list(diagonal_steps = as.integer(res$diag_steps),
                          curvature_mismatch = as.integer(res$curv_mismatch),
                          newton_steps = as.integer(res$newton_steps))
  # TWIN: points whose curvature-consistent residual failed and that passed
  # the first-order residual with no improving single-coordinate move on the
  # true loss (their kkt is the first-order residual)
  if (is_twin) {
    fit$diagnostics$true_loss_certificate <- as.logical(res$true_loss_cert)
    fit$diagnostics$proximal_gradient_steps <- as.integer(res$twin_pg_steps)
    fit$diagnostics$activation_moves <- as.integer(res$twin_activation_moves)
    fit$diagnostics$activation_restored <- as.logical(res$twin_restored)
    # jump repairs kept at uncertified points: a first-order
    # stationary point with a profitable jump of a zero coordinate on the true
    # objective is moved there and solved again (SPARSENAL_NO_COX_TWIN_JUMP=1
    # switches it off)
    fit$diagnostics$jump_moves <- as.integer(res$twin_jump_moves)
    # per point: a jump repair was undone (activation_restored
    # records undone activation moves only)
    fit$diagnostics$jump_restored <- as.logical(res$twin_jump_restored)
    # per point: the returned point is the result of the support polish: exact
    # coordinate descent on the true objective over the
    # nonzero coefficients of an uncertified point whose solve stopped short
    # of first-order stationarity (SPARSENAL_NO_COX_TWIN_POLISH=1 switches it
    # off); polish_restored: a polished re-solve after an activation or jump
    # move was undone, so the earlier point was returned
    fit$diagnostics$polished <- as.logical(res$twin_polished)
    fit$diagnostics$polish_restored <- as.logical(res$twin_polish_restored)
    # saturation evidence per point: support or p at least the number of
    # events, and the iteration cap reached or a deviance ratio >= 0.99
    fit$diagnostics$saturated <- as.logical(res$twin_saturated)
    # whether the activation repair ran (decided on the full data and passed
    # to cross-validation folds)
    fit$diagnostics$activation_gate <- if (.act_gate >= 0L) as.logical(.act_gate) else as.logical(res$activation_gate)
  }
  # group MCP: saturation evidence per point (as TWIN), which with a failed
  # stationarity residual ends a default path
  if (is_gmcp) {
    fit$diagnostics$saturated <- as.logical(res$saturated)
    fit$diagnostics$proximal_gradient_steps <- as.integer(res$gmcp_pg_steps)
  }
  # MCP: the same saturation evidence and end rule for default paths
  if (identical(penalty, "mcp")) fit$diagnostics$saturated <- as.logical(res$saturated)
  bad <- which(!fit$certified)
  if (length(bad))
    warning(sprintf("family = 'cox': %d of %d lambda values did not pass the certificate at tol %.2e (max KKT %.2e); inspect fit$certified, fit$kkt and fit$%s.",
                    length(bad), L, tol, max(res$kkt[bad], na.rm = TRUE),
                    if (nonconvex) "local_gap" else "gap"),
            if (any(fit$diagnostics$diagonal_steps[bad] > 0L))
              paste0(" Some risk sets are dominated by single subjects by more than exp(700) (for example",
                     " through extreme offsets); the exact Hessian factor loses rows there (diagonal model",
                     " used instead), and such problems are close to unbounded.") else "",
            .cox_twin_warning_detail(fit, bad, L, auto && is_twin, p),
            .cox_gmcp_warning_detail(fit, bad, L, auto && (is_gmcp || identical(penalty, "mcp")),
                                     if (is_gmcp) "group MCP" else "MCP"),
            call. = FALSE)
  structure(fit, class = "sparsenal_cox")
}

# Which certificate failed at the uncertified TWIN points, and, for a
# default path that ended at an uncertified last point, why: the
# saturation explanation is given only with the
# evidence that also ends a gap-only path (support or p at least the number of
# events, and the iteration cap or a deviance ratio of 0.99).
.cox_twin_warning_detail <- function(fit, bad, L, twin_default, p) {
  if (!twin_default) return("")
  kfail <- bad[!(fit$kkt[bad] <= fit$tol)]
  gfail <- setdiff(bad, kfail)
  msg <- sprintf(" Stationarity residual failed at %d and only the local gap at %d of these points.",
                 length(kfail), length(gfail))
  sat <- isTRUE(fit$diagnostics$saturated[L])
  if (L %in% kfail || (L %in% gfail && sat)) {
    msg <- paste0(msg, " A default TWIN path ends at its first point whose stationarity residual fails, or whose",
                  " local gap fails with signs of saturation",
                  if (sat) paste0(" (here the support or the number of predictors reaches the number of events and",
                                  " the solve reached its iteration cap or a deviance ratio of 0.99; the partial",
                                  " likelihood can then be driven to zero along a separating direction, and below",
                                  " some lambda the TWIN objective has no minimizer).")
                  else " (no sign of saturation here).")
  }
  msg
}

# Group MCP: which certificate failed at the uncertified points, and
# why a default path ended early: an uncertified last point with the
# saturation evidence of cox_path_run (the support is at least the number of
# events with positive weight or p exceeds it, and a solve at that lambda
# reached max_irls or the deviance ratio is at least 0.99).
.cox_gmcp_warning_detail <- function(fit, bad, L, gmcp_default, label = "group MCP") {
  if (!gmcp_default) return("")
  kfail <- bad[!(fit$kkt[bad] <= fit$tol)]
  msg <- sprintf(" Stationarity residual failed at %d and only the local gap at %d of these points.",
                 length(kfail), length(bad) - length(kfail))
  if (L %in% bad && isTRUE(fit$diagnostics$saturated[L]))
    msg <- paste0(msg, " The default path ended there, at a point with signs of saturation: the number of nonzero",
                  " coefficients is at least the number of events, or the number of predictors exceeds it, and the",
                  " solve reached its iteration cap or a deviance ratio of at least 0.99. The partial likelihood can",
                  " then be driven toward zero along a separating direction while the bounded ", label,
                  " penalty stays fixed.")
  msg
}

.cox_cols <- function(object, s) {
  if (is.null(s)) return(seq_along(object$lambda))
  if (!is.numeric(s) || !length(s) || any(!is.finite(s)) || any(s < 0))
    stop("s must be finite nonnegative lambda value(s).", call. = FALSE)
  .nearest_lambda(object$lambda, s)
}

#' Coefficients of a Cox sparsenal fit
#'
#' @param object a `sparsenal_cox` object from `sparsenal(x, y, family = "cox")`.
#' @param s optional lambda value(s); each is matched to the nearest fitted
#'   lambda, with a warning when it is not on the path. Defaults to the whole path.
#' @param ... ignored.
#' @return a matrix with one row per predictor (there is no intercept in the Cox
#'   model) and one column per selected lambda, on the original scale of `x`.
#' @export
coef.sparsenal_cox <- function(object, s = NULL, ...) {
  object$beta[, .cox_cols(object, s), drop = FALSE]
}

#' Predict from a Cox sparsenal fit
#'
#' @param object a `sparsenal_cox` object.
#' @param newx,newdata new design matrix with the same predictor columns or, for
#'   a model fitted with a formula, a data frame with its variables, given as
#'   either argument.
#' @param s optional lambda value(s); defaults to the whole path.
#' @param type `"link"` (the linear predictor `newx %*% beta + newoffset`,
#'   uncentered, as glmnet), `"response"` (the relative risk `exp(link)`),
#'   `"coefficients"` (as [coef.sparsenal_cox()]) or `"nonzero"` (a list of the
#'   predictors with a nonzero coefficient at each selected lambda).
#' @param newoffset offset for `newx` (required when the fit used an offset).
#' @param ... ignored.
#' @return For `"link"` and `"response"`, a matrix with one row per row of
#'   `newx` and one column per selected lambda.
#' @export
predict.sparsenal_cox <- function(object, newx, s = NULL,
                                  type = c("link", "response", "coefficients", "nonzero"),
                                  newoffset = NULL, newdata = NULL, ...) {
  type <- match.arg(type)
  cols <- .cox_cols(object, s)
  if (type == "coefficients") return(coef(object, s = s))
  if (type == "nonzero") {
    nz <- lapply(cols, function(l) which(object$beta[, l] != 0))
    names(nz) <- as.character(object$lambda[cols])
    return(nz)
  }
  if (!is.null(newdata)) newx <- newdata
  if (missing(newx)) stop("newx is required for type = 'link' or 'response'", call. = FALSE)
  if (is.data.frame(newx) && !is.null(object$design))
    return(.formula_predict(object, newx, newoffset, function(x, offset)
      predict.sparsenal_cox(object, x, s = s, type = type, newoffset = offset)))
  if (methods::is(newx, "sparseMatrix")) newx <- as.matrix(newx)
  if (is.data.frame(newx)) newx <- as.matrix(newx)
  if (!is.matrix(newx) || !is.numeric(newx)) stop("newx must be a numeric matrix", call. = FALSE)
  if (ncol(newx) != nrow(object$beta))
    stop(sprintf("newx has %d columns but the model was fit on %d predictors", ncol(newx),
                 nrow(object$beta)), call. = FALSE)
  if (isTRUE(object$offset) && is.null(newoffset))
    stop("the fit used an offset; supply newoffset", call. = FALSE)
  eta <- if (isTRUE(object$free_recovery)) .free_predict(newx, object$beta[, cols, drop = FALSE], numeric()) else
    newx %*% object$beta[, cols, drop = FALSE]
  if (!is.null(newoffset)) {
    if (length(newoffset) != nrow(newx)) stop("newoffset must have one entry per row of newx", call. = FALSE)
    eta <- eta + as.numeric(newoffset)
  }
  eta <- as.matrix(eta)
  if (type == "response") exp(eta) else eta
}

#' Print a Cox sparsenal fit
#'
#' @param x a `sparsenal_cox` object.
#' @param digits significant digits for the lambda column.
#' @param ... ignored.
#' @return The fit, invisibly.
#' @export
print.sparsenal_cox <- function(x, digits = 4, ...) {
  cat(sprintf("sparsenal fit: family = cox (%s ties), penalty = %s\n", if (identical(x$ties, "efron")) "Efron" else "Breslow",
              .cox_penalty_label(x)))
  .formula_line(x)
  cat(sprintf("  n = %d (%d events), p = %d, %d fitted path points\n", x$n, as.integer(x$nevent),
              nrow(x$beta), length(x$lambda)))
  tab <- data.frame(lambda = signif(x$lambda, digits), df = x$df,
                    `Training deviance explained (%)` = round(100 * x$dev.ratio, 2),
                    check.names = FALSE)
  names(tab)[2L] <- .cox_df_label(x)
  print(tab, row.names = FALSE)
  cat(sprintf("  Certificates passed at %d of %d path points (max KKT residual %.2g).\n",
              sum(x$certified %in% TRUE), length(x$certified), max(x$kkt, na.rm = TRUE)))
  invisible(x)
}

.cox_df_label <- function(x)
  if (identical(.fit_activity_info(x)$label, "Active contrasts")) "Nonzero contrasts" else "Nonzero coefficients"

.cox_penalty_label <- function(x) {
  if (!is.null(x$terms)) return(.terms_label(x))
  if (identical(x$overlap, "direct")) { x$overlap <- NULL; return(paste0("direct overlapping ", .cox_penalty_label(x))) }
  if (identical(x$penalty, "twin.b")) return(sprintf("%s (tau = %s)", x$penalty, format(x$tau)))
  if (identical(x$penalty, "groupmcp"))
    return(sprintf("group MCP (gamma = %s, %d groups)", format(x$gamma), length(x$group.weights)))
  if (identical(x$penalty, "genlasso"))
    return(if (isTRUE(x$gamma > 0)) sprintf("generalized lasso (gamma = %s)", format(x$gamma)) else "generalized lasso")
  if (identical(x$penalty, "genmcp")) return(sprintf("generalized MCP (gamma = %s)", format(x$gamma)))
  if (identical(x$penalty, "groupfused")) return(sprintf("group fused lasso (%d groups)", length(x$group.weights)))
  if (identical(x$penalty, "groupfusedmcp"))
    return(sprintf("group fused MCP (gamma = %s, %d groups)", format(x$gamma), length(x$group.weights)))
  if (!identical(x$penalty, "sgl")) return(x$penalty)
  ng <- length(x$group.weights)
  if (isTRUE(x$alpha == 0)) sprintf("group lasso (%d groups)", ng)
  else sprintf("sparse group lasso (alpha = %s, %d groups)", format(x$alpha), ng)
}

#' Plot coefficient paths of a Cox sparsenal fit
#'
#' @param x a `sparsenal_cox` object.
#' @param term,s,map,by as in [plot.sparsenal()].
#' @param ... overrides for `main`, `sub`, `xlab`, `ylab`, `xlim`, `ylim`.
#' @return A `ggplot` object. Requires the optional ggplot2 package.
#' @export
plot.sparsenal_cox <- function(x, term = NULL, s = NULL, map = NULL, by = NULL, ...) {
  .plot_require_ggplot2("sparsenal fits")
  if (.plot_one_term(term, s, map, by)) return(.plot_model_term(x, s, term, map, by, list(...)))
  p <- nrow(x$beta); L <- length(x$lambda)
  nm <- rownames(x$beta) %||% as.character(seq_len(p))
  active <- which(rowSums(x$beta != 0) > 0L)
  styles <- .sn_coefficient_styles(length(active))
  options <- .sn_plot_options(list(...), list(
    main = sprintf("Coefficient paths: Cox, %s", .cox_penalty_label(x)),
    sub = "One line per predictor; the Cox model has no intercept.",
    xlab = "log(lambda) (natural log; larger = stronger penalty)",
    ylab = "Coefficient value (log hazard ratio per unit of x)"))
  d <- data.frame(coefficient = rep(nm[active], each = L), x = rep(log(x$lambda), times = length(active)),
                  estimate = as.vector(t(x$beta[active, , drop = FALSE])),
                  shade = rep(styles$shade, each = L), line = rep(styles$line, each = L))
  g <- ggplot2::ggplot(d, ggplot2::aes(x = .data$x, y = .data$estimate, group = .data$coefficient,
                                       colour = .data$shade, linetype = .data$line)) +
    ggplot2::geom_hline(yintercept = 0, colour = .sn_plot_colors[["rule"]], linewidth = 0.3)
  g <- g + if (L == 1L) ggplot2::geom_point(size = 1.8, na.rm = TRUE) else ggplot2::geom_path(linewidth = 0.55, na.rm = TRUE)
  g + .sn_coefficient_scales() +
    .sn_plot_labs(options) + .sn_plot_limits(options) + .sn_plot_theme()
}

# ---------------------------------------------------------------------------
# Cross-validation.

# Folds balanced on event status (ncvreg's assign_fold): events and censored
# observations are each spread over the folds in turn, then shuffled. With
# several strata the same is done within each stratum (events, then censored
# observations, stratum by stratum, continuing the fold counter), so every
# fold keeps a share of each stratum's events.
.cox_folds <- function(status, nfolds, strata = NULL) {
  n <- length(status)
  if (!is.null(strata) && length(unique(strata)) > 1L) {
    fold <- integer(n); pos <- 0L
    for (s in sort(unique(strata))) {
      for (st in c(1, 0)) {
        ind <- which(strata == s & status == st)
        if (!length(ind)) next
        f <- (pos + seq_along(ind) - 1L) %% nfolds + 1L
        fold[ind] <- f[sample.int(length(f))]
        pos <- pos + length(ind)
      }
    }
    return(fold)
  }
  ind1 <- which(status == 1); ind0 <- which(status == 0)
  f1 <- (seq_along(ind1) - 1L) %% nfolds + 1L
  f0 <- (length(ind1) + seq_along(ind0) - 1L) %% nfolds + 1L
  fold <- integer(n)
  fold[ind1] <- f1[sample.int(length(f1))]
  fold[ind0] <- f0[sample.int(length(f0))]
  fold
}

# Harrell's concordance of the predictor with the survival times (larger
# predictor = higher risk), weighted; glmnet's Cindex. Stratified data use
# within-stratum pairs.
.cox_cindex <- function(time, status, eta, weights, strata = NULL) {
  y <- survival::Surv(time, status)
  ok <- is.finite(eta)
  if (!any(ok)) return(NA_real_)
  if (!is.null(strata) && length(unique(strata)) > 1L) {
    # concordancefit takes the strata directly: a strata() term in a formula
    # is looked up in this function's environment and fails when survival is
    # not attached
    out <- survival::concordancefit(y, -eta, strata = strata, weights = weights)
  } else {
    out <- survival::concordance(y ~ I(-eta), weights = weights)
  }
  as.numeric(out$concordance)
}

.cv_cox <- function(x, y, weights = NULL, offset = NULL, strata = NULL, lambda = NULL,
                    nfolds = 10, foldid = NULL, type.measure = "default", nlambda = 100,
                    lambda.min.ratio = NULL, call = NULL, fit_args = list(), .zero = NULL) {
  type.measure <- match.arg(type.measure, c("default", "deviance", "C", "deviance.lp"))
  if (identical(type.measure, "default")) type.measure <- "deviance"
  inp <- .cox_inputs(x, y, weights, offset, strata, fit_args$ties)
  n <- inp$n
  full <- do.call(.sparsenal_cox, c(list(x = inp$x, y = cbind(time = inp$time, status = inp$status),
                                         weights = inp$weights, offset = inp$offset,
                                         strata = inp$strata, lambda = lambda, nlambda = nlambda,
                                         lambda.min.ratio = lambda.min.ratio, call = call), fit_args),
                  quote = TRUE)
  lam <- full$lambda
  L <- length(lam)
  # TWIN: the folds use the full data's activation decision (p < events)
  if (identical(full$penalty, "twin.b"))
    fit_args$.act_gate <- as.integer(full$diagnostics$activation_gate)
  # Each training sample must use the entire grid of the full fit.
  if (!is.null(fit_args$fdev)) fit_args$fdev <- 0
  if (!is.null(fit_args$devmax)) fit_args$devmax <- 2
  fit_args$pmax <- NULL
  if (is.null(foldid)) {
    if (!is.numeric(nfolds) || length(nfolds) != 1L || nfolds < 3 || nfolds > n)
      stop("nfolds must be between 3 and the number of observations", call. = FALSE)
    foldid <- .cox_folds(inp$status, as.integer(nfolds), inp$strata)
  } else {
    if (length(foldid) != n || anyNA(foldid))
      stop("foldid must have one nonmissing entry per observation", call. = FALSE)
    foldid <- as.integer(factor(foldid))
    nfolds <- max(foldid)
    if (nfolds < 3L) stop("foldid must define at least three folds", call. = FALSE)
  }
  w <- inp$weights
  raw <- matrix(NA_real_, nfolds, L); fw <- numeric(nfolds)
  # fold points that did not pass the certificate (fold fits run quietly; the
  # counts are kept in the result and reported by print)
  fold_uncert <- integer(nfolds); fold_points <- integer(nfolds)
  fold_zero <- matrix(TRUE, L, nfolds)
  passed <- matrix(FALSE, L, nfolds)
  paths <- vector("list", nfolds)
  if (type.measure == "deviance.lp") eta_cv <- matrix(NA_real_, n, L)
  for (f in seq_len(nfolds)) {
    te <- which(foldid == f); tr <- which(foldid != f)
    if (!length(te) || !length(tr)) stop("every fold must be a proper nonempty subset", call. = FALSE)
    if (sum(w[te]) <= 0) stop("each fold needs positive total weight", call. = FALSE)
    if (sum(inp$status[tr] * w[tr]) <= 0)
      stop("each training fold needs an event with positive weight", call. = FALSE)
    fit <- .terms_quiet(do.call(.sparsenal_cox, c(list(
      x = inp$x, y = cbind(time = inp$time[tr], status = inp$status[tr]),
      weights = w[tr], offset = inp$offset[tr], strata = inp$strata[tr], lambda = lam,
      .rows = tr), fit_args), quote = TRUE))
    Lf <- length(fit$lambda)
    if (Lf != L || any(abs(fit$lambda - lam) > 8 * .Machine$double.eps * abs(lam)))
      stop("incomplete Cox fold path", call. = FALSE)
    passed[, f] <- fit$certified %in% TRUE
    paths[[f]] <- .family_driver_diagnostics(fit)
    fold_points[f] <- Lf; fold_uncert[f] <- sum(!passed[, f])
    fold_zero[seq_len(Lf), f] <- .cv_zero_fit(fit)
    if (type.measure == "deviance") {
      # Verweij and van Houwelingen: full-data deviance minus training deviance
      # at the training coefficients, raw weights (glmnet's grouped measure)
      eta <- (if (isTRUE(fit$free_recovery)) .free_predict(inp$x, fit$beta, numeric()) else
        .xbeta(inp$x, fit$beta)) + inp$offset
      dfull <- cox_deviance_cpp(eta, inp$time, inp$status, w, inp$strata, inp$efron)
      dtr <- cox_deviance_cpp(eta[tr, , drop = FALSE], inp$time[tr], inp$status[tr], w[tr],
                              inp$strata[tr], inp$efron)
      raw[f, seq_len(Lf)] <- (dfull - dtr) / sum(w[te])
    } else {
      # Both remaining measures need only the held-out linear predictors.
      xb <- if (isTRUE(fit$free_recovery)) .free_predict(inp$x[te, , drop = FALSE], fit$beta, numeric()) else
      if (.cv_overhead_native() && identical(getOption("matprod"), "default") &&
                all(is.finite(fit$beta))) .cv_dense_product(inp$x, te, fit$beta)
      if (is.null(xb)) xb <- .xbeta(inp$x[te, , drop = FALSE], fit$beta)
      eta <- xb + inp$offset[te]
      if (type.measure == "C") {
        for (l in seq_len(Lf))
          raw[f, l] <- .cox_cindex(inp$time[te], inp$status[te], eta[, l], w[te], inp$strata[te])
      } else {
        eta_cv[te, seq_len(Lf)] <- eta
      }
    }
    fw[f] <- sum(w[te])
  }
  if (type.measure == "deviance.lp") {
    # cross-validated linear predictors (Dai and Breheny 2019, ncvreg's
    # default): the full-data deviance at the assembled held-out predictors,
    # per unit weight. Its SE is ncvreg's "quick" one: the standard deviation
    # of the per-observation deviance terms times sqrt(n), per unit weight.
    cvm <- cvsd <- rep(NA_real_, L)
    for (l in which(colSums(is.na(eta_cv)) == 0)) {
      tl <- cox_deviance_terms_cpp(eta_cv[, l], inp$time, inp$status, w, inp$strata, inp$efron)
      cvm[l] <- sum(tl) / sum(w)
      cvsd[l] <- stats::sd(tl) * sqrt(n) / sum(w)
    }
  } else {
    good <- !is.na(raw)
    fwm <- matrix(fw, nfolds, L) * good
    cvm <- colSums(ifelse(good, raw, 0) * fwm) / colSums(fwm)
    cvsd <- sqrt(colSums(ifelse(good, sweep(raw, 2L, cvm, "-")^2, 0) * fwm) / colSums(fwm) /
                   pmax(colSums(good) - 1, 1))
  }
  # where the full fit is zero, the error of the zero model (.cv_zero_at)
  zero_at <- if (is.null(.zero)) .cv_zero_at(full$penalty, .cv_zero_fit(full), fold_zero)
  zero <- NULL
  if (length(zero_at)) {
    zero <- .cv_zero_search(lam, function(value)
      .cv_cox(x, y, weights, offset, strata, lambda = value, foldid = foldid,
              type.measure = type.measure, call = call, fit_args = fit_args, .zero = TRUE))
    cvm[zero_at] <- if (zero$ok) zero$cvm else NA_real_
    cvsd[zero_at] <- if (zero$ok) zero$cvsd else NA_real_
  }
  larger_better <- type.measure == "C"
  eligible <- (full$certified %in% TRUE) & rowSums(passed) == nfolds &
    is.finite(cvm) & is.finite(cvsd)
  cvm[!eligible] <- cvsd[!eligible] <- NA_real_
  # A failed auxiliary fit invalidates only its own zero model scores.
  if (!is.null(.zero))
    return(list(ok = all(full$certified %in% TRUE) && all(passed) &&
                  isTRUE(all(.cv_zero_fit(full))) && isTRUE(all(fold_zero)),
                cvm = cvm, cvsd = cvsd))
  ok <- which(eligible)
  if (!length(ok)) {
    if (!any((full$certified %in% TRUE) & rowSums(passed) == nfolds))
      stop("No lambda is certified on the full data and every Cox training fold.", call. = FALSE)
    stop("No finite Cox cross-validation scores. Check the events, weights and comparable pairs in each fold.",
         call. = FALSE)
  }
  if (any(!eligible))
    warning(sprintf(paste0("Cox cross-validation excluded %d of %d lambda values. ",
                           "Selection requires a certificate for the full sample and every training fold, ",
                           "a finite score and a finite standard error. Inspect eligible and fold_diagnostics."),
                    sum(!eligible), L), call. = FALSE)
  imin <- ok[if (larger_better) which.max(cvm[ok]) else which.min(cvm[ok])]
  within <- if (larger_better) ok[cvm[ok] >= cvm[imin] - cvsd[imin]] else ok[cvm[ok] <= cvm[imin] + cvsd[imin]]
  i1se <- within[which.max(lam[within])]
  name <- switch(type.measure,
                 deviance = "Partial likelihood deviance (Verweij and van Houwelingen)",
                 C = "Harrell's C index", deviance.lp = "Partial likelihood deviance (cross-validated linear predictors)")
  structure(list(lambda = lam, cvm = cvm, cvsd = cvsd, cvup = cvm + cvsd, cvlo = cvm - cvsd,
                 lambda.min = lam[imin], lambda.1se = lam[i1se],
                 index = c(min = imin, `1se` = i1se), nzero = full$df,
                 name = name, type.measure = type.measure, method = "exact", foldid = foldid,
                 eligible = eligible,
                 fold_diagnostics = list(certified = passed, paths = paths,
                                         zero_model = zero$diagnostics),
                 fold_uncertified = fold_uncert, fold_points = fold_points,
                 sparsenal.fit = full, call = call),
            class = c("cv.sparsenal_cox", "cv.sparsenal"))
}

#' Print a cross-validated Cox sparsenal fit
#'
#' @param x a `cv.sparsenal_cox` object from `cv.sparsenal(x, y, family = "cox")`.
#' @param ... ignored.
#' @return The object, invisibly.
#' @export
print.cv.sparsenal_cox <- function(x, ...) {
  cat(sprintf("K-fold cross-validation for sparsenal (cox / %s)\n", .cox_penalty_label(x$sparsenal.fit)))
  .formula_line(x$sparsenal.fit)
  cat("Measure: ", x$name, if (identical(x$type.measure, "C")) " (higher is better)" else " (lower is better)",
      "\n", sep = "")
  idx <- as.integer(x$index[c("min", "1se")])
  tab <- data.frame(lambda = signif(c(x$lambda.min, x$lambda.1se), 4), `Path point` = idx,
                    `Mean measure` = signif(x$cvm[idx], 4), `SE` = signif(x$cvsd[idx], 4),
                    df = x$nzero[idx], check.names = FALSE)
  names(tab)[5L] <- .cox_df_label(x$sparsenal.fit)
  rownames(tab) <- c("lambda.min", "lambda.1se")
  print(tab)
  cat("  lambda.min: best mean measure; lambda.1se: largest lambda within 1 SE of it.\n")
  if (!is.null(x$fold_uncertified) && sum(x$fold_uncertified) > 0L)
    cat(sprintf("  Fold fits: %d of %d fold path points did not pass the certificate (see $fold_uncertified).\n",
                sum(x$fold_uncertified), sum(x$fold_points)))
  invisible(x)
}

#' Coefficients and predictions of a cross-validated Cox sparsenal fit
#'
#' @param object a `cv.sparsenal_cox` object.
#' @param s `"lambda.1se"` (default), `"lambda.min"`, or numeric lambda value(s).
#' @param newx,newdata,type,newoffset passed to [predict.sparsenal_cox()].
#' @param ... ignored.
#' @return As [coef.sparsenal_cox()] and [predict.sparsenal_cox()].
#' @export
coef.cv.sparsenal_cox <- function(object, s = c("lambda.1se", "lambda.min"), ...) {
  coef(object$sparsenal.fit, s = .cv_cox_s(object, s))
}

#' @rdname coef.cv.sparsenal_cox
#' @export
predict.cv.sparsenal_cox <- function(object, newx, s = c("lambda.1se", "lambda.min"),
                                     type = c("link", "response", "coefficients", "nonzero"),
                                     newoffset = NULL, newdata = NULL, ...) {
  if (!is.null(newdata)) newx <- newdata
  predict(object$sparsenal.fit, newx, s = .cv_cox_s(object, s), type = match.arg(type),
          newoffset = newoffset)
}

.cv_cox_s <- function(object, s) {
  if (is.numeric(s)) return(s)
  s <- match.arg(s, c("lambda.1se", "lambda.min"))
  object[[s]]
}

#' Plot a cross-validation curve for a Cox sparsenal fit
#'
#' @param x a `cv.sparsenal_cox` object.
#' @param term,s,map,by as in [plot.cv.sparsenal()].
#' @param ... overrides for `main`, `sub`, `xlab`, `ylab`, `xlim`, `ylim`.
#' @return A `ggplot` object. Requires the optional ggplot2 package.
#' @export
plot.cv.sparsenal_cox <- function(x, term = NULL, s = c("lambda.1se", "lambda.min"), map = NULL, by = NULL, ...) {
  .plot_require_ggplot2("cross-validation results")
  if (.plot_one_term(term, s, map, by)) return(.plot_cv_term(x, s, term, map, by, list(...)))
  options <- .sn_plot_options(list(...), list(
    main = "Cross-validation: Cox",
    sub = "Mean +/- 1 SE across folds; solid and dashed lines mark lambda.min and lambda.1se.",
    xlab = "log(lambda) (natural log; larger = stronger penalty)", ylab = x$name))
  d <- data.frame(x = log(x$lambda), cvm = x$cvm, cvlo = x$cvlo, cvup = x$cvup)
  ggplot2::ggplot(d, ggplot2::aes(x = .data$x, y = .data$cvm)) +
    ggplot2::geom_errorbar(ggplot2::aes(ymin = .data$cvlo, ymax = .data$cvup), width = 0, na.rm = TRUE,
                           colour = .sn_plot_colors[["ink_muted"]]) +
    ggplot2::geom_point(size = 1.6, na.rm = TRUE) +
    ggplot2::geom_vline(xintercept = log(x$lambda.min), linetype = "solid", linewidth = 0.3) +
    ggplot2::geom_vline(xintercept = log(x$lambda.1se), linetype = "dashed", linewidth = 0.3) +
    .sn_plot_labs(options) + .sn_plot_limits(options) + .sn_plot_theme()
}

# The Cox risk probabilities can only perturb the score within the
# column space of H'. For dependent columns let N span ker(H). Then
# J' z lies in that space exactly when (J N)' z = 0, where the nonzero
# columns of J are DL. Prefer changes in inactive multipliers, and keep
# a zero radius fixed. Check every equation after the risk set update.
.free_cox_trial <- function(H, DL, z, rad, id, active, norm) {
  a <- qr(H, LAPACK = TRUE)
  d <- abs(diag(a$qr))
  r <- sum(d > 1e-10 * max(1, d))
  if (!r) return(NULL)
  ix <- a$pivot[seq_len(r)]
  at <- which(rad[id] > 0)
  if (r < ncol(H) && length(at)) {
    free <- a$pivot[-seq_len(r)]
    R <- qr.R(a)
    N <- matrix(0, ncol(H), length(free))
    N[free, ] <- diag(length(free))
    N[ix, ] <- -backsolve(R[seq_len(r), seq_len(r), drop = FALSE],
                          R[seq_len(r), -seq_len(r), drop = FALSE])
    J <- DL[at, , drop = FALSE] %*% N[seq_len(ncol(DL)), , drop = FALSE]
    wt <- ifelse(active[id[at]], 0.01, 1)
    aj <- qr(wt * J, LAPACK = TRUE)
    d <- abs(diag(aj$qr))
    rj <- sum(d > 1e-10 * max(1, d))
    if (rj) {
      Q <- qr.Q(aj)[, seq_len(rj), drop = FALSE]
      z[at] <- z[at] - wt * as.numeric(Q %*% crossprod(Q, z[at] / wt))
    }
  }
  pos <- rad > 0
  shrink <- max(1, norm(z)[pos] / rad[pos]) * (1 + 8 * .Machine$double.eps)
  if (!is.finite(shrink)) return(NULL)
  list(ix = ix, z = z / shrink)
}

# For a Cox risk set let p be its probabilities at the returned point.
# A perturbation v with range at most one produces probabilities
# q_i = p_i (1 + v_i - sum_j p_j v_j). This holds for each Efron substep
# as well, including zero weights. The perturbation of the total score
# is exactly the loss Hessian times v. Since log(t) <= t - 1, each
# KL(q,p) is at most Var_p(v). Their weighted sum is v' Hessian v.
# No risk set probabilities or n by n matrices need to be stored.
.free_cox_step <- function(H, error, probe, pos, mult) {
  if (ncol(H) > nrow(H)) return(NULL)
  K <- vapply(seq_len(ncol(H)), function(j) {
    column <- numeric(length(mult$weights))
    column[pos] <- H[, j]
    probe(column)$hvp[pos] * mult$scale
  }, numeric(nrow(H)))
  M <- crossprod(H, K)
  r <- tryCatch(chol((M + t(M)) * 0.5), error = function(e) NULL)
  if (is.null(r) || rcond(r) < 1e-9) return(NULL)
  b <- backsolve(r, backsolve(r, error, transpose = TRUE))
  v <- as.numeric(H %*% b)
  if (any(!is.finite(v)) || diff(range(v)) > 1) return(NULL)
  change <- as.numeric(K %*% b)
  list(delta = change, fy = abs(sum(v * change)))
}

.free_cox_fit <- function(m, args, original, inp, gamma, penalty) {
  n <- inp$n; p <- ncol(original); raw <- m$raw
  mc <- penalty %in% c("genmcp", "groupfusedmcp")
  args$x <- m$x
  args$.rows <- NULL
  args$.free_checked <- TRUE
  w <- if (raw) inp$weights else inp$weights * n / sum(inp$weights)
  curvature <- if (mc) .mcp_mean_curvature(original, w, TRUE, p) else 1
  if (mc) {
    args$gamma <- gamma * .mcp_mean_curvature(m$x, w, TRUE, p) / curvature
    if (!is.finite(args$gamma) || args$gamma <= 1) return(NULL)
  }
  f <- .call_by_name(".sparsenal_cox", args)
  if (mc) f$gamma <- gamma
  # The Cox likelihood is invariant to a common additive constant.
  # Keep the centered predictor for the numerical work and return
  # the uncentered linear predictor for new data.
  .free_cox_recover(m, f, original, inp, gamma, penalty, w, curvature)
}

.free_cox_recover <- function(m, f, original, inp, gamma, penalty, w, curvature) {
  raw <- m$raw
  n <- inp$n
  p <- ncol(original)
  rec <- .free_back(m, f$beta, rep(0, length(f$lambda)))
  B <- f$beta <- rec$beta
  f$free_recovery <- TRUE
  f$df <- if (penalty == "groupfused") .groupfused_df(f$D, B, TRUE) else
    as.integer(colSums(abs(B) > if (raw) 1e-10 else 0))
  scale <- if (!raw && f$standardize) standardize_inputs(original, numeric(n), TRUE, w)$scale else rep(1, p)
  V <- if (raw) .free_contrasts(f$D, B) else B * scale
  gid <- if (raw) f$d.groups else if (!is.null(f$groups)) as.integer(factor(f$groups)) - 1L
  gw <- f$group.weights %||% f$d.weights %||% f$penalty.factor %||% rep(1, nrow(V))
  pen <- vapply(seq_along(f$lambda), function(j) {
    v <- V[, j]
    size <- if (is.null(gid)) abs(v) else .group_norms(v, gid, length(gw))
    a <- f$lambda[j] * gw
    if (grepl("mcp", penalty, fixed = TRUE))
      return(sum(ifelse(size <= gamma * a / curvature, a * size - curvature * size^2 / (2 * gamma),
                        gamma * a^2 / (2 * curvature))))
    if (penalty == "twin.b") return(sum(a * .ncg_twin_rho(size, f$tau, 1L)))
    if (any(is.infinite(gw) & size > 0)) return(Inf)
    sum((a * size)[is.finite(gw)])
  }, numeric(1))
  eta <- .free_predict(original, B, rec$a0)
  E <- eta + inp$offset
  mult <- if (raw) n else 1
  probe <- function(j, u) cox_probe_cpp(E[, j], inp$time, inp$status, w, inp$strata, u, inp$efron)
  value <- rep(Inf, ncol(B))
  U <- matrix(NA_real_, n, ncol(B))
  for (j in seq_len(ncol(B))) {
    at <- tryCatch(probe(j, numeric(n)), error = function(e) NULL)
    if (is.null(at)) next
    U[, j] <- mult * at$grad
    value[j] <- mult * at$value
  }
  f$objective <- value + pen
  f$penalty_value <- pen
  f$deviance <- if (raw) 2 * value else 2 * sum(inp$weights) * value
  f$dev.ratio <- 1 - f$deviance / f$nulldev
  # The final column is the additive constant. All risk set scores and
  # Hessian products sum to zero within each stratum.
  m$design <- m$design[, -ncol(m$design), drop = FALSE]
  m$intercept <- FALSE
  m$fac <- NULL
  s <- list(penalty = penalty, family = list(family = "cox"), gamma = gamma,
            tau = f$tau, center = numeric(p), scale = scale, curvature = curvature,
            resolved = list(observation_weights = w, offset = inp$offset))
  tmp <- f
  tmp$fit_spec <- s
  if (!raw) tmp$groups <- gid
  loss <- list(score = U[m$ok, , drop = FALSE], step = function(j, H, error)
    .free_cox_step(H, error, function(v) probe(j, v), m$ok,
                   list(weights = w, scale = mult / n)))
  check <- .free_check(m, tmp, original, inp$status, eta, f, loss, if (raw) V)
  if (is.null(check)) check <- list(kkt = Inf, gap = Inf)
  name <- if (is.null(f$gap)) "local_gap" else "gap"
  f$kkt <- pmax(f$kkt, check$kkt)
  f[[name]] <- pmax(f[[name]], check$gap)
  f$converged <- f$converged & is.finite(f$kkt) & f$kkt <= f$tol & is.finite(f$objective)
  pass <- f$converged & is.finite(f[[name]]) & f[[name]] <= f$tol
  if (any(f$certified & !pass)) warning(sprintf(
    "The Cox certificate in the original coordinates failed at %d of %d penalty values. Inspect fit$certified.",
    sum(f$certified & !pass), length(pass)), call. = FALSE)
  f$certified <- f$certified & pass
  f
}
