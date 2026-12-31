# Cox models with a penalty on D beta (inst/include/cox_structured.h):
#   l(x beta + offset) + lambda (gamma ||beta||_1 + sum_i |(D beta)_i|)   (genlasso)
#   l(x beta + offset) + lambda sum_g w_g ||(D beta)_g||_2                (groupfused)
# and the MCP forms of the second term (genmcp, groupfusedmcp), l the
# negative log partial likelihood less its infimum. As for the other
# families, the loss is a sum over observations and x keeps its own scale.
.cox_structured_penalties <- c("genlasso", "genmcp", "groupfused", "groupfusedmcp")

# Keep the residual and certification distinct. Directed fits have an
# additional feasibility test in .directed_path(). A descent ray or a
# nonfinite returned point cannot pass even with small residuals.
.cox_structured_checks <- function(res, tol) {
  ok <- is.finite(res$kkt) & res$kkt <= tol & is.finite(res$objective) &
    colSums(!is.finite(res$beta)) == 0L & !(res$unbounded %in% c(TRUE, NA))
  certified <- ok & is.finite(res$gap) & res$gap <= tol
  if (!is.null(res$certified)) certified <- certified & (res$certified %in% TRUE)
  list(converged = ok, certified = certified)
}

.cox_structured <- function(x, inp, penalty, lambda, nlambda, ratio, gamma, D, d.weights, d.groups,
                            group.weights, tol, dfmax, pmax, fdev, devmax, max_irls, rows, call) {
  p <- ncol(x); n <- inp$n
  if (is.null(D)) stop(sprintf("penalty = '%s' requires a D matrix", penalty), call. = FALSE)
  Ds <- .as_dgC_matrix(D)
  if (ncol(Ds) != p) stop(sprintf("ncol(D) = %d must equal ncol(x) = %d", ncol(Ds), p), call. = FALSE)
  if (nrow(Ds) < 1L) stop("D must have at least one row", call. = FALSE)
  grouped <- penalty %in% c("groupfused", "groupfusedmcp")
  nonconvex <- penalty %in% c("genmcp", "groupfusedmcp")
  if (nonconvex && (!is.numeric(gamma) || length(gamma) != 1L || !is.finite(gamma) || gamma <= 1))
    stop(sprintf("penalty = '%s' with family = 'cox' requires a single gamma > 1", penalty), call. = FALSE)
  l1 <- if (identical(penalty, "genlasso")) gamma else 0
  if (!is.numeric(l1) || length(l1) != 1L || !is.finite(l1) || l1 < 0)
    stop("penalty = 'genlasso' requires a single finite gamma >= 0", call. = FALSE)
  id <- integer(0)
  if (grouped) {
    if (!is.null(d.weights))
      stop("d.weights applies to penalty = 'genlasso' or 'genmcp'; the group fused penalties take group.weights",
           call. = FALSE)
    if (is.null(d.groups) || length(d.groups) != nrow(Ds) || anyNA(d.groups))
      stop(sprintf("penalty = '%s' requires 'd.groups' of length nrow(D) = %d without missing values",
                   penalty, nrow(Ds)), call. = FALSE)
    f <- factor(d.groups); id <- as.integer(f) - 1L
    w <- if (is.null(group.weights)) sqrt(tabulate(id + 1L, nlevels(f))) else as.numeric(group.weights)
    if (length(w) != nlevels(f) || any(!is.finite(w)) || any(w < 0) || !any(w > 0))
      stop("group.weights must be finite and nonnegative, one per block of d.groups, with a positive entry",
           call. = FALSE)
    directions <- attr(group.weights, "direction")          # terms with a direction (R/directed.R)
    penalized <- (w > 0 | (directions %||% FALSE))[id + 1L]
  } else {
    w <- if (is.null(d.weights)) rep(1, nrow(Ds)) else as.numeric(d.weights)
    if (length(w) != nrow(Ds) || any(!is.finite(w)) || any(w < 0) || !any(w > 0))
      stop("d.weights must be finite and nonnegative, of length nrow(D), with a positive entry", call. = FALSE)
    penalized <- w > 0
  }
  N <- if (l1 > 0) methods::as(Matrix::Matrix(0, p, 0L, sparse = TRUE), "CsparseMatrix") else
    methods::as(.sparse_null_basis(Ds[penalized, , drop = FALSE]), "CsparseMatrix")
  sub <- if (is.null(rows)) integer(0) else as.integer(rows - 1L)
  head <- cox_structured_head_cpp(x, sub, inp$time, inp$status, inp$weights, inp$strata, inp$offset, N, inp$efron)
  if (!head$ok)
    stop("The partial likelihood has no maximum over the coefficients that the penalty leaves free (D beta = 0).",
         call. = FALSE)
  auto <- is.null(lambda)
  if (auto) {
    score <- head$score
    lmax <- if (grouped) lambda_max_groupfused(NULL, -score, Ds, id, w) else
      lambda_max_genlasso(NULL, -score, .as_dgC_matrix(Matrix::Diagonal(x = w[penalized]) %*% Ds[penalized, , drop = FALSE]),
                          l1)
    lmax <- as.numeric(lmax)
    if (!(lmax > 1e-12 * (1 + max(abs(score)))))
      stop("the partial likelihood carries no information about D beta (lambda_max = 0); no path can be fitted",
           call. = FALSE)
    lambda <- make_lambda_path_genlasso(lmax, nlambda, ratio)
  } else lmax <- NA_real_
  if (grouped && !is.null(directions)) {
    res <- .directed_path(x, c(inp$time, inp$status), Ds, id, w, directions, 3L, inp$weights, inp$offset, as.integer(inp$strata), N,
                          head$beta, head$score, if (!auto) lambda, nlambda, ratio, if (nonconvex) gamma else 0, head$curvature, tol,
                          c(dfmax, pmax, fdev, devmax), max_irls, efron = inp$efron)
    lambda <- res$lambda
    if (auto) lmax <- res$lambda_max
  } else res <- cox_structured_path_cpp(x, sub, inp$time, inp$status, inp$weights, inp$strata, inp$offset, Ds, N,
                                 id, w, l1, if (nonconvex) gamma else 0, head$curvature, lambda,
                                 if (l1 > 0) numeric(p) else head$beta, tol, max_irls,
                                 c(dfmax, pmax, fdev, devmax), inp$efron)
  L <- ncol(res$beta)
  beta <- res$beta
  dimnames(beta) <- list(colnames(x), NULL)
  checks <- .cox_structured_checks(res, tol)
  fit <- list(beta = beta, lambda = lambda[seq_len(L)],
              df = as.integer(if (grouped) .groupfused_df(Ds, beta) else colSums(abs(beta) > 1e-10)),
              dim = c(p, L), dev.ratio = 1 - res$dev / res$nulldev, nulldev = res$nulldev, deviance = res$dev,
              npasses = as.integer(res$steps), kkt = res$kkt, converged = checks$converged,
              certified = checks$certified, objective = res$objective,
              lambda_max = lmax, family = "cox", penalty = penalty, gamma = if (!grouped || nonconvex) gamma,
              ties = inp$ties, standardize = FALSE, tol = tol, n = n, nevent = sum(inp$status),
              offset = any(inp$offset != 0), strata = length(unique(inp$strata)) > 1L, hessian = "exact",
              refresh = as.integer(res$hessians), call = call, D = Ds)
  if (grouped) { fit$d.groups <- id; fit$group.weights <- w } else fit$d.weights <- d.weights
  if (nonconvex) fit$local_gap <- res$gap else fit$gap <- res$gap
  fit$diagnostics <- list(general_solves = as.integer(res$general))
  bad <- which(!fit$certified)
  if (length(bad))
    warning(sprintf("family = 'cox': %d of %d lambda values did not pass the certificate at tol %.2e (max KKT %.2e); inspect fit$certified, fit$kkt and fit$%s.",
                    length(bad), L, tol, max(res$kkt[bad]), if (nonconvex) "local_gap" else "gap"), call. = FALSE)
  structure(fit, class = "sparsenal_cox")
}
