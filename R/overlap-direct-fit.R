# Direct overlapping group penalties through the group interface
# (groups = <list>, overlap = "direct"):
#   (1/n) loss(a0 + X beta) + lambda sum_g w_g ||b_{G_g}||_2,
# or the MCP of the norms, with b the coefficients of the standardized
# columns, as for penalty = "group" and "groupmcp". The solvers of
# penalty = "groupfused" and "groupfusedmcp" fit the standardized columns
# with the summed loss at n lambda, and the result is returned in the units
# of the group penalties. A lasso part adds one group per coefficient.
.direct_overlap_penalties <- c("sgl", "groupmcp")

.is_direct_overlap <- function(overlap, groups, penalty) {
  overlap <- match.arg(overlap, c("latent", "direct"))
  if (overlap == "latent") return(FALSE)
  penalty <- if (identical(penalty[1L], "group")) "sgl" else penalty[1L]
  if (!penalty %in% .direct_overlap_penalties)
    stop(sprintf("overlap = 'direct' applies to penalty = 'group', 'sgl' and 'groupmcp', not '%s'", penalty),
         call. = FALSE)
  is.list(groups)                            # a vector defines groups without overlap
}

# The penalty as one on D b, for p standardized coefficients b.
.direct_overlap_operator <- function(groups, p, group.weights, alpha, penalty) {
  op <- overlap_group_matrix(groups, p)
  w <- if (is.null(group.weights)) sqrt(lengths(groups, use.names = FALSE)) else as.numeric(group.weights)
  if (length(w) != length(groups)) stop("group.weights must have length equal to the number of groups", call. = FALSE)
  if (anyNA(w) || any(!is.finite(w)) || any(w < 0)) stop("group.weights must be finite and nonnegative", call. = FALSE)
  if (!is.numeric(alpha) || length(alpha) != 1L || is.na(alpha) || alpha < 0 || alpha > 1)
    stop("alpha must be a single value in [0, 1]", call. = FALSE)
  if (identical(penalty, "groupmcp")) alpha <- 0
  D <- op$D; id <- op$d.groups; v <- (1 - alpha) * w
  if (alpha > 0) {
    D <- rbind(D, Matrix::Diagonal(p)); id <- c(id, length(w) + seq_len(p)); v <- c(v, rep(alpha, p))
  }
  list(D = methods::as(D, "CsparseMatrix"), id = id, v = v, w = w, alpha = alpha)
}

# The MCP of the group penalties has the concavity 1 / gamma, and that of the
# penalties on D beta c / gamma, c the mean curvature of the loss per
# coefficient. The two agree for standardized columns.
# For the other families `curvature` is that of the loss at the intercept-only
# fit (gamma_scale), and gamma may be any positive number.
.direct_overlap_gamma <- function(gamma, Xs, w, curvature = NULL) {
  if (!is.null(curvature)) {
    if (!is.numeric(gamma) || length(gamma) != 1L || !is.finite(gamma) || gamma <= 0)
      stop("penalty = 'groupmcp' requires a single gamma > 0", call. = FALSE)
    return(gamma / curvature * sum(w * Xs^2) / (nrow(Xs) * ncol(Xs)))
  }
  if (!is.numeric(gamma) || length(gamma) != 1L || !is.finite(gamma) || gamma <= 1)
    stop("penalty = 'groupmcp' with overlap = 'direct' requires a single gamma > 1", call. = FALSE)
  c <- sum(w * Xs^2) / (nrow(Xs) * ncol(Xs))
  if (abs(c - 1) < 1e-10) return(gamma)
  if (gamma * c <= 1)
    stop("The concavity 1 / gamma exceeds the mean curvature of the loss on the scale of x; use standardize = TRUE or a larger gamma.",
         call. = FALSE)
  gamma * c
}

# `args`: the evaluated arguments of sparsenal(); `supplied`: their names.
.sparsenal_direct <- function(args, call) {
  penalty <- if (identical(args[["penalty"]][1L], "group")) "sgl" else args[["penalty"]][1L]
  bad <- names(args)[names(args) %in% c("D", "d.groups", "d.weights", "penalty.factor", "warm_beta", "lambda0", "theta") &
                     !vapply(args, is.null, NA)]
  if (length(bad))
    stop(sprintf("overlap = 'direct' does not support the argument(s) %s", paste(bad, collapse = ", ")), call. = FALSE)
  if (!identical(tolower((args[["engine"]] %||% "cpp")[1L]), "cpp"))
    stop("overlap = 'direct' requires engine = 'cpp'", call. = FALSE)
  x <- args[["x"]]
  if (inherits(x, "sparsenal_fold_rows")) x <- .cv_fold_rows_x(x)
  if (is.null(x)) stop("overlap = 'direct' requires a design matrix x", call. = FALSE)
  if (methods::is(x, "sparseMatrix"))
    stop("overlap = 'direct' requires a dense x; convert with as.matrix(x)", call. = FALSE)
  x <- .validate_x(x)
  family <- args[["family"]] %||% "gaussian"
  if (is.character(family) && family[1L] %in% c("negbin", "mgaussian"))
    stop("overlap = 'direct' is available for the Gaussian, binomial (logit), Poisson (log) and Cox models", call. = FALSE)
  spec <- glm_family_spec(family)
  if (!spec$fallback && !spec$code %in% c(0L, 3L, 7L))
    stop(sprintf("overlap = 'direct' is available for the Gaussian, binomial (logit), Poisson (log) and Cox models; got %s with the %s link",
                 spec$family$family, spec$family$link), call. = FALSE)
  gaussian <- spec$code == 0L
  y <- .validate_y(args[["y"]], .family_name(family))
  n <- nrow(x); p <- ncol(x)
  if (length(y) != n)
    stop(sprintf("length(y) = %d does not match the number of rows of x = %d", length(y), n), call. = FALSE)
  obs <- .validate_observation_args(args[["weights"]], args[["offset"]], n)
  w <- obs$weights
  if (!is.null(w)) w <- w * n / sum(w)
  standardize <- args[["standardize"]] %||% TRUE
  if (!is.logical(standardize) || length(standardize) != 1L || is.na(standardize))
    stop("standardize must be TRUE or FALSE", call. = FALSE)
  op <- .direct_overlap_operator(args[["groups"]], p, args[["group.weights"]], args[["alpha"]] %||% 0, penalty)
  # Direct groups may leave some coefficients entirely unpenalized.
  # Test their dependence on the original columns, before centering.
  mapping <- if (op$alpha == 0 && (length(unique(op$D@p)) != ncol(op$D) + 1L ||
                                  any(op$v == 0)))
    .free_design(x, "groupfused", op$D, 0, NULL, NULL, NULL, op$v, 0,
                 TRUE, w, NULL, op$id)
  s <- standardize_inputs(mapping$x %||% x, if (gaussian) y - (obs$offset %||% 0) else y, standardize, w)
  Xs <- unname(s$Xs)
  gamma <- args[["gamma"]] %||% 3
  curvature <- if (!gaussian && penalty == "groupmcp") {
    if (match.arg(args[["gamma_scale"]][1L], c("curvature", "none")) == "none") 1 else
      .glm_null_curvature(y, family, w, obs$offset)
  }
  inner <- args[!names(args) %in% c("x", "y", "penalty", "groups", "overlap", "alpha", "group.weights", "standardize",
                                    "gamma", "gamma_scale", "weights", "offset", "lambda", "D", "d.groups", "d.weights",
                                    "penalty.factor", "warm_beta", "lambda0", "lambda1", "theta", "tau", "sieve",
                                    "glm_method", "sgl_inner")]
  inner <- c(list(x = Xs, y = if (gaussian) s$yc else y, penalty = if (penalty == "sgl") "groupfused" else "groupfusedmcp",
                  D = op$D, d.groups = op$id, group.weights = op$v), inner,
             if (penalty == "groupmcp") list(gamma = .direct_overlap_gamma(gamma, Xs, w %||% rep(1, n), curvature)),
             if (!is.null(args[["lambda"]])) list(lambda = n * args[["lambda"]]),
             if (!is.null(w)) list(weights = w),
             if (!gaussian && !is.null(obs$offset)) list(offset = obs$offset))
  # The messages of the inner fit name its penalty; the one below replaces them.
  fit <- withCallingHandlers(do.call(.sparsenal_fit, inner, quote = TRUE), warning = function(e)
    if (grepl("did not reach", conditionMessage(e), fixed = TRUE)) invokeRestart("muffleWarning"))
  if (!is.null(mapping)) {
    # A row of D selects one standardized coefficient. Its scale
    # belongs in the original-coordinate contrast.
    D <- op$D %*% Matrix::Diagonal(x = s$scale)
    fit <- .free_outer(fit, mapping, x, y, D, s$scale, s$center, w, obs$offset,
                       gamma / (curvature %||% 1), if (gaussian) s$ybar else 0)
    fit <- .direct_overlap_result(fit, 1 / n, list(scale = 1, center = numeric(p)), colnames(x))
    orig <- standardize_inputs(x, y, standardize, w)
    s$center <- orig$center
    s$scale <- orig$scale
  } else {
    fit <- .direct_overlap_result(fit, 1 / n, s, colnames(x))
    if (gaussian) fit$a0 <- s$ybar + fit$a0
  }
  fit$penalty <- penalty; fit$groups <- args[["groups"]]; fit$group.weights <- op$w; fit$overlap <- "direct"
  fit$standardize <- standardize; fit$call <- call
  if (penalty == "sgl") fit$alpha <- op$alpha else fit$gamma <- gamma
  if (!is.null(curvature)) fit$gamma_effective <- gamma / curvature
  fs <- fit$fit_spec
  user <- list(penalty = penalty, groups = args[["groups"]], overlap = "direct", group.weights = args[["group.weights"]],
               standardize = standardize, weights = obs$weights, offset = obs$offset, alpha = op$alpha,
               gamma = gamma, gamma_scale = args[["gamma_scale"]][1L] %||% "curvature", lambda = fit$lambda, intercept = TRUE, center = s$center, scale = s$scale,
               D = NULL, d.groups = NULL)
  fs[names(user)] <- user
  fs$gamma_effective <- fit$gamma_effective
  fs$capability <- .direct_overlap_capability(family, penalty)
  fs$objective_contract[c("normalization", "coordinates")] <- list("mean", "standardized")
  now <- list(penalty = penalty, intercept = TRUE, standardize = standardize, center = s$center, scale = s$scale,
              D = NULL, d.groups = NULL, groups = args[["groups"]], group.weights = op$w, coordinates = "standardized",
              observation_weights = w %||% rep(1, n), offset = obs$offset %||% rep(0, n))
  fs$resolved[names(now)] <- now
  fs$resolved$penalty_parameters[c("gamma", "alpha")] <- list(gamma, op$alpha)
  fit$fit_spec <- fs
  bad <- sum(!fit$certified)
  if (bad)
    warning(sprintf("%s with overlap = 'direct': %d of %d lambda values did not pass the certificate at tol %.2e (max KKT %.2e); inspect fit$certified, fit$kkt and fit$%s.",
                    if (penalty == "sgl") "group lasso" else "group MCP", bad, length(fit$certified), fit$tol,
                    max(fit$kkt), if (is.null(fit$gap)) "local_gap" else "gap"), call. = FALSE)
  fit
}

# A fit on standardized columns and the summed loss, in the units of the group
# penalties: `unit` multiplies the objective and lambda.
.direct_overlap_result <- function(fit, unit, s, names) {
  beta <- as.matrix(fit$beta) / s$scale
  dimnames(beta) <- if (is.null(names) && !inherits(fit, "sparsenal_cox")) NULL else list(names, NULL)
  fit$beta <- beta
  if (!is.null(fit$a0)) fit$a0 <- fit$a0 - as.numeric(crossprod(beta, s$center))
  for (nm in intersect(c("lambda", "objective", "loss", "penalty_value", "lambda_max"), names(fit))) fit[[nm]] <- fit[[nm]] * unit
  if (is.data.frame(fit$diagnostics))
    for (nm in intersect(c("lambda", "objective", "loss", "penalty"), names(fit$diagnostics)))
      fit$diagnostics[[nm]] <- fit$diagnostics[[nm]] * unit
  fit$D <- fit$d.groups <- NULL
  fit
}

# The group penalties' capabilities without leave-one-out, whose formulas are
# those of the latent form.
.direct_overlap_capability <- function(family, penalty) {
  cap <- .model_capability(family, penalty, "cpp", "dense", latent = TRUE)
  cap$alo <- FALSE
  cap$alo_conditions <- "ALO is not available for overlap = 'direct'"
  cap
}

# Cox models: x, already validated, on the rows used.
.cox_direct_overlap <- function(x, inp, penalty, lambda, nlambda, ratio, gamma, groups, group.weights, alpha,
                                standardize, tol, dfmax, pmax, fdev, devmax, max_irls, call) {
  n <- inp$n; total <- sum(inp$weights)
  op <- .direct_overlap_operator(groups, ncol(x), group.weights, alpha, penalty)
  w <- inp$weights
  # Direct groups may leave some coefficients entirely unpenalized.
  # Test their dependence on the original columns, before centering.
  mapping <- if (op$alpha == 0 && (length(unique(op$D@p)) != ncol(op$D) + 1L ||
                                  any(op$v == 0)))
    .free_design(x, "groupfused", op$D, 0, NULL, NULL, NULL, op$v, 0,
                 TRUE, w, NULL, op$id)
  s <- standardize_inputs(mapping$x %||% x, numeric(n), standardize, inp$weights * n / total)
  Xs <- unname(s$Xs)
  mcp <- penalty == "groupmcp"
  fit <- .cox_structured(Xs, inp, if (mcp) "groupfusedmcp" else "groupfused", if (!is.null(lambda)) total * lambda,
    nlambda, ratio, if (mcp) .direct_overlap_gamma(gamma, Xs, inp$weights * n / total) else gamma,
    op$D, NULL, op$id, op$v, tol, dfmax, pmax, fdev, devmax, max_irls, NULL, call)
  if (!is.null(mapping)) {
    # A row of D selects one standardized coefficient. Its scale
    # belongs in the original-coordinate contrast.
    D <- op$D %*% Matrix::Diagonal(x = s$scale)
    fit <- .free_outer(fit, mapping, x, NULL, D, s$scale, s$center, w, inp$offset, gamma, inp = inp)
    s <- list(scale = 1, center = numeric(ncol(x)))
  }
  fit <- .direct_overlap_result(fit, 1 / total, s, colnames(x))
  fit$penalty <- penalty; fit$groups <- groups; fit$group.weights <- op$w; fit$overlap <- "direct"
  fit$standardize <- standardize
  if (mcp) fit$gamma <- gamma else { fit$alpha <- op$alpha; fit$gamma <- NULL }
  fit
}
