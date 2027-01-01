#' Penalized regression paths
#'
#' Fits a regression model with a penalty at a decreasing sequence of `lambda`.
#' With the default penalty and a Gaussian response, the estimate minimizes
#' `(1/(2n)) sum_i (y_i - a0 - x_i'beta)^2 + lambda sum_j |beta_j|`, where the
#' predictors are standardized before the penalty is applied. This is the
#' parametrization of \pkg{glmnet}.
#'
#' The penalties, their formulas and the arguments that each of them uses are
#' described in [sparsenal_penalties], the families and links in
#' [sparsenal_families], the components of the result and the checks of
#' optimality in [sparsenal_fit], and the nonconvex penalties in
#' [sparsenal_nonconvex]. An argument that is supplied and that the penalty does
#' not use is an error.
#'
#' @param x numeric matrix with `n` rows and `p` columns, dense or a sparse
#'   matrix of the \pkg{Matrix} package; a formula such as
#'   `y ~ fuse(age) + group(z1, z2) + sex` with `data` (see [formula_terms]); or
#'   `NULL` for denoising with a penalty on `D`, where the model has one mean per
#'   observation (see [sparsenal_penalties]).
#' @param y numeric response of length `n`. For `family = "mgaussian"` a matrix
#'   with one column per response, and for `family = "cox"` a
#'   [survival::Surv()] object for right-censored data or a matrix with the
#'   columns time and status (1 for an event).
#' @param family `"gaussian"` (default), `"binomial"`, `"poisson"`, `"negbin"`,
#'   `"mgaussian"`, `"cox"`, or a family object such as `Gamma("log")` or
#'   `binomial("probit")`. See [sparsenal_families].
#' @param lambda decreasing sequence of penalty levels. By default a sequence of
#'   `nlambda` values is computed from the data.
#' @param nlambda number of values of `lambda`.
#' @param lambda.min.ratio smallest `lambda` as a fraction of the largest. The
#'   default is 0.01 when `n < p` and 1e-4 otherwise.
#' @param penalty one of `"lasso"` (default), `"mcp"`, `"twin"`, `"ssl"`
#'   (spike-and-slab lasso), and `"genlasso"`, `"genmcp"` and `"gentwin"` for
#'   penalties on `D %*% beta`. With `groups` or `d.groups` the penalty applies
#'   to the norms of the groups. Other accepted names, such as `"group"` and
#'   `"groupfused"`, are listed in [sparsenal_penalties].
#' @param ridge number in `[0, 1)`, the share of the penalty in a squared part,
#'   for `penalty = "lasso"` (elastic net) and `"mcp"`. The default is 0, no
#'   squared part, and `ridge = 0.1` corresponds to `alpha = 0.9` in
#'   \pkg{glmnet}. See the section on correlated predictors below.
#' @param D matrix with `p` columns whose rows define the penalized contrasts, for
#'   the penalties `"genlasso"`, `"genmcp"` and `"gentwin"`; see
#'   [fusion_matrix_1d()], [graph_diff_matrix()] and [trendfilter_matrix()].
#' @param groups group of each column of `x` (a vector of length `p`), or a list
#'   of column indices for overlapping groups. Used by the lasso, MCP and TWIN.
#' @param d.groups group of each row of `D` (a vector of length `nrow(D)`). Used by
#'   the penalties on `D`.
#' @param terms optional list of [lasso()], [group()], [fuse()] and
#'   [hierarchy()] terms, which describe penalties for sets of columns of `x`
#'   and are combined in one model, with `penalty = "lasso"` or `"mcp"`. The
#'   loss is a mean, the intercept is not penalized, and a dense `x` is
#'   required. Available for the Gaussian, binomial (logit), Poisson (log) and
#'   Cox models; see [penalty_terms].
#' @param other with `terms`, the treatment of columns in no term, which are
#'   listed in a message: `"penalized"` (default), one at a time with the lasso
#'   or the MCP as in a [lasso()] term, or `"unpenalized"`.
#' @param multipliers with `terms` or a formula with terms, `"fixed"` (default)
#'   or `"estimated"`. The tuning parameter of a term is `lambda` times its
#'   multiplier. With `"fixed"` the multipliers are those given in the terms, 1
#'   by default. With `"estimated"` they are estimated from the data; see
#'   [penalty_terms].
#' @param data a data frame with the variables of the formula, when the first
#'   argument is a formula; see [formula_terms].
#' @param alpha number in `[0, 1]`, the share of the absolute values of the
#'   coefficients in the sparse group lasso, `penalty = "lasso"` with `groups`.
#'   The default 0 is the group lasso. This is not the `alpha` of
#'   \pkg{glmnet}, for which see `ridge`.
#' @param gamma for the MCP penalties, the concavity parameter (default 3).
#'   Larger values give estimates closer to those of the lasso. For
#'   `penalty = "genlasso"`, the weight of `sum_j |beta_j|` relative to the
#'   penalty on `D %*% beta` (default 0).
#' @param tau for the TWIN penalties, the size of a coefficient at which the
#'   penalty is largest (default 0.15 on the standardized scale); see
#'   [sparsenal_penalties] for the penalties on `D`.
#' @param weights nonnegative observation weights of length `n`; see
#'   [sparsenal_penalties] for the scale of the loss.
#' @param offset vector of length `n` that is added to the linear predictor.
#' @param strata for `family = "cox"`, the stratum of each observation.
#' @param ties for `family = "cox"`, the approximation of the partial likelihood
#'   for tied event times, `"efron"` (the default of `survival::coxph()`) or
#'   `"breslow"`. The two are identical without ties.
#' @param penalty.factor nonnegative multipliers of `lambda`, one per column of
#'   `x`, for the penalties on single coefficients. A coefficient with multiplier
#'   0 is not penalized, and for the lasso `Inf` excludes the predictor. The
#'   finite values are rescaled so that their sum is their number.
#' @param group.weights weights of the groups in `groups` or `d.groups`. The
#'   default is the square root of the number of coefficients or rows in the
#'   group. In the group lasso, a zero weight leaves the group unpenalized.
#'   The automatic path starts from the fit of the unpenalized predictors.
#'   With a positive `alpha` the lasso term still applies to every coefficient.
#'   For convex group fusion with a logit or log link, a zero weight
#'   omits that group of contrasts. At least one group must have a
#'   positive weight. Group fused MCP with these links requires positive
#'   observation and group weights.
#' @param d.weights for `"genlasso"`, `"genmcp"` and `"gentwin"`, nonnegative
#'   weights of the rows of `D`.
#' @param standardize whether the columns of `x` are standardized before the
#'   penalty is applied (default `TRUE`). The coefficients are returned on the
#'   original scale. The penalties on `D` always apply to the original scale.
#' @param dfmax largest number of nonzero coefficients. The path ends at the first
#'   `lambda` at which it is exceeded, so the last fit can have more. All
#'   nonzero coefficients are counted, also for the group penalties. Available
#'   for all penalties except `"ssl"`. The default is no limit.
#' @param pmax largest number of coefficients that are nonzero at one or more
#'   values of `lambda`. The path ends as for `dfmax`. The default is
#'   `2 * dfmax + 20` when `dfmax` is supplied, and no limit otherwise.
#' @param tol tolerance for the check of optimality at each `lambda` (default
#'   1e-6): the bound for `fit$kkt`, and for `fit$gap` or `fit$local_gap` where
#'   they are available. See [sparsenal_fit].
#' @param control settings of the algorithm, from [sparsenal.control()].
#' @param ... `standardize.response` for `family = "mgaussian"` (see
#'   [sparsenal_families]). An unknown argument is an error.
#' @param overlap `"latent"` (default) or `"direct"`, the penalty for a list of
#'   overlapping `groups`; see [sparsenal_penalties].
#' @param gamma_scale `"curvature"` (default) or `"none"`, the scale of `gamma`
#'   for MCP penalties and families other than the Gaussian and Cox; see
#'   [sparsenal_nonconvex].
#' @param lambda0,lambda1,theta parameters of `penalty = "ssl"`; see
#'   [sparsenal_nonconvex].
#'
#' @section Correlated predictors:
#' With `ridge` equal to `r`, the penalty at `lambda` is
#' `sum_j { P(|b_j|; lambda (1 - r) c_j) + lambda r c_j b_j^2 / (2 u) }`, where
#' `b_j` are the coefficients of the standardized predictors, `c_j` the rescaled
#' values of `penalty.factor`, and `P(t; l)` is `l t` for the lasso and
#' `MCP(t; l, gamma)` for the MCP. For a Gaussian response `u` is its standard
#' deviation (divisor `n`, after subtraction of the offset), so that the model
#' does not depend on the unit of the response. For the other families `u` is 1.
#' This is the elastic net of \pkg{glmnet} with `alpha = 1 - ridge` (Zou and
#' Hastie, 2005, without their rescaling of the estimate). `ridge` is available
#' for the Gaussian, binomial (logit), Poisson (log) and Gamma (log) families.
#' It cannot be combined with `groups`, `D`, `terms` or `method = "alo"`, and of
#' the methods in [infer()] only sample splitting is available.
#'
#' @return An object of class `sparsenal`, a list with
#'   \item{beta}{coefficients, a matrix with `p` rows and one column per
#'     `lambda`.}
#'   \item{a0}{intercepts.}
#'   \item{lambda, df}{the values of `lambda` and the number of nonzero
#'     coefficients (for the penalties on `D`, usually of nonzero rows of
#'     `D %*% beta`).}
#'   \item{deviance, nulldev}{deviance of each fit and of the null model.}
#'   \item{kkt, gap, local_gap, certified}{residual of the optimality
#'     conditions, relative bounds on the objective, and whether they are at
#'     most `tol`.}
#'   The other components are described in [sparsenal_fit]. Methods are available for
#'   [coef()][coef.sparsenal], [predict()][predict.sparsenal],
#'   [plot()][plot.sparsenal], `print()` and [summary()][summary.sparsenal].
#' @references Zou, H. and Hastie, T. (2005). Regularization and variable
#'   selection via the elastic net. *Journal of the Royal Statistical Society:
#'   Series B*, 67(2), 301 to 320. \doi{10.1111/j.1467-9868.2005.00503.x}
#' @seealso [cv.sparsenal()] to select `lambda`, [infer()] for confidence intervals,
#'   [sparsenal_capabilities()] for the available combinations of penalty and
#'   family.
#' @examples
#' set.seed(1)
#' n <- 100; p <- 20
#' x <- matrix(rnorm(n * p), n, p)
#' y <- 2 * x[, 1] - 1.5 * x[, 2] + rnorm(n)
#' fit <- sparsenal(x, y)
#' coef(fit, s = 0.1)
#' head(predict(fit, x, s = 0.1))
#'
#' # Two highly correlated predictors, with and without a squared penalty
#' z <- x; z[, 2] <- z[, 1] + 0.1 * rnorm(n)
#' yz <- z[, 1] + z[, 2] + rnorm(n)
#' coef(sparsenal(z, yz), s = 0.2)[2:3, ]
#' coef(sparsenal(z, yz, ridge = 0.5), s = 0.2)[2:3, ]
#'
#' \donttest{
#' # Logistic regression with groups of predictors
#' yb <- rbinom(n, 1, plogis(x[, 1] - x[, 2]))
#' sparsenal(x, yb, family = "binomial", groups = rep(1:4, each = 5))
#'
#' # Fused lasso for a mean that changes at a few positions
#' mu <- rep(c(0, 3, 0), c(30, 40, 30))
#' sparsenal(NULL, mu + rnorm(100), penalty = "genlasso", D = fusion_matrix_1d(100))
#' }
#' @name sparsenal
#' @rdname sparsenal
#' @export
NULL

# Dual hints for the polish of a generalized-lasso path (genlasso_polish_one):
# the engine's duals at the points it left uncertified (`dual_uncertified`,
# Gaussian engine only) and, at the first point of an automatic path, the
# dual behind lambda_max (`head_dual`, with z1 + D'z2 = g; the KKT dual is its
# negative), which certifies the head fit there.
.genlasso_polish_hints <- function(nl, dual_uncertified = NULL, head_dual = NULL) {
  hints <- vector("list", nl); any_hint <- FALSE
  for (j in seq_len(nl)) {
    cols <- list()
    if (j <= length(dual_uncertified) && !is.null(dual_uncertified[[j]]))
      cols[[length(cols) + 1L]] <- as.numeric(dual_uncertified[[j]])
    if (j == 1L && !is.null(head_dual)) cols[[length(cols) + 1L]] <- -as.numeric(head_dual)
    if (length(cols)) {
      len <- vapply(cols, length, 1L)
      cols <- cols[len == len[1]]
      hints[[j]] <- do.call(cbind, cols); any_hint <- TRUE
    }
  }
  if (any_hint) hints else NULL
}

# Face of a generalized-lasso point and the first-face hold of the fdev rule,
# the R counterparts of genlasso_face_signature (ssnal_engine_genlasso.h) and
# PathStop::first_face (path_stop.h): the signed indices of the duals at their
# bounds (active coefficients when lam1 > 0, rows of D that are not fused),
# and TRUE while the path is in the head's face or the one face after it.
.genlasso_face_signature <- function(z, p, lam1, lam2) {
  bound <- c(rep(lam1, p), rep(lam2, length(z) - p))
  on <- bound > 0 & abs(z) >= bound
  paste(which(on) * sign(z[on]), collapse = ",")
}
.genlasso_first_face <- function(face, trusted = rep(TRUE, length(face))) {
  hold <- logical(length(face)); seen <- character(0)
  for (j in seq_along(face)) {
    if (!isTRUE(trusted[j])) { hold[j] <- length(seen) < 3L; next }
    if (length(seen) >= 3L) next
    if (face[j] %in% seen) { hold[j] <- TRUE; next }
    seen <- c(seen, face[j])
    hold[j] <- length(seen) <= 2L
  }
  hold
}

# Resolve/renormalize a user penalty.factor (length p) to the glmnet convention:
# finite entries rescaled to sum to the number of finite entries; 0 stays 0
# (unpenalized/always-in), Inf stays Inf (forced out). Returns NULL for NULL.
.resolve_penalty_factor <- function(penalty.factor, p) {
  if (is.null(penalty.factor)) return(NULL)
  pf <- as.numeric(penalty.factor)
  if (length(pf) != p) stop(sprintf("penalty.factor must have length p = %d; got %d", p, length(pf)), call. = FALSE)
  if (anyNA(pf) || any(pf < 0)) stop("penalty.factor must be non-negative and non-NA", call. = FALSE)
  fin <- is.finite(pf)
  if (!any(fin) || sum(pf[fin]) <= 0) stop("penalty.factor must have at least one finite positive entry", call. = FALSE)
  pf[fin] <- pf[fin] * sum(fin) / sum(pf[fin])
  pf
}

# Gaussian lasso on a sparse design: certified residual coordinate
# descent first on every shape, with a sweep budget that grows with the
# certified work. SSNAL_GAUSS_SPARSE_CD=0 is the off switch (sieved SSNAL on
# wide designs, fixed budget p + 3 nlambda elsewhere).
.gauss_sparse_cd_on <- function() !identical(Sys.getenv("SSNAL_GAUSS_SPARSE_CD"), "0")
# Exact 1-D fused lasso route for Gaussian denoising with a chain D
# (inst/include/fused1d_exact.h); SSNAL_FUSED1D_EXACT=0 is the off switch.
.fused1d_exact_on <- function() !identical(Sys.getenv("SSNAL_FUSED1D_EXACT"), "0")
# Exact solvers for trend filtering: second differences
# (inst/include/trend_exact.h), and third and fourth differences
# (inst/include/trend_order_exact.h), at any spacing. SSNAL_TREND_EXACT=0 is the off switch.
.trend_exact_on <- function() !identical(Sys.getenv("SSNAL_TREND_EXACT"), "0")
# Exact solver for differences along the edges of any graph
# (inst/include/graph_exact.h); SSNAL_GRAPH_EXACT=0 is the off switch.
.graph_exact_on <- function() !identical(Sys.getenv("SSNAL_GRAPH_EXACT"), "0")

#' @rdname sparsenal
#' @export
sparsenal <- function(x, y, family = "gaussian", lambda = NULL, nlambda = 100, lambda.min.ratio = NULL,
                      penalty = "lasso", ridge = 0, D = NULL, groups = NULL, d.groups = NULL,
                      terms = NULL, other = "penalized", multipliers = "fixed", data = NULL, alpha = 0, gamma = 0,
                      tau = 0.15, weights = NULL, offset = NULL, strata = NULL, ties = "efron",
                      penalty.factor = NULL, group.weights = NULL, d.weights = NULL,
                      standardize = TRUE, dfmax = NULL, pmax = NULL, tol = 1e-6,
                      control = sparsenal.control(), ..., overlap = "latent", gamma_scale = "curvature",
                      lambda0 = NULL, lambda1 = 1, theta = NULL) {
  call <- match.call()
  if (.is_formula_call(x, match.call(expand.dots = FALSE)$...))
    return(.formula_fit(call, parent.frame(), sparsenal))
  if (!is.null(data)) stop("data requires a formula as the first argument", call. = FALSE)
  args <- .supplied_arguments(call, environment(), list(...), names(formals(sparsenal)))
  args <- .multiplier_arguments(args[names(args) != "data"])
  fit <- .call_by_name(".sparsenal_fit", .model_arguments(args))
  fit$call <- call
  fit
}

# The fit, with the arguments as a flat list (R/arguments.R). Calls within the
# package use this function, which does not report unused arguments.
.sparsenal_fit <- function(x, y, family = c("gaussian", "binomial", "poisson"), lambda = NULL,
                      nlambda = 100, lambda_min_ratio = NULL, lambda.min.ratio = NULL, standardize = TRUE,
                      penalty = c("lasso", "genlasso", "genmcp", "sgl", "group", "groupfused", "mcp", "ssl",
                                  "twin.a", "twin.b", "groupmcp", "groupfusedmcp",
                                  "grouptwin.a", "grouptwin.b", "gentwin.a", "gentwin.b",
                                  "groupfusedtwin.a", "groupfusedtwin.b"),
                      D = NULL, gamma = 0, tau = 0.15,
                      groups = NULL, d.groups = NULL, d.weights = NULL, alpha = 0, group.weights = NULL,
                      penalty.factor = NULL,
                      lambda0 = NULL, lambda1 = 1, theta = NULL, ridge = 0,
                      engine = c("cpp", "r"), solver = c("auto", "direct", "cg"),
                      glm_method = c("direct", "irls", "cd"),
                      sgl_inner = c("cd", "ssnal"),
                      tol = 1e-6, sigma_max = NULL, sieve = "auto", max_lla = 10000L,
                      lla_start = c("path", "convex"), warm_beta = NULL,
                      dfmax = NULL, pmax = NULL, fdev = 1e-5, devmax = 0.999, control = list(),
                      gamma_scale = c("curvature", "none"), overlap = c("latent", "direct"),
                      terms = NULL, other = c("penalized", "unpenalized"), .free_checked = FALSE, ...) {
  # Terms (R/terms-fit.R); the Cox driver has its own branch.
  if (!is.null(terms) && !identical(family, "cox")) {
    term_args <- lapply(as.list(match.call(expand.dots = TRUE))[-1L], eval, envir = parent.frame())
    return(.sparsenal_terms(term_args, match.call()))
  }
  # Overlapping groups penalized directly (R/overlap-direct-fit.R). The Cox
  # driver has its own branch.
  if (!missing(overlap) && !identical(family, "cox") && .is_direct_overlap(overlap, groups, penalty)) {
    direct_args <- lapply(as.list(match.call(expand.dots = TRUE))[-1L], eval, envir = parent.frame())
    return(.sparsenal_direct(direct_args, match.call()))
  }
  # Negative binomial with theta estimated: alternating fits at fixed theta
  # (R/negbin.R) around this function.
  if (identical(family, "negbin")) {
    nb_args <- lapply(as.list(match.call(expand.dots = TRUE))[-1L], eval,
                      envir = parent.frame())
    return(.sparsenal_negbin(nb_args, match.call()))
  }
  # Capture the caller's raw dfmax (before any defaulting or the explicit-
  # lambda auto-disable below) so pmax's default sizing can be based on what
  # the caller actually asked for, independent of whether the auto-disable
  # silently turns dfmax's STOPPING rule off for this call. See the pmax
  # default resolution further below for why this separate variable exists.
  if (is.character(family) && length(family) == 1L && identical(family, "mgaussian")) {
    mg_bad <- setdiff(names(match.call())[-1L], c("x", "y", "family", "lambda", "nlambda", "lambda_min_ratio",
      "lambda.min.ratio", "standardize", "penalty", "penalty.factor", "tol", "dfmax", "pmax", "fdev",
      "devmax", "solver", "control"))
    mg_bad <- setdiff(mg_bad, "")
    mg_bad <- mg_bad[mg_bad %in% names(formals(.sparsenal_fit)) & mg_bad != "..."]
    if (length(mg_bad))
      stop(sprintf("family = 'mgaussian' does not support the argument(s) %s (only the row-wise group lasso is available; see ?sparsenal_families)",
                   paste(mg_bad, collapse = ", ")), call. = FALSE)
    mg_extra <- c(if (!missing(tol)) list(tol = tol), if (!missing(solver)) list(solver = solver),
                  if (!missing(control)) list(control = control),
                  if (!missing(dfmax) && !is.null(dfmax)) list(dfmax = dfmax),
                  if (!missing(pmax) && !is.null(pmax)) list(pmax = pmax),
                  if (!missing(fdev)) list(fdev = fdev), if (!missing(devmax)) list(devmax = devmax))
    return(do.call(.sparsenal_mgaussian, c(list(
      x = x, y = y, lambda = lambda, nlambda = nlambda,
      lambda.min.ratio = lambda.min.ratio %||% lambda_min_ratio, standardize = standardize,
      penalty = if (missing(penalty)) "lasso" else penalty, penalty.factor = penalty.factor,
      call = match.call()), mg_extra, list(...)), quote = TRUE))
  }
  # Cox proportional hazards (R/cox.R): its own driver and result class.
  if (is.character(family) && length(family) == 1L && identical(family, "cox")) {
    cox_ok <- c("x", "y", "family", "lambda", "nlambda", "lambda_min_ratio", "lambda.min.ratio",
                "standardize", "penalty", "gamma", "penalty.factor", "glm_method", "tol", "dfmax",
                "pmax", "fdev", "devmax", "control", "weights", "offset", "strata", "ties",
                "groups", "alpha", "group.weights", "tau", "engine", "D", "d.groups", "d.weights", "overlap",
                "terms", "other")
    cox_bad <- setdiff(setdiff(names(match.call())[-1L], cox_ok), "")
    if (length(cox_bad))
      stop(sprintf("family = 'cox' does not support the argument(s) %s (see ?sparsenal_families for its penalties)",
                   paste(cox_bad, collapse = ", ")), call. = FALSE)
    # engine: the capability rows list engine = "cpp"
    if (!missing(engine) && !identical(tolower(engine[1L]), "cpp"))
      stop("family = 'cox' requires engine = 'cpp'", call. = FALSE)
    cox_dots <- list(...)
    return(.sparsenal_cox(x, y, weights = cox_dots$weights, offset = cox_dots$offset,
      strata = cox_dots$strata, ties = cox_dots$ties, lambda = lambda, nlambda = nlambda,
      lambda.min.ratio = lambda.min.ratio %||% lambda_min_ratio, standardize = standardize,
      penalty = if (missing(penalty)) "lasso" else penalty,
      gamma = if (missing(gamma)) NULL else gamma,
      penalty.factor = penalty.factor, tol = tol,
      dfmax = if (missing(dfmax)) NULL else dfmax, pmax = if (missing(pmax)) NULL else pmax,
      fdev = if (missing(fdev)) NULL else fdev, devmax = if (missing(devmax)) NULL else devmax,
      glm_method = if (missing(glm_method)) NULL else match.arg(glm_method),
      control = control, call = match.call(), groups = groups, alpha = alpha,
      group.weights = group.weights, tau = tau, D = D, d.groups = d.groups, d.weights = d.weights,
      overlap = if (missing(overlap)) "latent" else overlap, terms = terms, other = if (missing(other)) NULL else other))
  }
  dfmax_user <- dfmax
  sigma_max_supplied <- !is.null(sigma_max)
  path_controls_supplied <- c(dfmax=!missing(dfmax),pmax=!missing(pmax),
    fdev=!missing(fdev),devmax=!missing(devmax))
  # A cross-validation fold may pass the training rows of a dense design as an
  # index into the full matrix (R/cv-heldout.R). `x` is then bound lazily to
  # x[rows, ]: the standardization reads the rows in place, and any other use
  # forms them on first access, so the fit is the same either way.
  fold_rows <- NULL
  if (inherits(x, "sparsenal_fold_rows")) {
    fold_rows <- x
    delayedAssign("x", .cv_fold_rows_x(fold_rows))
  }
  input_design <- if (!is.null(fold_rows)) "dense" else if (is.null(x)) "identity" else
    if (methods::is(x,"sparseMatrix")) "sparse" else "dense"
  x_names <- if (!is.null(fold_rows)) colnames(fold_rows$x) else
    if (is.null(x)) NULL else colnames(x)   # row names of the returned beta

  # fdev/devmax/dfmax default to glmnet's own (always-active) values so an
  # auto-generated lambda path gets glmnet-parity truncation for free. But
  # when the caller supplies an EXPLICIT lambda grid -- every cv.sparsenal
  # fold, ALO's exact-LOO validation harness, or any other matched-grid
  # refit -- and does NOT explicitly ask for fdev/devmax/dfmax, silently
  # truncating would break the matched-grid invariant those callers depend on
  # (length(fit$lambda) no longer equal to length(the requested lambda)).
  # This matches glmnet's own behavior for flmin >= 1 (an explicit lambda
  # grid), which likewise disables dfmax. pmax is NOT included here: it is a
  # storage bound rather than a stopping rule, so it stays active by default
  # under an explicit grid (see the pmax resolution below).
  if (!is.null(lambda) && missing(fdev))   fdev   <- 0
  if (!is.null(lambda) && missing(devmax)) devmax <- 2
  if (!is.null(lambda) && missing(dfmax))  dfmax  <- -1L
  family <- if (is.character(family)) match.arg(family) else family
  # statmod Tweedie objects with var.power 0, 1, 2 or 3 are the stats families
  # (glm_family_spec); fit them as those, including the Gaussian identity route.
  if (inherits(family, "family") && identical(.native_family_name(family), "Tweedie")) {
    tw_spec <- glm_family_spec(family)
    if (!tw_spec$fallback) family <- tw_spec$family
  }
  if (!is.null(lambda.min.ratio)) lambda_min_ratio <- lambda.min.ratio
  fam_check <- .family_name(family)   # may carry a Tweedie var_power attribute
  fam_nm <- as.vector(fam_check)
  gaussian_identity <- .is_gaussian_identity(family)
  # A Gaussian response on a very small scale is fitted in units of a power of
  # two near its standard deviation, and the fit is returned in the units of y
  # (R/response-units.R).
  if (gaussian_identity) {
    unit <- .response_unit(y, list(...)$offset, if (missing(penalty)) "lasso" else penalty)
    if (unit != 1) {
      supplied <- setdiff(names(match.call(expand.dots = FALSE))[-1L], c("", "x", "..."))
      args <- c(list(x = fold_rows %||% x), mget(supplied, envir = environment(), inherits = FALSE), list(...))
      # The default tau of the coefficient and group TWIN penalties is stated in
      # the units of y. (That of the structured ones is estimated from y.)
      if (missing(tau) && !missing(penalty) && grepl("^(group)?twin", penalty[1L])) args$tau <- tau
      fit <- do.call(.sparsenal_fit, .scale_response_args(args, unit), quote = TRUE)
      fit$call <- match.call()
      return(.unscale_response_fit(fit, unit))
    }
  }
  if (!is.logical(standardize) || length(standardize) != 1L || is.na(standardize))
    stop("standardize must be TRUE or FALSE", call. = FALSE)
  solver <- match.arg(solver)
  penalty <- match.arg(penalty)
  # "group" is an alias for the sparse group lasso with alpha defaulting to 0
  # (pure group lasso). Both map to the dedicated SGL engine.
  if (identical(penalty, "group")) penalty <- "sgl"
  # penalty.factor is wired for the coordinate penalties lasso, mcp and twin;
  # guard early so mis-specified calls fail fast rather than ignoring it.
  if (!is.null(penalty.factor) && !penalty %in% c("lasso", "mcp", "ssl", "twin.a", "twin.b"))
    stop("penalty.factor is supported for penalty = 'lasso', 'mcp', 'ssl', 'twin.a' and 'twin.b'; the group penalties take group.weights and the generalized penalties d.weights", call. = FALSE)
  # MCP, SSL and TWIN carry lambda pf_j inside the nonconvex prox, so an infinite
  # factor (glmnet's exclusion) has no finite counterpart there.
  if (!is.null(penalty.factor) && penalty != "lasso" && any(!is.finite(penalty.factor)))
    stop("penalty.factor must be finite for penalty = 'mcp', 'ssl' or 'twin.*'; drop excluded columns from x instead", call. = FALSE)
  # MCP concavity parameter shares the `gamma` formal (which doubles as the
  # genlasso lasso-weight ratio, default 0). For MCP penalties the meaningful
  # default is 3; honor an explicit user value. genMCP requires gamma > 1 (its
  # LLA majorizers assume it). Ordinary MCP accepts any gamma > 0: the exact
  # coordinate minimizer and the stationarity certificate (step gamma/2 when
  # gamma <= 1) are valid for every gamma > 0; GLM fits with gamma <= 1 are
  # limited to the coordinate-descent route below.
  if (penalty %in% c("mcp", "genmcp", "groupmcp", "groupfusedmcp")) {
    if (missing(gamma)) gamma <- 3
    gmin <- if (penalty == "genmcp" || (penalty == "groupfusedmcp" && gaussian_identity)) 1 else 0
    if (length(gamma) != 1L || is.na(gamma) || !is.finite(gamma) || gamma <= gmin)
      stop(sprintf("penalty = '%s' requires a single gamma > %d (the MCP concavity parameter)", penalty, gmin))
  }
  if (identical(penalty, "genmcp")) {
    if (length(max_lla) != 1L || !is.finite(max_lla) || max_lla < 1 ||
        max_lla != as.integer(max_lla))
      stop("max_lla must be a positive integer", call. = FALSE)
    max_lla <- as.integer(max_lla)
  }
  lla_start <- match.arg(lla_start)
  gamma_scale <- match.arg(gamma_scale)
  # TWIN "two-mountains" non-convex penalties share the `tau` shape parameter
  # (twin's R default 0.15). twin.a / twin.b map to the C++ TwinPenalty variant
  # index 0 / 1. penalty_twin.h also implements variants that are not offered
  # here: 2 (the twin package's exp shape) and 3 (an (h, w) generalization of
  # twin.b); neither improved on twin.b in the 2026-10 benchmarks.
  is_twin <- penalty %in% c("twin.a", "twin.b")
  is_group_twin <- penalty %in% c("grouptwin.a", "grouptwin.b")
  is_struct_twin <- penalty %in% c("gentwin.a", "gentwin.b", "groupfusedtwin.a", "groupfusedtwin.b")
  if (is_group_twin) {
    if (!is.numeric(tau) || length(tau) != 1L || is.na(tau) || !is.finite(tau) || tau <= 0)
      stop("penalty = 'grouptwin.*' requires a single numeric tau > 0 (the shape parameter)")
    group_twin_variant <- match(penalty, c("grouptwin.a", "grouptwin.b")) - 1L
  }
  if (is_twin) {
    if (!is.numeric(tau) || length(tau) != 1L || is.na(tau) ||
        !is.finite(tau) || tau <= 0)
      stop("penalty = 'twin.*' requires a single numeric tau > 0 (the shape parameter)")
    twin_variant <- match(penalty, c("twin.a", "twin.b")) - 1L
  }
  # Spike-and-slab lasso (SSL) parameters. lambda1 = slab rate (default 1),
  # lambda0 = spike-rate ladder (default built below if NULL), theta = mixing
  # weight: a single numeric value holds theta FIXED ("separable" prior); NULL
  # triggers the adaptive Beta(2,2) theta-loop.
  if (identical(penalty, "ssl")) {
    if (length(lambda1) != 1L || is.na(lambda1) ||
        !is.finite(lambda1) || lambda1 <= 0)
      stop("penalty = 'ssl' requires a single lambda1 > 0 (the slab rate)")
    if (!is.null(lambda0)) {
      lambda0 <- as.numeric(lambda0)
      # SSLASSO convention: lambda1 <= min(lambda0) (the ladder may START at
      # lambda1, where SSL reduces to the ordinary lasso, then climb).
      if (length(lambda0) == 0L || anyNA(lambda0) ||
          any(!is.finite(lambda0)) || any(lambda0 < lambda1))
        stop("penalty = 'ssl' requires lambda0 >= lambda1 > 0 (spike rate at or above slab rate)")
    }
    if (!is.null(theta)) {
      if (length(theta) != 1L || is.na(theta) || !is.finite(theta) ||
          theta <= 0 || theta >= 1)
        stop("penalty = 'ssl' requires theta in (0, 1) when supplied (NULL = adaptive)")
    }
  }
  # GLM-SGL inner-solve selector (Task GLM-SGL-CD). "cd" (default) routes each IRLS
  # reweighted SGL subproblem through groupwise block coordinate descent; "ssnal"
  # is the opt-out to the original SSNAL-SGL inner solve. Read ONLY by the
  # non-Gaussian SGL branch (codes: 1 = cd, 0 = ssnal); inert elsewhere.
  sgl_inner <- match.arg(sgl_inner)
  sgl_inner_code <- if (identical(sgl_inner, "cd")) 1L else 0L
  engine <- match.arg(tolower(engine[1]), c("cpp", "r"))
  capability <- .model_capability(family,penalty,engine,input_design,
    latent=is.list(groups),penalty_factor=!is.null(penalty.factor),
    observation_options=!is.null(list(...)$weights) || !is.null(list(...)$offset))
  .require_capability(capability,"fit")
  # tau is in the units of D beta, so its default scales with the noise:
  # tau = 6 sigma_hat (R/cv-denoise.R), the multiplier with the best median
  # error over chain, grid and k-NN designs in a development study, close to
  # tuning tau by cv.sparsenal(), which the message recommends once per session.
  # It is computed after the capability check, which refuses unsupported
  # designs (x not NULL) before any numerical work.
  # Overlapping groups of coefficients are the only operators with a design.
  if (is_struct_twin && !is.null(x)) {
    if (is.null(D)) stop(sprintf("penalty = '%s' requires a D matrix", penalty), call. = FALSE)
    if (is.null(.selection_columns(.as_dgC_matrix(D))))
      stop(sprintf(paste("penalty = '%s' with a design x is available for overlapping groups of coefficients",
                         "(D from overlap_group_matrix()). Other D require x = NULL."), penalty), call. = FALSE)
    if (missing(tau))
      stop(sprintf("penalty = '%s' with a design x requires tau (the peak location, in units of the group norms)", penalty),
           call. = FALSE)
  }
  if (is_struct_twin && missing(tau) && !is.null(D)) {
    tau <- .twin_tau_default_multiplier * .denoise_sigma(as.numeric(y), .as_dgC_matrix(D))
    .struct_twin_tau_message(tau)
  }
  if (is_struct_twin && (!is.numeric(tau) || length(tau) != 1L || !is.finite(tau) || tau <= 0))
    stop(sprintf("penalty = '%s' requires a single numeric tau > 0 (the peak location, in units of D beta)", penalty),
         call. = FALSE)
  control <- .resolve_solver_control(control,list(...),capability)
  .check_ridge(ridge, penalty, capability$family_code, engine, input_design, control)
  y <- .validate_y(y, fam_check)
  # group fused lasso special designs (sparse-free-set Newton):
  #   x = NULL    -> DENOISING (A = I): never materialise diag(p); p = ncol(D).
  #   x sparse    -> form/pass a sparse X to the engine (sparse-saddle z-form).
  # Both are detected BEFORE the generic as.matrix() coercion (which would either
  # error on NULL or densify a sparse x). Any other penalty with x = NULL errors
  # as before via as.matrix().
  gf_identity <- penalty %in% c("groupfused", "groupfusedmcp") && is.null(x)
  gf_xsparse  <- identical(penalty, "groupfused") && !is.null(x) &&
                 methods::is(x, "sparseMatrix")
  # Gaussian genlasso mirrors the groupfused triggers (SF3). Non-Gaussian
  # unbounded links use the shared implicit CSC working design below.
  gl_identity <- identical(penalty, "genlasso") && is.null(x)
  gl_xsparse  <- identical(penalty, "genlasso") && gaussian_identity && !is.null(x) &&
                 methods::is(x, "sparseMatrix")
  gl_glm_xsparse <- engine == "cpp" && penalty == "genlasso" &&
    !gaussian_identity && !capability$bounded && methods::is(x, "sparseMatrix")
  sgl_xsparse <- engine == "cpp" && penalty == "sgl" &&
    !capability$bounded && methods::is(x, "sparseMatrix")
  coordinate_xsparse <- engine == "cpp" &&
    penalty %in% c("lasso","mcp","ssl","twin.a","twin.b") &&
    (penalty == "lasso" || !capability$bounded) && identical(input_design, "sparse")
  lasso_xsparse <- coordinate_xsparse && penalty == "lasso"
  genmcp_xsparse <- engine == "cpp" && penalty == "genmcp" &&
    !capability$bounded && methods::is(x,"sparseMatrix")
  # Gaussian genMCP signal approximator (x = NULL) uses the same A = I engine.
  # (Non-Gaussian families are refused earlier by the capability table.)
  gm_identity <- identical(penalty, "genmcp") && is.null(x)
  tw_identity <- is_struct_twin && is.null(x)
  if (gf_identity || gl_identity || gm_identity || tw_identity) {
    if (is.null(D)) stop(sprintf("penalty = '%s' with x = NULL (denoising) requires a D matrix", penalty))
    p <- ncol(D); n <- p
    # x stays NULL; the engine treats A = I symbolically.
  } else if (gf_xsparse || gl_xsparse) {
    x_sp <- .validate_x(x, preserve_sparse = TRUE)
    n <- nrow(x_sp); p <- ncol(x_sp)
  } else if (coordinate_xsparse || sgl_xsparse || genmcp_xsparse || gl_glm_xsparse) {
    x <- .validate_x(x, preserve_sparse = TRUE)
    n <- nrow(x); p <- ncol(x)
  } else if (!is.null(fold_rows)) {
    # Rows of a design that cv.sparsenal() has validated.
    n <- length(fold_rows$rows); p <- ncol(fold_rows$x)
  } else {
    x <- .validate_x(x)
    n <- nrow(x); p <- ncol(x)
  }
  if (length(y) != n)
    stop(sprintf("length(y) = %d does not match the number of rows of x = %d",
                 length(y), n), call. = FALSE)

  lambda <- .validate_path_controls(lambda, nlambda, lambda_min_ratio, tol,
                                    sigma_max, fdev, devmax)
  dots_validation <- list(...)
  obs_validation <- .validate_observation_args(
    dots_validation$weights, dots_validation$offset, n
  )
  .validate_response_degeneracy(y, fam_check, obs_validation$weights)

  raw_penalty <- penalty %in% c("genlasso", "genmcp", "groupfused", "groupfusedmcp",
                                "gentwin.a", "gentwin.b", "groupfusedtwin.a", "groupfusedtwin.b")
  if (is_struct_twin && (!is.null(obs_validation$weights) || !is.null(obs_validation$offset)))
    stop(sprintf("penalty = '%s' does not yet support observation weights or offsets", penalty), call. = FALSE)
  full_rows <- recovery <- NULL
  # Check free directions before weighting can round away a small
  # difference of columns. Skip ordinary coefficient fits immediately.
  if (!.free_checked && engine == "cpp" && input_design != "identity" &&
      (raw_penalty || (!is.null(penalty.factor) && isTRUE(any(penalty.factor == 0))) ||
       (!is.null(group.weights) && isTRUE(any(group.weights == 0)) && !is.list(groups)))) {
    original_x <- if (gf_xsparse || gl_xsparse) x_sp else x
    # With a closed likelihood domain or Gaussian SSL, iterations in a
    # nearly dependent free block can stall before rounding dominates.
    # Ratios of 1/32 and 1/8 correspond to factors of 1024 and 64 in
    # squared lengths. They trigger preconditioning only. Each path
    # still has to pass the original checks at the requested tolerance.
    cutoff <- if (capability$bounded) 1 / 32 else
      if (gaussian_identity && penalty == "ssl") 1 / 8 else .Machine$double.eps^0.25
    mapping <- .free_design(original_x, penalty, D, gamma, d.weights, penalty.factor,
                            groups, group.weights, alpha, !(gaussian_identity && raw_penalty),
                            obs_validation$weights, family, d.groups,
                            cutoff = cutoff,
                            trend_ok = !is_struct_twin && is.null(d.weights) &&
                              capability$family_code %in% c(0L, 3L, 7L),
                            full_rows = !is_struct_twin && capability$family_code %in% c(0L, 3L, 7L))
    if (isTRUE(mapping$full)) {
      full_rows <- mapping
    } else if (!is.null(mapping)) {
      input <- .free_inputs(mapping, original_x, y, warm_beta, gamma, penalty,
                            obs_validation$weights)
      if (!is.null(input)) {
        recovery <- mapping
        recovery$original <- original_x
        recovery$response <- y
        recovery$gamma <- gamma
        gamma <- input$gamma
        warm_beta <- input$warm_beta
        # A training fold is already materialized by the rank check.
        # Its transformed design must replace any lazy row index.
        fold_rows <- NULL
        x <- mapping$x
        if (gf_xsparse || gl_xsparse) x_sp <- x
      }
    }
  }
  # Gaussian identity observation weights and offsets reduce to problems that
  # the Gaussian engines solve directly; without them nothing below differs
  # from the unweighted path.
  #   Standardized penalties, (1/2n) sum_i w_i (y_i - o_i - a0 - x_i'beta)^2
  #   with sum(w) = n: profiling a0 gives weighted centering, and the rows of
  #   the weighted-standardized design and response are multiplied by sqrt(w_i)
  #   (gauss_rw, read by .gaussian_standardize).
  #   Raw-scale penalties, (1/2) sum_i w_i (y_i - o_i - x_i'beta)^2 (genMCP's
  #   curvature c is computed by the engine from the design it receives, so it
  #   follows this rescaling; m = sum(w)): the engine sees weights wn = w n_e / m
  #   (n_e its row count, mean one) and lambda n_e / m, which is the same
  #   problem multiplied by n_e / m; lambdas are mapped back by
  #   gauss_lam_scale = m / n_e. With x the rows of x and y are multiplied by
  #   sqrt(wn). Denoising keeps D, whose graph structure the fast routes use:
  #   genlasso and genMCP solve it as the design diag(sqrt(wn)) (diagonal
  #   Gram wn), the group fused engines take wn natively (gauss_dw).
  gauss_obs <- gaussian_identity &&
    (!is.null(obs_validation$weights) || !is.null(obs_validation$offset))
  gauss_rw <- NULL
  gauss_denoise <- FALSE
  if (gauss_obs) {
    gauss_y_obs <- y; gauss_x_obs <- if (is.null(fold_rows)) x else fold_rows
    gauss_xsp_obs <- if (gf_xsparse || gl_xsparse) x_sp else NULL
    w_obs <- obs_validation$weights %||% rep(1, n)
    y <- y - (obs_validation$offset %||% 0)
    gauss_denoise <- raw_penalty && is.null(x)
    if (!raw_penalty) {
      gauss_rw <- w_obs * n / sum(w_obs)
      gauss_null_w <- gauss_rw
    } else {
      if (gauss_denoise && any(w_obs <= 0))
        stop("Weighted denoising (x = NULL) requires strictly positive weights.", call. = FALSE)
      gauss_lam_scale <- sum(w_obs) / n
      wn <- w_obs / gauss_lam_scale; gauss_r <- sqrt(wn)
      gauss_null_w <- wn
      if (gauss_denoise) {
        gauss_dw <- wn
      } else {
        if (gf_xsparse || gl_xsparse) {
          x_sp <- methods::as(Matrix::Diagonal(x = gauss_r) %*% x_sp, "CsparseMatrix")
        } else if (methods::is(x, "sparseMatrix")) {
          x <- methods::as(Matrix::Diagonal(x = gauss_r) %*% x, "CsparseMatrix")
        } else {
          x <- x * gauss_r
        }
        y <- gauss_r * y
      }
      if (!is.null(lambda)) lambda <- lambda / gauss_lam_scale
    }
    # Null deviance on the engine's scale: weighted RSS of the weighted mean,
    # matching the engines' (weighted) path deviances in every ratio. It is
    # taken over the observations with positive weight (as glmnet does): the
    # raw-scale response y / sqrt(wn) is undefined where a weight is zero, and
    # a NaN null deviance turned the deviance rules off.
    gauss_nulldev <- {
      pos <- gauss_null_w > 0
      yy <- if (raw_penalty && !gauss_denoise) y[pos] / gauss_r[pos] else y[pos]
      wp <- gauss_null_w[pos]
      sum(wp * (yy - sum(wp * yy) / sum(wp))^2)
    }
    .compute_nulldev <- function(...) gauss_nulldev
  }
  fit_spec <- list(
    family = .fit_family_object(family), penalty = penalty,
    capability = capability, control = control,
    requested = list(engine=engine,solver=solver,standardize=standardize,
      glm_method=glm_method[1],sgl_inner=sgl_inner,sieve=sieve,control=control),
    path_controls_supplied = path_controls_supplied,
    warm_start_requested = !is.null(warm_beta),
    standardize = if (raw_penalty) FALSE else standardize,
    intercept = !(raw_penalty && gaussian_identity),
    weights = obs_validation$weights, offset = obs_validation$offset,
    D = D, d.weights = d.weights, gamma = gamma, gamma_scale = gamma_scale, tau = tau, groups = groups, d.groups = d.groups,
    alpha = alpha, ridge = if (ridge > 0) ridge, group.weights = group.weights, penalty.factor = penalty.factor,
    lambda1 = lambda1, theta = theta, tol = tol, max_lla = max_lla,
    lla_start = if (identical(penalty, "genmcp")) lla_start,
    requested_path_length=if (penalty=="ssl") length(lambda0 %||% seq_len(nlambda)) else
      length(lambda %||% seq_len(nlambda)),
    nlambda = nlambda, lambda_min_ratio = lambda_min_ratio, sigma_max = sigma_max,
    dfmax = dfmax, pmax = pmax, fdev = fdev, devmax = devmax,
    engine = engine, solver = solver, glm_method = glm_method[1],
    # Whether glm_method was supplied: refits (CV folds) forward it only then,
    # so an unset default resolves to the same automatic route (coordinate
    # descent for canonical GLM lasso/MCP/TWIN) as the full fit.
    glm_method_supplied = !missing(glm_method),
    sgl_inner = sgl_inner, sieve = sieve, certificate_valid = TRUE,
    lambda_source = if (is.null(if (penalty=="ssl") lambda0 else lambda))
      "generated" else "supplied"
  )
  # MCP and group MCP for a GLM: gamma is relative to the curvature of the loss
  # at the intercept-only fit, so that gamma has the same meaning as for a
  # Gaussian response, whose curvature is 1. From here on `gamma` is the
  # concavity parameter of the fitted objective; refits (CV folds, inference)
  # receive the requested value and rescale it on their own data.
  gamma_requested <- gamma
  if (penalty %in% c("mcp", "groupmcp") && !gaussian_identity && gamma_scale == "curvature") {
    gamma <- gamma / .glm_null_curvature(y, family, obs_validation$weights, obs_validation$offset)
    fit_spec$gamma_effective <- gamma
  }
  # The deviance rules as applied: the nonconvex penalties apply
  # fdev only when it is supplied, and the SSL ladder does not apply devmax.
  # fit_spec records these effective values; refits forward fdev and devmax
  # only when the caller supplied them (.fit_spec_selection_args).
  fdev_supplied <- if (isTRUE(path_controls_supplied[["fdev"]])) fdev else 0
  if (penalty %in% c("mcp", "ssl", "twin.a", "twin.b", "genmcp", "groupmcp", "groupfusedmcp",
                     "grouptwin.a", "grouptwin.b", "gentwin.a", "gentwin.b",
                     "groupfusedtwin.a", "groupfusedtwin.b"))
    fit_spec$fdev <- fdev_supplied
  if (identical(penalty, "ssl")) fit_spec$devmax <- 2

  # Row weights on D (d.weights) for the generalized lasso and generalized MCP:
  # row i of the penalty carries lambda c_i. Rows with c_i = 0 are unpenalized
  # and dropped. For the generalized lasso this is the operator diag(c) D; for
  # generalized MCP the weight also moves the knot, c MCP(|(D beta)_i|;
  # lambda c_i / c, gamma) with c the mean curvature per coefficient, and is
  # passed to the engine (gm_dw). fit_spec keeps
  # the caller's D and d.weights, so refits apply the weights once.
  gm_dw <- NULL
  if (!is.null(d.weights)) {
    if (!penalty %in% c("genlasso", "genmcp", "gentwin.a", "gentwin.b"))
      stop(paste0("d.weights applies to penalty = 'genlasso', 'genmcp' or 'gentwin.*'; ",
                  "the group fused penalties take group.weights."), call. = FALSE)
    if (is.null(D)) stop("d.weights requires a D matrix", call. = FALSE)
    dwv <- as.numeric(d.weights)
    if (length(dwv) != nrow(D) || anyNA(dwv) || any(!is.finite(dwv)) || any(dwv < 0))
      stop("d.weights must be finite, nonnegative, and of length nrow(D)", call. = FALSE)
    if (!any(dwv > 0)) stop("d.weights must have at least one positive entry", call. = FALSE)
    keep <- dwv > 0
    D <- .as_dgC_matrix(.as_dgC_matrix(D)[keep, , drop = FALSE])
    dwv <- dwv[keep]
    if (identical(penalty, "genlasso")) D <- .as_dgC_matrix(Matrix::Diagonal(x = dwv) %*% D)
    else gm_dw <- dwv
  }

  # Resolve the `sieve` argument: TRUE/FALSE force a path; "auto" defers the
  # decision to per-branch rules (resolved at the relevant branch below).
  if (is.character(sieve)) {
    sieve <- match.arg(sieve, "auto")
  } else if (!is.logical(sieve) || length(sieve) != 1L || is.na(sieve)) {
    stop("sieve must be TRUE, FALSE, or \"auto\"")
  }
  sieve_auto <- identical(sieve, "auto")

  # glmnet-parity path truncation controls. Defaults are conservative: dfmax and
  # pmax rarely fire at these values, but they are exposed because they are
  # independently useful on wide problems.
  if (is.null(dfmax)) dfmax <- p + 1L
  if (is.null(pmax)) {
    # pmax's default size is based on dfmax AS THE CALLER SPECIFIED IT
    # (dfmax_user, captured above before any defaulting), not on the final
    # resolved `dfmax`. Two dfmax_user cases:
    #   - NULL (caller never touched dfmax): size from the ordinary p + 1
    #     default, exactly as if the explicit-lambda auto-disable above never
    #     ran. This is what keeps pmax active by default under an explicit
    #     lambda grid (Finding 6): pmax is a storage bound, not a stopping
    #     rule, so an explicit grid disabling dfmax must not silently disable
    #     pmax too.
    #   - a real value (including a caller-supplied negative sentinel, i.e.
    #     "disable dfmax"): size from that value directly, so a caller who
    #     explicitly disables dfmax also gets a disabled pmax default
    #     (Finding 1) instead of the nonsensical 2*(-1)+20 = 18.
    dfmax_size <- if (is.null(dfmax_user)) p + 1L else as.integer(dfmax_user)
    pmax <- if (dfmax_size < 0) -1L else min(2L * dfmax_size + 20L, p)
  }
  for (nm in c("dfmax", "pmax")) {
    value <- get(nm)
    if (length(value) != 1L || !is.finite(value) ||
        value != as.integer(value))
      stop(sprintf("%s must be a finite integer scalar.", nm), call. = FALSE)
  }
  dfmax <- as.integer(dfmax)
  pmax <- as.integer(pmax)
  fit_spec$dfmax <- dfmax; fit_spec$pmax <- pmax
  # Deviance rules for the penalties whose solvers have no path stop: `stop_rule`
  # = list(fdev, devmax, ladder) is read on the returned
  # points (.returned_path_stop) and the path is cut there. The nonconvex
  # coefficient penalties apply fdev only when it is supplied (as the
  # nonconvex structured penalties), and the SSL ladder reads it as the
  # change of the deviance ratio between rungs and does not apply devmax.
  stop_convex <- list(fdev = fdev, devmax = devmax, dfmax = dfmax, pmax = pmax)
  stop_nonconvex <- list(fdev = fdev_supplied, devmax = devmax, dfmax = dfmax, pmax = pmax)
  stop_ladder <- list(fdev = fdev_supplied, devmax = 2, ladder = TRUE)
  finish_fit <- function(fields,spec,preprocessing=NULL,native=NULL,stop_rule=NULL) {
    complete <- function(fit) if (is.null(recovery)) fit else .free_finish(recovery, fit)
    if (!is.null(x_names) && !is.null(dim(fields$beta)) &&
        nrow(fields$beta) == length(x_names) && is.null(rownames(fields$beta)))
      rownames(fields$beta) <- x_names
    spec$lambda_min_ratio <- lambda_min_ratio %||% if (n<p) 1e-2 else 1e-4
    spec$dimensions <- c(n=n,p=p)
    spec$path <- list(requested_length=spec$requested_path_length,
      returned_length=length(fields$lambda),
      stopping_controls=list(dfmax=spec$dfmax,pmax=spec$pmax,
        fdev=spec$fdev,devmax=spec$devmax),
      supported=spec$fdev > 0 || spec$devmax < 1)
    if (gauss_obs) {
      if (raw_penalty) {
        fields$lambda <- fields$lambda * gauss_lam_scale
        if (!is.null(fields$nulldev)) fields$nulldev <- fields$nulldev * gauss_lam_scale
        for (nm in intersect(c("dual", "z"), names(fields)))
          if (is.numeric(fields[[nm]])) fields[[nm]] <- fields[[nm]] * gauss_lam_scale
      }
      data <- list(x=if (gf_xsparse || gl_xsparse) gauss_xsp_obs else gauss_x_obs, y=gauss_y_obs)
    } else data <- list(x=if (gf_xsparse || gl_xsparse) x_sp else if (!is.null(fold_rows)) fold_rows else x,y=y)
    if (!is.null(full_rows) && gaussian_identity) {
      if (inherits(data$x, "sparsenal_fold_rows")) data$x <- .cv_fold_rows_x(data$x)
      exact <- .free_interpolant(full_rows, fields, spec, data)
      if (!is.null(exact)) {
        fields <- exact
        spec$free_recovery <- TRUE
        spec$interpolated <- TRUE
        if (is.null(native$diagnostics))
          native$diagnostics <- data.frame(point = seq_along(fields$lambda))
        if (is.null(native$diagnostics$algorithms)) native$diagnostics$algorithms <- ""
        tag <- "null-space interpolation"
        add <- !grepl(tag, native$diagnostics$algorithms[seq_along(fields$lambda)], fixed = TRUE)
        native$diagnostics <- .gl_tag_refined(native$diagnostics, add, tag)
      }
    }
    if (is.null(stop_rule))
      return(complete(.new_sparsenal_result(fields,spec,preprocessing,data=data,native=native)))
    # Warnings of the full path are held until the stop is known; a cut path
    # is built again and warns about the returned points only.
    held <- list()
    out <- withCallingHandlers(
      .new_sparsenal_result(fields,spec,preprocessing,data=data,native=native),
      warning = function(w) { held[[length(held) + 1L]] <<- w; invokeRestart("muffleWarning") })
    nl_out <- length(out$lambda)
    k <- min(.returned_path_stop(out, stop_rule, data$y), stop_rule$last %||% nl_out)
    if (k >= nl_out) {
      for (w in held) warning(w)
      return(complete(out))
    }
    fields <- .trim_point_fields(fields, k, nl_out)
    native <- .trim_point_fields(native, k, nl_out)
    spec$path$returned_length <- k
    complete(.new_sparsenal_result(fields,spec,preprocessing,data=data,native=native))
  }

  if (penalty %in% c("sgl", "groupmcp", "grouptwin.a", "grouptwin.b")) {
    # --- Sparse group lasso (Gaussian) ---
    #   1/2n ||y - X beta||^2 + lambda1 ||beta||_1 + lambda2 sum_g w_g ||beta_g||_2
    # with lambda1 = alpha*lambda, lambda2 = (1-alpha)*lambda. Standardized like
    # the Gaussian lasso (same 1/sqrt(n) scaling), so a 0 alpha 1 mix at alpha=1
    # reduces EXACTLY to the lasso path.
    is_gaussian_sgl <- gaussian_identity
    if (is.null(groups))
      stop(sprintf("penalty = '%s' requires a 'groups' vector of length ncol(x)", penalty))
    # Overlapping groups with a nonconvex penalty: the latent copies are the
    # columns of an expanded design with disjoint groups, fitted as such, and
    # beta sums the copies. The copies of one column can cancel, so a penalty
    # that returns to zero for large norms (twin.a) has no minimizer here.
    latent <- NULL
    if (penalty != "sgl" && is.list(groups)) {
      if (identical(penalty, "grouptwin.a"))
        stop(paste("penalty = 'grouptwin.a' has no minimizer for overlapping groups (a list), because copies of a",
                   "shared predictor can grow with opposite signs. Use penalty = 'grouptwin.b'."), call. = FALSE)
      map <- build_overlap_map(groups, p, group.weights)
      latent <- list(map = map, x = x, p = p, groups = groups, dfmax = dfmax, pmax = pmax)
      dfmax <- pmax <- -1L                      # limits on beta, applied in finish_group
      lambda_min_ratio <- lambda_min_ratio %||% if (n < p) 1e-2 else 1e-4
      x <- x[, map$colmap + 1L, drop = FALSE]; p <- map$P
      groups <- map$gid; group.weights <- map$w
    }
    finish_group <- function(fields, spec, s, native, stop_rule = NULL) {
      if (is.null(latent)) return(finish_fit(fields, spec, s, native = native, stop_rule = stop_rule))
      map <- latent$map; col <- map$colmap + 1L
      x <<- latent$x; p <<- latent$p
      copies <- unname(as.matrix(fields$beta))
      fields$beta <- as.matrix(Matrix::sparseMatrix(i = col, j = seq_along(col), x = 1, dims = c(p, map$P)) %*% copies)
      dimnames(fields$beta) <- NULL
      fields$df <- colSums(abs(fields$beta) > 1e-10)
      fields$latent <- copies
      nl <- length(fields$lambda)
      k <- .path_stop_nfit(fields$beta, numeric(nl), latent$dfmax, latent$pmax, 0, 2, 0, 5L)
      if (length(k) && k < nl) {
        fields <- .trim_point_fields(fields, k, nl)
        native <- .trim_point_fields(native, k, nl)
      }
      fields$groups <- latent$groups
      fields <- c(fields, list(overlap = map$overlap, colmap = map$colmap, gid = map$gid))
      center <- colMeans(x); scale <- rep(1, p)
      center[col] <- s$center; scale[col] <- s$scale
      s$center <- center; s$scale <- scale
      finish_fit(fields, spec, s, native = native, stop_rule = stop_rule)
    }
    if (length(alpha) != 1L || is.na(alpha) || alpha < 0 || alpha > 1)
      stop("alpha must be a single value in [0, 1]")

    # --- Overlapping group lasso (groups supplied as a LIST of index vectors) ---
    # Solve via the latent/replication reduction (Jacob, Obozinski & Vert 2009):
    # each variable gets a latent copy per group it belongs to, stacked into
    # gamma in R^P over DISJOINT latent groups, solved by the SAME non-overlap SGL
    # engine over an IMPLICIT expanded design (colmap = expanded -> physical
    # column). beta = S gamma reconstructs the original coefficient. The expanded
    # design X~ = X S and its Gram are NEVER materialized: the engine reads
    # physical columns through colmap for both Gaussian and GLM paths.
    if (is.list(groups)) {
      if (engine != "cpp")
        stop("overlapping groups (list) require engine = 'cpp'")
      m <- build_overlap_map(groups, p, group.weights)

      # --- Overlapping GLM sparse group lasso (binomial / poisson) ---
      # Same latent/replication reduction as the Gaussian case, but driven by the
      # GLM-SGL IRLS-over-SSNAL path. The implicit colmap threads through the GLM
      # driver into the inner SGL engine (Atil stays PHYSICAL n x p_orig; the
      # engine gathers physical columns via colmap; the latent primal gamma is
      # P-long over the DISJOINT latent groups). beta = S gamma reconstructs the
      # original coefficient. lambda_max uses the GLM head-gradient convention
      # (glm_overlap_lambda_max_sgl), expanded to the latent groups.
      if (!is_gaussian_sgl) {
        spec <- glm_family_spec(family)
        if (spec$fallback)
          .native_family_error(spec$family$family, spec$family$link)
        dots <- list(...)
        weights <- if (!is.null(dots$weights)) as.double(dots$weights) else rep(1.0, n)
        offset  <- if (!is.null(dots$offset))  as.double(dots$offset)  else rep(0.0, n)
        if (anyNA(x) || anyNA(y)) stop("x and y must not contain missing values")
        weights <- weights * (n / sum(weights))   # glmnet sum-to-n convention
        fam_name <- spec$family$family

        # Latent SGL over the IMPLICIT expanded design: lmax uses the GLM
        # head-gradient convention expanded to latent groups; colmap routes the
        # engine's column reads to the physical design (AS atom = latent group,
        # P > 2n rule). gamma is P x nlambda (latent, standardized-design coords).
        lmax <- if (!is.null(lambda)) NULL else if (sgl_xsparse) .sparse_sgl_lambda_max(x, y, standardize, m$gid, m$w, alpha,
                     spec, weights, offset, m$colmap, lambda) else
          glm_overlap_lambda_max_sgl(standardize_inputs(x, y, standardize, weights)$Xs, y, spec,
                                    weights, offset, m, alpha)
        fitp <- .fit_sgl_glm(x, y, spec, weights, offset, gid = m$gid, gw = m$w,
                             alpha = alpha, lambda = lambda, nlambda = nlambda,
                             lambda_min_ratio = lambda_min_ratio, tol = tol,
                             sieve_auto = sieve_auto, sieve = sieve,
                             warm_beta = NULL, colmap = m$colmap, lmax = lmax,
                             sgl_inner_code = sgl_inner_code,
                             standardize = standardize, control = control)
        res <- fitp$res; s <- fitp$s; lambda <- fitp$lambda
        cert <- .coef_sgl_glm_certify(x, s, y, spec, weights, offset, res, lambda, m$gid, m$w,
                                      alpha, tol, colmap = m$colmap)
        if (!is.null(cert)) { res$beta <- cert$beta; res$a0 <- cert$a0; res$kkt <- cert$kkt }
        gamma_std <- res$beta                 # P x nlambda (latent, standardized design)
        # Each latent copy was fit against its physical column's standardized
        # values, so unstandardize by that original column's scale, then scatter.
        gamma_unstd <- gamma_std / s$scale[m$colmap + 1L]
        if (is.null(dim(gamma_unstd))) gamma_unstd <- matrix(gamma_unstd, nrow = m$P)
        beta <- .latent_sum(gamma_unstd, m$colmap, p)    # p x nlambda
        if (is.null(dim(beta))) beta <- matrix(beta, nrow = p)
        a0 <- res$a0 - as.numeric(crossprod(s$center, beta))
        df <- colSums(abs(beta) > 1e-10)
        gamma <- gamma_unstd                           # original-scale latent copies

        return(finish_fit(list(beta = beta, a0 = a0, lambda = lambda, df = df,
                              npasses = res$iter, kkt = res$kkt, family = fam_name,
                              link = spec$family$link,
                              penalty = "sgl", groups = groups, alpha = alpha,
                              gap = cert$gap, polished = cert$polished,
                              group.weights = m$w, gamma = gamma, overlap = m$overlap,
                              colmap = m$colmap, gid = m$gid, call = match.call()), fit_spec, s, native = res, stop_rule = stop_convex))
      }

      # Solve the latent SGL over the IMPLICIT expanded design (colmap routes the
      # engine's column reads to the physical design). gamma is the latent
      # coefficient (P x nlambda) in the STANDARDIZED expanded space. lmax uses
      # the Gaussian overlap convention; AS atom = latent group (P > 2n rule).
      # lambda_max is needed only to build the default grid.
      lmax <- if (!is.null(lambda)) NULL else if (sgl_xsparse) .sparse_sgl_lambda_max(x, y, standardize, m$gid, m$w, alpha,
                    weights = gauss_rw, colmap=m$colmap, lambda=lambda) else
        overlap_lambda_max(x, y, m, alpha, standardize, gauss_rw)
      fitp <- .fit_sgl_gaussian(x, y, gid = m$gid, gw = m$w, alpha = alpha,
                                lambda = lambda, nlambda = nlambda,
                                lambda_min_ratio = lambda_min_ratio,
                                standardize = standardize, sigma_max = sigma_max,
                                tol = tol, sieve_auto = sieve_auto, sieve = sieve,
                                warm_beta = NULL, colmap = m$colmap, lmax = lmax, control = control,
                                rw = gauss_rw)
      res <- fitp$res; s <- fitp$s; lambda <- fitp$lambda
      # Block CD returns the certificate's relative gap of every point from
      # physical products; when every point passes both measures nothing is
      # refined, so the certificate (which forms the n x P latent design) is
      # skipped. Otherwise it runs as for the other routes.
      k_res <- length(res$kkt)
      cert <- if (!is.null(res$gap) && length(res$gap) == k_res && k_res > 0 &&
                  all(is.finite(res$gap)) && all(res$kkt <= tol & res$gap <= tol))
        list(beta = res$beta, kkt = res$kkt, gap = as.numeric(res$gap), polished = rep(FALSE, k_res)) else
        .coef_sgl_gaussian_certify(x, s, n, res, lambda, m$gid, m$w, alpha, tol, colmap = m$colmap,
                                   A = fitp$A)
      if (!is.null(cert)) { res$beta <- cert$beta; res$kkt <- cert$kkt }
      gamma_std <- res$beta                         # P x nlambda (latent, standardized)
      # Each latent copy was fit against the (standardized) ORIGINAL column it maps
      # to, so a latent coord shares its original column's scale; unstandardize by
      # the original column's scale, then scatter beta = S gamma.
      gamma_unstd <- gamma_std / s$scale[m$colmap + 1L]
      beta <- .latent_sum(gamma_unstd, m$colmap, p)    # p x nlambda
      if (is.null(dim(beta))) beta <- matrix(beta, nrow = p)
      a0 <- s$ybar - as.numeric(crossprod(s$center, beta))
      df <- colSums(abs(beta) > 1e-10)
      gamma <- gamma_unstd                           # original-scale latent copies

      return(finish_fit(list(beta = beta, a0 = a0, lambda = lambda, df = df,
                            npasses = res$iter, kkt = res$kkt, family = fam_nm,
                            penalty = "sgl", groups = groups, alpha = alpha,
                            gap = cert$gap, polished = cert$polished,
                            group.weights = m$w, gamma = gamma, overlap = m$overlap,
                            colmap = m$colmap, gid = m$gid, call = match.call()), fit_spec, s, native = res, stop_rule = stop_convex))
    }

    if (length(groups) != p)
      stop(sprintf("length(groups) = %d must equal ncol(x) = %d", length(groups), p))
    # Coerce groups to 0-based contiguous ids and validate it partitions 1..p:
    # every coordinate belongs to exactly one group and group ids are contiguous
    # (no empty groups), so the C++ engine's gid.maxCoeff()+1 == #groups holds.
    gfac <- factor(groups)
    gid <- as.integer(gfac) - 1L                # 0-based contiguous ids
    ng <- nlevels(gfac)
    if (any(is.na(gid))) stop("groups must not contain missing values")
    gsizes <- tabulate(gid + 1L, nbins = ng)
    if (any(gsizes == 0L)) stop("groups must define contiguous, non-empty groups")
    # Default group weights = sqrt(group size) (the standard group-lasso scaling).
    if (is.null(group.weights)) {
      gw <- sqrt(gsizes)
    } else {
      if (length(group.weights) != ng)
        stop(sprintf("group.weights must have length #groups = %d", ng))
      gw <- as.numeric(group.weights)
      if (anyNA(gw) || any(!is.finite(gw)) || any(gw < 0))
        stop("group.weights must be finite and nonnegative")
    }

    # Nonconvex group penalties: truncation on saturation only (devmax), as the
    # GLM TWIN path. Past an MCP knot or a TWIN plateau consecutive lambdas can
    # give the same fit, which the fdev rule reads as a finished path although
    # further groups still enter at smaller lambdas. An explicit fdev is honored.
    fdev_nc <- fdev_supplied
    if (is_group_twin) {
      # --- Group TWIN (Gaussian, dense x) ---
      #   1/2n ||y - X beta||^2 + lambda sum_g w_g rho(||beta_g||_2; tau)
      # on the standardized scale, rho the twin.a / twin.b shape (peak at group
      # norm tau), by exact block coordinate descent: each block update is the
      # global minimizer of its block problem (gaussian_group_bcd.h), and a
      # point is certified when every block is (the group form of the TWIN
      # certificate). At the path head, fit the unpenalized columns
      # first. Holding them fixed, zero must minimize the objective
      # over each penalized block separately.
      s <- .gaussian_standardize(x, y, standardize, gauss_rw, design = TRUE)
      A <- s$A; s$A <- NULL; b <- s$yc / sqrt(n)
      ord <- order(gid)
      Ao <- A[, ord, drop = FALSE]
      lmr <- if (is.null(lambda_min_ratio)) (if (n < p) 1e-2 else 1e-4) else lambda_min_ratio
      if (is.null(lambda)) {
        free <- .sgl_free_columns(p, gid, gw, 0)
        r <- if (is.null(free)) b else qr.resid(qr(A[, free, drop = FALSE]), b)
        lmax <- group_twin_lambda_max_cpp(Ao, r, gid[ord], gw, group_twin_variant, tau)
        lambda <- make_lambda_path(.sgl_path_start(lmax), lmr, nlambda)
      } else lambda <- sort(as.numeric(lambda), decreasing = TRUE)
      cs_A <- Ao; cs_b <- b
      cs_stop <- c(dfmax, pmax, fdev_nc, devmax); cs_nulldev <- sum(cs_b^2)
      # Stop rules read on the returned (refined) points; a second pass with the
      # deviance rules off when they refute the engine's stop.
      cs_lambda_all <- lambda
      cs_run <- function(cs_stop) {
        lambda <- cs_lambda_all
        res <- .solver_call(group_twin_bcd_path_cpp, control, Ao, b, lambda,
                            group_id = gid[ord], weights = gw, variant = group_twin_variant, tau = tau,
                            tol = tol, path_stop = cs_stop)
        lambda <- lambda[seq_len(res$nfit)]
        # Local-model certificate and refinement (coef_certificate.h).
        gram <- list(gram = res$gram, Atb = res$Atb, bb = res$bb)
        res$gram <- NULL; res$Atb <- NULL; res$bb <- NULL
        beta_engine <- res$beta
        cert <- if (length(lambda)) .coef_certify_gaussian_engine(Ao, s, b, lambda, res$beta, res$kkt,
          .coef_args(penalty, p, gid[ord], gw, tau = tau), tol, gram = gram,
          egap = res$engine_gap, erss = res$engine_rss)
        res$engine_gap <- NULL; res$engine_rss <- NULL
        if (!is.null(cert)) { res$beta <- cert$beta; res$kkt <- cert$kkt }
        if (group_twin_variant == 0L) {
          # twin.a on linearly dependent columns: a passing block certificate can
          # sit on a ray of strict descent toward an unattained infimum.
          ud <- .group_twin_unbounded_descent(Ao, b, res$beta, gid[ord], gw, lambda, tau)
          if (any(ud$flag)) {
            res$solver_termination_reason <- ifelse(ud$flag, "unbounded_descent", NA_character_)
            res$diagnostics$unbounded_descent_limit <- ud$limit
          }
        }
        environment()
      }
      cs_rule <- function(e) .refined_path_stop(length(cs_lambda_all), e$beta_engine, e$res$beta,
        .path_rss(e$cert, cs_A, cs_b, e$res$beta), .path_trusted(e$res$kkt, tol),
        cs_stop[1], cs_stop[2], cs_stop[3], cs_stop[4], cs_nulldev)
      e <- cs_run(cs_stop); st <- cs_rule(e)
      if (st$refit) { e <- cs_run(c(dfmax, pmax, 0, 2)); st <- cs_rule(e) }
      res <- e$res; lambda <- e$lambda; cert <- e$cert
      if (st$k < length(lambda)) {
        keep <- seq_len(st$k)
        res$beta <- as.matrix(res$beta)[, keep, drop = FALSE]; res$kkt <- res$kkt[keep]
        if (length(res$a0) > st$k) res$a0 <- res$a0[keep]
        for (field in c("iter", "dev", "solver_termination_reason")) if (length(res[[field]]) > st$k) res[[field]] <- res[[field]][keep]
        if (!is.null(res$diagnostics)) res$diagnostics <- res$diagnostics[keep, , drop = FALSE]
        for (field in c("gap", "polished")) cert[[field]] <- cert[[field]][keep]
        lambda <- lambda[keep]
      }
      beta_std <- matrix(0, p, length(lambda))
      beta_std[ord, ] <- res$beta
      beta <- beta_std / s$scale
      a0 <- s$ybar - as.numeric(crossprod(s$center, beta))
      df <- colSums(abs(beta_std) > 1e-10)
      return(finish_group(list(beta = beta, a0 = a0, lambda = lambda, df = df,
                            npasses = res$iter, kkt = res$kkt, family = fam_nm,
                            penalty = penalty, groups = gid, tau = tau,
                            local_gap = cert$gap, polished = cert$polished,
                            group.weights = gw, call = match.call()), fit_spec, s, res))
    }

    if (identical(penalty, "groupmcp") && !is_gaussian_sgl) {
      # --- GLM group MCP (dense x): IRLS with the exact group-MCP block CD on
      # each weighted subproblem and a line search on the penalized objective
      # (glm_group_mcp.h); standardized GLM convention as the GLM group lasso,
      #   (1/2n) dev + sum_g MCP(||beta_g||_2; lambda w_g, gamma).
      spec <- glm_family_spec(family)
      if (spec$fallback) .native_family_error(spec$family$family, spec$family$link)
      dots <- list(...)
      weights <- if (!is.null(dots$weights)) as.double(dots$weights) else rep(1.0, n)
      offset  <- if (!is.null(dots$offset))  as.double(dots$offset)  else rep(0.0, n)
      if (anyNA(x) || anyNA(y)) stop("x and y must not contain missing values")
      weights <- weights * (n / sum(weights))
      s <- standardize_inputs(x, y, standardize, weights)
      lmr <- if (is.null(lambda_min_ratio)) (if (n < p) 1e-2 else 1e-4) else lambda_min_ratio
      lambda <- if (is.null(lambda))
        make_lambda_path(.sgl_path_start(glm_lambda_max_sgl(s$Xs, y, spec, weights, offset,
                                                           gid, gw, 0)), lmr, nlambda) else
        sort(as.numeric(lambda), decreasing = TRUE)
      # Null-model intercept (weighted, with the offset) for every family, as
      # the SGL route; it is also the start of each cold restart.
      a0_init <- .glm_null_intercept(y, spec, weights, offset)
      nulldev <- .compute_nulldev(y, family, weights, offset)
      if (.domain_direct(spec$code, control, s$Xs, warm_beta)) {
        path <- .domain_path(s$Xs, s, y, weights, offset, spec, lambda,
          .coef_args("groupmcp", p, gid, gw, gamma = gamma), tol, a0_init)
        beta <- path$beta / s$scale
        fields <- list(beta = beta, a0 = path$a0 - as.numeric(crossprod(s$center, beta)),
          lambda = lambda, df = colSums(abs(path$beta) > 1e-10), npasses = path$iter,
          kkt = path$kkt, family = spec$family$family, link = spec$family$link,
          penalty = "groupmcp", groups = gid, local_gap = path$gap, polished = path$polished,
          gamma = gamma_requested, gamma_effective = gamma, group.weights = gw, call = match.call())
        return(finish_group(fields, fit_spec, s, path, stop_rule = stop_nonconvex))
      }
      ord <- order(gid)
      cs_A <- s$Xs[, ord, drop = FALSE]
      cs_stop <- c(dfmax, pmax, fdev_nc, devmax, nulldev); cs_nulldev <- nulldev
      # Stop rules read on the returned (refined) points; a second pass with the
      # deviance rules off when they refute the engine's stop.
      cs_lambda_all <- lambda
      cs_run <- function(cs_stop) {
        lambda <- cs_lambda_all
        res <- if (spec$code %in% c(3L, 7L, 10L))
          .group_mcp_newton(control, cs_A, y, weights, offset, spec$code, lambda, gid[ord], gw, gamma, a0_init,
                                tol, cs_stop)
        if (is.null(res)) res <- .solver_call(glm_group_mcp_path_cpp, control, cs_A, y, weights, offset,
                            code = spec$code, theta = spec$theta, var_power = spec$var_power,
                            lambda = lambda, group_id = gid[ord], weights_grp = gw, gamma = gamma,
                            tol = tol, max_irls = 200L, a0_init = a0_init,
                            path_stop = cs_stop)
        lambda <- lambda[seq_len(res$nfit)]
        beta_engine <- res$beta
        cert <- if (length(lambda)) .coef_certify_glm(s$Xs[, ord, drop = FALSE], s, y, weights, offset,
          spec, lambda, res$beta, res$a0, res$kkt, if (length(res$dev)) res$dev else rep(NA_real_, length(lambda)),
          .coef_args("groupmcp", p, gid[ord], gw, gamma = gamma), tol)
        if (!is.null(cert)) { res$beta <- cert$beta; res$a0 <- cert$a0; res$kkt <- cert$kkt }
        environment()
      }
      cs_rule <- function(e) .refined_path_stop(length(cs_lambda_all), e$beta_engine, e$res$beta,
        if (length(e$cert$dev) == length(e$lambda) && all(is.finite(e$cert$dev))) as.numeric(e$cert$dev) else {
          eta <- sweep(cs_A %*% as.matrix(e$res$beta), 2, e$res$a0, "+") + offset
          apply(eta, 2, function(et) sum(spec$family$dev.resids(y, spec$family$linkinv(et), weights))) }, .path_trusted(e$res$kkt, tol),
        cs_stop[1], cs_stop[2], cs_stop[3], cs_stop[4], cs_nulldev)
      e <- cs_run(cs_stop); st <- cs_rule(e)
      if (st$refit) { e <- cs_run(c(dfmax, pmax, 0, 2, nulldev)); st <- cs_rule(e) }
      res <- e$res; lambda <- e$lambda; cert <- e$cert
      if (st$k < length(lambda)) {
        keep <- seq_len(st$k)
        res$beta <- as.matrix(res$beta)[, keep, drop = FALSE]; res$kkt <- res$kkt[keep]
        if (length(res$a0) > st$k) res$a0 <- res$a0[keep]
        for (field in c("iter", "dev", "solver_termination_reason")) if (length(res[[field]]) > st$k) res[[field]] <- res[[field]][keep]
        if (!is.null(res$diagnostics)) res$diagnostics <- res$diagnostics[keep, , drop = FALSE]
        for (field in c("gap", "polished")) cert[[field]] <- cert[[field]][keep]
        lambda <- lambda[keep]
      }
      beta_std <- matrix(0, p, length(lambda))
      beta_std[ord, ] <- res$beta
      beta <- beta_std / s$scale
      a0 <- res$a0 - as.numeric(crossprod(s$center, beta))
      df <- colSums(abs(beta_std) > 1e-10)
      return(finish_group(list(beta = beta, a0 = a0, lambda = lambda, df = df,
                            npasses = res$iter, kkt = res$kkt, family = spec$family$family,
                            link = spec$family$link, penalty = "groupmcp", groups = gid,
                            local_gap = cert$gap, polished = cert$polished,
                            gamma = gamma_requested, gamma_effective = gamma,
                            group.weights = gw, call = match.call()),
                       fit_spec, s, res))
    }

    if (identical(penalty, "groupmcp")) {
      # --- Group MCP (Gaussian, dense x) ---
      #   1/2n ||y - X beta||^2 + sum_g MCP(||beta_g||_2; lambda w_g, gamma)
      # on the standardized scale (grpreg's grMCP with w_g = sqrt(|g|)), by
      # exact block coordinate descent: each block update is the global
      # minimizer of the block problem (gaussian_group_bcd.h). The path head is
      # the group lasso's, since MCP has slope lambda w_g at zero. The engine
      # needs contiguous groups, so columns are permuted when they are not.
      s <- .gaussian_standardize(x, y, standardize, gauss_rw, design = TRUE)
      A <- s$A; s$A <- NULL; b <- s$yc / sqrt(n)
      lmr <- if (is.null(lambda_min_ratio)) (if (n < p) 1e-2 else 1e-4) else lambda_min_ratio
      lambda <- if (is.null(lambda))
        make_lambda_path(.sgl_path_start(lambda_max_sgl(A, b, gid, gw, 0)), lmr, nlambda) else
        sort(as.numeric(lambda), decreasing = TRUE)
      ord <- order(gid)
      # Truncation on saturation (devmax; fdev_nc above): the saturated tail of
      # a group MCP path (p near n) is both the slowest and the least useful
      # region.
      cs_A <- A[, ord, drop = FALSE]; cs_b <- b
      cs_stop <- c(dfmax, pmax, fdev_nc, devmax); cs_nulldev <- sum(cs_b^2)
      # Stop rules read on the returned (refined) points; a second pass with the
      # deviance rules off when they refute the engine's stop.
      cs_lambda_all <- lambda
      cs_run <- function(cs_stop) {
        lambda <- cs_lambda_all
        # Newton steps on the nonzero groups (glm_group_newton.h), else block
        # coordinate descent.
        res <- if (!.gram_descent(n, p) && !identical(Sys.getenv("SSNAL_GROUP_MCP_NEWTON"), "0"))
          .group_mcp_newton(control, cs_A, b, rep(n, n), numeric(n), 0L, lambda, gid[ord], gw, gamma, 0, tol,
                            c(cs_stop, n * cs_nulldev), intercept = FALSE)
        if (is.null(res)) res <- .solver_call(group_mcp_bcd_path_cpp, control, cs_A, b, lambda,
                            group_id = gid[ord], weights = gw, gamma = gamma, tol = tol,
                            path_stop = cs_stop)
        lambda <- lambda[seq_len(res$nfit)]
        gram <- list(gram = res$gram, Atb = res$Atb, bb = res$bb)
        res$gram <- NULL; res$Atb <- NULL; res$bb <- NULL
        beta_engine <- res$beta
        cert <- if (length(lambda)) .coef_certify_gaussian_engine(A[, ord, drop = FALSE], s, b, lambda,
          res$beta, res$kkt, .coef_args("groupmcp", p, gid[ord], gw, gamma = gamma), tol, gram = gram,
          egap = res$engine_gap, erss = res$engine_rss)
        res$engine_gap <- NULL; res$engine_rss <- NULL
        if (!is.null(cert)) { res$beta <- cert$beta; res$kkt <- cert$kkt }
        environment()
      }
      cs_rule <- function(e) .refined_path_stop(length(cs_lambda_all), e$beta_engine, e$res$beta,
        .path_rss(e$cert, cs_A, cs_b, e$res$beta), .path_trusted(e$res$kkt, tol),
        cs_stop[1], cs_stop[2], cs_stop[3], cs_stop[4], cs_nulldev)
      e <- cs_run(cs_stop); st <- cs_rule(e)
      if (st$refit) { e <- cs_run(c(dfmax, pmax, 0, 2)); st <- cs_rule(e) }
      res <- e$res; lambda <- e$lambda; cert <- e$cert
      if (st$k < length(lambda)) {
        keep <- seq_len(st$k)
        res$beta <- as.matrix(res$beta)[, keep, drop = FALSE]; res$kkt <- res$kkt[keep]
        if (length(res$a0) > st$k) res$a0 <- res$a0[keep]
        for (field in c("iter", "dev", "solver_termination_reason")) if (length(res[[field]]) > st$k) res[[field]] <- res[[field]][keep]
        if (!is.null(res$diagnostics)) res$diagnostics <- res$diagnostics[keep, , drop = FALSE]
        for (field in c("gap", "polished")) cert[[field]] <- cert[[field]][keep]
        lambda <- lambda[keep]
      }
      beta_std <- matrix(0, p, length(lambda))
      beta_std[ord, ] <- res$beta
      beta <- beta_std / s$scale
      a0 <- s$ybar - as.numeric(crossprod(s$center, beta))
      df <- colSums(abs(beta_std) > 1e-10)
      return(finish_group(list(beta = beta, a0 = a0, lambda = lambda, df = df,
                            npasses = res$iter, kkt = res$kkt, family = fam_nm,
                            penalty = "groupmcp", groups = gid, gamma = gamma,
                            local_gap = cert$gap, polished = cert$polished,
                            group.weights = gw, call = match.call()), fit_spec, s, res))
    }

    if (!is_gaussian_sgl) {
      # --- GLM sparse group lasso (binomial / poisson) via IRLS-over-SSNAL ---
      # Standardized convention matching the GLM-lasso path: the engine works in
      # the standardized design space, intercept profiled by weighted centering,
      # objective (1/2n) dev + alpha*lambda||beta||_1 +
      # (1-alpha)*lambda sum_g w_g||beta_g||_2. alpha = 1 reduces to the GLM lasso.
      spec <- glm_family_spec(family)
      if (spec$fallback)
        .native_family_error(spec$family$family, spec$family$link)
      dots <- list(...)
      weights <- if (!is.null(dots$weights)) as.double(dots$weights) else rep(1.0, n)
      offset  <- if (!is.null(dots$offset))  as.double(dots$offset)  else rep(0.0, n)
      if (anyNA(x) || anyNA(y)) stop("x and y must not contain missing values")
      if (engine != "cpp")
        stop("penalty = 'sgl' with a non-gaussian family requires engine = 'cpp'")
      # Normalize prior weights to sum to n (glmnet's internal convention), so
      # lambda_max and the IRLS loss share the GLM-lasso scale.
      weights <- weights * (n / sum(weights))
      fam_name <- spec$family$family

      lmax <- if (!is.null(lambda)) NULL else if (sgl_xsparse) .sparse_sgl_lambda_max(x, y, standardize, gid, gw, alpha,
                    spec, weights, offset, lambda=lambda) else
        glm_lambda_max_sgl(standardize_inputs(x, y, standardize, weights)$Xs, y, spec, weights,
                           offset, gid, gw, alpha)
      fitp <- .fit_sgl_glm(x, y, spec, weights, offset, gid = gid, gw = gw,
                           alpha = alpha, lambda = lambda, nlambda = nlambda,
                           lambda_min_ratio = lambda_min_ratio, tol = tol,
                           sieve_auto = sieve_auto, sieve = sieve,
                           warm_beta = warm_beta, colmap = NULL, lmax = lmax,
                           sgl_inner_code = sgl_inner_code,
                           standardize = standardize, control = control)
      res <- fitp$res; s <- fitp$s; lambda <- fitp$lambda
      # Duality-gap certificate (coef_certificate.h). For links that are not
      # canonical, points failing the gap go through .coef_glm_resolve, as for
      # GLM MCP: the refinement in C++ first, then a re-solve by the native
      # GLM SGL solver warm-started at the point for those it leaves open; for
      # the canonical links that re-solve costs far more than the refinement.
      sgl_A <- if (methods::is(x, "sparseMatrix")) x else s$Xs
      sgl_cargs <- .coef_args("sgl", ncol(as.matrix(res$beta)), gid, gw, alpha = alpha)
      cert <- NULL
      if (ncol(as.matrix(res$beta))) {
        if (!spec$code %in% c(0L, 3L, 7L, 11L))
        res <- .coef_glm_resolve(res, lambda, sgl_cargs, tol, sgl_A, s, y, weights, offset, spec,
          function(j, tol2) .design_solver_call(glm_sgl_sieve_path_cpp, control, sgl_A, s, y, weights, offset,
            code = spec$code, theta = spec$theta, var_power = spec$var_power, lambda = lambda[j],
            group_id = gid, weights_grp = gw, alpha = alpha, sigma0 = 1, tol = tol2,
            max_irls = 200L, max_outer = 200L, max_inner = 100L,
            warm_beta = matrix(as.numeric(res$beta[, j]), ncol = 1),
            sgl_inner = sgl_inner_code, a0_init = res$a0[j]))
        res <- .coef_path_certify(res, lambda, sgl_cargs, tol, sgl_A, s, y = y, weights = weights,
                                  offset = offset, spec = spec)
        if (!is.null(res$local_gap)) cert <- list(gap = res$local_gap, polished = res$polished)
        res$local_gap <- NULL
      }
      beta_std <- res$beta
      # Unstandardize: beta_j = beta_std_j / scale_j; a0 absorbs centering.
      beta <- beta_std / s$scale
      a0   <- res$a0 - as.numeric(crossprod(s$center, beta))
      df   <- colSums(abs(beta_std) > 1e-10)

      return(finish_fit(list(beta = beta, a0 = a0, lambda = lambda, df = df,
                            npasses = res$iter, kkt = res$kkt, family = fam_name,
                            link = spec$family$link,
                            penalty = "sgl", groups = gid, alpha = alpha,
                            gap = cert$gap, polished = cert$polished,
                            group.weights = gw, call = match.call()), fit_spec, s, native = res, stop_rule = stop_convex))
    }

    # The Gaussian non-overlap SGL design uses 1/sqrt(n) scaling; lmax on the
    # standardized A/b. warm_beta (original-space) -> engine space inside helper.
    # Dense x: lambda_max on the engine design that .fit_sgl_gaussian forms
    # (the same A and b, so the same value), only when the grid is needed.
    lmax <- if (sgl_xsparse) .sparse_sgl_lambda_max(x, y, standardize, gid, gw, alpha,
                  weights = gauss_rw, lambda=lambda) else
      function(A, b) lambda_max_sgl(A, b, gid, gw, alpha)
    # The original score includes each redundant member of a free
    # group. Solve the reduced block more accurately before checking
    # all original scores at the requested tolerance.
    solve_tol <- if (isTRUE(recovery$affine) && !recovery$limited) tol / 100 else tol
    fitp <- .fit_sgl_gaussian(x, y, gid = gid, gw = gw, alpha = alpha,
                              lambda = lambda, nlambda = nlambda,
                              lambda_min_ratio = lambda_min_ratio,
                              standardize = standardize, sigma_max = sigma_max,
                              tol = solve_tol, sieve_auto = sieve_auto, sieve = sieve,
                              warm_beta = warm_beta, colmap = NULL, lmax = lmax, control = control,
                              rw = gauss_rw)
    res <- fitp$res; s <- fitp$s; lambda <- fitp$lambda
    # Duality-gap certificate and refinement (coef_certificate.h), on the
    # engine's Gram matrix when the block coordinate descent route returned it.
    cert <- if (engine == "cpp") .coef_sgl_gaussian_certify(x, s, n, res, lambda, gid, gw, alpha, solve_tol,
                                                            A = fitp$A)
    res$gram <- NULL; res$Atb <- NULL; res$bb <- NULL; res$engine_gap <- NULL; res$engine_rss <- NULL
    if (!is.null(cert)) { res$beta <- cert$beta; res$kkt <- cert$kkt }
    beta_std <- res$beta
    # Unstandardize: beta_j = beta_std_j / scale_j; a0 absorbs centering.
    beta <- beta_std / s$scale
    a0 <- s$ybar - as.numeric(crossprod(s$center, beta))
    # df = number of active coordinates (nonzeros), summed over active groups.
    df <- colSums(abs(beta_std) > 1e-10)

    return(finish_fit(list(beta = beta, a0 = a0, lambda = lambda, df = df,
                          npasses = res$iter, kkt = res$kkt, family = fam_nm,
                          penalty = "sgl", groups = gid, alpha = alpha,
                          gap = cert$gap, polished = cert$polished,
                          group.weights = gw, call = match.call()), fit_spec, s, native = res, stop_rule = stop_convex))
  }

  if (is_struct_twin) {
    # --- Generalized and group fused TWIN denoising (Gaussian, raw scale) ---
    #   1/2 ||y - beta||^2 + lambda sum_g w_g rho(||(D beta)_g||; tau),
    # rho the twin.a / twin.b shape with peak at tau (units of D beta). gentwin
    # uses singleton rows with weights d.weights (default 1); groupfusedtwin
    # partitions the rows by d.groups with group.weights (default sqrt(|g|)).
    # Fitted by majorize-minimize stages (a tangent line on groups below the
    # peak, the sharp quadratic above it) on the group fused engine
    # (groupfused_twin.h), warm started down the path from the fused head:
    # each point is the certified stationary point that path reaches.
    if (is.null(D)) stop(sprintf("penalty = '%s' requires a D matrix", penalty))
    Dsparse <- .as_dgC_matrix(D); m <- nrow(Dsparse)
    if (penalty %in% c("gentwin.a", "gentwin.b")) {
      dgid <- seq_len(m) - 1L; gw <- gm_dw %||% rep(1, m)
    } else {
      if (is.null(d.groups) || length(d.groups) != m)
        stop(sprintf("penalty = '%s' requires 'd.groups' of length nrow(D) = %d", penalty, m), call. = FALSE)
      dfac <- factor(d.groups); dgid <- as.integer(dfac) - 1L
      dsizes <- tabulate(dgid + 1L, nbins = nlevels(dfac))
      gw <- if (is.null(group.weights)) sqrt(dsizes) else as.numeric(group.weights)
      if (length(gw) != nlevels(dfac) || anyNA(gw) || any(!is.finite(gw)) || any(gw < 0))
        stop("group.weights must be finite, nonnegative, one per block of d.groups", call. = FALSE)
    }
    variant <- if (penalty %in% c("gentwin.a", "groupfusedtwin.a")) 0L else 1L
    if (is.null(lambda)) {
      # The fused point is stationary while lambda rho'(0+) = 2 lambda / tau is
      # at least the group fused lasso head.
      lmax <- (tau / 2) * lambda_max_groupfused(if (!tw_identity) x, y, Dsparse, dgid, gw)
      lmr <- if (is.null(lambda_min_ratio)) 1e-2 else lambda_min_ratio
      lambda <- make_lambda_path_genlasso(lmax, nlambda, lmr)
    } else {
      lambda <- sort(as.numeric(lambda), decreasing = TRUE)
    }
    # Saturation stop only (as the other nonconvex penalties); an explicit fdev is honored.
    fdev_tw <- fdev_supplied
    tw_nulldev <- .compute_nulldev(y, family)
    tw_stop <- c(dfmax, pmax, fdev_tw, devmax, tw_nulldev)
    # Stop rules read on the returned (refined) points; a second pass with the
    # deviance rules off when they refute the engine's stop.
    tw_lambda_all <- lambda
    tw_run <- function(tw_stop) {
      lambda <- tw_lambda_all
      res <- if (tw_identity)
        .solver_call(groupfused_twin_path_cpp, control, as.double(y), Dsparse, dgid, as.double(gw),
                     lambda, variant = variant, tau = tau, tol = tol, path_stop = tw_stop)
      else
        .solver_call(overlap_twin_path_cpp, control, x, as.double(y), Dsparse, dgid, as.double(gw),
                     lambda, variant = variant, tau = tau, tol = tol, path_stop = tw_stop)
      lambda <- lambda[seq_len(res$nfit)]
      nk <- length(lambda)
      res$beta <- res$beta[, seq_len(nk), drop = FALSE]; res$kkt <- res$kkt[seq_len(nk)]
      res$dual <- res$dual[, seq_len(nk), drop = FALSE]
      # Local gap of the convex majorant the stages minimize
      # (R/nonconvex-gen-gap.R), required for certification.
      tw_cert <- .ncg_certify(if (tw_identity) "denoise" else "gauss",
                              .ncg_par("twin", Dsparse, dgid + 1L, gw, tau = tau, variant = variant),
                              if (!tw_identity) x, y, lambda, res$beta, res$kkt, res$dual, tol)
      beta_engine <- res$beta
      res$beta <- tw_cert$beta; res$kkt <- tw_cert$kkt
      # A tighter bound can also use a new dual at unchanged coefficients.
      res$dual <- tw_cert$xi
      res$diagnostics <- .gl_tag_refined(res$diagnostics, tw_cert$refined, "local-gap refinement")
      environment()
    }
    tw_rule <- function(e) .refined_path_stop(length(tw_lambda_all), e$beta_engine, e$res$beta,
      colSums(((if (tw_identity) as.matrix(e$res$beta) else x %*% as.matrix(e$res$beta)) - y)^2),
      .path_trusted(e$res$kkt, tol),
      tw_stop[1], tw_stop[2], tw_stop[3], tw_stop[4], tw_nulldev)
    e <- tw_run(tw_stop); st <- tw_rule(e)
    if (st$refit) { e <- tw_run(c(dfmax, pmax, 0, 2, tw_nulldev)); st <- tw_rule(e) }
    res <- e$res; lambda <- e$lambda; tw_cert <- e$tw_cert
    if (st$k < length(lambda)) {
      keep <- seq_len(st$k)
      tr <- .trim_path(res, lambda, st$k); res <- tr$res; lambda <- tr$lambda
      res$dual <- res$dual[, keep, drop = FALSE]
      for (field in c("stages", "objective")) if (length(res[[field]]) > st$k) res[[field]] <- res[[field]][keep]
      for (field in c("local_gap", "refined")) tw_cert[[field]] <- tw_cert[[field]][keep]
    }
    n_bad <- sum(!is.finite(res$kkt) | res$kkt > tol)
    if (n_bad > 0L)
      warning(sprintf("%s: %d of %d lambda value(s) did not reach the stationarity tolerance (max residual %.2e > tol = %.2e). Inspect fit$kkt.",
                      penalty, n_bad, length(res$kkt), max(res$kkt), tol), call. = FALSE)
    beta <- res$beta
    df <- if (penalty %in% c("groupfusedtwin.a", "groupfusedtwin.b")) .groupfused_df(Dsparse, beta) else
      Matrix::colSums(abs(Dsparse %*% beta) > 1e-8)
    return(finish_fit(list(beta = beta, a0 = rep(0, length(lambda)), lambda = lambda, df = df,
                          npasses = res$stages, kkt = res$kkt, family = fam_nm, call = match.call(),
                          penalty = penalty, D = Dsparse, tau = tau, d.groups = dgid,
                          group.weights = gw, dual = res$dual, local_gap = tw_cert$local_gap,
                          polished = tw_cert$refined), fit_spec, native = res))
  }

  if (penalty %in% c("groupfused", "groupfusedmcp")) {
    # --- Group fused lasso (Gaussian, RAW scale, no intercept) ---
    #   1/2 ||y - X beta||^2 + lambda sum_g w_g ||(D beta)_g||_2
    # genlasso x SGL hybrid: disjoint row-blocks of D penalized by group ell-2.
    # The C++ engine is SHAPE-AWARE: the WIDE (n < p) regime uses a dedicated
    # y-form SSN+FISTA solver (n x n top Hessian block), and the TALL (n >= p)
    # regime uses a z-form (dual-on-D) solver mirroring the genlasso z-form
    # (H0 = X^T X + (1/sigma) I, a p x p Cholesky), which drives the deep
    # small-lambda tall tail KKT-clean (to a tightened tol_z = min(tol, 1e-8))
    # fast — the A/B gate showed it is 4-37x faster than the y-form on tall AND
    # tighter KKT. The C++ best-iterate/stall safeguard remains as a robustness
    # backstop in both forms; if any lambda still exceeds tol the returned beta is
    # the bounded, ball-feasible best iterate (never NA), and the warning below
    # fires.
    if (is.null(D)) stop(sprintf("penalty = '%s' requires a D matrix", penalty))
    if (ncol(D) != p)
      stop(sprintf("ncol(D) = %d must equal ncol(x) = %d", ncol(D), p))
    # Keep sparse structured operators sparse from R entry through C++.  The old
    # as.matrix(D) round-trip allocated O(nrow(D) * ncol(D)) memory before
    # immediately converting the result back to dgCMatrix.
    Dsparse <- .as_dgC_matrix(D)
    m  <- nrow(Dsparse)
    if (is.null(d.groups))
      stop(sprintf("penalty = '%s' requires 'd.groups' (length nrow(D))", penalty))
    if (length(d.groups) != m)
      stop(sprintf("length(d.groups) = %d must equal nrow(D) = %d",
                   length(d.groups), m))
    # Coerce d.groups to 0-based contiguous block ids partitioning the D-rows.
    dfac <- factor(d.groups)
    dgid <- as.integer(dfac) - 1L
    ng   <- nlevels(dfac)
    if (any(is.na(dgid))) stop("d.groups must not contain missing values")
    dsizes <- tabulate(dgid + 1L, nbins = ng)
    if (any(dsizes == 0L)) stop("d.groups must define contiguous, non-empty blocks")
    # Default group weights = sqrt(block size).
    if (is.null(group.weights)) {
      gw <- sqrt(dsizes)
    } else {
      if (length(group.weights) != ng)
        stop(sprintf("group.weights must have length #blocks = %d", ng))
      gw <- as.numeric(group.weights)
      if (anyNA(gw) || any(!is.finite(gw)) || any(gw < 0))
        stop("group.weights must be finite and nonnegative")
    }
    if (!is.null(res <- attr(group.weights, "path"))) {                 # a single fuse() term (R/terms-fit.R)
      mcp <- identical(penalty, "groupfusedmcp")
      fam <- glm_family_spec(family)$family
      out <- list(beta = res$beta, a0 = res$a0 %||% rep(0, length(res$kkt)), lambda = res$lambda, df = .groupfused_df(Dsparse, res$beta, exact = !mcp),
                  npasses = res$steps, kkt = res$kkt, converged = res$certified, family = fam$family, call = match.call(),
                  penalty = penalty, D = Dsparse, d.groups = dgid, group.weights = gw)
      out[[if (mcp) "local_gap" else "gap"]] <- res$gap
      if (mcp) out$gamma <- gamma
      if (!gaussian_identity) out$link <- fam$link
      return(finish_fit(out, fit_spec, native = res, stop_rule = if (mcp) c(list(fdev = fdev_supplied), stop_convex[-1L]) else stop_convex))
    }
    if (!is.null(directions <- attr(group.weights, "direction"))) {     # terms with a direction (R/directed.R)
      nonconvex <- identical(penalty, "groupfusedmcp")
      fam <- if (gaussian_identity) "gaussian" else glm_family_spec(family)$family$family
      res <- .solver_call(.directed_fit, control, x, y, Dsparse, dgid, gw, directions, fam, obs_validation$weights %||% rep(1, n),
        obs_validation$offset %||% rep(0, n), lambda, nlambda, lambda_min_ratio %||% if (n < p) 1e-2 else 1e-4,
        if (nonconvex) gamma else 0, tol, c(dfmax, pmax, fdev_supplied, devmax))
      n_bad <- sum(!res$certified)
      if (n_bad > 0L)
        warning(sprintf("group fused model with directions: %d of %d lambda value(s) did not reach the convergence tolerance (max KKT %.2e, tol %.2e).",
                        n_bad, length(res$kkt), max(res$kkt), tol))
      out <- list(beta = res$beta, a0 = res$a0 %||% rep(0, length(res$kkt)), lambda = res$lambda, df = .groupfused_df(Dsparse, res$beta),
                  npasses = res$steps, kkt = res$kkt, converged = res$certified, family = fam, call = match.call(),
                  penalty = penalty, D = Dsparse, d.groups = dgid, group.weights = gw)
      out[[if (nonconvex) "local_gap" else "gap"]] <- res$gap
      if (nonconvex) out$gamma <- gamma
      if (!gaussian_identity) out$link <- glm_family_spec(family)$family$link
      return(finish_fit(out, fit_spec, native = res))
    }
    if (!gaussian_identity) {
      # The capability table limits this route to dense canonical GLMs.
      spec <- glm_family_spec(family)
      # The convex problem uses the positive weight rows and groups.
      # Preserve the input errors of the MCP driver and invalid grids.
      if (!is.null(full_rows) && all(lambda > 0) &&
          (if (identical(penalty, "groupfused")) any(gw > 0)
           else all(gw > 0) && all(obs_validation$weights > 0)))
        .free_check_existence(full_rows, y, capability$family_code)
      if (identical(penalty, "groupfusedmcp")) {
        res <- .solver_call(.groupfused_mcp_glm, control, x, y, Dsparse, dgid + 1L, spec$family$family, gamma = gamma,
          lambda = lambda, nlambda = nlambda, ratio = lambda_min_ratio %||% if (n < p) 1e-2 else 1e-4, w = gw,
          weights = obs_validation$weights %||% rep(1, n), offset = obs_validation$offset %||% rep(0, n), tol = tol,
          stop_rule = c(dfmax, pmax, fdev_supplied, devmax))
        n_bad <- sum(!res$certified)
        if (n_bad > 0L)
          warning(sprintf("group fused MCP: %d of %d lambda value(s) did not reach the convergence tolerance (max stationarity residual = %.2e, tol = %.2e). Inspect fit$kkt and fit$local_gap.",
                          n_bad, length(res$kkt), max(res$kkt), tol))
        return(finish_fit(list(beta = res$beta, a0 = res$a0, lambda = res$lambda,
          df = .groupfused_df(Dsparse, res$beta), npasses = res$steps, kkt = res$kkt, local_gap = res$gap,
          converged = res$certified, family = spec$family$family, link = spec$family$link, call = match.call(),
          penalty = "groupfusedmcp", D = Dsparse, gamma = gamma, d.groups = dgid, group.weights = gw),
          fit_spec, native = res))
      }
      res <- .solver_call(.groupfused_glm, control, x, y, Dsparse, dgid + 1L,
        spec$family$family, lambda = lambda, nlambda = nlambda,
        ratio = lambda_min_ratio %||% if (n < p) 1e-2 else 1e-4,
        w = gw, weights = obs_validation$weights %||% rep(1, n),
        offset = obs_validation$offset %||% rep(0, n), tol = tol, max_irls = 30L,
        selection = !length(control))
      return(finish_fit(list(beta = res$beta, a0 = res$a0, lambda = res$lambda,
        df = .groupfused_df(Dsparse, res$beta), npasses = res$steps,
        kkt = res$kkt, gap = res$gap, converged = res$certified,
        family = spec$family$family, link = spec$family$link, call = match.call(),
        penalty = "groupfused", D = Dsparse, d.groups = dgid, group.weights = gw),
        fit_spec, native = res, stop_rule = stop_convex))
    }
    if (is.null(lambda)) {
      # lambda_max: denoising (A = I) scores on y directly (X^T y = y), so pass
      # A = NULL; sparse design passes the sparse X; dense passes the dense x.
      lmax_A <- if (gf_identity) NULL else if (gf_xsparse) x_sp else x
      lm_info <- lambda_max_groupfused(lmax_A, y, Dsparse, dgid, gw, with_rank = TRUE,
                                       weights = if (gauss_denoise) gauss_dw)
      lmax <- lm_info$lambda_max
      gf_rank_deficient <- lm_info$rank_deficient
      gf_head <- 1L
      lmr  <- if (is.null(lambda_min_ratio)) (if (n < p) 1e-2 else 1e-4)
              else lambda_min_ratio
      lambda <- make_lambda_path_genlasso(lmax, nlambda, lmr)
    } else {
      lambda <- sort(as.numeric(lambda), decreasing = TRUE)
      gf_rank_deficient <- .groupfused_rank_deficient(Dsparse)
      gf_head <- integer(0)
    }
    # The native stop verifies stationarity, ball feasibility, and group
    # complementarity directly. This certificate does not require full D rank.
    # Design dispatch into the engine: denoising (A = I) passes a 1x1 dummy A +
    # is_identity = TRUE (engine never touches A); sparse x passes the sparse X +
    # a dummy A; dense x passes the dense matrix on the unchanged path.
    A_arg  <- if (gf_identity || gf_xsparse) matrix(0, 1, 1) else x
    if (identical(penalty, "groupfusedmcp")) {
      # --- Group fused MCP: 1/2 ||y - X beta||^2 + sum_g c MCP(||(D beta)_g||;
      # lambda w_g / c, gamma), c the mean curvature per coefficient as genMCP
      # (||X||_F^2 / p; mean weight, 1 unweighted, for denoising), by
      # Newton steps on the objective with a design (cox_structured.h) and by LLA
      # over the group fused engines otherwise (groupfused_mcp.h); path truncation as
      # genMCP (saturation only unless fdev is supplied). lambda_max is the group fused lasso's (same slope at zero).
      gfm_nulldev <- .compute_nulldev(y, family)
      gfm_stop <- c(dfmax, pmax, fdev_supplied, devmax, gfm_nulldev)
      # Stop rules read on the returned (refined) points; a second pass with the
      # deviance rules off when they refute the engine's stop.
      gfm_lambda_all <- lambda
      gfm_run <- function(gfm_stop) {
        lambda <- gfm_lambda_all
        # c of the engines: the mean curvature of the loss per coefficient.
        gfm_c <- if (gf_identity) (if (gauss_denoise) mean(gauss_dw) else 1) else
          .mcp_mean_curvature(x, rep(1, n), intercept = FALSE, p = p)
        res <- if (!gf_identity && Sys.getenv("SSNAL_GFMCP_NEWTON") != "0") .solver_call(.groupfused_mcp_gauss, control, x, y, Dsparse, dgid, gamma = gamma,
                                              lambda = lambda, w = gw, curvature = gfm_c, tol = tol, stop_rule = gfm_stop)
        if (!length(res)) res <- .solver_call(groupfused_mcp_path_cpp, control, A_arg, y, Dsparse, dgid, gw, lambda,
                            gamma = gamma, tol = tol, max_lla = max_lla,
                            is_identity = gf_identity, rank_deficient = gf_rank_deficient,
                            path_stop = gfm_stop,
                            obs_weights = if (gauss_denoise) gauss_dw)
        lambda <- lambda[seq_len(res$nfit)]
        nk <- length(lambda)
        res$beta <- res$beta[, seq_len(nk), drop = FALSE]; res$kkt <- res$kkt[seq_len(nk)]
        # Local gap of the LLA majorant (R/nonconvex-gen-gap.R).
        # The solver with a design returns it; points near the tolerance are
        # evaluated again and refined.
        gfm_cert <- if (length(res$gap) >= nk && nk && all(is.finite(res$gap[seq_len(nk)]) & res$gap[seq_len(nk)] <= 0.1 * tol))
          list(beta = res$beta, kkt = res$kkt, local_gap = res$gap[seq_len(nk)], refined = logical(nk)) else
          .ncg_certify(if (gf_identity) "denoise" else "gauss",
                                 .ncg_par("mcp", Dsparse, dgid + 1L, gw, gamma = gamma, c = gfm_c),
                                 if (gf_identity) NULL else x, y, lambda, res$beta, res$kkt, res$dual, tol,
                                 wo = if (gf_identity && gauss_denoise) gauss_dw)
        beta_engine <- res$beta
        res$beta <- gfm_cert$beta; res$kkt <- gfm_cert$kkt; res$dual <- NULL
        res$diagnostics <- .gl_tag_refined(res$diagnostics, gfm_cert$refined, "local-gap refinement")
        environment()
      }
      gfm_rule <- function(e) {
        b <- as.matrix(e$res$beta)
        r2 <- if (gf_identity) (b - y)^2 else as.matrix(x %*% b - y)^2
        .refined_path_stop(length(gfm_lambda_all), e$beta_engine, b,
          colSums(if (gf_identity && gauss_denoise) gauss_dw * r2 else r2), .path_trusted(e$res$kkt, tol),
          gfm_stop[1], gfm_stop[2], gfm_stop[3], gfm_stop[4], gfm_nulldev)
      }
      e <- gfm_run(gfm_stop); st <- gfm_rule(e)
      if (st$refit) { e <- gfm_run(c(dfmax, pmax, 0, 2, gfm_nulldev)); st <- gfm_rule(e) }
      res <- e$res; lambda <- e$lambda; gfm_cert <- e$gfm_cert
      if (st$k < length(lambda)) {
        keep <- seq_len(st$k)
        tr <- .trim_path(res, lambda, st$k); res <- tr$res; lambda <- tr$lambda
        for (field in c("objective", "lla_stages", "cold_restarts")) if (length(res[[field]]) > st$k) res[[field]] <- res[[field]][keep]
        for (field in c("local_gap", "refined")) gfm_cert[[field]] <- gfm_cert[[field]][keep]
      }
      n_bad <- sum(!is.finite(res$kkt) | res$kkt > tol)
      if (n_bad > 0L)
        warning(sprintf("group fused MCP: %d of %d lambda value(s) did not reach the convergence tolerance (max stationarity residual = %.2e > tol = %.2e). Inspect fit$kkt.",
                        n_bad, length(res$kkt), max(res$kkt), tol))
      beta <- res$beta
      df <- .groupfused_df(Dsparse, beta)
      return(finish_fit(list(beta = beta, a0 = rep(0, length(lambda)),
                            lambda = lambda, df = df, npasses = res$lla_stages,
                            kkt = res$kkt, family = fam_nm, call = match.call(),
                            penalty = "groupfusedmcp", D = Dsparse, gamma = gamma,
                            local_gap = gfm_cert$local_gap, polished = gfm_cert$refined,
                            d.groups = dgid, group.weights = gw), fit_spec, native = res))
    }
    Xs_arg <- if (gf_xsparse) x_sp else NULL
    # Verify both routes on the original scale, including the check for
    # inactive groups. A failed selection fit leaves the general path intact.
    certify <- function(path) {
      .groupfused_gap_certify(if (gf_identity) NULL else if (gf_xsparse) x_sp else x, y,
        Dsparse, dgid, gw, lambda, path$beta, path$kkt, path$dual, tol,
        weights = if (gauss_denoise) gauss_dw,
        eng = list(A = A_arg, is_identity = gf_identity, Xsparse = Xs_arg,
                   rank_deficient = gf_rank_deficient), exact_zero = TRUE, head_zero = gf_head,
        head = if (length(gf_head)) lm_info$head)
    }
    res <- if (!gf_identity && !gf_xsparse && !length(control) && (m == p || m == 2 * p))
      .group_selection_path(x, y, Dsparse, dgid, gw, lambda, tol)
    if (length(res)) {
      gfc <- certify(res)
      if (!all(is.finite(gfc$kkt) & gfc$kkt <= tol & is.finite(gfc$gap) & gfc$gap <= tol))
        res <- NULL
    }
    if (!length(res)) {
      res <- .solver_call(ssnal_groupfused_path_cpp, control, A_arg, y, Dsparse, dgid, gw, lambda,
                           sigma0 = 1, tol = tol, max_outer = 500L, max_inner = 500L,
                           is_identity = gf_identity, Xsparse = Xs_arg,
                           rank_deficient = gf_rank_deficient,
                           obs_weights = if (gauss_denoise) gauss_dw,
                           return_dual = TRUE, allow_nested = TRUE)
      gfc <- certify(res)
    }
    res$dual <- NULL
    res$beta <- gfc$beta; res$kkt <- gfc$kkt; gf_gap <- gfc$gap
    res$diagnostics <- .gl_tag_refined(res$diagnostics, gfc$refined & !gfc$head_used)
    res$diagnostics <- .gl_tag_refined(res$diagnostics, gfc$head_used, "constrained path head")
    res$diagnostics <- .gl_tag_refined(res$diagnostics, gfc$resolved, label = "KKT re-solve")
    gf_polished <- gfc$refined | gfc$resolved
    # Points whose certified-inactive blocks were set exactly to zero
    # report the KKT components recomputed at the zeroed point.
    gf_new <- gf_polished | gfc$zeroed > 0L
    if (any(gf_new)) {
      res$kkt_stationarity[gf_new] <- gfc$parts[gf_new, 1]
      res$kkt_complementarity[gf_new] <- gfc$parts[gf_new, 2]
      res$kkt_feasibility[gf_new] <- gfc$parts[gf_new, 3]
    }
    # Generic convergence guard: if any lambda's relative-KKT exceeds tol, the
    # returned beta there is the bounded best-iterate (not converged). Warn rather
    # than fail silently. Note the tall (n >= p) z-form solves to a TIGHTER floor
    # (tol_z = min(tol, 1e-8)), so its fit$kkt may read tighter than the requested
    # tol — that is more accurate, not a failure, and cannot trip this gate (a
    # tighter kkt is < tol). This guard now fires only when some lambda genuinely
    # does not reach tol, not as a tall-regime caveat.
    n_bad <- sum(!is.finite(res$kkt) | res$kkt > tol)
    if (n_bad > 0L) {
      worst_at_tail <- which.max(res$kkt) > (length(res$kkt) / 2)
      warning(sprintf(
        "group fused lasso: %d of %d lambda value(s) did not reach the convergence tolerance (max relative KKT = %.2e > tol = %.2e); the solution at the %s lambda values may be inexact. Inspect fit$kkt.",
        n_bad, length(res$kkt), max(res$kkt), tol,
        if (worst_at_tail) "smallest" else "largest"))
    }
    beta <- res$beta
    df <- .groupfused_df(Dsparse, beta, exact = TRUE)
    return(finish_fit(list(beta = beta, a0 = rep(0, length(lambda)),
                          lambda = lambda, df = df, npasses = res$iter,
                          zeroed = gfc$zeroed, zero_rejected = gfc$zero_rejected,
                          kkt = res$kkt, family = fam_nm, call = match.call(),
                          kkt_stationarity = res$kkt_stationarity,
                          kkt_complementarity = res$kkt_complementarity,
                          kkt_feasibility = res$kkt_feasibility,
                          penalty = "groupfused", D = Dsparse, gap = gf_gap, polished = gf_polished,
                          d.groups = dgid, group.weights = gw), fit_spec, native = res, stop_rule = stop_convex))
  }

  if (penalty == "genmcp") {
    # Generalized MCP on the RAW generalized-lasso scale:
    #   Gaussian: 1/2 ||y-X beta||^2 + c sum_i MCP(|D beta|; lambda/c, gamma)
    #   GLM: 1/2 dev + c sum_i MCP(|D beta|; lambda/c, gamma),
    # with c the mean curvature of the loss per coefficient, computed by the
    # engine (genmcp_lla.h): ||X||_F^2 / p (Gaussian), the prior-weighted
    # centered analogue (GLM), 1 for denoising (x = NULL).
    # LLA turns every nonconvex stage into a weighted generalized lasso, solved
    # by the existing SSNAL engine.  The returned kkt is recomputed against the
    # ORIGINAL MCP objective, not copied from the convex surrogate.
    if (is.null(D)) stop("penalty = 'genmcp' requires a D matrix")
    if (ncol(D) != p)
      stop(sprintf("ncol(D) = %d must equal ncol(x) = %d", ncol(D), p))
    if (engine != "cpp")
      stop("penalty = 'genmcp' requires engine = 'cpp'")
    Dsparse <- .as_dgC_matrix(D)
    if (!is.null(full_rows)) .free_check_existence(full_rows, y, capability$family_code)
    # The head and the convex start use the generalized lasso of the same
    # slopes, lambda sum_i c_i |(D beta)_i|, so its operator diag(c) D.
    Dlam <- if (is.null(gm_dw)) Dsparse else .as_dgC_matrix(Matrix::Diagonal(x = gm_dw) %*% Dsparse)
    # Path truncation on dfmax/pmax and saturation (devmax), as for the other
    # nonconvex penalties: near the head consecutive lambdas give the same fully
    # fused fit, which the fdev rule read as a finished path (a 100-lambda
    # denoising path stopped after 5 values before any jump entered). An explicit
    # fdev is honored. For GLM families the saturation rule also stops separated
    # paths: MCP does not penalize differences beyond its knot, so a binomial
    # path can reach a deviance ratio of 1 with diverging coefficients.
    gm_dots <- list(...)
    gm_nulldev <- .compute_nulldev(y, family, gm_dots$weights, gm_dots$offset)
    fdev_gm <- fdev_supplied
    gm_stop <- c(dfmax, pmax, fdev_gm, devmax, gm_nulldev)

    # One pass: engine (its own stop rules, gm_stop) and the local-gap
    # refinement; a second pass with the deviance rules off only when the
    # returned points refute the engine's stop (.refined_path_stop).
    gm_lambda_in <- lambda
    gm_run <- function(gm_stop) {
      lambda <- gm_lambda_in
      if (gaussian_identity) {
        if (is.null(lambda)) {
          lmax <- if (gauss_denoise) lambda_max_genlasso(NULL, y, Dlam, gamma = 0, weights = gauss_dw) else
            lambda_max_genlasso(x, y, Dlam, gamma = 0)
          lmr <- if (is.null(lambda_min_ratio)) (if (n < p) 1e-2 else 1e-4)
                 else lambda_min_ratio
          lambda <- make_lambda_path_genlasso(lmax, nlambda, lmr)
        } else {
          lambda <- sort(as.numeric(lambda), decreasing = TRUE)
        }
        # With observation weights the convex start refits the original data at
        # the original lambdas, so the weights are applied once.
        convex <- if (gauss_obs)
          .genmcp_convex_start(lla_start, gauss_x_obs, gauss_y_obs, family, Dlam,
                               lambda * gauss_lam_scale, tol, control, list(...)) else
          .genmcp_convex_start(lla_start, x, y, family, Dlam, lambda,
                               tol, control, list(...))
        if (gauss_denoise) {
          # Weighted denoising: the design diag(sqrt(wn)), whose Gram wn keeps
          # D's graph structure for the genlasso stages; its mean curvature is
          # mean(wn) = 1, the engine's c.
          res <- .solver_call(sparse_ssnal_genmcp_lla_path_cpp, control,
            .as_dgC_matrix(Matrix::Diagonal(x = sqrt(gauss_dw))), sqrt(gauss_dw) * y,
            Dsparse, lambda, gamma, sigma0 = 1, tol = tol,
            max_lla = max_lla, max_outer = 300L, max_inner = 150L,
            convex_beta = convex$beta, path_stop = gm_stop, d_weights = gm_dw,
            entry_point = "sparse_ssnal_genmcp_lla_path_cpp")
        } else if (gm_identity) {
          res <- .solver_call(ssnal_genmcp_denoise_lla_path_cpp, control,
            as.double(y), Dsparse, lambda, gamma, sigma0 = 1, tol = tol,
            max_lla = max_lla, max_outer = 300L, max_inner = 150L,
            convex_beta = convex$beta, path_stop = gm_stop, d_weights = gm_dw,
            entry_point = "ssnal_genmcp_denoise_lla_path_cpp")
        } else {
          path_fun <- if (genmcp_xsparse) sparse_ssnal_genmcp_lla_path_cpp else ssnal_genmcp_lla_path_cpp
          res <- .solver_call(path_fun, control,
            x, y, Dsparse, lambda, gamma, sigma0 = 1, tol = tol,
            max_lla = max_lla, max_outer = 300L, max_inner = 150L,
            convex_beta = convex$beta, path_stop = gm_stop, d_weights = gm_dw,
            entry_point = if (genmcp_xsparse) "sparse_ssnal_genmcp_lla_path_cpp" else "ssnal_genmcp_lla_path_cpp"
          )
        }
        fam_name <- fam_nm
      } else {
        spec <- glm_family_spec(family)
        if (spec$fallback)
          .native_family_error(spec$family$family, spec$family$link)
        dots <- list(...)
        weights <- if (!is.null(dots$weights)) as.double(dots$weights) else rep(1.0, n)
        offset <- if (!is.null(dots$offset)) as.double(dots$offset) else rep(0.0, n)
        if (is.null(lambda)) {
          lmax <- glm_lambda_max_genlasso(x, y, Dlam, spec, weights, offset,
                                          gamma = 0)
          lmr <- if (is.null(lambda_min_ratio)) (if (n < p) 1e-2 else 1e-4)
                 else lambda_min_ratio
          lambda <- make_lambda_path_genlasso(lmax, nlambda, lmr)
        } else {
          lambda <- sort(as.numeric(lambda), decreasing = TRUE)
        }
        convex <- .genmcp_convex_start(lla_start, x, y, family, Dlam, lambda,
                                       tol, control, list(...))
        path_fun <- if (genmcp_xsparse) sparse_glm_genmcp_lla_path_cpp else glm_genmcp_lla_path_cpp
        res <- .solver_call(path_fun, control,
          x, y, weights, offset, spec$code, spec$theta, spec$var_power,
          Dsparse, lambda, gamma, sigma0 = 1, tol = tol,
          max_lla = max_lla, max_irls = 200L, max_outer = 300L,
          max_inner = 150L, a0_init = .glm_null_intercept(y, spec, weights, offset),
          convex_beta = convex$beta, convex_a0 = convex$a0, path_stop = gm_stop, d_weights = gm_dw,
          entry_point = if (genmcp_xsparse) "sparse_glm_genmcp_lla_path_cpp" else "glm_genmcp_lla_path_cpp"
        )
        fam_name <- spec$family$family
      }

      nl_req <- length(lambda); lambda_all <- lambda
      nfit <- if (is.null(res$nfit)) nl_req else as.integer(res$nfit)
      if (nfit < nl_req) {
        tr <- .trim_path(res, lambda, nfit)
        res <- tr$res; lambda <- tr$lambda
        for (field in c("objective", "lla_stages", "lla_rejected", "cold_restarts", "convex_selected"))
          if (!is.null(res[[field]])) res[[field]] <- res[[field]][seq_len(nfit)]
      }
      # Local gap of the LLA majorant at each point (R/nonconvex-gen-gap.R),
      # required for certification, with refinement of the points whose
      # stationarity residual passed but whose local gap did not. c is the
      # engine's mean curvature (genmcp_lla.h) on the engine's scale.
      nk <- length(lambda)
      gm_res_dual <- if (is.matrix(res$dual)) res$dual[, seq_len(nk), drop = FALSE]
      res$beta <- as.matrix(res$beta)[, seq_len(nk), drop = FALSE]
      gm_m <- nrow(Dsparse)
      gm_par_w <- gm_dw %||% rep(1, gm_m)
      if (gaussian_identity) {
        gm_c <- if (gauss_denoise) mean(gauss_dw) else if (gm_identity) 1 else
          .mcp_mean_curvature(x, rep(1, n), intercept = FALSE, p = p)
        gm_cert <- .ncg_certify(if (gauss_denoise || gm_identity) "denoise" else "gauss",
                                .ncg_par("mcp", Dsparse, seq_len(gm_m), gm_par_w, gamma = gamma, c = gm_c),
                                if (gauss_denoise || gm_identity) NULL else x, y, lambda, res$beta,
                                res$kkt[seq_len(nk)], gm_res_dual, tol,
                                wo = if (gauss_denoise) gauss_dw, rw = gm_dw)
      } else {
        gm_c <- .mcp_mean_curvature(x, weights, intercept = TRUE, p = p)
        gm_cert <- .ncg_certify("glm", .ncg_par("mcp", Dsparse, seq_len(gm_m), gm_par_w, gamma = gamma, c = gm_c),
                                x, y, lambda, res$beta, res$kkt[seq_len(nk)], gm_res_dual, tol,
                                a0 = res$a0[seq_len(nk)], spec = spec, weights = weights, offset = offset,
                                rw = gm_dw)
      }
      beta_engine <- res$beta
      res$beta <- gm_cert$beta; res$kkt <- gm_cert$kkt
      if (!is.null(gm_cert$a0)) res$a0 <- gm_cert$a0
      if (any(gm_cert$refined)) res$converged[gm_cert$refined] <- as.integer(gm_cert$kkt[gm_cert$refined] <= tol)
      res$diagnostics <- .gl_tag_refined(res$diagnostics, gm_cert$refined, "local-gap refinement")
      res$dual <- NULL
      environment()
    }
    gm_rule <- function(e) {
      b <- as.matrix(e$res$beta)
      dev <- if (gaussian_identity) {
        r2 <- if (gauss_denoise || gm_identity) (b - y)^2 else as.matrix(x %*% b - y)^2
        colSums(if (gauss_denoise) gauss_dw * r2 else r2)
      } else {
        eta <- sweep(as.matrix(x %*% b), 2, e$res$a0, "+") + e$offset
        apply(eta, 2, function(et) sum(e$spec$family$dev.resids(y, e$spec$family$linkinv(et), e$weights)))
      }
      .refined_path_stop(length(e$lambda_all), e$beta_engine, b, dev, .path_trusted(e$res$kkt, tol),
        gm_stop[1], gm_stop[2], gm_stop[3], gm_stop[4], gm_nulldev)
    }
    e <- gm_run(gm_stop); st <- gm_rule(e)
    # GLM families: the engine also ends LLA stages at a separated fit
    # (deviance at most (1 - devmax) nulldev), so devmax is part of the solve
    # there and stays on in the second pass; with fdev off as well (the
    # default) the second pass would repeat the first and is skipped.
    gm_off <- c(dfmax, pmax, 0, if (gaussian_identity) 2 else devmax, gm_nulldev)
    if (st$refit && !identical(gm_off, gm_stop)) { e <- gm_run(gm_off); st <- gm_rule(e) }
    for (v in c("res", "lambda", "fam_name", "spec", "weights", "offset", "gm_cert", "gm_c"))
      if (exists(v, envir = e, inherits = FALSE)) assign(v, get(v, envir = e))
    nl_req <- length(e$lambda_all)
    if (st$k < length(lambda)) {
      keep <- seq_len(st$k)
      tr <- .trim_path(res, lambda, st$k); res <- tr$res; lambda <- tr$lambda
      for (field in c("objective", "lla_stages", "lla_rejected", "cold_restarts", "convex_selected", "deviance"))
        if (length(res[[field]]) > st$k) res[[field]] <- res[[field]][keep]
      for (field in c("local_gap", "refined")) gm_cert[[field]] <- gm_cert[[field]][keep]
    }
    if (length(lambda) < nl_req && !gaussian_identity && gm_nulldev > 0 && devmax < 1) {
      dr_last <- 1 - sum(spec$family$dev.resids(y, spec$family$linkinv(as.numeric(x %*% res$beta[, length(lambda)]) +
        res$a0[length(lambda)] + offset), weights)) / gm_nulldev
      if (is.finite(dr_last) && dr_last > devmax)
        warning(sprintf(paste0("generalized MCP: path stopped at lambda %d of %d (lambda = %.4g): ",
          "deviance ratio %.6f exceeds devmax = %g; the fit has likely separated."), length(lambda), nl_req,
          lambda[length(lambda)], dr_last, devmax), call. = FALSE)
    }
    # A supplied lambda sequence turns devmax off, so the path continues past
    # separation, where the bounded penalty leaves no finite minimizer. Points
    # that are not certified and have a deviance ratio above 0.999 are reported.
    if (!gaussian_identity && gm_nulldev > 0 && devmax >= 1) {
      nk <- length(lambda); lg <- gm_cert$local_gap %||% rep(0, nk)
      dr <- 1 - vapply(seq_len(nk), function(j) sum(spec$family$dev.resids(y,
        spec$family$linkinv(as.numeric(x %*% res$beta[, j]) + res$a0[j] + offset), weights)), 0) / gm_nulldev
      sep <- which(!(as.logical(res$converged) & res$kkt <= tol & !(is.nan(lg) | (!is.na(lg) & lg > tol))) & is.finite(dr) & dr > 0.999)
      if (length(sep))
        warning(structure(class = c("sparsenal_separated", "warning", "condition"), list(message = sprintf(paste0(
          "generalized MCP: %d of %d lambda values, the largest %.4g, have a deviance ratio above 0.999 and are not certified; ",
          "the fit is nearly saturated or separated, and a finite solution may not exist there. The path ends before such values when devmax = 0.999 is supplied."),
          length(sep), nk, max(lambda[sep])), call = NULL)))
    }
    bad <- which(!as.logical(res$converged))
    if (length(bad))
      warning(sprintf(
        paste0("generalized MCP: %d of %d lambda value(s) did not reach original-problem ",
               "stationarity (max relative KKT = %.2e; tol = %.2e). Inspect fit$kkt."),
        length(bad), length(lambda), max(res$kkt), tol), call. = FALSE)
    beta <- res$beta
    df <- colSums(abs(beta) > 1e-10)
    return(finish_fit(list(
      beta = beta, a0 = res$a0, lambda = lambda, df = df,
      npasses = res$npasses, kkt = res$kkt, objective = res$objective,
      deviance = res$deviance, lla_stages = res$lla_stages,
      lla_rejected = res$lla_rejected, cold_restarts = res$cold_restarts,
      converged = as.logical(res$converged),
      convex_selected = if (lla_start == "convex") as.logical(res$convex_selected),
      family = fam_name,
      link = if (gaussian_identity) NULL else spec$family$link,
      call = match.call(), penalty = "genmcp", gamma = gamma, d.weights = gm_dw, D = Dsparse,
      local_gap = gm_cert$local_gap, polished = gm_cert$refined
    ), fit_spec, native = res))
  }

  if (penalty == "genlasso") {
    if (is.null(D)) stop("penalty = 'genlasso' requires a D matrix")
    if (ncol(D) != p)
      stop(sprintf("ncol(D) = %d must equal ncol(x) = %d", ncol(D), p))
    if (length(gamma) != 1L || !is.finite(gamma) || gamma < 0)
      stop("gamma must be a finite scalar >= 0")
    # C++ and all path-head operations consume sparse D directly.  Only the
    # deliberately dense R reference engine materializes D below.
    Dsparse <- .as_dgC_matrix(D)
    if (!is.null(full_rows)) .free_check_existence(full_rows, y, capability$family_code)
    # The stopping rules mix D beta, lambda and the coefficients, so a D whose
    # entries are far from 1 (trend filtering with nearly tied positions) is
    # solved in the units D / d_scale, where lambda is multiplied and gamma
    # divided by d_scale; the objective is unchanged. unscale_d() restores the
    # caller's units.
    D_user <- Dsparse; gamma_user <- gamma
    d_scale <- .genlasso_operator_scale(Dsparse)
    if (d_scale != 1) {
      Dsparse@x <- Dsparse@x / d_scale
      gamma <- gamma / d_scale
      if (!is.null(lambda)) lambda <- as.numeric(lambda) * d_scale
    }
    unscale_d <- function(fields) {
      if (d_scale != 1) fields$lambda <- fields$lambda / d_scale
      fields$D <- D_user; fields$gamma <- gamma_user
      fields
    }
    is_gaussian_gl <- gaussian_identity
    # Non-Gaussian denoising (x = NULL) is solved in the intercept-free gauge
    # u = a0 1 + beta, which is exact only when gamma = 0 and D 1 = 0.
    glm_denoise <- gl_identity && !is_gaussian_gl
    if (glm_denoise) {
      if (gamma != 0)
        stop("non-Gaussian penalty = 'genlasso' with x = NULL requires gamma = 0")
      row_sum <- abs(Matrix::rowSums(Dsparse))
      row_mag <- Matrix::rowSums(abs(Dsparse))
      if (any(row_sum > 1e-12 * pmax(row_mag, 1)))
        stop("non-Gaussian penalty = 'genlasso' with x = NULL requires every row of D to sum to zero")
    }
    if ((gl_identity || gl_xsparse) && isTRUE(sieve))
      stop("penalty = 'genlasso' denoising / sparse-x does not support adaptive sieving (sieve = TRUE)")
    if (!is_gaussian_gl) {
      spec <- glm_family_spec(family)
      if (spec$fallback)
        .native_family_error(spec$family$family, spec$family$link)
      dots <- list(...)
      weights <- if (!is.null(dots$weights)) as.double(dots$weights) else rep(1.0, n)
      offset  <- if (!is.null(dots$offset))  as.double(dots$offset)  else rep(0.0, n)
      if (anyNA(x) || anyNA(y)) stop("x and y must not contain missing values")
      if (engine != "cpp")
        stop("penalty = 'genlasso' with a non-gaussian family requires engine = 'cpp'")
      head_dual <- NULL; head_fit <- NULL
      if (is.null(lambda)) {
        lmax <- glm_lambda_max_genlasso(x, y, Dsparse, spec, weights, offset, gamma,
                                        keep_dual = TRUE)
        head_dual <- attr(lmax, "head_dual"); head_fit <- attr(lmax, "head_fit")
        lmax <- as.numeric(lmax)
        lmr  <- if (is.null(lambda_min_ratio)) (if (n < p) 1e-2 else 1e-4)
                else lambda_min_ratio
        lambda <- make_lambda_path_genlasso(lmax, nlambda, lmr)
      } else {
        lambda <- sort(as.numeric(lambda), decreasing = TRUE)
      }
      # At a domain endpoint the change of basis can amplify the
      # score residual when converting back to the original contrasts.
      # Leave accuracy in reserve for the independent check there.
      gl_tol <- if (!is.null(recovery) && capability$bounded) tol / 100 else tol
      # Adaptive Sieving for the GLM generalized-lasso path (gamma == 0 only;
      # gamma > 0 always uses the oracle). AS reproduces the oracle path exactly
      # (terminates on full GLM dual-feasibility). "auto" uses the same rule as
      # the Gaussian genlasso path (.genlasso_auto_sieve), except on graphs for
      # the logit link and the Poisson and Gamma log links, where the
      # active-set solver of the full path is faster (glm_face_newton.h).
      use_as <- if (glm_denoise) FALSE
                else if (sieve_auto) (gamma == 0 && .genlasso_auto_sieve(D, nrow(x), length(lambda)) &&
                  !(is.null(warm_beta) && spec$code %in% c(3L, 7L, 10L) && !is.null(.graph_incidence(Dsparse))))
                else (isTRUE(sieve) && gamma == 0)
      # D with independent rows and many nonzeros: the lasso in D beta, checked
      # below in the original variables like the engine's fits.
      res <- if (!glm_denoise && !gl_glm_xsparse && sieve_auto && gamma == 0 && is.null(warm_beta) &&
                 !length(control)) .genlasso_glm_lasso_path(x, y, Dsparse, lambda, spec, family, weights, offset, gl_tol)
      if (!is.null(res)) {
        head_dual <- NULL
      } else if (glm_denoise) {
        res <- .solver_call(glm_genlasso_denoise_path_cpp, control, y, weights, offset,
                             spec$code, spec$theta, spec$var_power, Dsparse, lambda,
                             sigma0 = 1, tol = gl_tol, max_irls = 200L,
                             max_outer = 200L, max_inner = 100L,
                             entry_point = "glm_genlasso_denoise_path_cpp")
      } else if (use_as) {
        # genlasso uses the RAW coefficient space (no standardization), so
        # warm_beta is already in the engine's beta space.
        wb <- if (!is.null(warm_beta)) as.matrix(warm_beta) else NULL
        path_fun <- if (gl_glm_xsparse) sparse_glm_genlasso_sieve_path_cpp else glm_genlasso_sieve_path_cpp
        res <- .solver_call(path_fun, control, x, y, weights, offset, spec$code,
                             spec$theta, spec$var_power, Dsparse, lambda, gamma,
                             sigma0 = 1, tol = gl_tol, max_irls = 200L,
                             max_outer = 200L, max_inner = 100L, warm_beta = wb,
                             entry_point = if (gl_glm_xsparse) "sparse_glm_genlasso_sieve_path_cpp" else "glm_genlasso_sieve_path_cpp")
      } else {
        # Head seed: the first lambda is the computed path head, whose solution
        # is the null(D) fit of the lambda_max computation, with the dual
        # behind lambda_max (the engine's sign is its negative). On the wide
        # y-form route the engine certifies it on the original problem before
        # any solve, and starts from it otherwise; other routes ignore it.
        # SPARSENAL_NO_GLM_HEAD_SEED=1 switches it off.
        if (identical(Sys.getenv("SPARSENAL_NO_GLM_HEAD_SEED"), "1")) head_fit <- NULL
        path_fun <- if (gl_glm_xsparse) sparse_glm_genlasso_path_cpp else glm_genlasso_path_cpp
        res <- .solver_call(path_fun, control, x, y, weights, offset, spec$code, spec$theta,
                             spec$var_power, Dsparse, lambda, gamma,
                             sigma0 = 1, tol = gl_tol, max_irls = 200L,
                             max_outer = 200L, max_inner = 100L,
                             head_beta = head_fit$beta, head_a0 = head_fit$a0 %||% 0,
                             head_z = if (!is.null(head_fit) && !is.null(head_dual)) -as.numeric(head_dual),
                             entry_point = if (gl_glm_xsparse) "sparse_glm_genlasso_path_cpp" else "glm_genlasso_path_cpp")
      }
      # x = NULL takes the polish's identity mode (a0 held fixed, canonical gauge).
      # Only the points whose own dual does not already give a gap at rounding
      # level are polished (.genlasso_glm_gap).
      hints <- .genlasso_polish_hints(length(lambda), NULL, head_dual)
      polish <- function(idx) .genlasso_polish(res$beta[, idx, drop = FALSE], res$a0[idx], res$kkt[idx],
        lambda[idx], x = x, y = y, D = Dsparse, gamma = gamma, tol = gl_tol, code = spec$code,
        theta = spec$theta, var_power = spec$var_power, weights = weights, offset = offset,
        hints = if (!is.null(hints)) hints[idx])
      # Duality gap (R/genlasso-gap.R); NULL for links whose loss is not
      # convex in eta, NA for the closed-domain links.
      # Points whose KKT residual passed but whose gap did not are re-solved
      # by the engine at tol / 100, then tol / 1000 (warm).
      res$beta <- as.matrix(res$beta)
      gg <- .genlasso_glm_gap(x, y, Dsparse, gamma, lambda, res$beta, res$a0, res$dual_z2, spec,
        weights, offset, denoise = glm_denoise, tol = gl_tol, kkt = res$kkt, polish = polish)
      gl_z2 <- gg$start$z2
      res$dual_z2 <- NULL
      # The faces are read from the polished points and their duals, before
      # the gap refinement (gg) re-solves the points whose gap failed; on the
      # designs checked the hold was the same as from the returned points.
      # The first-face hold of fdev, as for the Gaussian generalized lasso
      # (.genlasso_first_face): faces from the duals z2 of the rows of D and,
      # when gamma > 0, the signs of the coefficients (z1 is not returned; a
      # nonzero coefficient has its dual at the bound). A point without a dual
      # does not advance the faces.
      gl_face <- vapply(seq_along(lambda), function(j) {
        z <- gl_z2[, j]
        if (any(!is.finite(z))) return(NA_character_)
        f2 <- .genlasso_face_signature(z, 0L, 0, lambda[j])
        if (gamma > 0) { b <- gg$start$beta[, j]; nz <- which(b != 0)
          f2 <- paste(paste(nz * sign(b[nz]), collapse = ","), f2, sep = "|") }
        f2 }, "")
      gl_trust <- .path_trusted(gg$kkt, tol) & !is.na(gl_face)
      gl_stop <- c(stop_convex, list(fdev_hold = .genlasso_first_face(gl_face, gl_trust)))
      pol <- list(beta = gg$beta, a0 = gg$a0, kkt = gg$kkt, polished = gg$polished | gg$refined)
      res$diagnostics <- .gl_tag_refined(res$diagnostics, gg$refined)
      df <- colSums(abs(pol$beta) > 1e-10)
      fam_name <- spec$family$family
      return(finish_fit(unscale_d(list(beta = pol$beta, a0 = pol$a0, lambda = lambda, df = df,
                            npasses = res$iter, kkt = pol$kkt, family = fam_name,
                            link = spec$family$link,
                            call = match.call(), penalty = "genlasso", gamma = gamma,
                            D = Dsparse, polished = pol$polished, gap = gg$gap)), fit_spec, native = res, stop_rule = gl_stop))
    }
    head_dual <- NULL
    if (is.null(lambda)) {
      # Genlasso oracle convention: solve the RAW problem (no standardization /
      # no 1/n). Denoising scores on y directly, sparse design passes sparse X,
      # and dense design passes x.
      lmax_A <- if (gl_identity) NULL else if (gl_xsparse) x_sp else x
      lmax <- lambda_max_genlasso(lmax_A, y, Dsparse, gamma,
                                  weights = if (gauss_denoise) gauss_dw, keep_dual = TRUE)
      head_dual <- attr(lmax, "head_dual"); lmax <- as.numeric(lmax)
      lmr  <- if (is.null(lambda_min_ratio)) (if (n < p) 1e-2 else 1e-4)
              else lambda_min_ratio
      lambda <- make_lambda_path_genlasso(lmax, nlambda, lmr)
    } else {
      lambda <- sort(as.numeric(lambda), decreasing = TRUE)
    }
    nl <- length(lambda)
    # glmnet-parity path truncation baseline. The genlasso oracle solves the
    # RAW (uncentered/unscaled) problem (see above), so its Gaussian-RSS
    # deviance is already on the SAME raw scale as .compute_nulldev(y,
    # "gaussian")'s sum((y - ybar)^2) -- no extra n multiplier is needed here
    # (unlike the lasso path, whose A/b are pre-scaled by 1/sqrt(n), where the
    # n multiplier exists only to cancel that prescaling back to this same
    # original-scale RSS).
    nulldev <- .compute_nulldev(y, family)
    if (engine == "cpp") {
      # NOTE (SF3): unlike the group-fusion z-form (whose group-ball active-set is
      # inexact / false-clean on rank-deficient cyclic-graph D, hence its honest
      # warning), the genlasso z-form uses the BOX (ell1) active-set, which has
      # FINITE identification on cyclic D: validated against CVXR (objective gap
      # ~1e-7, the reported kkt is honest). No rank-deficient-D warning is needed.
      # Adaptive Sieving (gamma == 0 only; gamma > 0 always uses the oracle).
      # "auto" follows .genlasso_auto_sieve, except on graphs, where the
      # active-set solver of the full path is faster (4 to 10 times on wide
      # chains, December 2026). AS does not support the denoising / sparse-X
      # modes (SF3), so force the full z-form there.
      auto_as <- sieve_auto && !(gl_identity || gl_xsparse) && gamma == 0 &&
        .genlasso_auto_sieve(D, nrow(x), length(lambda)) && is.null(.graph_incidence(Dsparse))
      lasso_form <- if (!(gl_identity || gl_xsparse) && sieve_auto && gamma == 0 && is.null(warm_beta))
        .genlasso_lasso_form(x, y, Dsparse)
      if (!is.null(lasso_form)) auto_as <- FALSE
      # One pass: engine (its own stop rules at fdev, devmax), polish and gap
      # refinement. A second pass with the deviance rules off is made only
      # when the returned points refute the engine's stop (below).
      gl_run <- function(fdev, devmax, prev = NULL) {
        use_as <- if (gl_identity || gl_xsparse) FALSE
                  else if (sieve_auto) auto_as
                  else (isTRUE(sieve) && gamma == 0)
        if (use_as) {
          # genlasso = RAW coefficient space; warm_beta is already engine-space.
          wb <- if (!is.null(warm_beta)) as.matrix(warm_beta) else NULL
          res <- .solver_call(ssnal_genlasso_sieve_path_cpp, control, x, y, Dsparse, lambda, gamma,
                                               sigma0 = 1, tol = tol,
                                               max_outer = 200L, max_inner = 100L,
                                               warm_beta = wb,
                                               dfmax = dfmax, pmax = pmax,
                                               fdev = fdev, devmax = devmax,
                                               nulldev = nulldev)
          # PathStop is now threaded natively into the AS driver's own
          # per-lambda loop (as_genlasso_solve_path, at the end of the OUTER
          # per-lambda body -- see that function), so the engine's own nfit is
          # the single source of truth. NOT stacked with the R-side
          # .path_stop_nfit replica (that stayed correct only while AS returned
          # an untruncated path to reproduce the decision against post hoc;
          # doing so now would just re-derive the same cut the engine already
          # made). .trim_path additionally slices the FULL `lambda` R already
          # holds (the C++ side never owns it) down to match.
          trimmed <- .trim_path(res, lambda, res$nfit)
        } else if (!is.null(lasso_form)) {
          # D with independent rows and many nonzeros: the lasso in D beta
          # (.genlasso_lasso_path). Certified below in the original variables.
          res <- .genlasso_lasso_path(lasso_form, x, y, Dsparse, lambda, tol,
                                      solver_code(solver), control, dfmax, pmax, fdev, devmax, nulldev)
          trimmed <- .trim_path(res, lambda, res$nfit)
        } else {
          # Design dispatch into the engine: denoising (A = I) passes a 1x1 dummy A +
          # is_identity = TRUE (engine never touches A); sparse x passes the sparse X
          # + a dummy A; dense x passes the dense matrix on the unchanged path.
          A_arg  <- if (gl_identity || gl_xsparse) matrix(0, 1, 1) else x
          Xs_arg <- if (gl_xsparse) x_sp else NULL
          # A chain D (the 1-D fused lasso signal approximator, any edge
          # weights, any observation weights; gamma > 0 with equal weights) is
          # solved exactly in O(p) per lambda (inst/include/fused1d_exact.h);
          # its points are certified below (polish only where a check fails).
          # SSNAL_FUSED1D_EXACT=0 is the off switch. Second differences (linear
          # trend filtering, gamma = 0) are solved in the same call by a working
          # set of knots (inst/include/trend_exact.h), as are third and fourth
          # differences (inst/include/trend_order_exact.h), at any spacing, and
          # differences on any other graph by minimum cuts
          # (inst/include/graph_exact.h). Any other D returns recognized =
          # FALSE and takes the engine.
          res <- if (gl_identity && (.fused1d_exact_on() || .trend_exact_on() || .graph_exact_on()))
            .solver_call(fused1d_path_cpp, control, y, Dsparse, lambda, gamma, tol = tol,
                         dfmax = dfmax, pmax = pmax, fdev = fdev, devmax = devmax,
                         nulldev = nulldev, obs_weights = if (gauss_denoise) gauss_dw,
                         return_dual = TRUE, dual_if_missed = TRUE,
                         chain = .fused1d_exact_on(), trend = .trend_exact_on(),
                         graph = .graph_exact_on())
          if (!isTRUE(res$recognized)) {
          # Weighted denoising takes the identity mode with H0 = diag(wn + 1/sigma).
          res <- .solver_call(ssnal_genlasso_path_cpp, control, A_arg, y, Dsparse, lambda, gamma,
                                         sigma0 = 1, tol = tol,
                                         max_outer = 200L, max_inner = 100L,
                                         obs_weights = if (gauss_denoise) gauss_dw,
                                         is_identity = gl_identity,
                                         Xsparse = Xs_arg,
                                         dfmax = dfmax, pmax = pmax,
                                         fdev = fdev, devmax = devmax,
                                         nulldev = nulldev, return_dual = TRUE)
          }
          res$recognized <- NULL
          # The engine may already have truncated internally (res$nfit < nl);
          # .trim_path additionally slices the FULL `lambda` R already holds
          # (the C++ side never owns it) down to match.
          trimmed <- .trim_path(res, lambda, res$nfit)
        }
        beta    <- trimmed$res$beta
        npasses <- trimmed$res$npasses
        kkt_vec <- trimmed$res$kkt
        lambda  <- trimmed$lambda
        nl      <- length(lambda)
        beta_engine <- beta; kkt_engine <- kkt_vec
        # Second pass: the engine repeats the first pass's iterates (the same
        # warm-started sequence), so the refined points of that common prefix
        # are taken from the first pass and only the new points are refined.
        m0 <- 0L
        if (!is.null(prev)) {
          mm <- min(nl, ncol(prev$beta_engine))
          same <- vapply(seq_len(mm), function(j) identical(beta[, j], prev$beta_engine[, j]) &&
                           identical(kkt_vec[j], prev$kkt_engine[j]), TRUE)
          m0 <- if (all(same)) mm else which(!same)[1L] - 1L
        }
        idx <- if (m0 < nl) seq.int(m0 + 1L, nl) else integer(0)
        polished <- logical(nl); gap_vec <- rep(NA_real_, nl); refined <- logical(nl)
        refinement <- "duality-gap refinement"
        if (m0 > 0L) {
          pk <- seq_len(m0)
          beta[, pk] <- prev$beta[, pk]; kkt_vec[pk] <- prev$kkt[pk]; gap_vec[pk] <- prev$gap[pk]
          polished[pk] <- prev$polished[pk]
          if (!is.null(trimmed$res$diagnostics) && !is.null(prev$trimmed$res$diagnostics))
            trimmed$res$diagnostics[pk, ] <- prev$trimmed$res$diagnostics[pk, ]
        }
        # The exact 1-D route returns each point's duality gap from its own
        # exact dual (fused1d_audit, inst/include/fused1d_exact.h, the
        # bound of R/genlasso-gap.R for a diagonal design). A point passing
        # both the KKT certificate and that gap at tol is certified as it is
        # and skips the polish (counted as fused1d_polish_skipped in the
        # diagnostics); any other point takes the polish and the full gap
        # certificate below.
        rss <- rep(NA_real_, nl)
        if (length(idx) && length(trimmed$res$gap) == nl) {
          g0 <- trimmed$res$gap[idx]
          ok <- is.finite(kkt_vec[idx]) & kkt_vec[idx] <= tol & g0 <= tol
          gap_vec[idx[ok]] <- g0[ok]; rss[idx[ok]] <- trimmed$res$deviance[idx[ok]]
          if (!is.null(trimmed$res$diagnostics$fused1d_polish_skipped))
            trimmed$res$diagnostics$fused1d_polish_skipped[idx[ok]] <- 1
          idx <- idx[!ok]
        }
        trimmed$res$gap <- NULL
        # Points whose own dual already gives a gap at rounding level skip the
        # polish as well (.genlasso_gap_screen); the rest take the polish and
        # the full gap certificate.
        gap_st <- NULL
        if (m0 > 0L) rss[pk] <- prev$rss[pk]
        if (length(idx)) {
          gap_st <- .genlasso_gap_setup(if (gl_identity) NULL else if (gl_xsparse) x_sp else x, y, Dsparse,
                                        gamma, if (gauss_denoise) gauss_dw)
          level <- .genlasso_screen_level(tol)
          scr <- if (!is.null(level)) .genlasso_gap_screen(gap_st, lambda[idx], beta[, idx, drop = FALSE], kkt_vec[idx],
            if (is.matrix(trimmed$res$dual_z2)) trimmed$res$dual_z2[, idx, drop = FALSE], tol)
          if (!is.null(scr)) {
            ok <- scr$gap <= level[["gap"]] & kkt_vec[idx] <= level[["kkt"]]
            gap_vec[idx[ok]] <- scr$gap[ok]; rss[idx[ok]] <- scr$rss[ok]
            idx <- idx[!ok]
          }
        }
        if (length(idx)) {
          hints <- .genlasso_polish_hints(nl, trimmed$res$dual_uncertified, head_dual)
          pol <- .genlasso_polish(beta[, idx, drop = FALSE], rep(0, length(idx)), kkt_vec[idx], lambda[idx],
            x = if (gl_identity) NULL else if (gl_xsparse) x_sp else x, y = y, D = Dsparse,
            gamma = gamma, tol = tol, weights = if (gauss_denoise) gauss_dw,
            hints = if (!is.null(hints)) hints[idx])
          z2_idx <- if (is.matrix(trimmed$res$dual_z2)) trimmed$res$dual_z2[, idx, drop = FALSE]
          gap_z2 <- .genlasso_gap_hints(z2_idx, pol, nrow(Dsparse))
          # Duality gap (R/genlasso-gap.R): reported, required for certification,
          # and driving the dual refinement of points whose KKT residual passed
          # but whose gap did not.
          gc <- .genlasso_gap_certify(if (gl_identity) NULL else if (gl_xsparse) x_sp else x, y, Dsparse,
            gamma, lambda[idx], pol$beta, pol$kkt, gap_z2, tol, weights = if (gauss_denoise) gauss_dw, st = gap_st)
          beta[, idx] <- gc$beta; kkt_vec[idx] <- gc$kkt; gap_vec[idx] <- gc$gap
          polished[idx] <- pol$polished | gc$refined; refined[idx] <- gc$refined
          if (isTRUE(gc$interpolated)) refinement <- "null-space interpolation"
        }
        trimmed$res$dual_uncertified <- NULL; trimmed$res$dual_last <- NULL; trimmed$res$dual_z2 <- NULL
        trimmed$res$diagnostics <- .gl_tag_refined(trimmed$res$diagnostics, refined, refinement)
        face <- trimmed$res$face; trimmed$res$face <- NULL
        list(trimmed = trimmed, lambda = lambda, beta_engine = beta_engine, kkt_engine = kkt_engine,
             beta = beta, kkt = kkt_vec, gap = gap_vec, polished = polished, npasses = npasses, face = face,
             rss = .fill_rss(rss, beta))
      }
      # Residual sums of squares not already formed by the gap screen.
      .fill_rss <- function(rss, beta) {
        miss <- which(is.na(rss))
        if (length(miss)) rss[miss] <- gl_dev(beta[, miss, drop = FALSE])
        rss
      }
      nl_full <- length(lambda); lambda_full <- lambda
      gl_dev <- function(b) if (gl_identity) {
          r2 <- (b - y)^2; colSums(if (gauss_denoise) gauss_dw * r2 else r2)
        } else colSums(as.matrix(((if (gl_xsparse) x_sp else x) %*% b) - y)^2)
      gl_rule <- function(r) {
        tr <- .path_trusted(r$kkt, tol)
        .refined_path_stop(nl_full, r$beta_engine, r$beta, r$rss, tr, dfmax, pmax,
          fdev, devmax, nulldev, fdev_hold = if (length(r$face) == ncol(r$beta)) .genlasso_first_face(r$face, tr))
      }
      run <- gl_run(fdev, devmax); st <- gl_rule(run)
      if (st$refit) { run <- gl_run(0, 2, prev = run); st <- gl_rule(run) }
      keep <- seq_len(st$k)
      trimmed <- run$trimmed; trimmed <- .trim_path(trimmed$res, run$lambda, st$k)
      lambda <- trimmed$lambda; nl <- length(lambda)
      beta <- run$beta[, keep, drop = FALSE]; kkt_vec <- run$kkt[keep]; gap_vec <- run$gap[keep]
      polished <- run$polished[keep]; npasses <- run$npasses[keep]
      trimmed$res$deviance <- run$rss[keep]; trimmed$res$metric_contract <- "gaussian-rss"
    } else {
      reference_native <- list(diagnostics=data.frame(point=seq_len(nl),
        algorithms=rep("R-genlasso-reference",nl),ssnal_outer=numeric(nl),newton_inner=numeric(nl)))
      beta <- matrix(0, p, nl)
      npasses <- integer(nl)
      kkt_vec <- numeric(nl)
      face <- character(nl)
      ref_z2 <- matrix(NaN, nrow(Dsparse), nl)
      # The R engine is intentionally a small dense correctness reference.  Keep
      # this conversion local to that opt-in route so production C++ paths never
      # materialize a dense structured operator.
      Dref <- as.matrix(Dsparse)
      for (j in seq_len(nl)) {
        sol <- .solver_call(.ssnal_genlasso_ref,control,x,y,Dref,lam1=gamma*lambda[j],lam2=lambda[j])
        attr(reference_native,"solver_controls") <- attr(sol,"solver_controls")
        attr(reference_native,"entry_point") <- "R-genlasso-reference"
        reference_native$diagnostics$ssnal_outer[j] <- sol$outer
        reference_native$diagnostics$newton_inner[j] <- sol$inner
        sol$kkt <- .genlasso_reference_certificate(x,y,Dref,sol$beta,sol$z,gamma*lambda[j],lambda[j])
        ref_z2[, j] <- sol$z[p + seq_len(nrow(Dref))]
        beta[, j]  <- sol$beta
        npasses[j] <- sol$outer
        kkt_vec[j] <- sol$kkt
        face[j] <- .genlasso_face_signature(sol$z, p, gamma * lambda[j], lambda[j])
      }
      # The R engine is a reference implementation whose whole purpose is to
      # agree with the C++ one (test-genlasso-cpp.R's cpp-vs-r parity check),
      # so under the SAME default dfmax/pmax/fdev/devmax controls it has to
      # return a path of the same LENGTH. It solves every lambda, so the gap
      # refinement runs on the whole path and the stop rules are then read on
      # the returned points (.refined_path_stop, as the C++ route). Raw-scale
      # RSS (no "n *"), matching the cpp dense-mode dev formula.
      beta_engine <- beta
      gc <- .genlasso_gap_certify(x, y, Dsparse, gamma, lambda, beta, kkt_vec, ref_z2, tol)
      beta <- gc$beta; kkt_vec <- gc$kkt; gap_vec <- gc$gap; polished <- gc$refined
      tr <- .path_trusted(kkt_vec, tol)
      st <- .refined_path_stop(nl, beta_engine, beta, colSums((x %*% beta - y)^2), tr, dfmax, pmax,
                               fdev, devmax, nulldev, fdev_hold = .genlasso_first_face(face, tr))
      keep <- seq_len(st$k)
      beta <- beta[, keep, drop = FALSE]; npasses <- npasses[keep]; kkt_vec <- kkt_vec[keep]
      gap_vec <- gap_vec[keep]; polished <- polished[keep]; lambda <- lambda[keep]
      gc$refined <- gc$refined[keep]; nl <- st$k
      reference_native$diagnostics <- .gl_tag_refined(reference_native$diagnostics[seq_len(nl), , drop = FALSE],
        gc$refined, if (isTRUE(gc$interpolated)) "null-space interpolation" else "duality-gap refinement")
    }
    df <- colSums(abs(beta) > 1e-10)
    return(finish_fit(unscale_d(list(beta = beta, a0 = rep(0, nl), lambda = lambda, df = df,
                          npasses = npasses, kkt = kkt_vec, family = fam_nm,
                          call = match.call(),
                          penalty = "genlasso", gamma = gamma, D = Dsparse,
                          polished = polished, gap = gap_vec)),
                     fit_spec, native = if (engine=="cpp") trimmed$res else reference_native))
  }

  # --- Non-Gaussian GLM branch ---
  is_gaussian <- gaussian_identity
  if (!is_gaussian) {
    if (!(penalty %in% c("lasso", "mcp", "ssl", "twin.a", "twin.b")))
      stop("non-Gaussian families currently support penalty = 'lasso', 'mcp', 'ssl', or 'twin.*' only")
    spec <- glm_family_spec(family)
    weights <- list(...)$weights; if (is.null(weights)) weights <- rep(1.0, n)
    offset  <- list(...)$offset;  if (is.null(offset))  offset  <- rep(0.0, n)
    # Normalize prior weights to sum to n (matching glmnet's internal convention).
    # glmnet rescales weights so sum(weights) == nobs before any computation;
    # without this, lambda_max and the IRLS loss are on a different scale,
    # causing systematic coefficient discrepancies proportional to mean(weights).
    weights <- weights * (n / sum(weights))
    fam_name <- spec$family$family

    if (is.null(lambda_min_ratio)) lambda_min_ratio <- if (n < p) 1e-2 else 1e-4
    if (is.null(sigma_max)) sigma_max <- if (p > n) 1e3 else 1e6

    s <- if (coordinate_xsparse) .sparse_standardize_inputs(x, y, standardize, weights) else
      standardize_inputs(if (is.null(fold_rows)) x else fold_rows, y, standardize, weights)
    A <- if (coordinate_xsparse) x else s$Xs      # sparse native products apply s implicitly

    # penalty.factor (lasso only, guarded at entry -- see the early check near
    # the top of this function). Renormalized so finite entries sum to their
    # count (glmnet convention, same helper as the Gaussian branch); NULL when
    # the user didn't supply one, in which case every downstream use below is a
    # no-op / falls back to the pre-existing scalar behavior.
    pfr <- .resolve_penalty_factor(penalty.factor, p)

    # lambda_max: the convex lasso/MCP head is the closed form max|head gradient|
    # (divided coordinate-wise by `pfr` when a penalty.factor is in play); the
    # TWIN prox is non-convex with no such closed form, so bracket it
    # numerically via .twin_lambda_max on the GLM null-model head gradient (the
    # (1/n)-scaled score at the intercept-only fit), the GLM analogue of the
    # Gaussian .twin_lambda_max(crossprod(A, b), ...).
    # SSL follows its lambda0 ladder and needs no ordinary lambda head.
    if (is.null(lambda) && penalty != "ssl") {
      # lambda_max is needed only to BUILD a default path. When the caller
      # supplies `lambda` -- which every cv.sparsenal fold does -- computing it
      # is pure waste: here that is an intercept-only IRLS (up to 50 .Call
      # round trips) plus an O(np) crossprod, per fold.
      lmax <- if (is_twin) {
        # The head is the largest lambda at which the zero model is
        # coordinate-wise optimal on the TRUE loss (see src/utilities.cpp);
        # a quadratic model at the null fit can understate the gain from a jump.
        # With unpenalized coordinates (pf_j = 0) the head contains their GLM
        # fit; coordinate j leaves zero at lambda pf_j = thr_j.
        eta0 <- if (is.null(pfr) || !any(pfr == 0))
          .glm_null_intercept(y, spec, weights, offset) + offset else
          .glm_head_eta(A, y, spec, weights, offset, pfr == 0,
                        if (coordinate_xsparse) s$center, if (coordinate_xsparse) s$scale)
        # With a loss convex in the linear predictor the largest threshold is
        # found without computing the others.
        ptw <- if (is.null(pfr)) numeric(0) else as.double(pfr)
        top <- if (!(spec$code %in% c(3L, 7L, 10L, 17L, 20L))) -1
          else if (coordinate_xsparse)
            twin_glm_zero_head_sparse_cpp(methods::as(A, "CsparseMatrix"), s$center, s$scale,
              eta0, as.double(y), as.double(weights), spec$code, spec$theta, spec$var_power,
              twin_variant, tau, ptw)
          else twin_glm_zero_head_dense_cpp(A, eta0, as.double(y), as.double(weights),
              spec$code, spec$theta, spec$var_power, twin_variant, tau, ptw)
        if (top < 0) {
          thr <- if (coordinate_xsparse)
            twin_glm_zero_thresholds_sparse_cpp(methods::as(A, "CsparseMatrix"), s$center, s$scale,
              eta0, as.double(y), as.double(weights), spec$code, spec$theta, spec$var_power,
              twin_variant, tau)
          else twin_glm_zero_thresholds_dense_cpp(A, eta0, as.double(y), as.double(weights),
              spec$code, spec$theta, spec$var_power, twin_variant, tau)
          if (!is.null(pfr)) thr <- thr[pfr > 0] / pfr[pfr > 0]
          top <- max(thr)
        }
        top * (1 + 1e-8)
      }
      else if (coordinate_xsparse)
        .sparse_glm_lambda_max(A, y, spec, weights, offset, s, pfr)
      else
        glm_lambda_max(A, y, spec, weights, offset, pfr)
      if (ridge > 0) lmax <- lmax / (1 - ridge)
      lambda <- make_lambda_path(lmax, lambda_min_ratio, nlambda)
    } else {
      lambda <- sort(as.numeric(lambda), decreasing = TRUE)
    }
    nl <- length(lambda)

    if (spec$fallback)
      .native_family_error(spec$family$family, spec$family$link)

    if (ridge > 0) {
      nulldev <- .compute_nulldev(y, family, weights, offset)
      path <- .ridge_glm_path(A, s, y, spec, weights, offset, lambda, ridge, if (penalty == "mcp") gamma else 0, pfr, tol,
                              c(dfmax, pmax, if (penalty == "mcp") fdev_supplied else fdev, devmax, nulldev),
                              .path_start(warm_beta, nl, s))
      lambda <- lambda[seq_len(path$nfit)]
      beta <- path$beta / s$scale
      fields <- list(beta = beta, a0 = path$a0 - as.numeric(crossprod(s$center, beta)), lambda = lambda,
                     df = colSums(path$beta != 0), npasses = path$npasses, deviance = path$dev, kkt = path$kkt,
                     family = fam_name, link = spec$family$link, penalty = penalty, ridge = ridge)
      fields[[if (penalty == "mcp") "local_gap" else "gap"]] <- path$gap
      if (penalty == "mcp") fields <- c(fields, list(gamma = gamma_requested, gamma_effective = gamma))
      return(finish_fit(c(fields, list(penalty.factor = pfr, nulldev = nulldev, call = match.call())), fit_spec, s,
                        native = path))
    }

    # GLM-lasso outer-method default: "direct" (Task I-T1). An A/B across
    # binomial+poisson x {n>p, wide, big, ill-AR(0.9), near-separable logit,
    # large-mu poisson} found "direct" KKT-clean + converging in EVERY regime,
    # agreeing with "irls" to <=1e-3 (usually <=1e-6) coefficient-wise with equal
    # deviance, matching glmnet identically, and 1.4x-34x faster (~4x on big).
    # No regime favored "irls" on robustness once the lambda_max intercept-only
    # fit was corrected in glm_solve.h (direct previously left a0 = 0 there), so
    # "direct" is the default. Its INNER weighted-lasso solve is then auto-routed
    # to the CD engine for the regimes where CD wins (see the GLM-A3 block just
    # below); "irls" stays user-selectable as the reference oracle. NOTE: the
    # glm_method codes the C++ engine reads are ("irls","direct","cd") = 0/1/2;
    # only the match.arg default (the first level of the arg) sets the user default.
    glm_method_user_set <- !missing(glm_method)  # capture before match.arg collapses it
    glm_method <- match.arg(glm_method)
    # codes the C++ engine reads: 0 = irls, 1 = direct (SSNAL inner),
    # 2 = cd (glmnet-style weighted coordinate-descent inner solve; same
    # certified KKT, faster on most GLM-lasso regimes).
    glm_method_code <- match(glm_method, c("irls", "direct", "cd")) - 1L

    # --- Auto-routing the DEFAULT (Task GLM-A3) -----------------------------
    # When the user keeps the default glm_method = "direct" we silently route the
    # per-outer-step inner solve to the weighted-CD engine (code 2) in the regimes
    # where CD is an unconditional equal-or-better win, and keep the SSNAL inner
    # (code 1) elsewhere. A matched-precision A/B at the default tol (1e-6) over
    # binomial + poisson x {n>p 1000x100, wide 200x800, big 2000x500}, plus a
    # multi-seed stress at poisson big/tall (2000x500, 3000x300), found CD
    # objective-identical to SSNAL-direct per lambda (<=2e-8) and KKT-clean in
    # every config, with cd/direct time ratios of 0.39-0.92 -- i.e. CD never
    # regressed and won on every measured regime, the narrowest margin being
    # poisson-big at ~0.92 (still 8% faster). The CANONICAL links binomial/logit
    # (code 3) and poisson/log (code 7) are routed UNCONDITIONALLY across all
    # (n, p) shapes: their working weights are well-conditioned, so CD converges
    # in few sweeps and stays flat (cd/direct ~1.0) even at square shapes
    # (measured 1.02 at 300x150, 1.00 at 400x400).
    #
    # GLM-A3b (extension): the NON-CANONICAL but CD-correct links binomial/probit
    # (4), binomial/cloglog (5), Gamma/log (10), Gamma/inverse (11) were verified
    # objective-identical to SSNAL-direct (objgap <=7e-7), KKT-clean, and matching
    # the irls oracle (<=1e-6) on both n>p and wide configs. But their timing is
    # SHAPE-DEPENDENT: CD wins big when n >> p (small active set => the cheap
    # O(active) CD sweeps beat the per-step Cholesky SSNAL pays), and REGRESSES
    # badly otherwise (the working weights shift each outer step, so CD needs
    # ~30x more sweeps -- 167/outer vs 5/outer measured -- and the O(np)
    # reweighting rebuild is paid every step). A ratio sweep at fixed p=150 over
    # {cloglog, Gamma/inverse} measured cd/direct = 1.87 / 0.92 at n/p=2, then
    # 0.48 / 0.56 at n/p=3 and 0.23-0.48 at n/p>=4 -- a crisp crossover near
    # n/p~=2.5. These links are therefore routed to CD only when n >= 4*p (a
    # conservative margin clear of the n/p in [2,3] transition where cloglog
    # flips from 1.9x slower to 0.5x faster); at n < 4*p they stay on the SSNAL
    # inner solve, which never regresses. The remaining native non-Gaussian links
    # (binomial/log 6, poisson/identity 8, poisson/sqrt 9, Gamma/identity 12) sit
    # on a degenerate variance = 0 boundary at a0 = 0; the null-intercept a0_init
    # seed (passed to the C++ path below) lifts them off it. With that seed
    # binomial/log and Gamma/identity now fit KKT-clean across the path, and
    # poisson/identity & /sqrt fit a correct head (lambda_max) intercept but can
    # leave mid-path inner-KKT residue under the SSNAL/CD inner solves (the irls
    # oracle is clean for poisson/sqrt, NaN for poisson/identity) -- a remaining
    # bounded-link inner-solver limitation, not a routing one -- so these four
    # stay on the non-CD inner solve. Explicit glm_method = "cd" or "irls" is
    # honored verbatim and never overridden.
    if (identical(glm_method, "direct")) {
      cd_canon <- spec$code %in% c(3L, 7L)               # logit, poisson/log: any shape
      cd_tall  <- spec$code %in% c(4L, 5L, 10L, 11L) &&  # probit, cloglog, Gamma log/inverse
                  (n >= 4L * p)                          # only the n >> p regime CD wins
      # Gamma/log: the active-set Newton solver of the CD route, any shape.
      cd_active <- spec$code == 10L && .glm_active_newton_on()
      if (cd_canon || cd_tall || cd_active) glm_method_code <- 2L   # route default direct -> cd
    }
    # --- Non-convex MCP across GLM families ---------------------------------
    # The dedicated glm_mcp_path_cpp driver instantiates MCPPenalty{gamma}. Its
    # per-outer-step weighted MCP subproblem is solved either by exact MCP
    # coordinate descent (code 2: global one-dimensional minimizer per
    # coordinate, see mcp_coordinate_min) or by the SSNAL inner solve with the
    # gentle bounded sigma policy (code 1: sigma_max = 0.35*gamma,
    # sigma_scale = 1.5, max_outer >= 5000). Coordinate descent is the default
    # for the canonical logit (3) and log (7) links, where it was validated;
    # other links keep SSNAL unless glm_method = "cd" is requested. "irls" is
    # not offered for MCP and maps to the SSNAL inner solve. The returned
    # per-lambda kkt is the GLM-KKT stationarity residual (standardized space).
    if (penalty == "mcp") {
      if (glm_method_user_set && identical(glm_method, "irls"))
        warning("penalty = 'mcp' does not support glm_method = 'irls'; using 'direct'.", call. = FALSE)
      mcp_glm_method <- if (glm_method_user_set) {
        if (identical(glm_method, "cd")) 2L else 1L
      } else if (spec$code %in% c(3L, 7L) || (spec$code == 10L && .glm_active_newton_on())) 2L else 1L
      if (gamma <= 1 && mcp_glm_method != 2L)
        stop("penalty = 'mcp' with gamma <= 1 (after scaling by gamma_scale) requires the coordinate-descent route (binomial/logit, poisson/log or Gamma/log, glm_method not 'direct').", call. = FALSE)
      a0_init <- .glm_null_intercept(y, spec, weights, offset)
      if (!glm_method_user_set && !sigma_max_supplied && .domain_direct(spec$code, control, A, warm_beta)) {
        path <- .domain_path(A, s, y, weights, offset, spec, lambda,
          .coef_args("mcp", p, pf = pfr, gamma = gamma), tol, a0_init)
      } else {
        # With unpenalized coordinates the path starts at the head solution, so
        # the continuation (and every cold restart) begins in its basin.
        x_init <- NULL
        if (!is.null(pfr) && any(pfr == 0)) {
          hs <- .glm_head_start(A, y, spec, weights, offset, pfr == 0,
                                if (coordinate_xsparse) s$center, if (coordinate_xsparse) s$scale)
          a0_init <- hs$a0; x_init <- hs$x
        }
        path <- .design_solver_call(glm_mcp_path_cpp, control, A, s, y, weights, offset,
                                 code = spec$code, theta = spec$theta,
                                 var_power = spec$var_power, lambda = lambda,
                                 gamma = gamma, sigma_init = 1,
                                 solver_code = solver_code(solver), tol = tol,
                                 # Non-convex outer budget: the GLM prox-Newton
                                 # outer loop occasionally needs more than the
                                 # lasso's 100 steps on a path transition lambda
                                 # where the active set first grows (warm-started
                                 # from a neighbour can land in a slow basin the
                                 # cold solve clears in ~60). 500 is the analogue
                                 # of the inner max_outer >= 5000 floor; it binds
                                 # only on those few non-convex transitions.
                                 max_irls = 500L, max_outer = 200L,
                                 max_inner = 50L, sigma_scale = 1.5,
                                 sigma_max = sigma_max, glm_method = mcp_glm_method,
                                 a0_init = a0_init, pf = pfr, x_init = x_init)
        mcp_cargs <- .coef_args("mcp", p, pf = pfr, gamma = gamma)
        path <- .coef_glm_resolve(path, lambda, mcp_cargs, tol, A, s, y, weights, offset, spec,
          function(j, tol2) .design_solver_call(glm_mcp_path_cpp, control, A, s, y, weights, offset,
            code = spec$code, theta = spec$theta, var_power = spec$var_power, lambda = lambda[j],
            gamma = gamma, sigma_init = 1, solver_code = solver_code(solver), tol = tol2,
            max_irls = 500L, max_outer = 200L, max_inner = 50L, sigma_scale = 1.5,
            sigma_max = sigma_max, glm_method = mcp_glm_method, a0_init = path$a0[j], pf = pfr,
            x_init = as.numeric(path$beta[, j])),
          # re-solve first; staged for the links whose native solver takes
          # Fisher steps (probit, cloglog); see .coef_glm_resolve
          refine_first = FALSE, staged = spec$code %in% c(4L, 5L))
        path <- .coef_path_certify(path, lambda, mcp_cargs, tol,
                                   A, s, y = y, weights = weights, offset = offset, spec = spec)
      }
      beta_std <- path$beta
      beta <- beta_std / s$scale
      a0   <- path$a0 - as.numeric(crossprod(s$center, beta))
      df   <- colSums(abs(beta_std) > 0)
      # Binomial MCP on separated classes: a point whose
      # coefficients past the knot and intercept separate the classes lies on
      # a ray of strict descent; it is not a local minimizer, although its
      # relative stationarity residual can pass (.glm_mcp_unbounded_descent).
      ud <- .glm_mcp_unbounded_descent(x, y, weights, spec, lambda[seq_len(ncol(beta))],
                                       beta_std, beta, gamma, pfr)
      if (any(ud)) path$solver_termination_reason <- ifelse(ud, "unbounded_descent", NA_character_)
      # Smaller lambdas have no minimizer to report either. End a generated
      # path at its first such point, under the devmax rule's switch and after
      # at least five points, as the other stopping rules.
      if (any(ud) && devmax < 1 && identical(fit_spec$lambda_source, "generated"))
        stop_nonconvex$last <- max(which(ud)[1L], min(5L, length(ud)))
      return(finish_fit(list(beta = beta, a0 = a0, lambda = lambda, df = df,
                            npasses = path$npasses, deviance = path$dev,
                            kkt = path$kkt, family = fam_name,
                            link = spec$family$link, penalty = "mcp",
                            local_gap = path$local_gap, polished = path$polished,
                            gamma = gamma_requested, gamma_effective = gamma, penalty.factor = pfr,
                            nulldev = .compute_nulldev(y, family, weights, offset),
                            call = match.call()), fit_spec, s, native = path, stop_rule = stop_nonconvex))
    }
    # --- Spike-and-slab lasso (SSL) across GLM families ---------------------
    # The GLM analogue of the Gaussian SSL path: fix the slab rate lambda1,
    # continue along the lambda0 LADDER, and at each rung alternate a GLM SSNAL
    # beta-solve (glm_solve_one<SSLPenalty>) with conditional theta maximization. Like MCP,
    # SSL is non-convex and must run on the SSNAL inner solve (glm_method forced
    # to "direct"/1; the CD and strong-rule lasso drivers can't take a general
    # penalty), and uses the cold-restart warm-start safeguard inside the driver.
    #
    # pen_scale / GLM-DEVIANCE CONVENTION. The GLM driver minimizes
    #   (1/2n) dev(y, eta) + Penalty::value(beta)  on the standardized design
    # A = Xs (NO 1/sqrt(n)), certifying the (1/n)-scaled gradient via the original
    # first-order weighted-L1 map. For the SSL prox subgradient (pen_scale * lambda_star) to be
    # commensurate with that (1/n)-scaled deviance gradient, pen_scale = 1/n --
    # the Gaussian SSL convention applied to the GLM deviance loss. (Verified:
    # the per-rung GLM-KKT reaches < tol with pen_scale = 1/n.) The non-convex
    # sigma policy (base cap 1, additional curvature cap, max_outer >= 5000)
    # is set inside glm_ssl_path_cpp, matching the Gaussian SSL driver.
    if (penalty == "ssl") {
      if (glm_method_user_set && !identical(glm_method, "direct"))
        warning("penalty = 'ssl' uses the SSNAL inner solver; the supplied 'glm_method' is ignored for non-convex penalties.", call. = FALSE)
      pen_scale <- 1 / n
      if (is.null(lambda0)) {
        lambda0 <- seq(lambda1, max(n, lambda1 + 1), length.out = nlambda)
      } else {
        lambda0 <- sort(as.numeric(lambda0), decreasing = FALSE)  # increasing ladder
      }
      theta_init  <- if (is.null(theta)) 0.5 else theta
      theta_fixed <- if (is.null(theta)) 0.0 else theta   # >0 signals FIXED to C++
      a0_init <- .glm_null_intercept(y, spec, weights, offset)
      if (!glm_method_user_set && !sigma_max_supplied && .domain_direct(spec$code, control, A, warm_beta)) {
        path <- .domain_path(A, s, y, weights, offset, spec, lambda0,
          .coef_args("ssl", p, pf = pfr, lambda1 = lambda1, theta = rep(theta_init, length(lambda0)),
                     ssl_scale = pen_scale, ssl_adaptive = is.null(theta)), tol, a0_init)
      } else {
        # First-rung warm start for the strong-signal / large-mu GLM regimes. The
        # SSL ladder's weakest (first) rung is a near-unpenalized GLM solve whose
        # IRLS line search stalls from a cold x = 0 (e.g. an extreme large-mu
        # Poisson, mu ~ 1e4-1e7). The GLM lasso reaches the same basin reliably via
        # lambda_max continuation, so we run a short lasso path and seed the SSL
        # ladder's first rung with the lasso primal/intercept at the SSL ladder's
        # smallest lambda0 (the rung that solver actually starts from). Cheap (a
        # short warm path) and inert for the well-conditioned families (they
        # converge from cold). beta_std = beta * scale (standardized-design coords).
        x_warm <- NULL; a0_warm <- a0_init
        initialization_error <- NULL
        lw <- tryCatch(
          .design_solver_call(glm_solve_path_cpp, control, A, s, y, weights, offset, code = spec$code,
                             theta = spec$theta, var_power = spec$var_power,
                             lambda = sort(c(lambda0[1], lambda0[1] * c(8, 4, 2)),
                                           decreasing = TRUE),
                             sigma_init = 1, solver_code = solver_code(solver),
                             tol = max(tol, 1e-6), max_irls = 200L, max_outer = 200L,
                             max_inner = 50L, sigma_scale = 1.5, sigma_max = sigma_max,
                             glm_method = glm_method_code, a0_init = a0_init, pf = pfr),
          error = function(e) { initialization_error <<- conditionMessage(e); NULL })
        if (!is.null(lw) && !anyNA(lw$beta)) {
          nlw <- ncol(lw$beta)
          x_warm <- as.numeric(lw$beta[, nlw])
          a0_warm <- lw$a0[nlw]
        }
        fit_spec$initialization <- list(entry_point=if(coordinate_xsparse) "sparse_glm_solve_path_cpp" else "glm_solve_path_cpp",
          used=!is.null(x_warm),failure=initialization_error,
          solver_controls=attr(lw,"solver_controls"),diagnostics=lw$diagnostics)
        path <- .design_solver_call(glm_ssl_path_cpp, control, A, s, y, weights, offset,
                                 code = spec$code, theta = spec$theta,
                                 var_power = spec$var_power, lambda0 = lambda0,
                                 lambda1 = lambda1, theta_init = theta_init,
                                 theta_fixed = theta_fixed, pen_scale = pen_scale,
                                 sigma_init = 1, solver_code = solver_code(solver),
                                 tol = tol, max_irls = 500L, max_outer = 200L,
                                 max_inner = 50L, sigma_scale = 1.5,
                                 sigma_max = sigma_max,
                                 glm_method = 1L, a0_init = a0_warm,
                                 x_warm = x_warm, pf = pfr)
        path <- .coef_path_certify(path, lambda0, .coef_args("ssl", p, pf = pfr, lambda1 = lambda1,
                                     theta = path$theta, ssl_scale = pen_scale, ssl_adaptive = is.null(theta)),
                                   tol, A, s, y = y, weights = weights, offset = offset, spec = spec)
      }
      beta_std <- path$beta
      beta <- beta_std / s$scale
      a0   <- path$a0 - as.numeric(crossprod(s$center, beta))
      df   <- colSums(abs(beta_std) > 0)
      return(finish_fit(list(beta = beta, a0 = a0, lambda = lambda0, df = df,
                            npasses = path$npasses, deviance = path$dev,
                            kkt = path$kkt, family = fam_name,
                            link = spec$family$link, penalty = "ssl",
                            local_gap = path$local_gap, polished = path$polished,
                            lambda0 = lambda0, lambda1 = lambda1,
                            theta = path$theta, penalty.factor = pfr,
                            nulldev = .compute_nulldev(y, family, weights, offset),
                            call = match.call()), fit_spec, s, native = path, stop_rule = stop_ladder))
    }
    # --- Non-convex TWIN (two-mountains) across GLM families ----------------
    # TWIN threads its Penalty policy through glm_solve_one: by default exact
    # coordinate descent (code 2; the coordinate update is the global scalar
    # prox) for the canonical logit/log links, otherwise the SSNAL inner path
    # (code 1). Both run in the dedicated glm_twin_path_cpp driver,
    # which instantiates TwinPenalty{variant, tau, jac_floor} with the moderate
    # non-convex sigma policy (sigma_max = 1, sigma_scale = 1.5) and the FISTA
    # polish that cures the twin.a merit-discontinuity stall in the GLM inner
    # solve. jac_floor = 1e-3 is the PD-surrogate of the internal exp variant
    # (direction only; inert for twin.a / twin.b). The
    # returned per-lambda kkt is the GLM-KKT stationarity residual (standardized
    # space, never NA). TWIN is non-convex: warm-started across lambdas.
    if (is_twin) {
      # Exact coordinate descent (code 2) is the default for the canonical
      # logit (3) and log (7) links, as for MCP, and for Gamma/log (10);
      # glm_method = "direct" keeps the FISTA/SSNAL route. "irls" is not
      # offered for TWIN and maps to "direct".
      # Gamma/log (2026-10-29): below the path head the null fit is a strict
      # local minimum (|g_j| far below the slope 2 lambda / tau of lambda rho at
      # zero) that is not coordinate-wise optimal on the true loss (the head is
      # the true-loss zero threshold). FISTA and SSNAL are local methods and
      # stayed there (KKT 0.2-0.6 on 200 x 800 and 2000 x 200 designs); the CD
      # route's true-objective jump repair leaves it and certifies every rung.
      # Non-canonical links (2026-10-29): probit (4), cloglog (5), poisson/sqrt
      # (9), Gamma/inverse (11) and Gamma/identity (12) default to CD as well:
      # the FISTA/SSNAL route left the same null-model trap uncertified on wide
      # and mid designs (KKT up to 0.3) and was 2-90x slower where both
      # certified. poisson/identity (8) also defaults to CD; it has a closed
      # domain (eta >= 0, finite deviance at 0 when y = 0), and its
      # boundary-active rungs are re-solved by the domain ADMM inside
      # glm_twin_path_cpp and certified by the domain KKT.
      # binomial/log (6, 2026-10-30) joins poisson/identity on this route: its
      # domain eta <= 0 is closed (finite deviance at eta = 0 when y = 1), and
      # its optima touch that boundary (the lasso fits, which use the domain
      # ADMM, do at most rungs). On the FISTA/SSNAL route every rung stalled
      # against it (1-3 of 15 certified, also before the 10-29 change); with
      # the domain ADMM all n > p rungs certify.
      # The CD path is the estimator for these links (2026-10-30). On p >= n
      # designs the FISTA/SSNAL route often reaches certified points with a
      # lower objective, but they are dense, near-interpolating jumps (df far
      # above the CD path's neighbors); on 165 such held-out rungs they had
      # higher held-out deviance in 124, larger coefficient error in 141 and
      # more false positives in 125. Running both routes and keeping the lower
      # objective cost 6.3-6.5x the CD time and certified only 1 of 3260
      # rungs (240 paths) that CD left uncertified, so the default does not
      # consult the other route.
      if (glm_method_user_set && identical(glm_method, "irls"))
        warning("penalty = 'twin.*' does not support glm_method = 'irls'; using 'direct'.", call. = FALSE)
      twin_glm_method <- if (glm_method_user_set) {
        if (identical(glm_method, "cd")) 2L else 1L
      } else if (spec$code %in% c(3L, 4L, 5L, 6L, 7L, 8L, 9L, 10L, 11L, 12L)) 2L else 1L
      a0_init <- .glm_null_intercept(y, spec, weights, offset)
      # With unpenalized coordinates the path starts at the head solution, so
      # the continuation (and every cold restart) begins in its basin.
      x_init <- NULL
      if (!is.null(pfr) && any(pfr == 0)) {
        hs <- .glm_head_start(A, y, spec, weights, offset, pfr == 0,
                              if (coordinate_xsparse) s$center, if (coordinate_xsparse) s$scale)
        a0_init <- hs$a0; x_init <- hs$x
      }
      path <- .design_solver_call(glm_twin_path_cpp, control, A, s, y, weights, offset,
                                code = spec$code, theta = spec$theta,
                                var_power = spec$var_power, lambda = lambda,
                                variant = twin_variant, tau = tau,
                                jac_floor = 1e-3, sigma_init = 1,
                                solver_code = solver_code(solver), tol = tol,
                                max_irls = 500L, max_outer = 200L,
                                max_inner = 50L, sigma_scale = 1.5,
                                sigma_max = sigma_max, glm_method = twin_glm_method,
                                a0_init = a0_init, pf = pfr, x_init = x_init,
                                stop_away = devmax <= 1)
      beta_std <- path$beta
      nulldev_tw <- .compute_nulldev(y, family, weights, offset)
      # Saturation stop (devmax; fdev only when supplied): past a
      # deviance ratio of devmax the TWIN objective is heading to a point at
      # infinity (see the saturation guard in glm_twin_path_impl), so a
      # default path ends at the first saturated
      # lambda, as glmnet's does. An explicit lambda sets devmax = 2 (off).
      # The rule is read on the certified (refined) points the fit returns: the
      # engine's points locate the first saturated lambda, the
      # certificate refines the path up to it, and the rule is evaluated again
      # on the returned points; when they refute it the whole path is
      # certified and the rule read on it.
      tw_trim <- function(path, k) {
        keep <- seq_len(k)
        path$beta <- as.matrix(path$beta)[, keep, drop = FALSE]
        for (f in c("a0", "dev", "kkt", "npasses", "local_gap", "polished", "theta"))
          if (length(path[[f]]) > k) path[[f]] <- path[[f]][keep]
        if (!is.null(path$diagnostics)) path$diagnostics <- path$diagnostics[keep, , drop = FALSE]
        path
      }
      tw_glm_rule <- function(dev) .path_stop_nfit(matrix(0, 1L, length(dev)), dev, dfmax = -1, pmax = -1,
                                               fdev = fdev_supplied, devmax = devmax, nulldev = nulldev_tw)
      tw_cert <- function(path, k) .coef_path_certify(tw_trim(path, k), lambda[seq_len(k)],
        .coef_args(penalty, p, pf = pfr, tau = tau), tol, A, s, y = y, weights = weights,
        offset = offset, spec = spec)
      # A default path ends before the first lambda at which the objective
      # decreases towards infinity (separated classes).
      away <- if (devmax <= 1) which(path$runaway > 0L) else integer(0)
      nl_tw <- if (length(away)) max(1L, away[1L] - 1L) else length(lambda)
      nfit_tw <- tw_glm_rule(path$dev[seq_len(nl_tw)])
      k_tw <- if (is.null(nfit_tw)) nl_tw else nfit_tw
      path_c <- tw_cert(path, k_tw)
      k_ret <- tw_glm_rule(path_c$dev)
      if (is.null(k_ret) && k_tw < nl_tw) {
        path_c <- tw_cert(path, nl_tw)
        k_ret <- tw_glm_rule(path_c$dev)
      }
      k_fin <- if (is.null(k_ret)) length(path_c$dev) else k_ret
      path <- tw_trim(path_c, k_fin); lambda <- lambda[seq_len(k_fin)]
      beta_std <- path$beta
      beta <- beta_std / s$scale
      a0   <- path$a0 - as.numeric(crossprod(s$center, beta))
      df   <- colSums(abs(beta_std) > 0)
      return(finish_fit(list(beta = beta, a0 = a0, lambda = lambda, df = df,
                            npasses = path$npasses, deviance = path$dev,
                            kkt = path$kkt, family = fam_name,
                            link = spec$family$link, penalty = penalty,
                            local_gap = path$local_gap, polished = path$polished,
                            tau = tau, penalty.factor = pfr,
                            nulldev = nulldev_tw,
                            call = match.call()), fit_spec, s, native = path,
                        # the deviance rules were applied above
                        stop_rule = list(fdev = 0, devmax = 2, dfmax = dfmax, pmax = pmax)))
    }
    # GLM-lasso AS unification: a full-path A/B (Task E-T4) found AS reproduces
    # the strong-rule path to <1e-8 across all six logit/poisson configs (n>p,
    # wide, big) with no >10% time regression (worst ratio 1.03), so AS is the
    # default. Under "auto" or explicit TRUE -> AS (glm_sieve_path_cpp);
    # explicit FALSE forces the existing strong-rule path (glm_solve_path_cpp).
    # A non-NULL pfr forces the strong-rule path -- glm_sieve_path_cpp has no
    # `pf` param (mirrors the Gaussian ssnal_sieve_path_cpp/allow_wide caveat:
    # the AS working-set solve restricts to a column subset, which would
    # size-mismatch a full-p penalty.factor).
    # Needed to drive the fdev/devmax path-stop rules in BOTH drivers below
    # (glm_solve_path_cpp AND glm_sieve_path_cpp -- unlike the Gaussian AS
    # branch, AS's own C++ loop is instrumented natively here, see
    # adaptive_sieving_glm.h, so no post-hoc .path_stop_nfit replica is
    # needed for the GLM lasso path). Computed once, before either path call,
    # since nulldev depends only on y/family/weights/offset.
    nulldev <- .compute_nulldev(y, family, weights, offset)

    # One pass: engine (its own stop rules) and the certificate's polish; a
    # second pass with the deviance rules off only when the returned points
    # refute the engine's stop (.refined_path_stop).
    lambda_full <- lambda
    fdev_user <- fdev; devmax_user <- devmax
    # `prev` (second pass only) is the first pass's engine output and
    # certificates, returned by glm_run as `memo`.
    glm_run <- function(fdev, devmax, prev = NULL) {
      lambda <- lambda_full
      memo <- NULL
      use_as <- if (!is.null(pfr)) FALSE
                else if (sieve_auto) TRUE else isTRUE(sieve)
      if (use_as) {
        # Engine works in the STANDARDIZED design space: beta_std = beta * scale.
        # Convert the original-space warm_beta to standardized coords (row j scaled
        # by scale[j]; column-major recycling, length(scale) == nrow(warm_beta)).
        wb <- if (!is.null(warm_beta) && (NCOL(warm_beta) > 1L || length(lambda) == 1L))
          as.matrix(warm_beta) * s$scale
        # Seed the first-lambda warm intercept from the link-valid null intercept.
        # a0 = 0 is degenerate (variance = 0) for the bounded links (binomial/log,
        # poisson/identity & /sqrt, Gamma/identity); the interior null intercept
        # keeps mu in-domain. Canonical links converge to this value anyway.
        a0_init <- .glm_null_intercept(y, spec, weights, offset)
        # Gamma/identity Fisher scoring can converge linearly near its domain
        # boundary. Retain a finite budget while allowing these slower steps;
        # original-objective KKT remains the acceptance criterion.
        glm_max_irls <- if (spec$code == 12L) 300L else 100L
        glm_path_fun <- if (lasso_xsparse) sparse_glm_sieve_path_cpp else glm_sieve_path_cpp
        sparse_args <- if (lasso_xsparse) list(center = s$center, scale = s$scale) else list()
        sieve_call <- function(lam, sigma_init, a0_init, resume_args = list())
          do.call(.solver_call, c(list(fun = glm_path_fun, control = control,
                                 A, y, weights, offset,
                                 code = spec$code, theta = spec$theta,
                                 var_power = spec$var_power, lambda = lam,
                                 sigma_init = sigma_init, solver_code = solver_code(solver),
                                 tol = tol, max_irls = glm_max_irls, max_outer = 200L,
                                 max_inner = 50L, sigma_scale = 1.5,
                                 sigma_max = sigma_max, glm_method = glm_method_code,
                                 a0_init = a0_init, warm_beta = wb,
                                 dfmax = dfmax, pmax = pmax,
                                 fdev = fdev, devmax = devmax, nulldev = nulldev,
                                 entry_point = if (lasso_xsparse) "sparse_glm_sieve_path_cpp" else "glm_sieve_path_cpp"),
                                 sparse_args, resume_args))
        # Second pass: the first pass's points are the prefix this
        # pass would recompute bit for bit (the deviance rules change only
        # where the engine stops), so the engine continues from the first
        # pass's state after its last point instead of restarting at
        # lambda_max (.glm_path_resume_ok). SSNAL_GLM_PATH_RESUME=0 restores
        # the restart.
        k0 <- if (.glm_path_resume_ok(prev, lambda, wb, spec, control)) length(prev$lambda) else 0L
        if (k0 > 0L) {
          hb <- as.matrix(prev$path$beta)
          tail <- sieve_call(lambda[-seq_len(k0)], prev$path$sigma_next, prev$path$a0[k0],
            list(x_init = hb[, k0], lambda_prev = lambda[k0], nsolved = k0,
                 seen = rowSums(hb != 0) > 0))
          path <- .splice_path(prev$path, tail)
        } else {
          start <- if (!spec$code %in% c(6L, 8L, 9L)) .path_start(warm_beta, length(lambda), s)
          path <- if (is.null(start)) sieve_call(lambda, 1, a0_init) else
            sieve_call(lambda, 1, start$a0 %||% a0_init,
                       list(x_init = start$beta, lambda_prev = lambda[1L], nsolved = 0L,
                            seen = start$beta != 0))
        }
      } else {
        a0_init <- .glm_null_intercept(y, spec, weights, offset)
        glm_max_irls <- if (spec$code == 12L) 300L else 100L
        glm_path_fun <- if (lasso_xsparse) sparse_glm_solve_path_cpp else glm_solve_path_cpp
        sparse_args <- if (lasso_xsparse) list(center = s$center, scale = s$scale) else list()
        path <- do.call(.solver_call, c(list(fun = glm_path_fun, control = control,
                                 A, y, weights, offset,
                                 code = spec$code, theta = spec$theta,
                                 var_power = spec$var_power, lambda = lambda,
                                 sigma_init = 1, solver_code = solver_code(solver),
                                 tol = tol, max_irls = glm_max_irls, max_outer = 200L,
                                 max_inner = 50L, sigma_scale = 1.5,
                                 sigma_max = sigma_max, glm_method = glm_method_code,
                                 a0_init = a0_init, pf = pfr,
                                 dfmax = dfmax, pmax = pmax,
                                 fdev = fdev, devmax = devmax, nulldev = nulldev,
                                 entry_point = if (lasso_xsparse) "sparse_glm_solve_path_cpp" else "glm_solve_path_cpp"), sparse_args))
      }
      # Trim `lambda` (and, redundantly-but-harmlessly, any field the C++ side
      # already trimmed via nfit) to what was actually solved.
      trimmed <- .trim_path(path, lambda, path$nfit)
      path <- trimmed$res
      lambda <- trimmed$lambda
      path_engine <- path   # the engine's output, before the certificate

      beta_engine <- path$beta
      # Duality-gap certificate (and proximal Newton polish of failing points)
      # where the loss is convex in the linear predictor; see
      # inst/include/glm_lasso_certificate.h. Elsewhere the certificate
      # establishes only stationarity and no gap is formed.
      if (identical(fit_spec$capability$residual_type, "optimality")) {
        cert_fun <- if (lasso_xsparse) sparse_glm_lasso_certify_cpp else glm_lasso_certify_cpp
        cert_args <- list(y = y, weights = weights, offset = offset, code = spec$code,
          theta = spec$theta, var_power = spec$var_power, lambda = lambda,
          beta = as.matrix(path$beta), a0 = as.numeric(path$a0), kkt = as.numeric(path$kkt),
          dev = as.numeric(path$dev), tol = tol, pf = pfr, polish = TRUE,
          solver_code = solver_code(solver), max_irls = glm_max_irls, max_outer = 200L,
          max_inner = 50L, sigma_scale = 1.5, sigma_max = sigma_max,
          glm_method = glm_method_code)
        for (key in intersect(names(control), names(cert_args))) cert_args[[key]] <- control[[key]]
        design_args <- if (lasso_xsparse) list(X = A, center = s$center, scale = s$scale) else list(A = A)
        eng <- list(beta = as.matrix(path$beta), a0 = as.numeric(path$a0),
                    kkt = as.numeric(path$kkt), dev = as.numeric(path$dev))
        if (is.null(prev)) {
          cert <- .cv_native(if (lasso_xsparse) "sparse_glm_lasso_certify_cpp" else "glm_lasso_certify_cpp",
                             cert_fun, c(design_args, cert_args))
          memo <- list(eng = eng, cert = cert, lambda = lambda,
                       path = if (use_as) path_engine)
        } else {
          # Second pass: certify lazily. The points are certified in order, in
          # blocks of 10, 20, 40, ..., and certification ends at the first
          # block on whose certified prefix the path-stop rule fires. Each
          # point's certificate depends only on that point and the previous
          # lambda, and the rule is a sequential scan, so the retained points
          # equal those of a full certification; the points after the block
          # are discarded uncertified, as the rule would discard them. The
          # engine is deterministic, so the leading points that repeat the
          # first pass exactly (coefficients, intercept, residual, deviance
          # and lambda) take the first pass's certificates.
          k_eng <- length(lambda)
          cert <- c(eng, list(gap = rep(NA_real_, k_eng), polished = rep(FALSE, k_eng)))
          fields <- c("a0", "kkt", "dev", "gap", "polished")
          done <- 0L
          while (done < min(k_eng, length(prev$lambda)) &&
                 identical(eng$beta[, done + 1L], prev$eng$beta[, done + 1L]) &&
                 identical(eng$a0[done + 1L], prev$eng$a0[done + 1L]) &&
                 identical(eng$kkt[done + 1L], prev$eng$kkt[done + 1L]) &&
                 identical(eng$dev[done + 1L], prev$eng$dev[done + 1L]) &&
                 identical(lambda[done + 1L], prev$lambda[done + 1L])) done <- done + 1L
          if (done > 0L) {
            ix <- seq_len(done)
            cert$beta[, ix] <- prev$cert$beta[, ix]
            for (f in fields) cert[[f]][ix] <- prev$cert[[f]][ix]
          }
          chunk <- 10L
          while (done < k_eng) {
            last <- min(done + chunk, k_eng); chunk <- 2L * chunk
            ca <- cert_args
            ca$beta <- cert$beta; ca$a0 <- cert$a0; ca$kkt <- cert$kkt; ca$dev <- cert$dev
            ca$first <- done; ca$last <- last - 1L
            cb <- do.call(cert_fun, c(design_args, ca))
            ix <- (done + 1L):last
            cert$beta[, ix] <- cb$beta[, ix]
            for (f in fields) cert[[f]][ix] <- cb[[f]][ix]
            done <- last
            st0 <- .refined_path_stop(Inf, beta_engine[, seq_len(done), drop = FALSE],
              cert$beta[, seq_len(done), drop = FALSE], cert$dev[seq_len(done)], NULL,
              dfmax, pmax, fdev_user, devmax_user, nulldev)
            if (!st0$refit) break
          }
          if (done < k_eng) {
            keep <- seq_len(done)
            cert$beta <- cert$beta[, keep, drop = FALSE]
            for (f in fields) cert[[f]] <- cert[[f]][keep]
            trimmed <- .trim_path(path, lambda, done)
            path <- trimmed$res; lambda <- trimmed$lambda
            beta_engine <- beta_engine[, keep, drop = FALSE]
          }
        }
        path$beta <- cert$beta; path$a0 <- cert$a0; path$kkt <- cert$kkt
        path$dev <- cert$dev; path$gap <- cert$gap; path$polished <- cert$polished
        if (any(cert$polished)) path$converged[cert$polished] <- cert$kkt[cert$polished] <= tol
      }
      list(path = path, lambda = lambda, beta_engine = beta_engine, memo = memo)
    }
    glm_rule <- function(r) .refined_path_stop(length(lambda_full), r$beta_engine, r$path$beta,
      r$path$dev, NULL, dfmax, pmax, fdev_user, devmax_user, nulldev)   # the lasso engines trust every point
    run <- glm_run(fdev, devmax); st <- glm_rule(run)
    if (st$refit) { run <- glm_run(0, 2, prev = run$memo); st <- glm_rule(run) }
    trimmed <- .trim_path(run$path, run$lambda, st$k)
    path <- trimmed$res; lambda <- trimmed$lambda

    beta_std <- path$beta
    # Unstandardize: beta_j = beta_std_j / scale_j; a0 absorbs centering.
    # beta_std is p x nlambda; / s$scale recycles column-major (row j scaled by
    # scale[j]) — correct since length(s$scale) == nrow(beta_std).
    beta <- beta_std / s$scale
    a0   <- path$a0 - as.numeric(crossprod(s$center, beta))
    df   <- colSums(abs(beta_std) > 0)

    # Keep near-boundary floating-point misses visible in `converged` without
    # making ordinary fits noisy; warn when the retained certificate materially
    # exceeds the requested tolerance (or is non-finite).
    bad_warn <- !path$converged &
      (!is.finite(path$kkt) | path$kkt > 10 * tol)
    if (any(bad_warn)) {
      n_bad <- sum(bad_warn)
      warning(sprintf(
        paste0(
          "GLM lasso: %d of %d lambda value(s) did not reach the requested ",
          "solver convergence criterion (max relative KKT = %.2e, tol = %.2e); ",
          "inspect fit$converged and fit$kkt."
        ),
        n_bad, length(path$converged), max(path$kkt), tol
      ), call. = FALSE)
    }
    # Points whose residual passed (or missed by less than the margin above)
    # but whose duality gap failed are not certified either (fit$certified);
    # warn with the wording of the other penalties' certificate warning
    # (.new_sparsenal_result). NA marks the closed-domain links, which keep
    # the residual certificate alone; NaN or an infinite gap is a failure.
    gap_fail <- if (is.null(path$gap)) FALSE else
      !bad_warn & (is.nan(path$gap) | (!is.na(path$gap) & path$gap > tol))
    if (any(gap_fail)) {
      warning(sprintf(
        "lasso: %d of %d lambda values did not reach tol %.2e (max KKT %.2e, max relative duality gap %.2e); inspect fit$converged, fit$kkt and fit$gap.",
        sum(gap_fail), length(gap_fail), tol, max(path$kkt),
        if (all(is.na(path$gap))) NA_real_ else max(path$gap, na.rm = TRUE)), call. = FALSE)
    }

    return(finish_fit(list(beta = beta, a0 = a0, lambda = lambda, df = df,
                          npasses = path$npasses, deviance = path$dev,
                          kkt = path$kkt, converged = path$converged,
                          gap = path$gap, polished = path$polished,
                          solver_route = path$solver_route,
                          family = fam_name, link = spec$family$link,
                          penalty = "lasso",
                          nulldev = nulldev,
                          penalty.factor = pfr,
                          call = match.call()), fit_spec, s, native = path))
  }

  # --- Gaussian branch (unchanged below) ---
  if (is.null(lambda_min_ratio)) lambda_min_ratio <- if (n < p) 1e-2 else 1e-4
  # Shape-aware ALM parameter cap. In the underdetermined (p > n) regime the
  # active set saturates toward n and many columns sit near their threshold, so
  # a large sigma makes the Newton subproblem overshoot and the line search
  # backtrack deeply (empirically ~6 halvings/step). Capping sigma low there
  # cuts wide-problem solve time 3-5x with no loss of accuracy (the outer KKT
  # gate still enforces tol). When n >= p a high cap minimizes outer iterations,
  # which is what dominates the Gram-bound cost there.
  if (is.null(sigma_max)) sigma_max <- if (p > n) 1e3 else 1e6

  # The lasso with default controls reads the original x in place
  # (R/lasso-design.R); otherwise a standardized copy A is formed.
  design <- if (penalty %in% c("lasso", "mcp", "twin.a", "twin.b") && engine == "cpp" && !coordinate_xsparse && sieve_auto && identical(solver, "auto") && is.null(warm_beta) && !length(control) && !sigma_max_supplied)
    .lasso_design(if (is.null(fold_rows)) x else fold_rows, y, gauss_rw, standardize)
  standard_design <- function() {
    s <- .gaussian_standardize(if (is.null(fold_rows)) x else fold_rows, y, standardize, gauss_rw,
                               coordinate_xsparse, design = TRUE)
    A <- if (coordinate_xsparse) x else s$A
    s$A <- NULL
    list(s = s, A = A, b = s$yc / sqrt(n))
  }
  s <- if (is.null(design)) {
    d0 <- standard_design(); A <- d0$A; b <- d0$b
    d0$s
  } else design$s

  # --- Spike-and-slab lasso (SSL) Gaussian path -----------------------------
  # SSL is NOT a single-lambda path: fix the slab rate lambda1, CONTINUE along a
  # lambda0 LADDER (the spike rate), and at each rung alternate a SSNAL beta-
  # solve with conditional theta maximization (or hold theta FIXED). The driver is fed
  # the STANDARDIZED design A = Xs and b = yc (NOT /sqrt(n) -- this differs from
  # the lasso/MCP convention) so the engine minimizes
  #   1/2 ||yc - Xs beta_std||^2 + pen_SSL(beta_std),   beta_std = beta * scale,
  # which is exactly  n * ssl_obj  for ssl_obj = (1/n)[1/2 RSS + pen_SSL]: the
  # objective SSLASSO minimizes on the centered design. The 1/n factor does not
  # move the minimizer, so a downstream gate scores BOTH solvers' fitted betas
  # under one identical ssl_obj. theta NULL => adaptive Beta(2,2) loop; a numeric
  # theta holds it fixed (the SSLASSO "separable" prior). Default lambda0 ladder
  # follows SSLASSO: seq(lambda1, n, length.out = nlambda), increasing.
  if (penalty == "ssl") {
    if (engine != "cpp")
      stop("penalty = 'ssl' requires engine = 'cpp'")
    # (Non-Gaussian families are handled earlier in the GLM branch via
    # glm_ssl_path_cpp; this branch is the Gaussian SSL path.)
    # UNIT-norm engine design (column norm^2 = 1): A = Xs/sqrt(n), b = yc/sqrt(n),
    # paired with the SSL penalty objective weight pen_scale = 1/n. Then the
    # engine minimizes 1/(2n)||yc - Xs x||^2 + (1/n) pen_SSL(x), whose minimizer
    # equals that of SSLASSO's 1/2||yc - Xs x||^2 + pen_SSL(x) (a global 1/n
    # factor) and equals the standardized ssl_obj at x = beta_std = beta*scale.
    # The unit-norm columns keep the SSL prox + sigma curvature cap on the scale
    # the policy was transcribed for (SSLASSO works against the RAW gradient
    # X_j^T r whose column norm^2 = n; pen_scale = 1/n absorbs exactly that n).
    Assl <- A; bssl <- s$yc / sqrt(n)
    pen_scale <- 1 / n
    # penalty.factor: coordinate j has rates lambda0 pf_j and lambda1 pf_j.
    pfr_ssl <- .resolve_penalty_factor(penalty.factor, p)
    if (is.null(lambda0)) {
      lambda0 <- seq(lambda1, max(n, lambda1 + 1), length.out = nlambda)
    } else {
      lambda0 <- sort(as.numeric(lambda0), decreasing = FALSE)  # increasing ladder
    }
    theta_init  <- if (is.null(theta)) 0.5 else theta
    theta_fixed <- if (is.null(theta)) 0.0 else theta   # >0 signals FIXED to C++
    path <- .design_solver_call(ssnal_ssl_path_cpp, control, Assl, s, bssl, lambda0, lambda1 = lambda1,
                               theta_init = theta_init, theta_fixed = theta_fixed,
                               pen_scale = pen_scale,
                               sigma_init = 1, solver_code = solver_code(solver),
                               tol = tol, sigma_max = sigma_max, pf = pfr_ssl)
    path <- .coef_path_certify(path, lambda0, .coef_args("ssl", p, pf = pfr_ssl, lambda1 = lambda1,
                                 theta = path$theta, ssl_scale = pen_scale, ssl_adaptive = is.null(theta)),
                               tol, Assl, s, b = bssl)
    beta_std <- path$beta
    beta <- beta_std / s$scale
    a0 <- s$ybar - as.numeric(crossprod(s$center, beta))
    df <- colSums(abs(beta_std) > 0)
    return(finish_fit(list(beta = beta, a0 = a0, lambda = lambda0, df = df,
                          npasses = path$npasses, kkt = path$kkt,
                          family = fam_nm, penalty = "ssl",
                          local_gap = path$local_gap, polished = path$polished,
                          lambda0 = lambda0, lambda1 = lambda1,
                          theta = path$theta, penalty.factor = pfr_ssl,
                          nulldev = .compute_nulldev(y, family),
                          call = match.call()), fit_spec, s, native = path, stop_rule = stop_ladder))
  }

  # penalty.factor (lasso only, guarded at entry). Renormalized so finite
  # entries sum to their count (glmnet convention); NULL when the user didn't
  # supply one, in which case every downstream use below is a no-op / falls
  # back to the pre-existing scalar behavior.
  pfr <- .resolve_penalty_factor(penalty.factor, p)

  # lambda_max. For the convex lasso/MCP head this is the closed form
  # max|A^T b| (the smallest lambda where soft-thresholding zeroes every
  # coordinate; divided coordinate-wise by `pfr` when a penalty.factor is in
  # play). The TWIN prox is non-convex with no such closed form, so we bracket
  # it numerically via .twin_lambda_max (the smallest lambda for which the
  # zero model is the global prox argmin at every coordinate).
  if (is.null(lambda)) {
    # lambda_max is needed only to BUILD a default path; when the caller supplies
    # `lambda` (every cv.sparsenal fold does) computing it is pure waste -- an
    # O(np) crossprod here, or a numeric bracket loop for TWIN.
    lmax <- if (is_twin) {
          # Unpenalized columns (pf_j = 0) are fitted at the head; coordinate j
          # stays at zero while prox(z_j, lambda pf_j) = 0, the curvature form
          # prox(z_j / d_j, lambda / d_j) with z_j / pf_j and d_j = 1 / pf_j.
          bh <- if (is.null(design)) b
          if (is.null(design) && !is.null(pfr) && any(pfr == 0)) {
            Z <- if (coordinate_xsparse) {
              Zs <- .sparse_standardized_columns(A, s, pfr == 0) / sqrt(n)
              if (!is.null(s$row_sqrt)) Zs * s$row_sqrt else Zs
            } else A[, pfr == 0, drop = FALSE]
            bh <- qr.resid(qr(Z), b)
          }
          z <- if (!is.null(design)) .lasso_design_scores(design, pfr) else if (coordinate_xsparse) {
            rb <- .sparse_row_response(s, bh)
            (as.numeric(crossprod(A,rb))-s$center*sum(rb))/(s$scale*sqrt(n)) } else
            as.numeric(crossprod(A, bh))
          if (is.null(pfr)) .twin_lambda_max(z, twin_variant, tau) else {
            keep <- pfr > 0
            .twin_lambda_max(z[keep] / pfr[keep], twin_variant, tau, d = 1 / pfr[keep])
          }
        }
            else if (coordinate_xsparse) .sparse_gaussian_lambda_max(A, b, s, pfr)
            else if (!is.null(design)) .lasso_design_lambda_max(design, pfr)
            else lambda_max(A, b, pfr)
    if (ridge > 0) lmax <- lmax / (1 - ridge)
    lambda <- make_lambda_path(lmax, lambda_min_ratio, nlambda)
  } else {
    lambda <- sort(as.numeric(lambda), decreasing = TRUE)
  }
  nl <- length(lambda)

  # --- Lasso and MCP with a ridge part (R/ridge.R) ---
  if (ridge > 0) {
    nulldev <- .compute_nulldev(y, family)
    path <- .ridge_gaussian_path(design, if (is.null(design)) A, if (is.null(design)) b, s, n, lambda, ridge,
                                 if (penalty == "mcp") gamma else 0, pfr, tol,
                                 c(dfmax, pmax, if (penalty == "mcp") fdev_supplied else fdev, devmax, nulldev),
                                 standardize, .path_start(warm_beta, nl, s)$beta)
    lambda <- lambda[seq_len(path$nfit)]
    beta <- path$beta / s$scale
    fields <- list(beta = beta, a0 = s$ybar - as.numeric(crossprod(s$center, beta)), lambda = lambda,
                   df = colSums(path$beta != 0), npasses = path$npasses, deviance = path$deviance, kkt = path$kkt,
                   family = fam_nm, penalty = penalty, ridge = ridge)
    fields[[if (penalty == "mcp") "local_gap" else "gap"]] <- path$gap
    if (penalty == "mcp") fields$gamma <- gamma
    return(finish_fit(c(fields, list(penalty.factor = pfr, nulldev = nulldev, call = match.call())), fit_spec, s,
                      native = path))
  }

  # --- MCP (non-convex) Gaussian path ---
  # Same standardized (1/sqrt(n)) convention as the lasso, so the engine solves
  # (1/2n)||y - X beta||^2 + sum_j MCP(|beta_std_j|; lambda, gamma) -- a user
  # `lambda` therefore means the SAME (1/2n)-scaled objective as glmnet/ncvreg,
  # with no lambda rescaling needed (the lambda "bridge" is the identity). MCP is
  # non-convex; the returned kkt is the per-lambda relative stationarity residual.
  if (penalty == "mcp") {
    if (engine != "cpp")
      stop("penalty = 'mcp' requires engine = 'cpp'")
    path <- .coordinate_design_path(design, lambda, gamma = gamma, tol = tol, fdev = stop_nonconvex$fdev,
                                    devmax = devmax, nulldev = .compute_nulldev(y, family), standardize = standardize,
                                    pf = pfr, control = control, dfmax = dfmax, pmax = pmax)
    if (!is.null(path)) lambda <- lambda[seq_len(path$nfit)] else {
    if (!is.null(design)) { d0 <- standard_design(); s <- d0$s; A <- d0$A; b <- d0$b }
    path <- .design_solver_call(ssnal_mcp_path_cpp, control, A, s, b, lambda, gamma = gamma, sigma_init = 1,
                               solver_code(solver), tol, sigma_max = sigma_max, pf = pfr)
    mcp_cargs <- .coef_args("mcp", p, pf = pfr, gamma = gamma)
    path <- .coef_gaussian_resolve(path, lambda, mcp_cargs, tol, A, s, b,
      function(j, tol2) .design_solver_call(ssnal_mcp_path_cpp, control, A, s, b, lambda[j], gamma = gamma,
        sigma_init = 1, solver_code(solver), tol2, sigma_max = sigma_max, pf = pfr,
        x_init = as.numeric(path$beta[, j])))
    path <- .coef_path_certify(path, lambda, mcp_cargs, tol, A, s, b = b)
    }
    beta_std <- path$beta
    beta <- beta_std / s$scale
    a0 <- s$ybar - as.numeric(crossprod(s$center, beta))
    df <- colSums(abs(beta_std) > 0)
    return(finish_fit(list(beta = beta, a0 = a0, lambda = lambda, df = df,
                          npasses = path$npasses, kkt = path$kkt,
                          local_gap = path$local_gap, polished = path$polished,
                          family = fam_nm, penalty = "mcp", gamma = gamma,
                          penalty.factor = pfr,
                          nulldev = .compute_nulldev(y, family),
                          call = match.call()), fit_spec, s, native = path, stop_rule = stop_nonconvex))
  }

  # --- TWIN (two-mountains, non-convex) Gaussian path ---
  # Same standardized (1/sqrt(n)) convention as the lasso/MCP: the engine solves
  # (1/2n)||y - X beta||^2 + lambda * sum_j rho(|beta_std_j|; tau). lambda_max is
  # the numeric bracket .twin_lambda_max (no closed form for the non-convex prox).
  # jac_floor = 1e-3 is the internal exp variant's PD-surrogate (direction only;
  # inert for twin.a / twin.b); the returned
  # kkt is the per-lambda relative stationarity residual.
  if (is_twin) {
    if (engine != "cpp")
      stop("penalty = 'twin.*' requires engine = 'cpp'")
    path <- .coordinate_design_path(design, lambda, variant = twin_variant, tau = tau, tol = tol,
                                    fdev = stop_nonconvex$fdev, devmax = devmax, nulldev = .compute_nulldev(y, family),
                                    standardize = standardize, pf = pfr, control = control, dfmax = dfmax, pmax = pmax)
    if (!is.null(path)) lambda <- lambda[seq_len(path$nfit)] else {
    if (!is.null(design)) { d0 <- standard_design(); s <- d0$s; A <- d0$A; b <- d0$b }
    path <- .design_solver_call(ssnal_twin_path_cpp, control, A, s, b, lambda, variant = twin_variant, tau = tau,
                                jac_floor = 1e-3, sigma_init = 1,
                                solver_code(solver), tol, sigma_max = sigma_max, pf = pfr)
    path <- .coef_path_certify(path, lambda, .coef_args(penalty, p, pf = pfr, tau = tau), tol,
                               A, s, b = b)
    }
    beta_std <- path$beta
    beta <- beta_std / s$scale
    a0 <- s$ybar - as.numeric(crossprod(s$center, beta))
    df <- colSums(abs(beta_std) > 0)
    return(finish_fit(list(beta = beta, a0 = a0, lambda = lambda, df = df,
                          npasses = path$npasses, kkt = path$kkt,
                          local_gap = path$local_gap, polished = path$polished,
                          family = fam_nm, penalty = penalty, tau = tau,
                          penalty.factor = pfr,
                          nulldev = .compute_nulldev(y, family),
                          call = match.call()), fit_spec, s, native = path, stop_rule = stop_nonconvex))
  }

  # Needed inside the cpp/non-AS branch below to drive the fdev/devmax path-stop
  # rules; computed here (rather than after `path`) since the engine needs it
  # BEFORE solving, and hoisting it costs nothing (nulldev depends only on
  # y/family/weights/offset, none of which the path call touches).
  nulldev <- .compute_nulldev(y, family, list(...)$weights, list(...)$offset)

  if (engine == "cpp") {
    # Whole path in C++: A/b copied once, warm starts carried internally.
    # Under "auto", AS wins on the WIDE regime (p > 2*n on the standardized
    # design); the oracle wins on tall/square/medium-dense problems. A
    # non-NULL pfr forces the dense (non working-set) path -- the full-p `pf`
    # only indexes correctly against the un-restricted coordinate set (see
    # allow_wide in R/path-control.R).
    # One pass: engine (its own stop rules) with the certificate's polish in
    # C++; a second pass with the deviance rules off only when the returned
    # points refute the engine's stop (.refined_path_stop). The
    # polished points replace the iterates in C++, so dfmax and pmax are read
    # on the returned points here.
    lambda_full <- lambda
    ls_run <- function(fdev, devmax) {
      lambda <- lambda_full
      use_as <- if (!is.null(pfr)) FALSE
                else if (sieve_auto) (p > 2 * n) else isTRUE(sieve)
      if (!is.null(design)) {
        path <- .solver_call(lasso_design_path_cpp, control, x = design$x, b = design$b, atb = design$atb,
                             center = design$center, scale = design$scale, row = design$row, used = design$used,
                             lambda = lambda, tol = tol, sigma_max = sigma_max, dfmax = dfmax, pmax = pmax,
                             fdev = fdev, devmax = devmax, nulldev = nulldev, cross = design$cross, pf = pfr)
        trimmed <- .trim_path(path, lambda, path$nfit)
        path <- trimmed$res
        lambda <- trimmed$lambda
      } else if (lasso_xsparse) {
        sparse_path_fun <- if (use_as) sparse_ssnal_sieve_path_cpp else sparse_ssnal_solve_path_cpp
        # Certified residual coordinate descent is tried first on both
        # branches (on the wide branch it replaces sieved SSNAL when
        # it certifies, and its sweep budget grows with the certified work);
        # SSNAL_GAUSS_SPARSE_CD=0 restores the earlier routing and budget.
        cd_new <- .gauss_sparse_cd_on()
        cd_ok <- sieve_auto && identical(solver,"auto") &&
          is.null(warm_beta) && !length(control) && !sigma_max_supplied
        sparse_args <- if (use_as) list(warm_beta = if (!is.null(warm_beta)) as.matrix(warm_beta) * s$scale else NULL,
                                        allow_cd = cd_new && cd_ok, cd_budget_growth = cd_new) else
          list(pf = pfr, allow_cd = cd_ok, cd_budget_growth = cd_new)
        # The active-set path (inst/include/lasso_block_path.h) comes before
        # both; SSNAL_LASSO_DESIGN=0 is the off switch, as for a dense design.
        sparse_args$active_path <- cd_new && cd_ok && !identical(Sys.getenv("SSNAL_LASSO_DESIGN"), "0")
        if (!is.null(s$row_scale)) sparse_args$row_scale <- s$row_scale
        path <- do.call(.solver_call, c(list(fun = sparse_path_fun, control = control,
          X = A, b = b, lambda = lambda, center = s$center, scale = s$scale,
          sigma_init = 1, solver_code = solver_code(solver), tol = tol,
          sigma_max = sigma_max, dfmax = dfmax, pmax = pmax, fdev = fdev,
          devmax = devmax, nulldev = nulldev,
          entry_point = if (use_as) "sparse_ssnal_sieve_path_cpp" else "sparse_ssnal_solve_path_cpp"), sparse_args))
        trimmed <- .trim_path(path, lambda, path$nfit)
        path <- trimmed$res
        lambda <- trimmed$lambda
      } else if (use_as) {
        # Adaptive Sieving: per-lambda working-set solve + full-problem KKT
        # certification. Same arg list / return shape as the full-solve path.
        # Engine space: beta_std = beta * scale; convert original-space warm_beta.
        # PathStop runs inside AS's own lambda loop, so a truncated tail is never
        # solved merely to be discarded in R.
        wb <- if (!is.null(warm_beta)) as.matrix(warm_beta) * s$scale else NULL
        path <- .solver_call(ssnal_sieve_path_cpp, control, A, b, lambda, sigma_init = 1,
                                     solver_code(solver), tol, sigma_max = sigma_max,
                                     warm_beta = wb, dfmax = dfmax, pmax = pmax,
                                     fdev = fdev, devmax = devmax,
                                     nulldev = nulldev)
        trimmed <- .trim_path(path, lambda, path$nfit)
        path <- trimmed$res
        lambda <- trimmed$lambda
      } else {
        path <- .solver_call(ssnal_solve_path_cpp, control, A, b, lambda, sigma_init = 1,
                                     solver_code(solver), tol, sigma_max = sigma_max,
                                     pf = pfr, dfmax = dfmax, pmax = pmax,
                                     fdev = fdev, devmax = devmax, nulldev = nulldev)
        trimmed <- .trim_path(path, lambda, path$nfit)
        path <- trimmed$res
        lambda <- trimmed$lambda
      }
      list(path = path, lambda = lambda)
    }
    ls_rule <- function(r) .refined_path_stop(length(lambda_full), r$path$beta, r$path$beta,
      r$path$deviance, NULL, dfmax, pmax, fdev, devmax, nulldev)
    run <- ls_run(fdev, devmax); st <- ls_rule(run)
    if (st$refit) { run <- ls_run(0, 2); st <- ls_rule(run) }
    trimmed <- .trim_path(run$path, run$lambda, st$k)
    path <- trimmed$res; lambda <- trimmed$lambda
    beta_std <- path$beta
    npasses <- path$npasses
  } else {
    if (!is.null(pfr))
      stop("penalty.factor requires engine = 'cpp'", call. = FALSE)
    reference_native <- list(diagnostics=data.frame(point=seq_len(nl),
      algorithms=rep("R-lasso-reference",nl),ssnal_outer=numeric(nl),newton_inner=numeric(nl)))
    pen <- lasso_penalty()
    beta_std <- matrix(0, p, nl)
    npasses <- integer(nl)
    x_warm <- numeric(p); y_warm <- numeric(n); sigma_warm <- 1
    for (j in seq_len(nl)) {
      fit <- .solver_call(ssnal_solve_one,control,A,b,lambda[j],pen,x_init=x_warm,
                             y_init = y_warm, sigma = sigma_warm,
                             solver = solver, tol = tol, sigma_max = sigma_max)
      attr(reference_native,"solver_controls") <- attr(fit,"solver_controls")
      attr(reference_native,"entry_point") <- "R-lasso-reference"
      reference_native$diagnostics$ssnal_outer[j] <- fit$iter
      reference_native$diagnostics$newton_inner[j] <- fit$inner
      beta_std[, j] <- fit$x
      npasses[j] <- fit$iter
      x_warm <- fit$x; y_warm <- fit$y; sigma_warm <- max(fit$sigma, 1)
    }
  }

  # deviance / kkt: from the C++ path return, or computed in R for engine = "r".
  gap_vec <- NULL; polished_vec <- NULL
  if (engine == "cpp") {
    dev <- path$deviance
    kkt_vec <- path$kkt
    gap_vec <- path$gap
    polished_vec <- path$polished
  } else {
    resid <- A %*% beta_std - b
    dev <- n * colSums(resid^2)
    # Apply the SAME stopping decision the C++ engine reaches in-loop. The R
    # engine is a reference implementation whose whole purpose is to agree with
    # the C++ one (test-engine-cpp-vs-r.R), so it has to return a path of the
    # same LENGTH, not merely the same coefficients where the two overlap.
    # Re-deriving the stop post hoc wastes the solves past the stopping point,
    # which is irrelevant here: nothing times the R engine.
    nfit_r <- .path_stop_nfit(beta_std, dev, dfmax, pmax, fdev, devmax, nulldev)
    if (!is.null(nfit_r) && nfit_r > 0L && nfit_r < nl) {
      keep     <- seq_len(nfit_r)
      beta_std <- beta_std[, keep, drop = FALSE]
      npasses  <- npasses[keep]
      dev      <- dev[keep]
      lambda   <- lambda[keep]
      nl       <- nfit_r
    }
    pen_r <- lasso_penalty()
    kkt_vec <- vapply(seq_len(nl),
      function(j) pen_r$kkt_residual(beta_std[, j], A, b, lambda[j]), numeric(1))
    gap_vec <- vapply(seq_len(nl),
      function(j) .lasso_relative_gap(A, b, beta_std[, j], lambda[j]), numeric(1))
  }

  # unstandardize each column
  beta <- beta_std / s$scale
  a0 <- s$ybar - as.numeric(crossprod(s$center, beta))
  df <- colSums(abs(beta_std) > 0)

  finish_fit(list(beta = beta, a0 = a0, lambda = lambda, df = df,
                 npasses = npasses, family = fam_nm, penalty = "lasso",
                 deviance = dev, kkt = kkt_vec, gap = gap_vec,
                 polished = polished_vec, nulldev = nulldev,
                 penalty.factor = pfr,
                 call = match.call()), fit_spec, s, native = if (engine=="cpp") path else reference_native)
}

# Whether the active-set Newton solver for GLM paths is on (as in
# inst/include/glm_active_newton.h).
.glm_active_newton_on <- function() {
  e <- suppressWarnings(as.integer(Sys.getenv("SSNAL_GLM_ACTIVE_NEWTON", "1")))
  is.na(e) || e != 0L
}

# integer codes for the C++ solver switch
solver_code <- function(solver) match(solver, c("auto", "direct", "cg")) - 1L

# Numeric lambda_max bracket for the non-convex TWIN penalties. Unlike the convex
# lasso (closed form max|A^T b|), the TWIN prox is a global argmin with no closed
# path-head, so we bracket the SMALLEST lambda at which the all-zero model is the
# prox argmin at every coordinate. At x = 0 the inner prox argument is z = A^T b
# (unit step, sigma = 1, t = lam), so the zero model is optimal iff
# prox(z_j; t = lam) == 0 for all j -- a predicate that is TRUE for large lam and
# FALSE for small lam (a larger threshold zeroes more coordinates). Bracket
# [max|z|*1e-4, max|z|^2/(2*tau*0.9) + max|z|] (the upper bound covers the widest
# admissible parabola threshold), guard-expand the top if needed, then geometric-
# bisect to the smallest all-zero lam (~1% relative). Returning that smallest lam
# (the tight head) makes column 1 of the path the exact zero model.
.twin_lambda_max <- function(z, variant, tau, d = NULL) {
  z <- abs(as.numeric(z))
  zmax <- max(z)
  if (!is.finite(zmax) || zmax <= 0) return(.Machine$double.eps)
  # d (GLM): coordinate curvatures at the null model; zero is optimal when
  # prox(z_j / d_j, lambda / d_j) == 0 for every j (the curvature-consistent
  # TWIN certificate). Gaussian standardized columns have d_j = 1.
  all_zero <- if (is.null(d)) function(lam)
    all(.twin_prox_check(z, variant, tau, t = lam)$prox == 0)
  else function(lam) twin_all_zero_cpp(z, as.numeric(d), as.integer(variant), tau, lam)
  lo <- zmax * 1e-4
  hi <- zmax^2 / (2 * tau * 0.9) + zmax
  guard <- 0L
  while (!all_zero(hi) && guard < 100L) { hi <- hi * 2; guard <- guard + 1L }
  if (all_zero(lo)) return(lo)
  for (i in seq_len(200L)) {
    mid <- sqrt(lo * hi)                 # geometric midpoint (both > 0)
    if (all_zero(mid)) hi <- mid else lo <- mid
    if (hi / lo < 1.01) break
  }
  hi
}

# Unbounded-descent check for Gaussian group TWIN, shape twin.a, at returned
# path points. A (standardized design), b, beta and gid (0-based) are in the
# engine's group order. The block solver searches range(A_g'A_g) only, so a
# group whose columns are linearly dependent (all levels of a one-hot factor,
# duplicated columns, more columns than rows) never moves along its null
# directions, and the block certificate passes. Along such a direction the
# objective can still fall: let M be the directions v with A v = 0, v_g = 0
# for every penalized group with norm <= tau, and beta_g'v_g = 0 for every
# penalized group beyond tau. For v in M the loss is unchanged and each moved
# group's norm grows as sqrt(t_g^2 + s^2 ||v_g||^2), and twin.a decreases
# strictly beyond tau, so the objective decreases strictly in s > 0 toward
# F(beta) minus the moved groups' penalty, which is never attained: the point
# is not a local minimizer. Null directions are those the block solver treats
# as null (eigenvalue of A'A at most 1e-12 max(1, largest), i.e. singular
# value at most 1e-6 max(1, largest)); a point is flagged only when the
# objective, evaluated along the ray, decreases at every step and the limiting
# drop exceeds sqrt(eps) (1 + |F|). With singleton groups beta_g'v_g = 0
# forces v_g = 0, so M = {0} and the coordinate twin.a is never flagged.
# Returns a logical flag and the limiting objective per column.
.group_twin_unbounded_descent <- function(A, b, beta, gid, w, lambda, tau) {
  beta <- as.matrix(beta); nl <- ncol(beta); ng <- length(w)
  flag <- logical(nl); limit <- rep(NA_real_, nl)
  rho <- function(t) ifelse(t <= 0, 0, ifelse(t <= 4 * tau / 3, 1 - ((t - tau) / tau)^2,
                                              (32 * tau / 27) / t))
  objective <- function(bb, lam) {
    tt <- .group_norms(bb, gid, ng)
    0.5 * sum((b - A %*% bb)^2) + lam * sum(w * rho(tt))
  }
  cache_key <- NULL; cache_null <- NULL
  for (j in seq_len(nl)) {
    bj <- beta[, j]
    t <- .group_norms(bj, gid, ng)
    tail <- w > 0 & t > tau
    if (!any(tail)) next
    # Columns free to move: penalized groups beyond tau and unpenalized groups.
    cols <- which((tail | w == 0)[gid + 1L])
    key <- paste(cols, collapse = ",")
    if (!identical(key, cache_key)) {
      As <- A[, cols, drop = FALSE]
      sv <- svd(As, nu = 0L, nv = ncol(As))
      r <- sum(sv$d > 1e-6 * max(1, sv$d[1L]))
      cache_null <- if (r < ncol(As)) sv$v[, (r + 1L):ncol(As), drop = FALSE] else NULL
      cache_key <- key
    }
    if (is.null(cache_null)) next
    N0 <- cache_null
    g_cols <- gid[cols] + 1L
    tg <- which(tail)
    K <- matrix(0, length(tg), ncol(N0))
    for (k in seq_along(tg)) {
      idx <- which(g_cols == tg[k])
      K[k, ] <- crossprod(bj[cols[idx]] / t[tg[k]], N0[idx, , drop = FALSE])
    }
    sk <- svd(K, nu = 0L, nv = ncol(K))
    rk <- sum(sk$d > 1e-8 * max(1, sk$d[1L]))
    if (rk >= ncol(K)) next
    M <- N0 %*% sk$v[, (rk + 1L):ncol(K), drop = FALSE]
    # The basis direction that moves the penalized tail groups the most.
    pen_rows <- tail[g_cols]
    mass <- colSums(M[pen_rows, , drop = FALSE]^2)
    if (!(max(mass) > 1e-12)) next
    v <- numeric(length(bj)); v[cols] <- M[, which.max(mass)]
    v <- v / sqrt(sum(v^2))
    vn <- .group_norms(v, gid, ng)
    moved <- tail & vn > 1e-8 * max(vn)
    if (!any(moved)) next
    f0 <- objective(bj, lambda[j])
    drop <- lambda[j] * sum((w * rho(t))[moved])
    if (!(drop > sqrt(.Machine$double.eps) * (1 + abs(f0)))) next
    s <- (1 + sqrt(sum(bj^2))) * 10^(0:3)
    fs <- vapply(s, function(si) objective(bj + si * v, lambda[j]), numeric(1))
    if (all(diff(c(f0, fs)) < 0)) { flag[j] <- TRUE; limit[j] <- f0 - drop }
  }
  list(flag = flag, limit = limit)
}

# Binomial MCP points on a ray of strict descent. Let U be the
# nonzero coordinates in MCP's flat region (|beta_j| >= gamma lambda pf_j in
# standardized coordinates) together with those with pf_j = 0, and
# v = x_U beta_U (original scale). Along the ray that scales beta_U by 1 + t
# (t > 0) and moves the intercept by t d0, the U coordinates stay in the flat
# region, so the penalty is constant, and the linear predictor of
# observation i moves by t (d0 + v_i). When y is 0 or 1 at every observation
# with positive weight and min{v_i : y_i = 1} > max{v_i : y_i = 0}, the
# midpoint d0 = -(min + max) / 2 gives (2 y_i - 1)(d0 + v_i) > 0 at all of
# them: every observation's deviance falls strictly and, for the logit,
# probit and cloglog links (the links this test covers), tends to zero along the ray,
# so the objective decreases strictly without
# attaining its infimum (complete separation by the coordinates past the
# knot), and the point is not a local minimizer. Its stationarity residual
# can still pass, since the scores decay exponentially in the margins and the
# residual is relative to 1 + ||beta|| + ||g||. On the census cell
# mcp__binomial__large____path (n = 5000, p = 2000) the points at lambda
# ratios 0.045 and below have all 1512 nonzero coefficients past the knot,
# minimum margin 5.06 and residual 4.1e-7; scaling the coefficients and the
# intercept by 2 lowers the objective at the last point from 2.15e-4 to
# 9.1e-6. The test is sufficient, not necessary (quasi-complete separation,
# and separation that needs coordinates in the concave region, are not
# detected); it can only remove a certificate, never grant one. Returns a
# logical per column.
.glm_mcp_unbounded_descent <- function(x, y, weights, spec, lambda, beta_std, beta, gamma, pf) {
  beta_std <- as.matrix(beta_std); nl <- ncol(beta_std)
  flag <- logical(nl)
  # logit, probit and cloglog only: with the log link mu = exp(eta) <= 1, so
  # the ray leaves the domain at a finite t and the deviance need not tend to
  # zero along it.
  if (!nl || !identical(spec$family$family, "binomial") || !spec$code %in% 3:5) return(flag)
  pos <- weights > 0
  if (!any(pos) || any(y[pos] != 0 & y[pos] != 1)) return(flag)
  one <- y[pos] == 1
  if (all(one) || !any(one)) return(flag)
  pfv <- if (is.null(pf)) rep(1, nrow(beta_std)) else pf
  beta <- as.matrix(beta)
  for (j in seq_len(nl)) {
    b <- beta_std[, j]
    U <- which(b != 0 & (pfv == 0 | abs(b) >= gamma * lambda[j] * pfv))
    if (!length(U)) next
    v <- as.numeric(x[, U, drop = FALSE] %*% beta[U, j])[pos]
    if (!all(is.finite(v))) next
    if (min(v[one]) - max(v[!one]) > 1e-10 * max(abs(v))) flag[j] <- TRUE
  }
  flag
}

# Generalized-lasso solutions used as the optional LLA start for genmcp. The
# fit uses the same raw scale, family, weights, offset and lambdas, so each
# column starts LLA at the convex solution of the same lambda. Columns the
# convex path did not return are NaN and the C++ path skips them.
.genmcp_convex_start <- function(lla_start, x, y, family, D, lambda, tol,
                                 control, dots) {
  if (lla_start != "convex")
    return(list(beta = matrix(0, 0, 0), a0 = numeric(0)))
  keep <- intersect(names(dots), c("weights", "offset"))
  fit <- suppressWarnings(do.call(.sparsenal_fit, c(list(x = x, y = y, family = family,
    penalty = "genlasso", D = D, gamma = 0, lambda = lambda, tol = tol,
    control = control), dots[keep])))
  beta <- matrix(NaN, ncol(D), length(lambda)); a0 <- rep(NaN, length(lambda))
  j <- match(fit$lambda, lambda)
  beta[, j] <- as.matrix(fit$beta)
  a0[j] <- if (is.null(fit$a0)) 0 else fit$a0
  list(beta = beta, a0 = a0)
}

# sieve = "auto" routing for the generalized lasso (gamma = 0). AS certifies a
# working set through one recovered dual (min-norm least squares on the dropped
# rows). That dual is the unique one only when D has full row rank; on graphs
# with cycles (grids, kNN, complete graphs) other duals exist, the recovered one
# can exceed lambda at an optimal point, and AS grows redundant working sets
# (2.4 to 2.8 times slower than the full solve on 32 x 32 grids with n = 200).
# m < p is necessary for full row rank when D 1 = 0, which holds for chains,
# trees and trend filters and fails for grids. AS also has to be wide to pay:
# on chains it loses 1.5 to 2 times at n = 1600, p = 196 and n = 800, p = 1024,
# and wins at p > 2n (1.1 to 40 times across chains and trend filters).
.genlasso_auto_sieve <- function(D, n, nlambda) {
  nlambda >= 30 && nrow(D) < ncol(D) && ncol(D) > 2 * n
}

# Active-set polish of a fitted generalized-lasso path (inst/include/genlasso_polish.h).
# A point is replaced only when the polished point passes the original KKT
# certificate at tol and lowers the original objective. code = -1L is the raw
# Gaussian objective without intercept; x = NULL is the signal approximator.
# `hints`: NULL or a list with one element per lambda, NULL or a numeric
# matrix of dual candidates [z1; z2] (columns, sign g + z1 + D'z2 = 0) for the
# polish of an uncertified point (genlasso_polish_one).
# `accept_any = TRUE` (duality-gap refinement, R/genlasso-gap.R) accepts the
# lowest-objective candidate that passes the certificate even when it does
# not lower the objective (the caller decides by the gap); kkt <= tol points
# are then polished as well when kkt is passed as Inf.
.genlasso_polish <- function(beta, a0, kkt, lambda, x, y, D, gamma, tol, code = -1L,
                             theta = 0, var_power = 0, weights = NULL, offset = NULL,
                             hints = NULL, accept_any = FALSE) {
  beta <- as.matrix(beta); nl <- ncol(beta)
  if (nl == 0L) return(list(beta = beta, a0 = a0, kkt = kkt, polished = logical(0)))
  n <- if (is.null(x)) ncol(D) else nrow(x)
  if (is.null(weights)) weights <- rep(1, n)
  if (is.null(offset)) offset <- rep(0, n)
  Dc <- methods::as(D, "CsparseMatrix")
  args <- list(y = as.double(y), weights = as.double(weights), offset = as.double(offset),
               code = as.integer(code), theta = as.double(theta), var_power = as.double(var_power),
               D = Dc, lambda = as.double(lambda), gamma = as.double(gamma), beta = beta,
               a0 = as.double(a0), tol = as.double(tol),
               kkt0 = as.double(rep_len(if (length(kkt)) kkt else NA_real_, nl)),
               hints = if (is.null(hints)) list() else hints, accept_any = isTRUE(accept_any))
  res <- if (is.null(x)) do.call(genlasso_polish_dense_cpp, c(list(A = matrix(0, 1, 1)), args, identity = TRUE))
         else if (methods::is(x, "sparseMatrix")) do.call(genlasso_polish_sparse_cpp, c(list(A = methods::as(x, "CsparseMatrix")), args))
         else do.call(genlasso_polish_dense_cpp, c(list(A = as.matrix(x)), args))
  keep <- res$accepted == 1L
  kkt[keep] <- res$kkt[keep]
  list(beta = res$beta, a0 = res$a0, kkt = kkt, polished = keep, dual_z2 = res$dual_z2,
       dual_z1 = res$dual_z1)
}

# Mark the points the duality-gap refinement replaced in the native
# diagnostics, whose solver route otherwise names only the engine.
.gl_tag_refined <- function(diag, refined, label = "duality-gap refinement") {
  if (is.null(diag) || !any(refined) || is.null(diag$algorithms) || nrow(diag) < length(refined)) return(diag)
  k <- which(refined)
  diag$algorithms[k] <- paste0(diag$algorithms[k], ifelse(nzchar(diag$algorithms[k]), " + ", ""),
                               label)
  diag
}

# Dual hints z2 (m x nl) for the duality gap: the engine's duals, replaced by
# the polish's at the points it replaced.
.genlasso_gap_hints <- function(engine_z2, pol, m) {
  nl <- length(pol$polished)
  z2 <- if (is.matrix(engine_z2) && nrow(engine_z2) == m && ncol(engine_z2) >= nl)
    engine_z2[, seq_len(nl), drop = FALSE] else matrix(NaN, m, nl)
  if (any(pol$polished) && is.matrix(pol$dual_z2))
    z2[, pol$polished] <- pol$dual_z2[, pol$polished, drop = FALSE]
  z2
}

# Relative duality gap of the scaled Gaussian lasso at beta (no penalty
# factor), the R counterpart of lasso_duality_gap() in
# inst/include/lasso_certificate.h, used by engine = "r". With r = A beta - b,
# g = A'r and theta = min(1, lambda / max|g|), xi = theta r is dual feasible and
#   P(beta) - D(xi) = 1/2 (1 - theta)^2 ||r||^2 + sum_j (lambda |beta_j| + theta beta_j g_j),
# a sum of nonnegative terms bounding P(beta) - min P; returned relative to P(beta).
.lasso_relative_gap <- function(A, b, beta, lambda) {
  r <- drop(A %*% beta) - b
  g <- drop(crossprod(A, r))
  m <- max(abs(g), 0)
  theta <- if (m > lambda) lambda / m else 1
  primal <- sum(r^2) / 2 + lambda * sum(abs(beta))
  gap <- (1 - theta)^2 * sum(r^2) / 2 + sum(pmax(lambda * abs(beta) + theta * beta * g, 0))
  if (primal > 0) gap / primal else if (gap == 0) 0 else Inf
}
