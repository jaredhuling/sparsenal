#' Fit a sparse Huber regression model
#'
#' Fits a convex Huber regression objective with a lasso, generalized-lasso,
#' group-lasso, or grouped-analysis penalty. A fit can use a supplied raw penalty
#' and Huber threshold, or estimate
#' a response scale from a training-only split and derive both quantities.
#'
#' @param x A finite real numeric matrix or sparse Matrix with observations in
#'   rows and predictors in columns.
#' @param y A finite numeric response vector.
#' @param penalty One of `"lasso"`, `"genlasso"`, `"group"`, or `"groupfused"`,
#'   or their minimax concave (MCP) forms `"mcp"`, `"genmcp"`, `"groupmcp"`, and
#'   `"groupfusedmcp"`. The lasso and group lasso use `D = I`. Grouped fusion
#'   applies an L2 norm to each declared block of analysis coefficients
#'   `D %*% beta`. An MCP penalty replaces `lambda * q_g * t` for a block norm
#'   `t` by `lambda * q_g * t - c_g * t^2 / (2 * gamma)` up to the knot
#'   `gamma * lambda * q_g / c_g` and by its value there beyond it, so its slope
#'   at zero equals the convex penalty's. For `"mcp"`, `c_j` is the weighted sum of squares of column `j`,
#'   centered at the weighted mean when `intercept = TRUE`, so `gamma` refers to standardized
#'   coefficients; for `"genmcp"` and `"groupfusedmcp"` every `c_g` is the mean of these
#'   column sums of squares, `n_X`, as in [sparsenal()]'s `"genmcp"` (for an
#'   identity design without intercept and unit weights `n_X = 1` and the knot
#'   is `gamma * lambda * q_g`; before November 2026 they used the sum of the
#'   weights). For `"groupmcp"`, `c_g` is the mean of `c_j` over the columns of
#'   group `g`, so singleton groups reproduce `"mcp"` (before November 2026 it was
#'   the sum of the weights).
#'   The MCP objective is nonconvex. It is fitted by local linear approximation:
#'   a sequence of weighted convex fits, each audited as above, that ends at a
#'   stationary point. The point depends on the start, so a fit follows a fixed
#'   path of penalties from `level = 0.1` (or `level`, if larger) down to
#'   `level` through `0.03, 0.01, 0.003, 0.001, ...`, as [cv_robust()] does;
#'   with explicit `lambda` the path is `lambda * c(100, 30, 10, 3, 1)`.
#'   `nonconvex` in the result records the stages and the objective.
#'   The TWIN forms `"twin.a"`, `"twin.b"`, `"gentwin.a"`, `"gentwin.b"`,
#'   `"grouptwin.a"`, `"grouptwin.b"`, `"groupfusedtwin.a"`, and
#'   `"groupfusedtwin.b"` replace `lambda * q_g * t` by
#'   `lambda * (tau_g / 2) * q_g * rho(t; tau_g)`, with `rho` the two-mountains
#'   shape (rising to its peak 1 at `tau_g`, slope `2 / tau_g` at zero), so the
#'   slope at zero again equals the convex penalty's. They are fitted by
#'   majorize-minimize stages, each a convex fit audited as above with
#'   quadratic terms for blocks past `tau_g`, along the same path as the MCP
#'   forms; `nonconvex$stationarity` reports the proximal stationarity residual,
#'   which must be at most `audit_tol`.
#' @param standardize whether the columns of `x` are scaled to standard
#'   deviation 1 before the penalty is applied (default `TRUE`), as in
#'   [sparsenal()]. The coefficients are returned on the original scale, while
#'   `lambda`, the group norms and the check of optimality refer to the
#'   standardized columns. In [cv_robust()] the standard deviations are computed
#'   once from all rows. A penalty on `D` always applies to the original scale.
#'   Fits with columns of very different sizes and `standardize = FALSE` can be
#'   slow.
#' @param ... not used. An unknown argument is an error.
#' @param gamma MCP concavity parameter, greater than one; used only by the
#'   MCP penalties.
#' @param tau TWIN location parameter. For `"twin.a"` and `"twin.b"` it refers to
#'   standardized coefficients (default 0.15). The structured TWIN penalties
#'   require it, in the units of `D %*% beta`. [cv_robust()] accepts several
#'   values and selects the pair of `level` and `tau` with the smallest
#'   cross-validated loss.
#' @param D A finite analysis matrix for `"genlasso"` or `"groupfused"`.
#'   Its supplied units are retained. Lasso and group lasso construct the identity.
#' @param groups Group labels, one per predictor, for `penalty = "group"`.
#'   Each predictor belongs to exactly one group.
#' @param d.groups Group labels, one per row of `D`, for `"groupfused"`.
#'   Rows with the same label share an L2 penalty, even when nonadjacent.
#' @param group.weights Nonnegative group weights. Defaults to the square root
#'   of each group size. Unnamed weights follow `levels(factor(groups))` or
#'   `levels(factor(d.groups))`; named weights are matched to those labels.
#'   A zero weight leaves that block unpenalized. These three group arguments
#'   are available only with the grouped penalties.
#' @param lambda A nonnegative raw-sum penalty coefficient. Supply it together with `delta`
#'   for explicit mode. In that mode the objective is
#'   `sum_i weights[i] * rho_delta(y[i] - a0 - x[i, ]' beta) +
#'   lambda * P(beta)`. For scalar penalties, `P(beta) = sum(abs(D %*% beta))`;
#'   for grouped penalties, `P(beta) = sum_g q_g * norm((D beta)_g, 2)`,
#'   where `q_g` is the group weight.
#'   A strictly decreasing vector of values fits a penalty path with the one
#'   `delta`: the result is then a `sparsenal_robust_path` (see Value). Each
#'   point starts from the last point that passed its audit and must pass the
#'   same original-Huber audit as a single fit at that `lambda`, so the path
#'   gives the fits of separate calls up to the solver tolerance, usually
#'   several times faster. For the MCP and TWIN forms the first point follows
#'   the fixed path of a single fit described under `penalty`, and each later
#'   point starts from the previous point's fit instead of its own fixed path,
#'   so a later point can reach a different stationary point than a single
#'   fit at that `lambda`.
#' @param delta A positive Huber threshold in response units. Supply it together
#'   with `lambda` for explicit mode.
#' @param level Positive scale-normalized penalty fraction used when `lambda`
#'   and `delta` are both omitted. The raw penalty becomes
#'   `n * scale * level`. A strictly decreasing vector fits a penalty path,
#'   as for a vector `lambda`, with one scale estimated once (the scale does
#'   not depend on `level`) and shared by every point, so `delta` is the same
#'   at every point and `lambda = n * scale * level`.
#' @param kappa Positive Huber threshold multiplier used in scale mode, where
#'   `delta = kappa * scale`. In cross-validation, one fixed value is shared by
#'   all values of `level`.
#' @param scale_pilot The pilot fit whose calibration residual MAD sets the
#'   scale. `"lad"` (default) follows a least-absolute-deviation path with the
#'   fit's penalty, at fractions of a pivotal penalty level (one that does not
#'   depend on the error scale), and takes the smallest calibration residual
#'   MAD along the path; it resists gross outliers in the response. `"gaussian"`
#'   is a least-squares pilot at `pilot_lambda`, whose scale can be
#'   inflated many times by contamination.
#' @param pilot_lambda Positive raw-sum Gaussian penalty for the scale pilot
#'   when `scale_pilot = "gaussian"`; ignored otherwise.
#'   The pilot uses the same analysis operator, groups, and weights as the fit.
#' @param seed Nonnegative integer seed for the training-only pilot/calibration
#'   split. The caller's random-number state is restored after split creation.
#' @param pilot_fraction Fraction of the training sample assigned to the pilot
#'   fit before applying the calibration minimum.
#' @param min_calibration Minimum number of calibration rows.
#' @param relative_floor Reject a residual MAD no larger than this fraction of
#'   the largest absolute deviation of training responses from their median.
#' @param intercept Whether to include an unpenalized intercept.
#' @param weights Optional finite nonnegative observation weights. Unequal or
#'   zero weights are supported only with explicit `lambda` and `delta`; the
#'   automatic scale workflow requires unit weights.
#' @param solver_tol Positive tolerance passed to the Gaussian augmented
#'   structured-penalty subsolver. It sets where the subsolver stops, not
#'   acceptance: every returned point must pass the original-Huber audit at
#'   `audit_tol`. The default is `options("sparsenal.robust_solver_tol")` when
#'   set, otherwise `1e-8`.
#' @param audit_tol Positive tolerance for the original-Huber KKT, primal-dual,
#'   augmentation-identity, and dual-feasibility checks.
#' @param max_outer Maximum outer iterations for the Gaussian subsolver.
#'   Fits share this budget across the initial solve, at most one
#'   precision refinement, and one fallback to exact-diagonal stabilization
#'   when the original Huber audit fails. Grouped fits may then refine the
#'   exact-diagonal z-form with tighter inner accuracy when that accuracy is
#'   not already requested by the process setting. Grouped fits use at most
#'   four native attempts in total. Scalar penalties may
#'   use the existing active-set polish before and after the native retries
#'   if budget remains; it adds no SSNAL outer
#'   iterations and must pass the original audit without increasing the objective.
#'   Grouped fits instead use a face polish after the first failed attempt and
#'   again after the last: Newton steps on the original Huber objective with
#'   the zero groups of the incumbent held at zero, followed by reconstruction
#'   of the penalty dual. It uses dense matrices of order `ncol(x)`, is skipped
#'   when these would be large, and is accepted under the same audit and
#'   objective conditions.
#'   Before any of these, a lasso or group lasso fit, or a fit whose `D` has
#'   linearly independent rows (one-dimensional fusion or trend filtering, up to
#'   2000 predictors), is solved by a semismooth Newton augmented Lagrangian
#'   method on a dense copy of the design. Its Newton systems have one unknown
#'   per selected predictor, also when most residuals exceed `delta`. The result
#'   is returned only if it passes the same audit. Otherwise a design with at
#'   least as many observations (of positive weight) as coefficients, and at most
#'   4000 coefficients, is solved by proximal Newton on the original Huber objective in the intercept
#'   and coefficients alone. On a fixed set of inliers the Huber loss is exactly
#'   quadratic, so each step is one penalized least-squares problem of order
#'   `ncol(x) + 1`. Its result is returned only if it passes the same audit;
#'   otherwise the sequence above runs. It uses no SSNAL outer iterations.
#'   `options(sparsenal.robust_direct = FALSE)` disables it.
#'   Otherwise, when `D` is the identity (`penalty = "lasso"` or `"group"`), the
#'   augmented problem is a weighted lasso or group lasso in the coefficients
#'   and outlier terms, and it is first solved by the corresponding Gaussian
#'   SSNAL engine on a dense copy of the augmentation (skipped above 1e9 bytes).
#'   Its result is returned only if it passes the same audit; otherwise the
#'   sequence above runs. `options(sparsenal.robust_separable = FALSE)`
#'   disables it.
#' @param max_inner Maximum inner iterations for the Gaussian subsolver.
#' @param dual_maxit Maximum iterations of the dual reconstruction after an optional
#'   scalar active-set polish. Other fits reuse the native penalty dual;
#'   `configuration$dual_maxit_used` records whether the limit was used.
#' @param projection_maxit Maximum conjugate-gradient iterations for the Huber
#'   dual-feasibility projection.
#'
#' @return For a single `lambda` or `level`, an object of class
#'   `sparsenal_robust_fit`. Numerical solver and
#'   original-Huber audit statuses are retained. Prediction is available only
#'   when the original-Huber audit passes. Huber fits do not support inference.
#'
#'   For a vector `lambda` or `level`, an object of class
#'   `sparsenal_robust_path` with `beta` (a predictor by point matrix whose
#'   column names are the formatted `lambda` values), `intercept`, `lambda`,
#'   `alpha` (the values of `level`, scale mode only), the shared `delta` and `scale_contract`, and
#'   per point `status`, `audit` (a list), `objective`, `outlier` (an
#'   observation by point matrix) and `seconds`; `fits` holds each point as a
#'   `sparsenal_robust_fit`. `coef()`, `predict()`, `plot()` and
#'   [sparsenal_diagnostics()] select points by fitted `lambda`; see
#'   [robust_path_methods].
#' @details
#' The sparse augmentation solves the Huber objective through a Gaussian
#' generalized-lasso or group-fusion subproblem. Acceptance is determined by a separate audit
#' of the original Huber objective, including stationarity, primal-dual gap,
#' augmentation identity, and dual feasibility. A Gaussian subsolver certificate
#' is recorded as an intermediate diagnostic and is not a Huber certificate.
#' The stationarity residual of each coefficient is divided by the weighted
#' root-mean-square of its column before it enters the relative KKT measure, so
#' the audit does not depend on the units of the predictors; the unscaled
#' maximum is kept in `audit$stationarity`.
#'
#' In scale mode, rows are split within the declared training sample. The
#' pilot fits use only pilot rows; a residual MAD uses only calibration rows.
#' With the default `scale_pilot = "lad"`, the pilot is a least-absolute-deviation
#' fit with the same penalty, along a path of fractions of a pivotal penalty level
#' (the level depends on the predictors but not on the error scale), and the
#' scale is the smallest calibration residual MAD along the path. This is a
#' training-only calibration heuristic, not a consistency guarantee under
#' arbitrary pilot bias or contamination. The calibration residuals also
#' contain the pilot's own prediction error, so `delta` can still be several
#' times the noise scale when the predictors are comparable to or more numerous
#' than the pilot rows, or when a large fraction of responses is contaminated (in
#' development checks with 25 percent of responses shifted far from the rest,
#' about two to five times with more rows than predictors and up to eight times
#' with fewer; the least-squares pilot of `scale_pilot = "gaussian"` gave ten to
#' twenty times). Supplying `delta` (with `lambda`), or choosing
#' `kappa` by [cv_robust()] with a grid of values, avoids relying on it. The
#' scale workflow uses unit
#' weights only. The solver and audit use sparse operators and do not construct
#' a dense `n` by `n` identity matrix. Their numerical checks are conditional
#' on the stated convex objective and tolerances; they do not make an inferential
#' claim.
#'
#' @examples
#' set.seed(7)
#' x <- matrix(rnorm(100 * 10), 100, 10)
#' y <- drop(x[, 1:3] %*% c(2, -1.5, 1)) + rt(100, df = 3)
#' y[1:8] <- y[1:8] + 15   # gross outliers
#' fit <- fit_robust(x, y, penalty = "lasso")
#' fit
#' coef(fit)[1:4]
#' @seealso [cv_robust()], [sparsenal_diagnostics()]
#' @export
fit_robust <- function(x, y, penalty = "lasso", D = NULL, lambda = NULL, delta = NULL, level = 0.01,
                       kappa = 1.345, scale_pilot = c("lad", "gaussian"),
                       pilot_lambda = 1, seed = 1L,
                       pilot_fraction = 0.5, min_calibration = 10L,
                       relative_floor = 1e-8, intercept = TRUE,
                       weights = NULL, solver_tol = getOption("sparsenal.robust_solver_tol", 1e-8),
                       audit_tol = 1e-6, max_outer = 1000L,
                       max_inner = 300L, dual_maxit = 5000L,
                       projection_maxit = 1000L, groups = NULL, d.groups = NULL,
                       group.weights = NULL, gamma = 3, tau = NULL, standardize = TRUE, ...) {
  call <- match.call()
  args <- .supplied_arguments(call, environment(), list(...), names(formals(fit_robust)))
  standardize <- args[["standardize"]]
  args <- .robust_arguments(args[names(args) != "standardize"])
  s <- .robust_standardization(args, standardize)
  if (!is.null(s)) args$x <- s$x
  fit <- .call_by_name(".fit_robust_fit", args)
  fit <- if (is.null(s)) `$<-`(fit, "standardize", FALSE) else .robust_unstandardize(fit, s)
  fit$call <- call
  fit
}

.fit_robust_fit <- function(x, y, penalty = c("lasso", "genlasso", "group", "groupfused",
                         "mcp", "genmcp", "groupmcp", "groupfusedmcp",
                         "twin.a", "twin.b", "gentwin.a", "gentwin.b", "grouptwin.a",
                         "grouptwin.b", "groupfusedtwin.a", "groupfusedtwin.b"), D = NULL,
                       lambda = NULL, delta = NULL, alpha = 0.01,
                       kappa = 1.345, scale_pilot = c("lad", "gaussian"),
                       pilot_lambda = 1, seed = 1L,
                       pilot_fraction = 0.5, min_calibration = 10L,
                       relative_floor = 1e-8, intercept = TRUE,
                       weights = NULL, solver_tol = getOption("sparsenal.robust_solver_tol", 1e-8),
                       audit_tol = 1e-6, max_outer = 1000L,
                       max_inner = 300L, dual_maxit = 5000L,
                       projection_maxit = 1000L, groups = NULL, d.groups = NULL,
                       group.weights = NULL, gamma = 3, tau = NULL) {
  penalty <- match.arg(penalty)
  nonconvex <- penalty %in% .robust_nonconvex_penalties()
  base <- if (nonconvex) .robust_nonconvex_base(penalty) else penalty
  if (penalty %in% names(.robust_mcp_base)) gamma <- .robust_scalar(gamma, "gamma", 1, strict = TRUE)
  tau <- .robust_check_tau(penalty, tau)
  # A base matrix x stays dense here (no copy of the caller's matrix): the
  # convex solves build their sparse design [1, x] from it once
  # (.robust_design_csc), and a sparse x as well was a further full copy (115 MB
  # at n = 10000, p = 1000, dense x 76 MB) held for the whole fit. The scale
  # pilot and the nonconvex fits take the sparse x they were written for (xs).
  input <- .robust_validate_x_y(x, y, keep_dense = TRUE); x <- input$x; y <- input$y
  xs <- function() .robust_as_csc(x)
  x_names <- input$x_names
  group_spec <- .robust_penalty_spec(x, base, D, groups, d.groups, group.weights)
  D <- group_spec$D
  solve <- if (group_spec$grouped) function(...) .robust_group_solve_exact(...,
    group_spec = group_spec) else .robust_solve
  scale_pilot <- match.arg(scale_pilot)
  # The pilot type is passed only when it is not the default, so the contract keeps
  # its positional signature.
  scale_fit <- function(...) do.call(.robust_scale_contract, c(list(...),
    if (group_spec$grouped) list(group_spec = group_spec),
    if (scale_pilot != "lad") list(pilot = scale_pilot)))
  alpha_path <- is.numeric(alpha) && length(alpha) > 1L
  alpha <- if (alpha_path) .robust_path_values(alpha, "alpha", strict = TRUE) else
    .robust_scalar(alpha, "alpha", 0, strict = TRUE)
  kappa <- .robust_scalar(kappa, "kappa", 0, strict = TRUE)
  seed <- .robust_integer(seed, "seed", 0L)
  pilot_lambda <- .robust_scalar(pilot_lambda, "pilot_lambda", 0, strict = TRUE)
  pilot_fraction <- .robust_scalar(pilot_fraction, "pilot_fraction", 0, strict = TRUE)
  if (pilot_fraction >= 1) stop("pilot_fraction must be less than one", call. = FALSE)
  min_calibration <- .robust_integer(min_calibration, "min_calibration", 1L)
  relative_floor <- .robust_scalar(relative_floor, "relative_floor", 0, strict = TRUE)
  solver_tol <- .robust_scalar(solver_tol, "solver_tol", 0, strict = TRUE)
  audit_tol <- .robust_scalar(audit_tol, "audit_tol", 0, strict = TRUE)
  max_outer <- .robust_integer(max_outer, "max_outer")
  max_inner <- .robust_integer(max_inner, "max_inner")
  dual_maxit <- .robust_integer(dual_maxit, "dual_maxit")
  projection_maxit <- .robust_integer(projection_maxit, "projection_maxit")
  if (!is.logical(intercept) || length(intercept) != 1L || is.na(intercept))
    stop("intercept must be TRUE or FALSE", call. = FALSE)
  if (is.null(weights)) weights <- rep(1, length(y))
  if (!is.numeric(weights) || is.complex(weights) || !is.null(dim(weights)) ||
      length(weights) != length(y) || anyNA(weights) || any(!is.finite(weights)) ||
      any(weights < 0) || !any(weights > 0))
    stop("weights must be finite, nonnegative, and have positive total", call. = FALSE)
  weights <- as.numeric(weights)
  explicit <- !is.null(lambda) || !is.null(delta)
  if (xor(is.null(lambda), is.null(delta)))
    stop("lambda and delta must be supplied together or both omitted", call. = FALSE)
  if (!explicit && any(weights != 1))
    stop("scale selection currently requires unit weights; supply explicit lambda and delta", call. = FALSE)

  scale_contract <- NULL
  if (explicit) {
    path <- is.numeric(lambda) && length(lambda) > 1L
    lambda <- if (path) .robust_path_values(lambda, "lambda") else
      .robust_scalar(lambda, "lambda", 0)
    delta <- .robust_scalar(delta, "delta", 0, strict = TRUE)
  } else {
    path <- alpha_path
    split <- .robust_make_split(seq_along(y), seed, pilot_fraction, min_calibration)
    # One scale for the whole path: the contract does not depend on alpha.
    scale_contract <- scale_fit(xs(), y, D, seq_along(y), split,
      pilot_lambda, alpha[1L], kappa, min_calibration, relative_floor, intercept)
    if (path) {
      scale_contract$alpha <- alpha
      scale_contract$lambda <- length(y) * scale_contract$scale * alpha
    }
    lambda <- scale_contract$lambda; delta <- scale_contract$delta
  }
  original <- x
  mapping <- if (base %in% c("genlasso", "groupfused") ||
                 (base == "group" && any(group_spec$group.weights == 0)))
    .robust_free_map(x, D, group_spec, intercept, weights)
  if (!is.null(mapping)) x <- mapping$x
  recover <- function(f, lam) if (is.null(mapping)) f else
    .robust_recover(f, mapping, original, y, group_spec, penalty, lam, delta, weights,
                    intercept, gamma, tau, audit_tol)
  controls <- list(solver_tol = solver_tol, audit_tol = audit_tol,
    max_outer = max_outer, max_inner = max_inner, dual_maxit = dual_maxit,
    projection_maxit = projection_maxit)
  solver_error <- function(e, lambda) list(beta = rep(NA_real_, ncol(x)), intercept = NA_real_,
    beta_full = NULL, outlier = NULL, fitted = NULL, residual = NULL,
    status = "solver_error",
    audit = NULL, storage = NULL, solver_seconds = NA_real_,
    gaussian_subsolver_certified = NA, gaussian_subsolver_kkt = NA_real_,
    gaussian_subsolver_objective = NA_real_, solver_algorithms = NULL,
    configuration = list(lambda = lambda, delta = delta, intercept = intercept,
      solver_tol = solver_tol, audit_tol = audit_tol), error = conditionMessage(e))
  # The single-fit object of one path point; the call is the path's.
  this_call <- match.call()
  fit_object <- function(solved, lambda, alpha, scale_contract) {
    names(solved$beta) <- x_names %||% paste0("V", seq_len(ncol(x)))
    structure(c(solved, list(call = this_call, penalty = penalty, D = D,
      groups = group_spec$groups, d.groups = group_spec$d.groups,
      group.weights = group_spec$group.weights, penalty_spec = group_spec,
      lambda = lambda, delta = delta, alpha = if (explicit) NULL else alpha,
      kappa = if (explicit) NULL else kappa, weights = weights,
      scale_mode = if (explicit) "explicit_raw" else "training_mad",
      scale_contract = scale_contract, x_names = x_names,
      gamma = if (penalty %in% names(.robust_mcp_base)) gamma else NULL, tau = tau,
      objective_scope = if (nonconvex) "weighted sum Huber loss plus raw-sum nonconvex (MCP or TWIN) analysis penalty" else
        "weighted sum Huber loss plus raw-sum convex analysis penalty",
      loss = "huber", inference = list(supported = FALSE,
        reason = "Huber inference is not implemented."),
      audit_limits = list(tolerance = audit_tol, type = "numerical original-Huber primal-dual audit; conditional certificate",
        global_optimum_claim = FALSE))), class = "sparsenal_robust_fit")
  }
  if (path) {
    t0 <- proc.time()[3]
    fits <- if (nonconvex) {
      x <- xs()
      setup <- .robust_nonconvex_setup(penalty, original, weights, intercept, group_spec, gamma, tau)
      .robust_nonconvex_lambda_path(x, y, D, lambda,
        if (explicit) c(100, 30, 10, 3, 1) else .robust_mcp_path_alphas(alpha[1L]) / alpha[1L],
        delta, weights, intercept, controls, setup$solver, setup$args)
    } else {
      workspace <- tryCatch(.robust_cv_workspace(x, y, D, delta, intercept, weights),
        error = function(e) NULL)
      .robust_convex_path(solve, x, y, D, lambda, delta, weights, intercept,
        controls, workspace)
    }
    seconds <- unname(proc.time()[3] - t0)
    fits <- lapply(seq_along(lambda), function(k) {
      f <- fits[[k]]
      if (inherits(f, "error")) f <- solver_error(f, lambda[k])
      sc <- scale_contract
      if (!is.null(sc)) { sc$alpha <- alpha[k]; sc$lambda <- lambda[k] }
      fit_object(recover(f, lambda[k]), lambda[k], alpha[k], sc)
    })
    labels <- .robust_path_names(lambda)
    beta <- matrix(vapply(fits, function(f) as.numeric(f$beta), numeric(ncol(x))),
      ncol(x), length(lambda), dimnames = list(names(fits[[1L]]$beta), labels))
    status <- vapply(fits, function(f) f$status, character(1))
    audit <- lapply(fits, function(f) f$audit)
    return(structure(list(beta = beta,
      intercept = stats::setNames(vapply(fits, function(f) as.numeric(f$intercept), numeric(1)), labels),
      lambda = lambda, alpha = if (explicit) NULL else alpha, delta = delta,
      kappa = if (explicit) NULL else kappa, status = status, audit = audit,
      objective = vapply(fits, function(f) f$nonconvex$objective %||% f$audit$objective %||% NA_real_, numeric(1)),
      free_recovery = !is.null(mapping),
      outlier = do.call(cbind, lapply(fits, function(f)
        if (is.null(f$outlier)) rep(NA_real_, length(y)) else f$outlier)),
      seconds = vapply(fits, function(f) as.numeric(f$solver_seconds %||% NA_real_), numeric(1)),
      path_seconds = seconds, fits = fits, call = this_call, penalty = penalty, D = D,
      groups = group_spec$groups, d.groups = group_spec$d.groups,
      group.weights = group_spec$group.weights, penalty_spec = group_spec,
      weights = weights, scale_mode = if (explicit) "explicit_raw" else "training_mad",
      scale_contract = scale_contract, x_names = x_names,
      gamma = if (penalty %in% names(.robust_mcp_base)) gamma else NULL, tau = tau,
      warm_start = if (nonconvex) paste("first point: the single-fit stage path;",
        "later points: started from the previous point") else
        "each point started from the last validated point; same audit as a single fit",
      loss = "huber", inference = list(supported = FALSE,
        reason = "Huber inference is not implemented."),
      audit_limits = list(tolerance = audit_tol, type = "numerical original-Huber primal-dual audit; conditional certificate",
        global_optimum_claim = FALSE)), class = "sparsenal_robust_path"))
  }
  solved <- if (nonconvex) {
    x <- xs()
    setup <- .robust_nonconvex_setup(penalty, original, weights, intercept, group_spec, gamma, tau)
    ratios <- if (explicit) c(100, 30, 10, 3, 1) else .robust_mcp_path_alphas(alpha) / alpha
    .robust_nonconvex_path(x, y, D, lambda * ratios, format(lambda * ratios, digits = 15), delta,
      weights, intercept, list(solver_tol = solver_tol, audit_tol = audit_tol,
        max_outer = max_outer, max_inner = max_inner, dual_maxit = dual_maxit,
        projection_maxit = projection_maxit), setup$solver, setup$args)
  } else tryCatch(solve(x, y, D, lambda, delta, weights, intercept,
    solver_tol, audit_tol, max_outer, max_inner, dual_maxit, projection_maxit),
    error = function(e) e)
  if (inherits(solved, "error")) {
    solved <- list(beta = rep(NA_real_, ncol(x)), intercept = NA_real_,
      beta_full = NULL, outlier = NULL, fitted = NULL, residual = NULL,
      status = "solver_error",
      audit = NULL, storage = NULL, solver_seconds = NA_real_,
      gaussian_subsolver_certified = NA, gaussian_subsolver_kkt = NA_real_,
      gaussian_subsolver_objective = NA_real_, solver_algorithms = NULL,
      configuration = list(lambda = lambda, delta = delta, intercept = intercept,
        solver_tol = solver_tol, audit_tol = audit_tol), error = conditionMessage(solved))
  }
  solved <- recover(solved, lambda)
  names(solved$beta) <- x_names %||% paste0("V", seq_len(ncol(x)))
  structure(c(solved, list(call = match.call(), penalty = penalty, D = D,
    groups = group_spec$groups, d.groups = group_spec$d.groups,
    group.weights = group_spec$group.weights, penalty_spec = group_spec,
    lambda = lambda, delta = delta, alpha = if (explicit) NULL else alpha,
    kappa = if (explicit) NULL else kappa, weights = weights,
    scale_mode = if (explicit) "explicit_raw" else "training_mad",
    scale_contract = scale_contract, x_names = x_names,
    gamma = if (penalty %in% names(.robust_mcp_base)) gamma else NULL, tau = tau,
    objective_scope = if (nonconvex) "weighted sum Huber loss plus raw-sum nonconvex (MCP or TWIN) analysis penalty" else
      "weighted sum Huber loss plus raw-sum convex analysis penalty",
    loss = "huber", inference = list(supported = FALSE,
      reason = "Huber inference is not implemented."),
    audit_limits = list(tolerance = audit_tol, type = "numerical original-Huber primal-dual audit; conditional certificate",
      global_optimum_claim = FALSE))), class = "sparsenal_robust_fit")
}

# Scale contracts shared by the runs of a kappa grid in cv_robust(); NULL outside one.
.robust_scale_memo <- new.env(parent = emptyenv())

.robust_cv_scale_fit <- function(contract) {
  function(x, y, D, training, split, pilot_lambda, alpha, kappa, ...) {
    store <- .robust_scale_memo$store
    if (is.null(store)) return(contract(x, y, D, training, split, pilot_lambda, alpha, kappa, ...))
    key <- paste(paste(training, collapse = ","), paste(split$pilot, collapse = ","),
      paste(split$calibration, collapse = ","), sep = "|")
    sc <- store[[key]]
    if (is.null(sc)) {
      sc <- contract(x, y, D, training, split, pilot_lambda, alpha, kappa, ...)
      assign(key, sc, envir = store)
    }
    sc$alpha <- alpha; sc$kappa <- kappa
    sc$delta <- kappa * sc$scale; sc$lambda <- length(training) * sc$scale * alpha
    sc
  }
}

#' Cross-validate a sparse Huber regression model
#'
#' Uses analysis-fold-only scale estimation and scores heldout predictions with
#' normalized Huber loss. Each analysis-fold scale is estimated once and shared
#' across the values of `level`.
#'
#' @param x A finite real numeric matrix or sparse Matrix, with observations in
#'   rows and predictors in columns.
#' @param y A finite numeric response vector.
#' @inheritParams fit_robust
#' @param penalty A convex, MCP, or TWIN penalty name; see [fit_robust()].
#'   Each fold fits the nonconvex penalties along the same fixed path as
#'   [fit_robust()]. With several `tau` values, the result also contains
#'   `tau_table`, `selected_tau`, and the per-`tau` runs.
#' @param D Analysis matrix for `"genlasso"` or `"groupfused"`; lasso and group
#'   lasso use the identity. Group arguments have the same meaning as in [fit_robust()].
#' @param level A vector of distinct positive scale-normalized penalty fractions,
#'   or `NULL` to start with `c(0.001, 0.003, 0.01, 0.03, 0.1)`.
#' @param ... not used. An unknown argument is an error.
#' @param reuse Reuse fold-local quadratic products and validated solutions
#'   across level values: each fold fits its convex level grid as one penalty
#'   path from the largest level down, as a vector `level` does in
#'   [fit_robust()], each fit starting from the last validated one in the
#'   solving route's own coordinates. Set `FALSE` for independent solves.
#' @param extend Maximum number of tuning-range extensions. The default, zero,
#'   retains the initial grid and reports its boundary status. Each extension
#'   adds two candidates beyond a unique eligible endpoint minimum. Failed
#'   endpoints, ties, and interior minima stop extension. Set `extend = 2L` for
#'   at most two rounds; weak penalties can increase runtime or fail the final audit.
#' @param kappa A positive Huber threshold multiplier shared by all level
#'   candidates, or a vector of distinct values. With several values every
#'   `kappa` is cross-validated on the same folds and the (`kappa`, `level`)
#'   pair (and `tau`, for TWIN grids) with the smallest held-out mean absolute
#'   error is selected; the result also contains `kappa_table`,
#'   `selected_kappa`, and the per-`kappa` runs. Choosing `kappa` this way does
#'   not rely on the scale pilot's `delta` (see [fit_robust()]).
#' @param measure Held-out criterion for the selection: `"huber"` (the
#'   normalized Huber loss below; default for one `kappa`) or `"absolute"`
#'   (mean absolute error; required and the default for a `kappa` grid, as the
#'   normalized Huber loss depends on `kappa`).
#' @param scale_pilot The scale pilot of each analysis set, as in [fit_robust()].
#' @param pilot_lambda Positive raw-sum Gaussian pilot penalty using the
#'   same penalty structure as each Huber fit, when `scale_pilot = "gaussian"`.
#' @param foldid Optional integer fold labels, one per observation.
#' @param nfolds Number of folds generated when `foldid` is `NULL`.
#' @param seed Nonnegative integer seed for generated folds and fold-local
#'   pilot/calibration splits. The caller's random-number state is restored.
#' @param pilot_fraction Fraction assigned to the fold-local pilot before the
#'   calibration minimum is applied.
#' @param min_calibration Minimum calibration sample size within each analysis
#'   fold.
#' @param relative_floor Reject residual MAD values too small relative to the
#'   largest absolute deviation of analysis-fold responses from their median.
#' @param intercept Whether to include an unpenalized intercept.
#' @param solver_tol Positive tolerance passed to each Gaussian augmented solver;
#'   the default is as for [fit_robust()].
#' @param audit_tol Positive tolerance for each original-Huber numerical audit.
#' @param max_outer Maximum outer iterations per augmented Gaussian fit,
#'   shared across the initial solve, at most one precision refinement,
#'   and one exact-diagonal stabilization fallback. The reuse-enabled
#'   full-training continuation shares one aggregate budget across its path.
#' @param max_inner Maximum inner iterations per augmented Gaussian fit.
#' @param dual_maxit Maximum dual-reconstruction iterations after optional
#'   scalar active-set polishing. Other fits recover the native penalty dual.
#' @param projection_maxit Maximum conjugate-gradient iterations for the dual
#'   feasibility projection.
#' @return An object of class `sparsenal_robust_cv`. Its ledger retains every
#'   fold-level status and score. A final training-data fit is formed only when
#'   a level is eligible in every fold. If its Huber audit fails, the fit is
#'   retained for diagnostics but coefficients and predictions are blocked. A
#'   thrown solver error is retained in `final_error` when `final_fit` is `NULL`.
#' @details The score is the observation-weighted mean of
#'   `rho_kappa((y_i - prediction_i) / scale_analysis)` over heldout rows.
#'   Outcomes and predictors from an assessment fold do not enter its scale or
#'   fitted coefficients. If any fold-level fit fails its original-Huber audit,
#'   that level is ineligible. No fallback level is selected when every level
#'   fails. The final scale is estimated from a fresh pilot/calibration split of
#'   the full training data. The final audit status is separate from level
#'   eligibility. With `reuse = TRUE`, when higher searched level values above
#'   the selected level are available, a bounded
#'   full-training continuation is run proactively within the shared outer
#'   budget. Each intermediate fit must pass its original-Huber audit before it
#'   can warm-start the next point. Only the selected-level target can be the
#'   final fit. If no higher searched level is available, the selected-level
#'   cold fit is run directly. `final_recovery` retains continuation attempts.
#'   `range` records the initial grid, extensions, and stopping reason. Bounded
#'   extension does not establish that the global tuning minimum was found.
#'   When the selected level is adjacent in the sorted grid to a level that
#'   failed the audit in some fold, a warning is issued and `selection_check`
#'   records the failed neighbors: no score exists on that side, so the
#'   selection may reflect numerical failures rather than prediction error.
#'   Inference is not supported.
#' @examples
#' set.seed(7)
#' x <- matrix(rnorm(100 * 10), 100, 10)
#' y <- drop(x[, 1:3] %*% c(2, -1.5, 1)) + rt(100, df = 3)
#' y[1:8] <- y[1:8] + 15   # gross outliers
#' cv <- cv_robust(x, y, penalty = "lasso", nfolds = 3, seed = 1)
#' cv
#' @seealso [fit_robust()], [sparsenal_diagnostics()]
#' @export
cv_robust <- function(x, y, penalty = "lasso", D = NULL, level = NULL,
                      kappa = 1.345, scale_pilot = c("lad", "gaussian"),
                      pilot_lambda = 1, foldid = NULL,
                      nfolds = 5L, seed = 1L, pilot_fraction = 0.5,
                      min_calibration = 10L, relative_floor = 1e-8,
                      intercept = TRUE, solver_tol = getOption("sparsenal.robust_solver_tol", 1e-8),
                      audit_tol = 1e-6, max_outer = 1000L,
                      max_inner = 300L, dual_maxit = 5000L,
                      projection_maxit = 1000L, groups = NULL, d.groups = NULL,
                      group.weights = NULL, reuse = TRUE,
                      extend = 0L, gamma = 3, tau = NULL, measure = NULL, standardize = TRUE, ...) {
  call <- match.call()
  args <- .supplied_arguments(call, environment(), list(...), names(formals(cv_robust)))
  standardize <- args[["standardize"]]
  args <- .robust_arguments(args[names(args) != "standardize"], cv = TRUE)
  s <- .robust_standardization(args, standardize)
  if (!is.null(s)) args$x <- s$x
  fit <- .call_by_name(".cv_robust_fit", args)
  fit <- if (is.null(s)) `$<-`(fit, "standardize", FALSE) else .robust_unstandardize(fit, s)
  fit$call <- call
  fit
}

.cv_robust_fit <- function(x, y, penalty = c("lasso", "genlasso", "group", "groupfused",
                        "mcp", "genmcp", "groupmcp", "groupfusedmcp",
                        "twin.a", "twin.b", "gentwin.a", "gentwin.b", "grouptwin.a",
                        "grouptwin.b", "groupfusedtwin.a", "groupfusedtwin.b"), D = NULL,
                      alpha = NULL,
                      kappa = 1.345, scale_pilot = c("lad", "gaussian"),
                      pilot_lambda = 1, foldid = NULL,
                      nfolds = 5L, seed = 1L, pilot_fraction = 0.5,
                      min_calibration = 10L, relative_floor = 1e-8,
                      intercept = TRUE, solver_tol = getOption("sparsenal.robust_solver_tol", 1e-8),
                      audit_tol = 1e-6, max_outer = 1000L,
                      max_inner = 300L, dual_maxit = 5000L,
                      projection_maxit = 1000L, groups = NULL, d.groups = NULL,
                       group.weights = NULL, reuse = TRUE,
                       extend = 0L, gamma = 3, tau = NULL, measure = NULL) {
  penalty <- match.arg(penalty)
  if (!is.numeric(kappa) || !length(kappa) || anyNA(kappa) || any(!is.finite(kappa)) ||
      any(kappa <= 0) || anyDuplicated(kappa))
    stop("kappa must contain distinct positive finite values", call. = FALSE)
  if (is.null(measure)) measure <- if (length(kappa) > 1L) "absolute" else "huber"
  measure <- match.arg(measure, c("huber", "absolute"))
  if (length(kappa) > 1L && measure != "absolute")
    stop("a kappa grid is selected by measure = 'absolute'", call. = FALSE)
  if (length(kappa) > 1L) {
    # A kappa grid: the same folds and pilots for every kappa. The normalized
    # Huber score depends on kappa, so candidates are compared by the
    # held-out mean absolute error, which does not.
    call <- match.call(); runs <- vector("list", length(kappa))
    # The scale contracts do not depend on kappa: each is computed once, for the
    # first kappa, and reused with delta and lambda rescaled (.robust_cv_scale_fit).
    .robust_scale_memo$store <- new.env(parent = emptyenv())
    on.exit(.robust_scale_memo$store <- NULL, add = TRUE)
    for (i in seq_along(kappa)) {
      call$kappa <- kappa[i]; call$measure <- "absolute"
      runs[[i]] <- eval(call, parent.frame())
    }
    best <- vapply(runs, function(r) if (is.finite(r$selected_alpha))
      min(r$cv_table$mean_absolute_error, na.rm = TRUE) else Inf, numeric(1))
    k <- which.min(best)
    out <- runs[[k]]
    out$kappa_table <- data.frame(kappa = kappa, selected_alpha = vapply(runs,
      function(r) r$selected_alpha, numeric(1)), selected_tau = vapply(runs,
      function(r) if (is.null(r$selected_tau)) NA_real_ else r$selected_tau, numeric(1)),
      mean_absolute_error = best, selected = seq_along(kappa) == k)
    out$selected_kappa <- if (is.finite(best[k])) kappa[k] else NA_real_
    out$kappa_runs <- runs
    out$call <- match.call()
    return(out)
  }
  nonconvex <- penalty %in% .robust_nonconvex_penalties()
  base <- if (nonconvex) .robust_nonconvex_base(penalty) else penalty
  if (penalty %in% names(.robust_mcp_base)) gamma <- .robust_scalar(gamma, "gamma", 1, strict = TRUE)
  tau <- .robust_check_tau(penalty, tau, allow_grid = TRUE)
  if (length(tau) > 1L) {
    # A TWIN tau grid: the same folds and pilots for every tau, and the
    # (alpha, tau) pair with the smallest cross-validated loss is selected.
    call <- match.call(); runs <- vector("list", length(tau))
    for (i in seq_along(tau)) {
      call$tau <- tau[i]
      runs[[i]] <- eval(call, parent.frame())
    }
    column <- if (measure == "absolute") "mean_absolute_error" else "mean_normalized_huber"
    best <- vapply(runs, function(r) if (is.finite(r$selected_alpha))
      min(r$cv_table[[column]], na.rm = TRUE) else Inf, numeric(1))
    k <- which.min(best)
    out <- runs[[k]]
    out$tau_table <- data.frame(tau = tau, selected_alpha = vapply(runs,
      function(r) r$selected_alpha, numeric(1)), best, selected = seq_along(tau) == k)
    names(out$tau_table)[3L] <- column
    out$selected_tau <- if (is.finite(best[k])) tau[k] else NA_real_
    out$tau_runs <- runs
    out$call <- match.call()
    return(out)
  }
  input <- .robust_validate_x_y(x, y); x <- input$x; y <- input$y
  x_names <- input$x_names
  group_spec <- .robust_penalty_spec(x, base, D, groups, d.groups, group.weights)
  D <- group_spec$D
  solve <- if (group_spec$grouped) function(...) .robust_group_solve_exact(...,
    group_spec = group_spec) else .robust_solve
  scale_pilot <- match.arg(scale_pilot)
  # The pilot type is passed only when it is not the default, so the contract keeps
  # its positional signature.
  scale_fit <- .robust_cv_scale_fit(function(...) do.call(.robust_scale_contract, c(list(...),
    if (group_spec$grouped) list(group_spec = group_spec),
    if (scale_pilot != "lad") list(pilot = scale_pilot))))
  extension_limit <- .robust_integer(extend, "extend", 0L)
  alpha_spec <- .robust_cv_alpha_grid(alpha)
  alpha <- initial_alpha <- alpha_spec$alpha
  if (!is.logical(reuse) || length(reuse) != 1L || is.na(reuse))
    stop("reuse must be TRUE or FALSE", call. = FALSE)
  kappa <- .robust_scalar(kappa, "kappa", 0, strict = TRUE)
  pilot_lambda <- .robust_scalar(pilot_lambda, "pilot_lambda", 0, strict = TRUE)
  seed <- .robust_integer(seed, "seed", 0L)
  nfolds <- .robust_integer(nfolds, "nfolds", 2L)
  pilot_fraction <- .robust_scalar(pilot_fraction, "pilot_fraction", 0, strict = TRUE)
  if (pilot_fraction >= 1) stop("pilot_fraction must be less than one", call. = FALSE)
  min_calibration <- .robust_integer(min_calibration, "min_calibration", 1L)
  relative_floor <- .robust_scalar(relative_floor, "relative_floor", 0, strict = TRUE)
  solver_tol <- .robust_scalar(solver_tol, "solver_tol", 0, strict = TRUE)
  audit_tol <- .robust_scalar(audit_tol, "audit_tol", 0, strict = TRUE)
  max_outer <- .robust_integer(max_outer, "max_outer")
  max_inner <- .robust_integer(max_inner, "max_inner")
  dual_maxit <- .robust_integer(dual_maxit, "dual_maxit")
  projection_maxit <- .robust_integer(projection_maxit, "projection_maxit")
  if (!is.logical(intercept) || length(intercept) != 1L || is.na(intercept))
    stop("intercept must be TRUE or FALSE", call. = FALSE)
  n <- length(y)
  if (nfolds > n) stop("nfolds cannot exceed the number of observations", call. = FALSE)
  # MCP fits follow the fixed alpha path in each fold (R/robust-nonconvex.R),
  # sharing that fold's solved path points across the alpha grid.
  check_free <- base %in% c("genlasso", "groupfused") ||
                (base == "group" && any(group_spec$group.weights == 0))
  mcp_caches <- list()
  mcp_fit <- function(rows, alpha_target, lambda_scale, delta, cache, work) {
    setup <- .robust_nonconvex_setup(penalty, x[rows, , drop = FALSE], rep(1, length(rows)),
      intercept, group_spec, gamma, tau)
    path <- .robust_mcp_path_alphas(alpha_target)
    .robust_nonconvex_path(work, y[rows], D, lambda_scale * path,
      format(path, digits = 15), delta, rep(1, length(rows)), intercept,
      list(solver_tol = solver_tol, audit_tol = audit_tol, max_outer = max_outer,
        max_inner = max_inner, dual_maxit = dual_maxit, projection_maxit = projection_maxit),
      setup$solver, setup$args, cache)
  }
  if (is.null(foldid)) {
    foldid <- .robust_seed_run(seed, function() sample(rep(seq_len(nfolds), length.out = n)))
  } else {
    if (!is.numeric(foldid) || is.complex(foldid) || !is.null(dim(foldid)) ||
        length(foldid) != n || anyNA(foldid) || any(!is.finite(foldid)) ||
        any(foldid != floor(foldid)))
      stop("foldid must contain one finite integer label per row", call. = FALSE)
    if (any(abs(foldid) > .Machine$integer.max))
      stop("foldid labels must fit in R's integer range", call. = FALSE)
    foldid <- as.integer(foldid)
  }
  folds <- sort(unique(foldid))
  if (length(folds) < 2L) stop("foldid must contain at least two folds", call. = FALSE)
  if (seed > .Machine$integer.max - length(folds) - 1L)
    stop("seed must leave room for the per-fold pilot split seeds", call. = FALSE)
  partitions <- lapply(seq_along(folds), function(k) {
    assessment <- which(foldid == folds[k]); analysis <- which(foldid != folds[k])
    split <- .robust_make_split(analysis, seed + k, pilot_fraction, min_calibration)
    list(fold = folds[k], analysis = analysis, assessment = assessment, split = split)
  })
  ledger <- list(); scale_contracts <- vector("list", length(folds))
  fold_fits <- vector("list", length(folds))
  predictions <- matrix(NA_real_, nrow = n, ncol = length(alpha),
    dimnames = list(NULL, format(alpha, digits = 17, trim = TRUE)))
  pending <- seq_along(alpha); extension_count <- 0L; extension_log <- list()
  repeat {
  for (k in seq_along(partitions)) {
    part <- partitions[[k]]; an <- part$analysis; va <- part$assessment
    sc <- scale_contracts[[k]]
    if (is.null(sc)) sc <- tryCatch(scale_fit(x, y, D, an, part$split,
      pilot_lambda, alpha[1L], kappa, min_calibration, relative_floor, intercept),
      error = function(e) e)
    if (inherits(sc, "error")) {
      scale_contracts[[k]] <- list(fold = folds[k], status = "scale_failure",
        analysis_rows = an, assessment_rows = va, error = conditionMessage(sc))
      fold_fits[[k]] <- lapply(alpha, function(a) list(alpha = a,
        status = "scale_failure", error = conditionMessage(sc)))
      for (j in pending) ledger[[length(ledger) + 1L]] <- data.frame(
        fold = folds[k], alpha = alpha[j], scale = NA_real_, delta = NA_real_,
        lambda = NA_real_, n_validation = length(va), validation_score = NA_real_,
        validation_absolute_error = NA_real_, status = "scale_failure", huber_audit_passed = FALSE,
        error = conditionMessage(sc), stringsAsFactors = FALSE)
      next
    }
    sc$analysis_rows <- an; sc$assessment_rows <- va
    sc$alpha_grid <- alpha; sc$lambda_by_alpha <- length(an) * sc$scale * alpha
    scale_contracts[[k]] <- sc
    if (is.null(fold_fits[[k]])) fold_fits[[k]] <- vector("list", length(alpha)) else
      length(fold_fits[[k]]) <- length(alpha)
    fold_x <- x[an, , drop = FALSE]
    mapping <- if (check_free) .robust_free_map(fold_x, D, group_spec, intercept, NULL)
    work <- if (is.null(mapping)) fold_x else mapping$x
    if (!is.null(mapping)) {
      work <- .robust_as_csc(work)
    }
    workspace <- if (reuse && !nonconvex) .robust_cv_workspace(work, y[an],
      D, sc$delta, intercept) else NULL
    if (nonconvex && (length(mcp_caches) < k || is.null(mcp_caches[[k]])))
      mcp_caches[[k]] <- new.env(parent = emptyenv())
    # Convex fits: the pending alphas as one decreasing path within the fold
    # (R/robust-path.R), started from the validated fit at the nearest larger
    # alpha already in the fold (extension rounds), and without starts when
    # reuse = FALSE.
    path_fits <- NULL
    if (!nonconvex) {
      order_j <- pending[order(alpha[pending], decreasing = TRUE)]
      done <- setdiff(seq_along(alpha), pending)
      done <- done[vapply(done, function(j) isTRUE(fold_fits[[k]][[j]]$audit$valid), logical(1)) &
        alpha[done] > alpha[order_j[1L]]]
      previous <- if (length(done)) fold_fits[[k]][[done[which.min(alpha[done])]]] else NULL
      path_fits <- vector("list", length(alpha))
      path_fits[order_j] <- .robust_convex_path(solve, work, y[an], D,
        sc$lambda_by_alpha[order_j], sc$delta, rep(1, length(an)), intercept,
        list(solver_tol, audit_tol, max_outer, max_inner, dual_maxit, projection_maxit),
        workspace, if (is.null(workspace) || !is.null(mapping)) NULL else previous)
    }
    for (j in pending) {
      lambda_j <- sc$lambda_by_alpha[j]
      fit <- if (nonconvex) mcp_fit(an, alpha[j], length(an) * sc$scale, sc$delta,
        mcp_caches[[k]], work) else path_fits[[j]]
      if (!is.null(mapping))
        fit <- .robust_recover(fit, mapping, fold_x, y[an], group_spec, penalty, lambda_j, sc$delta,
                               rep(1, length(an)), intercept, gamma, tau, audit_tol)
      if (inherits(fit, "error")) {
        fold_fits[[k]][[j]] <- list(alpha = alpha[j], status = "solver_error",
          beta = NULL, intercept = NA_real_, audit = NULL, error = conditionMessage(fit))
        score <- absolute <- NA_real_; status <- "solver_error"; passed <- FALSE
        error_text <- conditionMessage(fit)
      } else {
        fit$beta <- stats::setNames(fit$beta, x_names %||% paste0("V", seq_len(ncol(x))))
        fold_fits[[k]][[j]] <- c(fit, list(alpha = alpha[j], lambda = lambda_j))
        status <- fit$status; passed <- identical(status, "validated_numerically")
        error_text <- if (passed) "" else "original-Huber audit did not pass"
        if (passed) {
          pred <- .robust_predict_values(fit, x[va, , drop = FALSE])
          predictions[va, j] <- pred
          score <- mean(.robust_huber_loss((y[va] - pred) / sc$scale, kappa))
          absolute <- mean(abs(y[va] - pred))
        } else score <- absolute <- NA_real_
      }
      ledger[[length(ledger) + 1L]] <- data.frame(fold = folds[k], alpha = alpha[j],
        scale = sc$scale, delta = sc$delta, lambda = lambda_j,
        n_validation = length(va), validation_score = score,
        validation_absolute_error = absolute, status = status,
        huber_audit_passed = passed, error = error_text, stringsAsFactors = FALSE)
    }
  }
  ledger_table <- do.call(rbind, ledger); rownames(ledger_table) <- NULL
  cv_table <- do.call(rbind, lapply(seq_along(alpha), function(j) {
    z <- ledger_table[ledger_table$alpha == alpha[j], , drop = FALSE]
    ok <- is.finite(z$validation_score) & z$huber_audit_passed
    eligible <- nrow(z) == length(folds) && all(ok)
    data.frame(alpha = alpha[j], mean_normalized_huber = if (eligible)
      sum(z$validation_score * z$n_validation) / sum(z$n_validation) else NA_real_,
      mean_absolute_error = if (eligible) sum(z$validation_absolute_error * z$n_validation) /
        sum(z$n_validation) else NA_real_,
      successful_folds = sum(ok), total_folds = length(folds), eligible = eligible)
  }))
  criterion <- if (measure == "absolute") cv_table$mean_absolute_error else
    cv_table$mean_normalized_huber
  range_decision <- .robust_cv_alpha_extension(alpha,
    criterion, cv_table$eligible,
    ifelse(cv_table$eligible, "validated_numerically", "numerical_failure"),
    extension_count, extension_limit, alpha_spec$source,
    extend_explicit = extension_limit > 0L)
  extension_log[[length(extension_log) + 1L]] <- range_decision
  extra <- range_decision$proposed_candidates
  if (!length(extra)) break
  pending <- length(alpha) + seq_along(extra)
  alpha <- c(alpha, extra)
  predictions <- cbind(predictions, matrix(NA_real_, nrow = n, ncol = length(extra),
    dimnames = list(NULL, format(extra, digits = 17, trim = TRUE))))
  extension_count <- extension_count + 1L
  }
  ledger <- ledger_table
  range_decision$initial_alpha <- initial_alpha
  range_decision$extensions <- extension_count
  range_decision$history <- extension_log
  criterion <- if (measure == "absolute") cv_table$mean_absolute_error else
    cv_table$mean_normalized_huber
  eligible <- which(cv_table$eligible & is.finite(criterion))
  selected_alpha <- if (length(eligible))
    cv_table$alpha[eligible[which.min(criterion[eligible])]] else NA_real_
  selection_check <- .robust_cv_failure_adjacency(cv_table$alpha, cv_table$eligible,
    selected_alpha)
  if (selection_check$adjacent_failed)
    warning(sprintf(paste0("The selected alpha (%s) is adjacent to alpha %s, which failed the ",
      "original-Huber audit in at least one fold. The cross-validation minimum may lie among ",
      "those penalties, so the selection may reflect numerical failures rather than ",
      "prediction error; see cv_table and selection_check."),
      format(selected_alpha), paste(format(selection_check$failed_neighbors), collapse = ", ")),
      call. = FALSE)
  final_fit <- NULL; final_scale <- NULL; final_error <- ""
  final_recovery <- NULL
  if (is.finite(selected_alpha)) {
    final_split <- .robust_make_split(seq_len(n), seed + length(folds) + 1L,
      pilot_fraction, min_calibration)
    final_scale <- tryCatch(scale_fit(x, y, D, seq_len(n), final_split,
      pilot_lambda, selected_alpha, kappa, min_calibration, relative_floor, intercept),
      error = function(e) e)
    if (inherits(final_scale, "error")) {
      final_error <- conditionMessage(final_scale); final_scale <- NULL
    } else {
      mapping <- if (check_free) .robust_free_map(x, D, group_spec, intercept, NULL)
      work <- if (is.null(mapping)) x else .robust_as_csc(mapping$x)
      if (nonconvex) {
        attempt <- mcp_fit(seq_len(n), selected_alpha, n * final_scale$scale,
          final_scale$delta, new.env(parent = emptyenv()), work)
      } else if (reuse && any(alpha > selected_alpha)) {
        # Start a full-training path before a cold selected-alpha solve can
        # consume the shared budget. The helper represents this as an actual
        # unstarted state (`initial = NULL`), not fabricated solver telemetry.
        final_recovery <- .robust_final_recover(NULL, solve, work, y, D,
          alpha, selected_alpha, final_scale, intercept, solver_tol, audit_tol,
          max_outer, max_inner, dual_maxit, projection_maxit)
        attempt <- final_recovery$fit
      } else {
        attempt <- tryCatch(solve(work, y, D, final_scale$lambda,
          final_scale$delta, rep(1, n), intercept, solver_tol, audit_tol,
          max_outer, max_inner, dual_maxit, projection_maxit), error = function(e) e)
        if (reuse && !inherits(attempt, "error") && !isTRUE(attempt$audit$valid)) {
          final_recovery <- .robust_final_recover(attempt, solve, work, y, D,
            alpha, selected_alpha, final_scale, intercept, solver_tol, audit_tol,
            max_outer, max_inner, dual_maxit, projection_maxit)
          attempt <- final_recovery$fit
        }
      }
      if (!is.null(mapping) && !is.null(attempt)) {
        attempt <- .robust_recover(attempt, mapping, x, y, group_spec, penalty, final_scale$lambda,
           final_scale$delta, rep(1, n), intercept, gamma, tau, audit_tol)
        if (!is.null(final_recovery)) final_recovery$fit <- attempt
      }
      if (inherits(attempt, "error")) final_error <- conditionMessage(attempt) else {
        if (is.null(attempt)) {
          recovery_reason <- if (is.null(final_recovery)) "no fit was returned" else
            final_recovery$reason
          final_error <- paste0("full-data continuation did not produce an eligible selected-alpha fit (",
            recovery_reason, ")")
        } else {
          attempt$beta <- stats::setNames(attempt$beta, x_names %||% paste0("V", seq_len(ncol(x))))
          final_fit <- structure(c(attempt, list(penalty = penalty, D = D,
    groups = group_spec$groups, d.groups = group_spec$d.groups,
    group.weights = group_spec$group.weights, penalty_spec = group_spec,
          lambda = final_scale$lambda, delta = final_scale$delta,
          alpha = selected_alpha, kappa = kappa, weights = rep(1, n),
          scale_mode = "training_mad", scale_contract = final_scale,
          x_names = x_names, call = match.call(),
          gamma = if (penalty %in% names(.robust_mcp_base)) gamma else NULL, tau = tau,
          objective_scope = if (nonconvex)
            "unit-weight sum Huber loss plus raw-sum nonconvex (MCP or TWIN) analysis penalty" else
            "unit-weight sum Huber loss plus raw-sum convex analysis penalty",
          loss = "huber", inference = list(supported = FALSE,
            reason = "Huber inference is not implemented."),
          audit_limits = list(tolerance = audit_tol,
            type = "numerical original-Huber primal-dual audit; conditional certificate",
            global_optimum_claim = FALSE))), class = "sparsenal_robust_fit")
        }
      }
    }
  }
  status <- if (!is.finite(selected_alpha)) "no_eligible_alpha" else
    if (is.null(final_fit)) "final_fit_failure" else final_fit$status
  structure(list(status = status, cv_table = cv_table, ledger = ledger,
    alpha = alpha, kappa = kappa, selected_alpha = selected_alpha, reuse = reuse,
    range = range_decision, selection_check = selection_check,
    foldid = foldid, folds = folds, scale_contracts = scale_contracts,
    fold_fits = fold_fits, predictions = predictions, final_fit = final_fit,
    final_scale_contract = final_scale, final_error = final_error,
    final_recovery = final_recovery,
    seed = seed, pilot_fraction = pilot_fraction, pilot_lambda = pilot_lambda,
    scale_pilot = scale_pilot, penalty = penalty, D = D,
    groups = group_spec$groups, d.groups = group_spec$d.groups,
    group.weights = group_spec$group.weights, penalty_spec = group_spec, x_names = x_names,
    measure = measure, score = if (measure == "absolute")
      "observation-weighted mean |y_validation - prediction|" else
      "observation-weighted mean H_kappa((y_validation - prediction) / analysis_scale)",
    gamma = if (penalty %in% names(.robust_mcp_base)) gamma else NULL, tau = tau,
    loss = "huber", objective_scope = if (nonconvex)
      "unit-weight raw-sum Huber nonconvex (MCP or TWIN) analysis objective" else
      "unit-weight raw-sum Huber convex analysis objective",
    inference = list(supported = FALSE, reason = "Huber inference is not implemented."),
    call = match.call()), class = "sparsenal_robust_cv")
}

.robust_no_dots <- function(...) {
  if (length(list(...))) stop("Unused arguments; see the robust method's help", call. = FALSE)
}

#' @export
coef.sparsenal_robust_fit <- function(object, ...) {
  .robust_no_dots(...)
  if (!identical(object$status, "validated_numerically"))
    stop("coefficients are unavailable because the original-Huber audit did not pass", call. = FALSE)
  c("(Intercept)" = object$intercept, object$beta)
}

#' @export
coef.sparsenal_robust_cv <- function(object, ...) {
  .robust_no_dots(...)
  if (is.null(object$final_fit)) stop("no eligible final robust fit is available", call. = FALSE)
  coef.sparsenal_robust_fit(object$final_fit)
}

.robust_newx <- function(object, newx) {
  if (!(is.matrix(newx) || inherits(newx, "Matrix")) || length(dim(newx)) != 2L ||
      !(if (is.matrix(newx)) is.numeric(newx) && !is.complex(newx) else
        is.numeric(newx@x) && !is.complex(newx@x)) ||
      any(!is.finite(if (is.matrix(newx)) newx else newx@x)))
    stop("newx must be a finite real numeric matrix or Matrix", call. = FALSE)
  if (ncol(newx) != length(object$beta)) stop("newx has the wrong number of columns", call. = FALSE)
  if (!is.null(object$x_names) && !is.null(colnames(newx))) {
    if (!setequal(colnames(newx), object$x_names))
      stop("newx column names must match the fitted predictors", call. = FALSE)
    newx <- newx[, object$x_names, drop = FALSE]
  }
  newx
}

#' @export
predict.sparsenal_robust_fit <- function(object, newx, ...) {
  .robust_no_dots(...)
  if (!identical(object$status, "validated_numerically"))
    stop("prediction is blocked because the original-Huber audit did not pass", call. = FALSE)
  newx <- .robust_newx(object, newx)
  .robust_predict_values(object, newx)
}

#' @export
predict.sparsenal_robust_cv <- function(object, newx, ...) {
  .robust_no_dots(...)
  if (is.null(object$final_fit)) stop("no eligible final robust fit is available", call. = FALSE)
  predict.sparsenal_robust_fit(object$final_fit, newx)
}

#' @export
summary.sparsenal_robust_fit <- function(object, ...) {
  .robust_no_dots(...)
  structure(list(call = object$call, status = object$status, penalty = object$penalty,
    loss = object$loss, objective = object$nonconvex$objective %||% object$audit$objective %||% NA_real_,
    lambda = object$lambda, delta = object$delta, alpha = object$alpha,
    scale = if (is.null(object$scale_contract)) NA_real_ else object$scale_contract$scale,
    audit = if (is.null(object$audit)) NULL else object$audit,
    inference = object$inference), class = "summary.sparsenal_robust_fit")
}

#' @export
summary.sparsenal_robust_cv <- function(object, ...) {
  .robust_no_dots(...)
  structure(list(call = object$call, status = object$status,
    cv_table = object$cv_table, selected_alpha = object$selected_alpha,
    range = object$range, selection_check = object$selection_check,
    final_fit_status = if (is.null(object$final_fit)) NA_character_ else object$final_fit$status,
    final_error = object$final_error, inference = object$inference),
    class = "summary.sparsenal_robust_cv")
}

#' @export
print.sparsenal_robust_fit <- function(x, ...) {
  .robust_no_dots(...)
  cat("Sparse Huber fit\n")
  cat("  Penalty: ", x$penalty, "; status: ", x$status, "\n", sep = "")
  cat("  Raw lambda: ", format(x$lambda), "; delta: ", format(x$delta), "\n", sep = "")
  cat("  Original-Huber audit: ", if (is.null(x$audit)) "unavailable" else
    if (isTRUE(x$audit$valid)) "passed" else "failed", "\n", sep = "")
  cat("  Inference: unsupported\n")
  invisible(x)
}

#' @export
print.summary.sparsenal_robust_fit <- function(x, ...) {
  .robust_no_dots(...)
  cat("Sparse Huber fit summary\n")
  cat("  Status: ", x$status, "; objective: ", format(x$objective), "\n", sep = "")
  cat("  Inference: unsupported\n")
  invisible(x)
}

#' @export
print.sparsenal_robust_cv <- function(x, ...) {
  .robust_no_dots(...)
  cat("Sparse Huber cross-validation\n")
  cat("  Status: ", x$status, "; selected alpha: ",
    if (is.finite(x$selected_alpha)) format(x$selected_alpha) else "none", "\n", sep = "")
  if (!is.null(x$range)) cat("  Tuning range: ", .robust_range_label(x$range), "\n", sep = "")
  sel <- .robust_selection_label(x$selection_check)
  if (!is.null(sel)) cat("  Selection: ", sel, "\n", sep = "")
  cat("  Inference: unsupported\n")
  invisible(x)
}

#' @export
print.summary.sparsenal_robust_cv <- function(x, ...) {
  .robust_no_dots(...)
  cat("Sparse Huber cross-validation summary\n")
  print(x$cv_table, row.names = FALSE)
  if (!is.null(x$range)) cat("  Tuning range: ", .robust_range_label(x$range), "\n", sep = "")
  sel <- .robust_selection_label(x$selection_check)
  if (!is.null(sel)) cat("  Selection: ", sel, "\n", sep = "")
  invisible(x)
}

#' Inference methods for sparse Huber fits
#'
#' These methods fail explicitly because this Huber fitting workflow does not
#' implement a valid uncertainty procedure.
#'
#' @param object A Huber fit or cross-validation result.
#' @param ... Additional arguments, which are ignored after reporting that
#'   inference is unavailable.
#' @param parm Parameters requested by `confint()`; no intervals are available.
#' @param level Confidence level; no intervals are available.
#' @return None; each method stops with an error explaining that inference
#'   is not available for Huber fits.
#' @name robust_inference
#' @aliases infer.sparsenal_robust_fit infer.sparsenal_robust_cv
#'   vcov.sparsenal_robust_fit vcov.sparsenal_robust_cv
#'   confint.sparsenal_robust_fit confint.sparsenal_robust_cv
NULL

.robust_inference_error <- function() {
  stop("Huber inference is unavailable: this workflow does not implement a valid uncertainty procedure",
    call. = FALSE)
}

#' @rdname robust_inference
#' @method infer sparsenal_robust_fit
#' @export
infer.sparsenal_robust_fit <- function(object, ...) .robust_inference_error()

#' @rdname robust_inference
#' @method infer sparsenal_robust_cv
#' @export
infer.sparsenal_robust_cv <- function(object, ...) .robust_inference_error()

#' @rdname robust_inference
#' @export
vcov.sparsenal_robust_fit <- function(object, ...) .robust_inference_error()

#' @rdname robust_inference
#' @export
vcov.sparsenal_robust_cv <- function(object, ...) .robust_inference_error()

#' @rdname robust_inference
#' @export
confint.sparsenal_robust_fit <- function(object, parm, level = 0.95, ...)
  .robust_inference_error()

#' @rdname robust_inference
#' @export
confint.sparsenal_robust_cv <- function(object, parm, level = 0.95, ...)
  .robust_inference_error()
