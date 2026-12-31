# Arguments of sparsenal(), cv.sparsenal(), fit_robust() and cv_robust().
#
# The exported functions translate the arguments of a call into the flat list
# that .sparsenal_fit() and .cv_sparsenal_fit() take, and report an argument
# that has no effect. Refits (cross-validation folds, inference, starts) call
# the internal functions directly, so that these checks concern only what the
# user supplied.

# Settings of the solver that .sparsenal_fit() takes as arguments. A user gives
# them in `control`.
.moved_arguments <- c("engine", "solver", "glm_method", "sgl_inner", "sigma_max", "sieve", "max_lla",
                      "lla_start", "warm_beta", "fdev", "devmax")
.moved_cv_arguments <- c(.moved_arguments, "fold.stop")

#' Settings of the solver
#'
#' A list of settings for the `control` argument of [sparsenal()] and
#' [cv.sparsenal()]. They concern how a solution is computed and where a path
#' ends. They do not define the penalized likelihood. Only the settings that are
#' supplied are contained in the list, and each function uses its default for
#' the others.
#'
#' A list with the same names, such as `control = list(fdev = 0)`, is accepted as
#' well. The budgets (`max_outer`, `max_inner`, `max_irls`, `max_theta_iter` and
#' `sigma_scale`) are checked against the solver that fits the model, and a
#' budget that it does not have is an error. The other settings have no effect
#' for the penalties and families that are not named below.
#'
#' A budget limits the work, and thereby the accuracy that is reached. Whether
#' the solution at each `lambda` satisfies the tolerance is reported in
#' `fit$certified`, `fit$kkt` and `fit$gap` or `fit$local_gap`.
#'
#' For the nonconvex penalties, `solver`, `glm_method`, `max_lla`, `lla_start`
#' and `warm_beta` can change which stationary point is returned.
#'
#' @param fdev,devmax Rules that end a path. The path ends after the first
#'   `lambda` (from the fifth on) at which the fraction of deviance explained
#'   increases by less than `fdev` times its value, or exceeds `devmax`. The
#'   defaults are those of \pkg{glmnet}, `fdev = 1e-5` and `devmax = 0.999`, when
#'   the path is generated, and no early end when `lambda` is supplied. The
#'   nonconvex penalties apply `fdev` only when it is supplied, and the
#'   spike-and-slab lasso does not apply `devmax`. `fdev = 0, devmax = 1` gives
#'   the full path.
#' @param engine `"cpp"` (default) or `"r"`, a reference implementation in R for
#'   the Gaussian `"lasso"` and `"genlasso"`.
#' @param solver Linear solver of the semismooth Newton systems for the
#'   penalties `"lasso"`, `"mcp"` and `"twin"`: `"auto"` (default), `"direct"` or
#'   `"cg"` (conjugate gradient).
#' @param glm_method Outer method for non-Gaussian families with the penalties
#'   on single coefficients: `"direct"` (default), `"irls"` or `"cd"`. See the
#'   section on generalized linear models below.
#' @param sgl_inner Inner solver for non-Gaussian group lasso fits: `"cd"`
#'   (default, block coordinate descent) or `"ssnal"`.
#' @param sigma_max Largest value of the augmented Lagrangian parameter.
#' @param sieve `"auto"` (default), `TRUE` or `FALSE`: whether the lasso and
#'   generalized lasso are solved on working sets of predictors that are
#'   enlarged until the optimality conditions of the full problem hold.
#' @param max_lla,lla_start For `penalty = "genmcp"`, the largest number of
#'   convex problems solved per `lambda` (default 10000), and their start:
#'   `"path"` (default), the solution at the previous `lambda`, or `"convex"`,
#'   the generalized lasso solution at the same `lambda`.
#' @param warm_beta Starting coefficients on the scale of `x`: a matrix with one
#'   column per `lambda`, or a single column that starts the first `lambda`.
#' @param fold.stop For [cv.sparsenal()] only: `"auto"` (default), `FALSE`, `TRUE`
#'   or a number of `lambda` values. The folds are fitted at decreasing `lambda`
#'   until the cross-validated error has increased for that many values. See
#'   the section on the folds below.
#' @param max_outer,max_inner Largest numbers of outer and inner iterations.
#' @param max_irls Largest number of reweighting or proximal Newton steps for
#'   non-Gaussian families.
#' @param max_theta_iter Largest number of updates of `theta` for
#'   `penalty = "ssl"`.
#' @param sigma_scale Factor by which the augmented Lagrangian parameter
#'   increases.
#' @section End of the path:
#' `fdev` is the minimum fractional gain in deviance ratio a lambda step must
#' produce before the path stops; default 1e-5, matching glmnet. Set to 0 to
#' disable it. Supplying an explicit `lambda` sequence disables fdev by
#' default (it is set to 0 for that call), since silently truncating a
#' caller's requested grid would break invariants such as the matched
#' lambda length each `cv.sparsenal` fold depends on; pass fdev explicitly
#' to keep it active anyway. The nonconvex penalties (`"mcp"`,
#' `"twin.a"`, `"twin.b"`, `"genmcp"`, `"groupmcp"`, `"groupfusedmcp"`, the
#' group and structured TWIN penalties) do not apply the default, because
#' consecutive lambdas can give the same fit (past an MCP knot, on a TWIN
#' plateau, or near the head of a fused path) although the fit changes
#' again at smaller lambdas; they stop on saturation (`devmax`) unless
#' `fdev` is supplied. For `penalty = "ssl"` a step is one rung of the
#' `lambda0` ladder, along which the fit becomes sparser and the deviance
#' ratio falls: a supplied `fdev` ends the ladder at the first rung whose
#' deviance ratio differs from that of the previous rung by less than
#' `fdev` times its own (the ladder has settled), no rule applies by
#' default, and `devmax` does not apply. For `penalty =
#' "genlasso"` the rule does not fire while the path is still in the face
#' of its head or in the one face after it (the same active coefficients
#' and the same rows of `D beta` fused), that is, until the structure has
#' changed twice; only certified points count. With a small lasso
#' weight (`gamma`, or a `D` that stacks a small multiple of the identity
#' under a fusion operator) the fit there is a constant vector shrinking
#' toward zero over many lambdas, and its small deviance gains do not mean
#' the path has saturated.
#' Where the deviance rules (`fdev`, `devmax`) apply, they are read on the
#' points the fit returns, after the polish and the gap or local-gap
#' refinement: when a rule fired on a solver iterate that the refinement
#' then moved, the path is computed further and ends at the first returned
#' point at which the rule fires, so that it agrees with the beginning of
#' the path computed with `fdev = 0` and `devmax = 2`. For `penalty =
#' "genmcp"` with a non-Gaussian family, `devmax` also ends separated fits
#' inside the solver and is read on the solver's points. For the sparse
#' group and group lasso, the group fused lasso, the generalized lasso with
#' a non-Gaussian family, MCP and SSL (every family) and TWIN with the
#' Gaussian family, the whole lambda sequence is solved and certified,
#' and the path returned ends at the first point at which a rule fires.
#' The deviance in these rules is that of the returned coefficients with
#' the observation weights and offset, and the null deviance is taken over
#' the observations with positive weight. `fit_spec$fdev` and
#' `fit_spec$devmax` record the values applied.
#'
#' `devmax` is the deviance-ratio ceiling; the path stops once the fitted model
#' explains this fraction of the null deviance (for TWIN GLMs, a saturated
#' fit heading to infinity). It applies to every penalty except `"ssl"`
#' (see `fdev`), and is read on the returned points in the same way. Default
#' 0.999, matching glmnet. Set to a value at or above 1 to disable
#' it. Supplying an explicit `lambda` sequence disables devmax by default
#' (it is set to 2 for that call), for the same matched-grid reason as
#' fdev; pass devmax explicitly to keep it active anyway.
#'
#' @section Solvers for generalized linear models:
#' `glm_method` is the outer-loop method for the non-Gaussian GLM-lasso path: one
#' of `"direct"` (default), `"cd"`, or `"irls"`. All three share the family
#' layer and certify the SAME relative GLM-KKT stop; they differ only in how
#' the per-outer-step weighted-lasso subproblem is solved. `"direct"` uses an
#' inexact SSNAL inner solve (forcing-sequence tolerance, working-set Gram
#' caching, and canonical-link weight freezing when `n > p`) with a
#' penalized-deviance line search; `"cd"` solves that subproblem by
#' glmnet-style warm-started weighted coordinate descent (no Gram, no
#' Cholesky), which reaches the same certified KKT and is faster on most
#' GLM-lasso regimes; `"irls"` uses a full step
#' with a tight inner solve and a deviance stop (the reference / correctness
#' oracle). An A/B validation across
#' binomial and poisson regimes (n>p, wide p>n, big, ill-conditioned AR(1)
#' rho=0.9, near-separable logit, large-mu poisson) found both `"direct"` and
#' `"cd"` KKT-clean and convergent in every regime, agreeing with `"irls"` to
#' <=1e-3 (typically <=1e-6) coefficient-wise with equal deviance and matching
#' `glmnet` identically.
#' Lasso, MCP and TWIN fits of logistic models and of Poisson and Gamma models
#' with the log link use an active-set solver
#' unless another method is supplied (`"irls"` for the lasso, `"direct"` for
#' MCP and TWIN): Newton steps on the nonzero coefficients with a line search on the
#' penalized deviance, and a check of every coefficient before a point is
#' accepted. The route is recorded as `active-set-newton` in
#' `fit$diagnostics$solver_route`. Points
#' that do not pass its checks use the coordinate-descent solver.
#'
#' Auto-routing: with the default `"direct"`, the inner solve is silently
#' routed to the CD engine in the regimes where a matched-precision A/B at the
#' default tolerance found CD an unconditional equal-or-better win, namely the
#' canonical `binomial`/logit and `poisson`/log families, across all `(n, p)`
#' shapes (cd/direct time ratios 0.39-0.92, objective-identical per lambda to
#' ~2e-8). The bounded convex links `binomial("log")`, `poisson("identity")`,
#' and `poisson("sqrt")` always use observation-space ADMM with a Gaussian CD
#' coefficient step and exact scalar likelihood proximal steps. This route
#' includes domain normals in screening and certification and records
#' `solver_route = "domain-admm"`. Its `npasses` counts ADMM iterations across
#' sieve rounds; its iteration budget is `max_irls * max_outer` internally.
#' For the remaining links, explicit `"cd"` or `"irls"` selects the requested
#' route. Gamma/identity lasso allows up to 300 outer steps for slower Fisher
#' scoring; other lasso links use 100, with the same KKT acceptance rule.
#' Only the non-Gaussian
#' GLM-lasso branch, `penalty = "mcp"` and the TWIN penalties read this
#' argument. For
#' `penalty = "mcp"` the default solves each weighted MCP subproblem by exact
#' coordinate descent for the `binomial`/logit, `poisson`/log and `Gamma`/log
#' families and by the SSNAL inner solve otherwise; `"cd"` or `"direct"`
#' selects one explicitly (`"irls"` is not offered for MCP and uses
#' `"direct"`). For `penalty = "twin.a"` or `"twin.b"` the default is the
#' exact coordinate-descent path for the `binomial` logit, probit and
#' cloglog links, `binomial("log")`, the `poisson` log, sqrt and identity
#' links, and the `Gamma` log, inverse and identity links, and the
#' FISTA/SSNAL route for any other link. The coordinate-descent
#' path is warm-started from rung to rung, so its fits grow the support
#' gradually from the null model. A rung that coordinate descent leaves
#' uncertified is re-solved by the FISTA/SSNAL route warm-started from the
#' previous rung of the same path, and a certified point is preferred
#' (except on the two closed-domain links, below). On `poisson("log")` and
#' `Gamma("log")`, a rung that the
#' certificate rejects because activating a zero coefficient lowers the
#' penalized objective is repaired by taking that activation and re-running
#' coordinate descent. On `poisson("identity")` and `binomial("log")`, whose
#' domains (`eta >= 0` and `eta <= 0`) are closed, rungs that end on the
#' boundary are re-solved by observation-space ADMM and certified by the
#' domain KKT, which includes the boundary normal. TWIN is non-convex, and on `p >= n`
#' designs `"direct"` can reach certified points with a lower objective;
#' these are dense, near-interpolating fits, which in our checks had worse
#' held-out deviance, coefficient error and false-positive counts than the
#' coordinate-descent path, so the default does not seek them. `"cd"` or
#' `"direct"` selects a route explicitly (`"irls"` uses `"direct"`). Other
#' non-convex penalties use the SSNAL inner solver.
#'
#' `sgl_inner` is the solver of the group and sparse group lasso for a
#' non-Gaussian family, with separate or overlapping groups. `"cd"` (default)
#' uses block coordinate descent, followed by Newton steps on the nonzero
#' groups for a dense `x` with the logit link or the Poisson or Gamma log
#' link. `"ssnal"` solves each weighted subproblem by SSNAL, which is slower
#' and serves as a reference. Both solve the same problem and pass the same
#' optimality check. The argument has no effect for the Gaussian family.
#'
#' @section Linear systems and working sets:
#' `solver` is the Newton linear solver: "auto","direct","cg". Automatic
#' sparse Gaussian lasso paths may use residual coordinate descent when a
#' dense Gram would require more storage than the CSC input; the descent
#' itself stores no Gram, at any number of columns. Complete-path speculative
#' work is bounded, and every point must
#' pass the original certificate; failed attempts fall back to SSNAL. Forced
#' covariance experiments retain SSNAL. Explicit solver choices, sieve choices, warm starts,
#' ALM caps, or iteration controls retain their selected SSNAL route.
#'
#' `sieve` controls Adaptive Sieving (AS) for the Gaussian-lasso / generalized-lasso
#' "cpp" path. AS solves each lambda on a small working set and certifies
#' optimality against the full problem, growing the set on any KKT violation
#' until clean. The result reproduces the full-solve (oracle) path exactly
#' (to ~1e-6). Accepts `TRUE` (always AS), `FALSE` (always oracle), or the
#' string `"auto"` (default). AS is available for the Gaussian lasso /
#' generalized lasso and the GLM (binomial/poisson) lasso / generalized lasso
#' "cpp" paths. Under `"auto"` AS is selected only where it is empirically
#' faster:
#' \itemize{
#'   \item Gaussian generalized lasso (`penalty = "genlasso"`, `gamma == 0`):
#'     AS when the path has `length(lambda) >= 30`, `D` has fewer rows than
#'     columns and is not a matrix of pairwise differences (trend filters),
#'     and `ncol(D) > 2 * n`; oracle otherwise. For the fused lasso on chains
#'     and other graphs the oracle uses an active-set solver that is faster
#'     than AS.
#'     `gamma > 0` always uses the oracle.
#'   \item Gaussian lasso (`penalty = "lasso"`): AS when `p > 2 * n` (the wide
#'     regime, using the standardized design's dimensions); oracle otherwise.
#'   \item GLM generalized lasso (`penalty = "genlasso"`, non-Gaussian family,
#'     `gamma == 0`): AS when `length(lambda) >= 30`, `D` has fewer rows
#'     than columns, and `ncol(D) > 2 * n`; oracle otherwise.
#'     `gamma > 0` always uses the oracle.
#'   \item GLM lasso (`penalty = "lasso"`, non-Gaussian family): AS always
#'     (unified default). A full-path A/B verified AS reproduces the
#'     strong-rule path with no meaningful time regression, so `"auto"` and
#'     `TRUE` both route through AS; explicit `sieve = FALSE` forces the
#'     strong-rule path.
#' }
#'
#' `warm_beta` is an optional warm-start coefficient matrix (`p x length(lambda)`)
#' in the ORIGINAL (unstandardized) coefficient space, used only when the
#' selected branch runs Adaptive Sieving (`sieve` active). Column `j` seeds the
#' per-lambda starting primal for `lambda[j]`, letting a later cross-validation
#' layer warm-start each fold from the full-data fit. For the binomial, Poisson
#' and other GLM lasso and for the group and sparse group lasso, a single
#' column seeds the first `lambda` only and later values continue from the
#' preceding solution. When `NULL` (default), the first `lambda` starts from
#' zero and each later one from the preceding solution. `warm_beta` has no effect
#' on paths without sieving and with `engine = "R"`.
#'
#' `sigma_max` defaults to 1e3 when `p > n` and 1e6 otherwise.
#'
#' @section Budgets:
#' Native defaults and the floors and caps of each penalty remain in force. The
#' effective values are in `fit_spec$solver_controls`, and
#' `fit_spec$solver_control_usage` identifies budgets that are inactive under the
#' chosen inner route, with a warning for inactive budgets that were supplied.
#'
#' @section Early end of the folds:
#' `fold.stop` ends the training-fold paths early once the
#' cross-validation curve has passed its minimum (exact K-fold with a
#' design only). `TRUE` uses a patience of 5 grid points, a positive integer
#' sets it, and `FALSE` fits every fold on the whole grid. `"auto"` (the
#' default) is `TRUE` for the lasso with a GLM family when `nrow(x) * ncol(x)`
#' is at least 100,000, and for the group and sparse group lasso with
#' non-overlapping groups when it is at least 40,000 and either the family is
#' not Gaussian or `x` has more columns than rows. It is `FALSE` otherwise.
#'
#' The rule holds when, among the values certified on the full data and on
#' every fold, the minimum of `cvm` lies before the last `patience` values
#' fitted, these values are all certified and all exceed that minimum
#' by more than its `cvsd`, and every fold's own held-out loss over them
#' exceeds that fold's minimum so far. Values not fitted have no fold
#' estimate: their `cvm` and `cvsd` are `NA` and they are not eligible, so
#' `lambda.min` changes only if the full curve has a lower value further
#' along, and `lambda.1se`, which lies at or before `lambda.min` on a
#' decreasing grid, changes only with it. The full-data fit still uses the
#' whole grid.
#'
#' For the lasso and the (sparse) group lasso with non-overlapping groups the
#' folds are fitted on the first 20% of the grid and then continued from their
#' last solutions, half as far again at each step, until the rule holds or the
#' grid is complete. The estimates agree with those of a single pass to the
#' solver tolerance. For other penalties, where `fold.stop` must be requested,
#' the folds are fitted on the first 30% and refitted from the start on a
#' doubled prefix, which can cost up to about twice the time of a single
#' pass when the rule does not hold early.
#' `workflow_spec$fold_stop` records the patience and the fitted prefixes,
#' and `print()` notes when the folds were truncated. Not available for
#' `penalty = "ssl"`, whose `lambda0` grid increases.
#' When the rule holds early, the fold paths skip the dense end of the grid:
#' on a binomial lasso design with n = 5000 and p = 2000, 10-fold
#' cross-validation took 0.48 times as long as the default (60 of 100
#' values fitted), and 0.4 to 0.8 times on smaller binomial designs. When
#' it does not hold before the end of the grid, the refitted prefixes cost
#' more than the default: 1.2 to 1.5 times on the binomial designs
#' measured and up to about 2 times when the cost is spread evenly along
#' the path (0.3 + 0.6 + 1 of the grid).
#' @return A named list with the supplied settings.
#' @seealso [sparsenal()], [cv.sparsenal()]
#' @examples
#' set.seed(1)
#' x <- matrix(rnorm(100 * 10), 100, 10)
#' y <- drop(x[, 1:2] %*% c(2, -1)) + rnorm(100)
#' # All 100 values of lambda, without an early end of the path
#' fit <- sparsenal(x, y, control = sparsenal.control(fdev = 0, devmax = 1))
#' length(fit$lambda)
#' @export
sparsenal.control <- function(fdev = NULL, devmax = NULL, engine = NULL, solver = NULL, glm_method = NULL,
                              sgl_inner = NULL, sigma_max = NULL, sieve = NULL, max_lla = NULL, lla_start = NULL,
                              warm_beta = NULL, fold.stop = NULL, max_outer = NULL, max_inner = NULL,
                              max_irls = NULL, max_theta_iter = NULL, sigma_scale = NULL) {
  out <- mget(names(formals()), envir = environment())
  out[!vapply(out, is.null, NA)]
}

# Calls the internal function named `fun` with evaluated arguments, by name.
# The call that the function sees contains symbols and not the data.
.call_by_name <- function(fun, args) {
  env <- list2env(args, parent = environment(.call_by_name))
  eval(as.call(c(list(as.name(fun)), lapply(stats::setNames(nm = names(args)), as.name))), env)
}

# The arguments supplied in a call, evaluated. `env` is the frame of the
# exported function, `dots` its list(...), `formal` the names of its arguments.
.supplied_arguments <- function(call, env, dots, formal) {
  named <- setdiff(intersect(names(call)[-1L], formal), "...")
  if (length(dots) && (is.null(names(dots)) || any(!nzchar(names(dots)))))
    stop("All engine arguments in ... must be named; use control for solver budgets.", call. = FALSE)
  if (anyDuplicated(names(dots)))
    stop(sprintf("Argument(s) supplied more than once: %s.", paste(unique(names(dots)[duplicated(names(dots))]), collapse = ", ")),
         call. = FALSE)
  c(mget(named, envir = env), dots)
}

.penalty_names <- c("lasso", "mcp", "twin", "ssl", "genlasso", "genmcp", "gentwin")
.penalty_aliases <- c("sgl", "group", "groupfused", "groupmcp", "groupfusedmcp", "twin.a", "twin.b", "grouptwin.a", "grouptwin.b",
                      "gentwin.a", "gentwin.b", "groupfusedtwin.a", "groupfusedtwin.b")

# The name used internally: the penalty and whether it applies to groups of
# coefficients (`groups`) or to groups of rows of D (`d.groups`).
.resolve_penalty <- function(penalty, groups = NULL, d.groups = NULL) {
  known <- c(.penalty_names, .penalty_aliases)
  p <- if (is.character(penalty) && length(penalty) == 1L && !is.na(penalty)) tolower(penalty) else ""
  if (!p %in% known)
    stop(sprintf("penalty should be one of %s%s", paste(sprintf("'%s'", .penalty_names), collapse = ", "),
                 if (is.character(penalty) && length(penalty) == 1L) sprintf("; got '%s'", penalty) else ""), call. = FALSE)
  p <- switch(p, twin = "twin.b", gentwin = "gentwin.b", group = "sgl", p)
  if (!is.null(groups)) {
    if (grepl("^gen", p))
      stop(sprintf(paste("`groups` assigns the columns of x to groups, and penalty = '%s' applies to D beta.",
                         "Groups of rows of D are given in `d.groups`."), penalty), call. = FALSE)
    p <- switch(p, lasso = "sgl", mcp = "groupmcp", twin.a = "grouptwin.a", twin.b = "grouptwin.b", p)
  }
  if (!is.null(d.groups)) {
    if (!grepl("^(gen|groupfused)", p))
      stop(sprintf(paste("`d.groups` assigns the rows of D to groups, and penalty = '%s' does not use D.",
                         "Use penalty = 'genlasso', 'genmcp' or 'gentwin'; groups of columns of x are given in `groups`."),
                   penalty), call. = FALSE)
    p <- switch(p, genlasso = "groupfused", genmcp = "groupfusedmcp", gentwin.a = "groupfusedtwin.a",
                gentwin.b = "groupfusedtwin.b", p)
  }
  p
}

# Which penalties use an argument (a regular expression for the internal
# names), its default, and the text of the error for the others.
.argument_use <- list(
  D = list(use = "^(gen|groupfused)", default = NULL,
    text = paste("`D` is used by penalty = 'genlasso', 'genmcp' and 'gentwin'. Their loss is a sum over the observations,",
                 "and x is not standardized, so that lambda is on another scale (see ?sparsenal_penalties).")),
  groups = list(use = "^(sgl|groupmcp|grouptwin)", default = NULL,
    text = "`groups` is used by penalty = 'lasso', 'mcp' and 'twin'."),
  group.weights = list(use = "^(sgl|group)", default = NULL,
    text = "`group.weights` requires `groups`, or `D` and `d.groups`."),
  alpha = list(use = "^sgl$", default = 0),
  ridge = list(use = "^(lasso|mcp)$", default = 0,
    text = "`ridge` is available for penalty = 'lasso' and 'mcp' on single coefficients."),
  gamma = list(use = "mcp$|^genlasso$", default = 0,
    text = paste("`gamma` is the concavity parameter of penalty = 'mcp' and 'genmcp', and the relative weight of the L1 norm of",
                 "the coefficients in penalty = 'genlasso'.")),
  tau = list(use = "twin", default = 0.15, text = "`tau` is the shape parameter of penalty = 'twin' and 'gentwin'."),
  gamma_scale = list(use = "^(mcp|groupmcp|groupfusedmcp)$", default = "curvature",
    text = "`gamma_scale` concerns the parameter `gamma` of penalty = 'mcp'."),
  overlap = list(use = "^(sgl|groupmcp|grouptwin)", default = "latent", text = "`overlap` requires overlapping `groups`."),
  lambda0 = list(use = "^ssl$", default = NULL, text = "`lambda0` is a parameter of penalty = 'ssl'."),
  lambda1 = list(use = "^ssl$", default = 1, text = "`lambda1` is a parameter of penalty = 'ssl'."),
  theta = list(use = "^ssl$", default = NULL, text = "`theta` is a parameter of penalty = 'ssl'."))

.alpha_text <- function(alpha) {
  in_glmnet <- if (is.numeric(alpha) && length(alpha) == 1L && isTRUE(alpha >= 0 && alpha <= 1)) alpha else 0.5
  sprintf(paste("`alpha` divides the penalty for groups into an L1 part and a group part, and requires penalty = 'lasso' with `groups`.",
                "The elastic net is obtained with `ridge`: alpha = %s in glmnet corresponds to ridge = %s."),
          format(in_glmnet), format(1 - in_glmnet))
}

# Stops when an argument of the call has no effect on this penalty. A value
# equal to the default is accepted.
.check_argument_use <- function(args, penalty, cv = FALSE) {
  terms <- !is.null(args[["terms"]])
  text <- character()
  for (nm in intersect(names(.argument_use), names(args))) {
    u <- .argument_use[[nm]]; v <- args[[nm]]
    if (is.null(v) || (grepl(u$use, penalty) && !(terms && nm == "ridge"))) next
    if (terms && nm == "ridge") {
      text <- c(text, ridge = "`ridge` cannot be combined with `terms`.")
      next
    }
    # The messages of .sparsenal_terms() cover the structure of the penalty.
    if (terms && nm %in% c("D", "groups", "group.weights", "overlap", "lambda0", "theta")) next
    same <- if (is.character(u$default)) identical(v[1L], u$default) else
      !is.null(u$default) && is.numeric(v) && length(v) == 1L && isTRUE(v == u$default)
    if (same) next
    text <- c(text, stats::setNames(if (nm == "alpha") .alpha_text(v) else u$text, nm))
  }
  if (!terms && !is.null(args[["other"]]) && !identical(args[["other"]][1L], "penalized"))
    text <- c(text, other = "`other` requires `terms`.")
  if (penalty == "ssl") {
    if (!cv && !is.null(args[["lambda"]]))
      text <- c(text, lambda = "The path of penalty = 'ssl' is given by `lambda0`.")
    if (!is.null(args[["lambda.min.ratio"]]))
      text <- c(text, lambda.min.ratio = "The path of penalty = 'ssl' is given by `lambda0`.")
    for (nm in c("dfmax", "pmax")) if (is.numeric(args[[nm]]) && isTRUE(args[[nm]][1L] >= 0))
      text <- c(text, stats::setNames("The number of nonzero coefficients decreases along the path of `lambda0`.", nm))
  }
  if (length(text))
    stop(sprintf("penalty = '%s' does not use the argument(s) %s. %s", penalty, paste(names(text), collapse = ", "),
                 paste(unique(text), collapse = " ")), call. = FALSE)
}

.unknown_argument_text <- function(names) {
  hint <- c(thresh = "the tolerance is `tol`", lambda_min_ratio = "the argument is `lambda.min.ratio`",
            exclude = "predictors are excluded with `penalty.factor = Inf`",
            maxit = "iteration limits are set in `control`", strata = "`strata` is used by family = 'cox'",
            ties = "`ties` is used by family = 'cox'",
            group = "groups are given in `groups`", fold.stop = "`fold.stop` is used by cv.sparsenal()")
  h <- hint[intersect(names, names(hint))]
  sprintf("Unknown fitting argument(s): %s%s.", paste(names, collapse = ", "),
          if (length(h)) paste0(" (", paste(h, collapse = "; "), ")") else "")
}

# Translates the supplied arguments of sparsenal() or cv.sparsenal() into those
# of the internal functions. With check = FALSE (inference, which forwards the
# settings of a fit together with those of the user) there are no errors for
# unused arguments, solver settings can be given outside of `control`, and
# `control` has precedence.
.model_arguments <- function(args, cv = FALSE, check = TRUE) {
  given <- names(args)
  family <- args[["family"]]
  named_family <- if (is.character(family) && length(family) == 1L) family else ""
  if (check) {
    if ("lambda_min_ratio" %in% given) stop(.unknown_argument_text("lambda_min_ratio"), call. = FALSE)
    outside <- intersect(given, c(if (cv) .moved_cv_arguments else .moved_arguments, .solver_control_names))
    if (length(outside))
      stop(sprintf("Settings of the algorithm are given in `control`, here control = sparsenal.control(%s).",
                   paste0(outside, " = ...", collapse = ", ")), call. = FALSE)
  }
  if ("lambda_min_ratio" %in% given) {
    if (is.null(args[["lambda.min.ratio"]])) args["lambda.min.ratio"] <- args["lambda_min_ratio"]
    args <- args[names(args) != "lambda_min_ratio"]
  }
  moved <- if (cv) .moved_cv_arguments else .moved_arguments
  flat <- intersect(given, c(moved, .solver_control_names))
  control <- args[["control"]]
  # Settings that the Cox solver reads from `control` itself.
  cox_control <- if (named_family == "cox") c("sieve", "freeze")
  if (!is.null(control)) {
    if (!is.list(control) || (length(control) &&
        (is.null(names(control)) || any(!nzchar(names(control))) || anyDuplicated(names(control)))))
      stop("control must be a list with unique, nonempty names.", call. = FALSE)
    unknown <- setdiff(names(control), c(.moved_cv_arguments, .solver_control_names, cox_control))
    if (length(unknown))
      stop(sprintf("Unknown solver control(s): %s.", paste(unknown, collapse = ", ")), call. = FALSE)
    if (!cv && "fold.stop" %in% names(control)) {
      if (check) stop("control$fold.stop is used by cv.sparsenal() only.", call. = FALSE)
      control$fold.stop <- NULL
    }
    both <- intersect(names(control), flat)
    args <- args[!names(args) %in% both]
    out <- setdiff(intersect(names(control), moved), cox_control)
    args[out] <- control[out]
    control <- control[setdiff(names(control), out)]
  }
  budgets <- intersect(names(args), .solver_control_names)
  control <- c(control, args[budgets])
  args <- args[!names(args) %in% c("control", budgets)]
  if (length(control)) args[["control"]] <- control
  if (is.numeric(args[["ridge"]]) && isTRUE(args[["ridge"]][1L] == 0) && length(args[["ridge"]]) == 1L) args[["ridge"]] <- NULL
  known <- setdiff(names(formals(.sparsenal_fit)), c("...", "data", ".free_checked"))
  known <- c(known, "weights", "offset", "strata", "ties", if (named_family == "mgaussian") "standardize.response",
             if (cv) setdiff(names(formals(.cv_sparsenal_fit)), "..."))
  unknown <- setdiff(names(args), known)
  if (length(unknown)) stop(.unknown_argument_text(unknown), call. = FALSE)
  for (nm in c("weights", "offset", "strata", "ties")) if (is.null(args[[nm]])) args[[nm]] <- NULL

  if (named_family %in% setdiff(c(.penalty_names, .penalty_aliases), "group"))
    stop(sprintf("family = '%s' is the name of a penalty. The third argument is the family; use penalty = '%s'.",
                 named_family, named_family), call. = FALSE)
  if (!is.null(args[["strata"]]) && named_family != "cox")
    stop(.unknown_argument_text("strata"), call. = FALSE)
  if (!is.null(args[["ties"]]) && named_family != "cox")
    stop(.unknown_argument_text("ties"), call. = FALSE)
  if (named_family != "mgaussian") {
    terms <- !is.null(args[["terms"]])
    if ("penalty" %in% names(args) || !is.null(args[["groups"]]) || !is.null(args[["d.groups"]])) {
      requested <- args[["penalty"]] %||% "lasso"
      penalty <- if (terms) .resolve_penalty(requested) else
        .resolve_penalty(requested, args[["groups"]], args[["d.groups"]])
      # The group lasso without alpha is named "group" by callers and results.
      args[["penalty"]] <- if (identical(tolower(requested), "group")) "group" else penalty
    }
    if (check) .check_argument_use(args, .canonical_penalty(args[["penalty"]] %||% "lasso"), cv)
  } else if (is.character(args[["penalty"]])) args[["penalty"]] <- tolower(args[["penalty"]])
  if (cv && identical(args[["penalty"]], "ssl") && "lambda0" %in% names(args)) {
    if (!is.null(args[["lambda0"]])) {
      if (!is.null(args[["lambda"]]))
        stop("For SSL cross-validation supply one grid, either lambda or lambda0.", call. = FALSE)
      args[["lambda"]] <- args[["lambda0"]]
    }
    args[["lambda0"]] <- NULL
  }

  args
}

# sparsenal() and cv.sparsenal() for use within the package with arguments
# that a user has supplied to another function.
.sparsenal_quiet <- function(...) .call_by_name(".sparsenal_fit", .model_arguments(list(...), check = FALSE))
.cv_sparsenal_quiet <- function(...) .call_by_name(".cv_sparsenal_fit", .model_arguments(list(...), cv = TRUE, check = FALSE))

# fit_robust() and cv_robust(): `level` is `alpha` in the internal functions;
# `gamma` and `tau` belong to the nonconvex penalties; a fit at given lambda and
# delta uses neither the level nor the scale estimate.
.robust_arguments <- function(args, cv = FALSE) {
  if ("alpha" %in% names(args)) stop("Unknown argument(s): alpha (the penalty fraction is `level`).", call. = FALSE)
  names(args)[names(args) == "level"] <- "alpha"
  known <- names(formals(if (cv) .cv_robust_fit else .fit_robust_fit))
  unknown <- setdiff(names(args), known)
  if (length(unknown)) stop(sprintf("Unknown argument(s): %s.", paste(unknown, collapse = ", ")), call. = FALSE)
  if (!is.null(args[["penalty"]])) {
    p <- args[["penalty"]]
    if (is.character(p) && length(p) == 1L) p <- switch(tolower(p), twin = "twin.b", gentwin = "gentwin.b", tolower(p))
    args[["penalty"]] <- p
  }
  p <- args[["penalty"]][1L] %||% "lasso"
  unused <- c(if (!is.null(args[["gamma"]]) && !grepl("mcp", p) && !isTRUE(args[["gamma"]] == 3)) "gamma",
              if (!is.null(args[["tau"]]) && !grepl("twin", p)) "tau")
  if (length(unused))
    stop(sprintf("penalty = '%s' does not use the argument(s) %s. `gamma` is used by the MCP penalties and `tau` by the TWIN penalties.",
                 p, paste(unused, collapse = ", ")), call. = FALSE)
  if (!cv && !is.null(args[["lambda"]]) && !is.null(args[["delta"]])) {
    scale <- intersect(names(args), c("alpha", "kappa", "scale_pilot", "seed", "pilot_lambda", "pilot_fraction",
                                      "min_calibration", "relative_floor"))
    if (length(scale))
      stop(sprintf(paste("With lambda and delta given, the scale of the errors is not estimated, and the argument(s) %s",
                         "have no effect."), paste(sub("^alpha$", "level", scale), collapse = ", ")), call. = FALSE)
  }
  args
}
