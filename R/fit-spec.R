# Resolved model settings and common path diagnostics. Keep the selector's
# declared inputs separate from fitted quantities, warm starts, and lambda grids
# learned from the response; randomized inference must select using its own data.
.fit_family_object <- function(family) {
  if (identical(family, "negbin")) return(MASS::negative.binomial(1, link = "log"))
  if (is.character(family)) return(get(family, envir=asNamespace("stats"))())
  if (is.function(family)) return(family())
  family
}

# Warning policy for binomial MCP points on a separating ray (stopping_reason
# "unbounded_descent", always set; see .glm_mcp_unbounded_descent in R/fit.R).
# The value "B" is used. The alternatives stay
# selectable by changing this one line:
#   "always": every fit with such points warns, including each fold fit of
#             cv.sparsenal();
#   "A":      fold fits of cv.sparsenal() do not warn; a single fit warns
#             unless the only such point is the last point of a path that
#             devmax ends (a default path);
#   "B":      silent, like the other GLM certificate failures
#             (warn_coefficient_failure); print() reports the count.
# The option sparsenal.mcp_descent_warning overrides it (used by the tests).
.mcp_descent_warning_default <- "B"
.mcp_descent_warning_policy <- function() {
  pol <- getOption("sparsenal.mcp_descent_warning", .mcp_descent_warning_default)
  if (!pol %in% c("always", "A", "B")) stop("sparsenal.mcp_descent_warning must be \"always\", \"A\" or \"B\"", call. = FALSE)
  pol
}
.mcp_descent_should_warn <- function(descent, spec, warn_coefficient_failure) {
  switch(.mcp_descent_warning_policy(),
    always = TRUE,
    A = { k <- which(descent)
          !(length(k) == 1L && k == length(descent) && isTRUE(spec$devmax < 1)) },
    B = warn_coefficient_failure)
}
# Fold fits of cv.sparsenal(): the warning about a separated generalized MCP
# fit is muffled, and under policy "A" the separating-ray warnings as well (the
# label stays in each fold's diagnostics).
.mcp_descent_fold_quiet <- function(expr) {
  quiet_ray <- identical(.mcp_descent_warning_policy(), "A")
  withCallingHandlers(expr,
    sparsenal_separated = function(w) invokeRestart("muffleWarning"),
    sparsenal_unbounded_descent = function(w) if (quiet_ray) invokeRestart("muffleWarning"))
}

.new_sparsenal_result <- function(fields, spec, preprocessing = NULL,
                                   data = NULL, native = NULL) {
  warn_coefficient_failure <- is.null(fields$deviance)
  if (!is.null(preprocessing)) {
    spec$center <- preprocessing$center
    spec$scale <- preprocessing$scale
  } else {
    spec$center <- rep(0, nrow(fields$beta))
    spec$scale <- rep(1, nrow(fields$beta))
  }
  spec$version <- 1L
  spec$resolved <- list(family=spec$family, penalty=spec$penalty,
    intercept=spec$intercept, standardize=spec$standardize,
    center=spec$center, scale=spec$scale,
    D=fields$D, d.weights=fields$d.weights, groups=fields$groups, d.groups=fields$d.groups,
    group.weights=fields$group.weights, penalty.factor=fields$penalty.factor,
    penalty_parameters=list(gamma=spec$gamma,alpha=fields$alpha %||% spec$alpha,ridge=spec$ridge,
      tau=spec$tau,lambda1=fields$lambda1,theta=fields$theta,
      theta_mode=if (spec$penalty=="ssl") if (is.null(spec$theta)) "adaptive" else "fixed" else NULL),
    colmap=fields$colmap, gid=fields$gid,
    coordinates=spec$capability$coordinates,
    observation_weights=if (is.null(spec$weights)) rep(1,nrow(data$x) %||% length(data$y)) else
      if (spec$capability$loss_normalization=="mean") spec$weights*length(data$y)/sum(spec$weights) else spec$weights,
    offset=spec$offset %||% rep(0,length(data$y)))
  spec$solver_controls <- attr(native,"solver_controls") %||% list()
  spec$solver_control_usage <- attr(native,"solver_control_usage") %||% logical()
  spec$entry_point <- attr(native,"entry_point") %||% if (spec$engine=="r") "R-reference" else "unreported"
  spec$solver_start <- attr(native,"solver_start") %||% list()
  spec$environment <- attr(native,"solver_environment") %||% character()
  spec$lambda <- fields$lambda
  spec$path_parameter <- if (spec$penalty=="ssl") "lambda0" else "lambda"
  spec$objective_contract <- list(loss="one half of family deviance",
    normalization=spec$capability$loss_normalization,
    coordinates=spec$capability$coordinates,
    ssl_target=if (spec$penalty=="ssl")
      if (is.null(spec$theta)) "joint mixture-density objective with Beta(2,2) theta prior; additive Beta normalizer omitted" else
        "conditional coefficient objective with zero penalty at beta=0" else NULL)
  fields$fit_spec <- spec
  fields$standardize <- spec$standardize
  fields$tol <- spec$tol
  fields$solver_converged <- native$solver_converged %||% fields$converged %||% native$converged %||%
    rep(NA,length(fields$lambda))
  fields$solver_termination_reason <- native$solver_termination_reason %||%
    rep(NA_character_,length(fields$lambda))
  good <- is.finite(fields$kkt) & fields$kkt <= spec$tol
  # Convex penalties that report a relative duality gap (the lasso) are
  # certified only when the gap also passes, which bounds the relative excess
  # objective by tol / (1 - tol) (inst/include/lasso_certificate.h).
  # NA (not NaN) marks the closed-domain links, which keep the KKT-only
  # certificate; a NaN or infinite gap is a failure.
  # The sparse group lasso reports the same gap (coef_certificate.h), as do
  # the generalized lasso and the group fused lasso (R/genlasso-gap.R). The
  # nonconvex coefficient penalties (coef_certificate.h) and the nonconvex
  # generalized penalties (R/nonconvex-gen-gap.R) report `local_gap`, the relative gap of a
  # convex majorant touching the objective at the point, which bounds how far
  # the point is from minimizing that majorant (not the decrease of the
  # objective itself); they are certified only when it passes as well.
  for (nm in c("gap", "local_gap")) if (!is.null(fields[[nm]])) {
    gv <- fields[[nm]]
    gap_na <- isTRUE(spec$capability$bounded) & is.na(gv) & !is.nan(gv)
    good <- good & (gap_na | (is.finite(gv) & gv <= spec$tol))
  }
  if (!is.null(fields$converged)) good <- good & fields$converged
  # A passing residual on a ray of strict descent toward an unattained
  # infimum (group TWIN twin.a on dependent columns; binomial MCP whose
  # coefficients past the knot separate the classes) is not a solution.
  descent <- !is.na(fields$solver_termination_reason) &
    fields$solver_termination_reason == "unbounded_descent"
  good <- good & !descent
  fields$converged <- good
  fields$coefficient_converged <- good
  fields$certificate_valid <- rep(isTRUE(spec$certificate_valid), length(good))
  fields$certified <- good & fields$certificate_valid
  fields$residual_type <- spec$capability$residual_type
  if (isTRUE(spec$interpolated)) {
    prediction <- .free_predict(data$x, fields$beta, fields$a0)
    metrics <- .fit_objectives(fields, spec, data, linear_predictor = prediction,
                               contrasts = .free_contrasts(fields$D, fields$beta))
  } else metrics <- .fit_objectives(fields,spec,data,native=native)
  fields$objective <- metrics$objective
  fields$loss <- metrics$loss
  fields$penalty_value <- metrics$penalty
  fields$deviance <- metrics$deviance
  fields$joint_objective <- metrics$joint_objective
  fields$conditional_objective <- metrics$conditional_objective
  fields$theta_residual <- metrics$theta_residual
  fields$theta_converged <- metrics$theta_converged
  fields$joint_converged <- good & metrics$theta_converged
  if (spec$penalty=="ssl" && is.null(spec$theta)) {
    fields$converged <- fields$joint_converged
    fields$certified <- fields$certified & fields$joint_converged
  }
  finite <- is.finite(fields$objective) & is.finite(fields$kkt) &
    (colSums(!is.finite(fields$beta))==0) & is.finite(fields$a0)
  fields$coefficient_converged <- fields$coefficient_converged & finite
  fields$joint_converged <- fields$joint_converged & finite
  fields$converged <- fields$converged & finite
  fields$certified <- fields$certified & finite
  fields$diagnostics <- .fit_diagnostic_table(fields,spec,native,finite)
  fields$attempted_diagnostics <- native$attempted_diagnostics
  fields$solver_trial <- if (isTRUE(native$cd_attempted)) list(
    algorithm="Gaussian residual coordinate descent",
    accepted=isTRUE(native$cd_accepted),
    path_sweep_budget=native$cd_path_sweep_budget,
    sweeps=native$cd_path_sweeps,
    points_attempted=native$cd_path_points_attempted,
    points_kept=native$cd_points_kept %||% 0L) else NULL
  fields$solver_algorithms <- fields$diagnostics$solver_route
  fields$solver_route <- fields$solver_route %||% fields$solver_algorithms
  fields$stopping_reason <- fields$diagnostics$stopping_reason
  inactive <- intersect(names(spec$control),names(spec$solver_control_usage)[!spec$solver_control_usage])
  if (length(inactive)) warning(sprintf("Solver control(s) %s are inactive under the chosen inner route; inspect fit_spec$solver_control_usage.",
    paste(inactive,collapse=", ")),call.=FALSE)
  if (any(descent) && identical(spec$penalty, "mcp")) {
    if (.mcp_descent_should_warn(descent, spec, warn_coefficient_failure))
      warning(structure(class = c("sparsenal_unbounded_descent", "warning", "condition"),
        list(message = sprintf("mcp: at %d of %d lambda values the returned point is not a local minimizer: the coefficients past the MCP knot separate the two classes completely, so scaling them up (with the intercept) lowers the deviance toward zero at a constant penalty, and the objective has no minimizer along that ray. These points are not certified (stopping_reason 'unbounded_descent'); a path that ends at a larger lambda avoids them.",
          sum(descent), length(good)), call = NULL)))
  } else if (any(descent))
    warning(sprintf("%s: at %d of %d lambda values the returned point is not a local minimizer: groups beyond tau with linearly dependent columns can grow along a null direction of x, lowering the objective without attaining its infimum. These points are not certified (stopping_reason 'unbounded_descent'); drop dependent columns (for example one level of each factor) or use the twin.b shape.",
      spec$penalty,sum(descent),length(good)),call.=FALSE)
  if (any(!good & !descent) && warn_coefficient_failure &&
      (identical(spec$penalty, "genlasso") || isTRUE(spec$interpolated)) &&
      length(fields$solver_algorithms) == length(good) &&
      all(grepl("null-space interpolation", fields$solver_algorithms[!good], fixed = TRUE))) {
    warning(sprintf(paste0("The unpenalized directions interpolate the response. ",
      "The minimum objective is zero. The largest computed objective is %.2e. ",
      "The relative duality gap is 1 for a positive objective, so %d of %d points remain uncertified."),
      max(fields$objective), sum(!good), length(good)), call. = FALSE)
  } else if (any(!good & !descent) && warn_coefficient_failure)
    warning(if (is.null(fields$gap) && is.null(fields$local_gap)) sprintf("%s: %d of %d lambda values did not reach tol %.2e (max KKT %.2e); inspect fit$converged and fit$kkt.",
      spec$penalty,sum(!good & !descent),length(good),spec$tol,max(fields$kkt)) else
      { gv <- fields$gap %||% fields$local_gap
        sprintf("%s: %d of %d lambda values did not reach tol %.2e (max KKT %.2e, max relative %s %.2e); inspect fit$converged, fit$kkt and fit$%s.",
      spec$penalty,sum(!good & !descent),length(good),spec$tol,max(fields$kkt),
      if (is.null(fields$gap)) "local model gap" else "duality gap",
      if (all(is.na(gv))) NA_real_ else max(gv,na.rm=TRUE),
      if (is.null(fields$gap)) "local_gap" else "gap") },call.=FALSE)
  if (spec$penalty=="ssl" && is.null(spec$theta) && any(!fields$theta_converged))
    warning(sprintf("ssl: %d of %d lambda values did not converge jointly in coefficients and theta; inspect sparsenal_diagnostics(fit).",
      sum(!fields$theta_converged),length(good)),call.=FALSE)
  structure(fields,class="sparsenal")
}

.fit_spec_selection_args <- function(fit) {
  spec <- fit$fit_spec
  if (is.null(spec))
    stop("This fit predates resolved model specifications; refit it before inference.",call.=FALSE)
  keys <- c("standardize","D","d.weights","gamma","gamma_scale","tau","terms","other","groups","overlap","d.groups","alpha","ridge",
            "group.weights","penalty.factor","lambda1","theta","tol","max_lla","lla_start",
            "nlambda","lambda_min_ratio","sigma_max","dfmax","pmax","fdev","devmax",
            "engine","solver","glm_method","sgl_inner","sieve","weights","offset","control")
  if (isFALSE(spec$glm_method_supplied)) keys <- setdiff(keys, "glm_method")
  # fdev and devmax are forwarded only when the caller supplied them, so a
  # refit resolves the same defaults as the original call (the nonconvex
  # penalties apply fdev only when it is supplied).
  for (k in c("fdev", "devmax"))
    if (!isTRUE(spec$path_controls_supplied[[k]])) keys <- setdiff(keys, k)
  args <- spec[intersect(keys,names(spec))]
  args[!vapply(args,is.null,logical(1))]
}
