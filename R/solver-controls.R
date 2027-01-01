# Only controls that change actual iteration/linear-solve behavior belong here.
# Defaults still come from each existing solver entry point. This avoids a
# second set of defaults drifting away from the algorithms.
.solver_control_names <- c("max_outer","max_inner","max_irls","max_theta_iter",
                           "sigma_scale")

.native_atoi <- function(value) {
  match <- regexpr("^[[:space:]]*[+-]?[0-9]+",value)
  if (match[1]<0L) 0 else as.double(regmatches(value,match))
}

.resolve_solver_control <- function(control, dots, capability) {
  if (!is.list(control) || (length(control) &&
      (is.null(names(control)) || any(!nzchar(names(control))) || anyDuplicated(names(control)))))
    stop("control must be a list with unique, nonempty names.",call.=FALSE)
  unknown <- setdiff(names(dots),c("weights","offset",.solver_control_names))
  if (length(dots) && (is.null(names(dots)) || any(!nzchar(names(dots)))))
    stop("All engine arguments in ... must be named; use control for solver budgets.",call.=FALSE)
  if (length(unknown)) stop(sprintf("Unknown fitting argument(s): %s.",paste(unknown,collapse=", ")),call.=FALSE)
  legacy <- dots[intersect(names(dots),.solver_control_names)]
  duplicate <- intersect(names(control),names(legacy))
  if (length(duplicate)) stop("Supply each solver control once, in control or ... .",call.=FALSE)
  control <- c(control,legacy)
  unknown <- setdiff(names(control),.solver_control_names)
  if (length(unknown)) stop(sprintf("Unknown solver control(s): %s.",paste(unknown,collapse=", ")),call.=FALSE)
  allowed <- c("max_outer","max_inner")
  if (capability$family_code!=0L) allowed <- c(allowed,"max_irls")
  if (capability$penalty=="ssl") allowed <- c(allowed,"max_theta_iter")
  if (capability$penalty %in% c("lasso","mcp","ssl","twin.a","twin.b"))
    allowed <- c(allowed,"sigma_scale")
  bad <- setdiff(names(control),allowed)
  if (length(bad)) stop(sprintf("Solver control(s) %s do not apply to this model route.",paste(bad,collapse=", ")),call.=FALSE)
  for (key in names(control)) {
    value <- control[[key]]
    if (!is.numeric(value) || length(value)!=1L || is.na(value) || !is.finite(value) || value<=0 ||
        (startsWith(key,"max_") && (value!=floor(value) || value>.Machine$integer.max)))
      stop(sprintf("control$%s must be a positive %s scalar.",key,
                   if (startsWith(key,"max_")) "integer" else "finite numeric"),call.=FALSE)
    if (startsWith(key,"max_")) control[[key]] <- as.integer(value)
  }
  control
}

.solver_call <- function(fun, control, ..., entry_point=deparse(substitute(fun))) {
  args <- list(...)
  fnames <- names(formals(fun))
  anames <- names(args)
  if (is.null(anames)) anames <- rep("",length(args))
  positional <- which(!nzchar(anames))
  available <- setdiff(fnames,anames[nzchar(anames)])
  if (length(positional)) anames[positional] <- available[seq_along(positional)]
  names(args) <- anames
  for (key in intersect(names(control),fnames)) args[[key]] <- control[[key]]
  result <- .cv_native(entry_point,fun,args)
  numeric_controls <- c(.solver_control_names,"sigma_max","sigma_init","sigma0",
                        "tol","max_lla","jac_floor","sigma_frac","glm_method","sgl_inner",
                        "solver_code")
  effective <- lapply(intersect(numeric_controls,fnames),function(key) {
    if (key %in% names(args)) args[[key]] else eval(formals(fun)[[key]],envir=environment(fun))
  })
  names(effective) <- intersect(numeric_controls,fnames)
  control_entry <- sub("^sparse_", "", entry_point)
  if (control_entry %in% c("ssnal_mcp_path_cpp","glm_mcp_path_cpp")) {
    effective$sigma_scale <- 1.5
    effective$sigma_max <- min(effective$sigma_max,.35*args$gamma)
    effective$sigma_init <- min(effective$sigma_init,effective$sigma_max)
    effective$max_outer <- max(effective$max_outer,5000L)
  }
  if (control_entry %in% c("ssnal_ssl_path_cpp","glm_ssl_path_cpp")) {
    effective$sigma_scale <- max(effective$sigma_scale,if (control_entry=="glm_ssl_path_cpp") 3 else 1.5)
    # Both SSL paths limit the inner sigma by the proximal curvature (below). The
    # GLM path has a further cap of 1 only when SSNAL_SSL_GLM_SIGMA_RAMP=0.
    if (effective$jac_floor>0 && control_entry=="glm_ssl_path_cpp" &&
        identical(Sys.getenv("SSNAL_SSL_GLM_SIGMA_RAMP"),"0"))
      effective$sigma_max <- min(effective$sigma_max,1)
    if (control_entry=="glm_ssl_path_cpp") {
      effective$max_outer <- max(effective$max_outer,5000L)
      effective$sigma_init <- min(max(effective$sigma_init,1e-12),effective$sigma_max)
    }
    gap <- args$lambda0-args$lambda1
    effective$ssl_prox_sigma_max <- pmin(effective$sigma_max,
      ifelse(gap==0,Inf,2/args$pen_scale/gap/gap))
    if (control_entry=="ssnal_ssl_path_cpp" && effective$jac_floor<=0 && effective$sigma_frac<.5)
      effective$ssl_prox_sigma_max <- pmin(effective$ssl_prox_sigma_max,
        ifelse(gap==0,Inf,4*effective$sigma_frac/args$pen_scale/gap/gap))
    effective$ssl_curvature_policy <- "sigma * pen_scale * (lambda0-lambda1)^2 / 4 <= 0.5"
    effective$ssl_stationarity_map <- "local weighted-l1 first-order fixed point"
    effective$theta_tol <- 1e-8
    effective$theta_inner_tol <- 1e-12
    effective$theta_inner_max_iter <- 128L
    effective$theta_solver <- "bracketed Newton conditional maximization"
  }
  if (control_entry %in% c("ssnal_twin_path_cpp","glm_twin_path_cpp")) {
    effective$sigma_scale <- 1.5
    effective$sigma_max <- min(effective$sigma_max,1)
    effective$sigma_init <- min(max(effective$sigma_init,1e-12),effective$sigma_max)
    effective$max_outer <- if (control_entry=="glm_twin_path_cpp") max(effective$max_outer,200L) else 200L
    effective$fista_max_iter <- if (control_entry=="glm_twin_path_cpp") 3000L else 5000L
    if (control_entry=="glm_twin_path_cpp") effective$fista_stall_window <- 300L
  }
  environment_keys <- c("SSNAL_MCP_DIRECT","SSNAL_MCP_LLA","SSNAL_MCP_LLA_MAX",
    "SSNAL_GRAM_ATD","SSNAL_GRAM_AJTRHS","SSNAL_LS_MAX","SSNAL_GLM_AA",
    "SSNAL_GLM_CD_COV","SSNAL_GLM_CD_MAXSWEEP","SSNAL_GLM_CD_C",
    "SSNAL_INNER_C","SSNAL_INNER_SHAPE","SSNAL_SGL_CD_MAXSWEEP",
    "SSNAL_GLM_WGRAM","SSNAL_GLM_WGRAM_CD","SSNAL_GLM_WGRAM_CHECK","SSNAL_GLM_PATH_RESUME",
    "SSNAL_GLM_ACCEPT_MATCH","SSNAL_GLM_ACTIVE_NEWTON",
    "SSNAL_GLM_NEWTON_FACTOR_UPDATE","SSNAL_CERT_NEWTON_PIVOT",
    "SSNAL_POLISH_CURVATURE_REUSE")
  if (control_entry %in% c("ssnal_groupfused_path_cpp", ".groupfused_glm"))
    environment_keys <- c(environment_keys, "SSNAL_GF_NESTED", "SSNAL_GF_SELECTION_NEWTON",
                          "SSNAL_NO_GF_PARTITION", "SSNAL_NO_GF_ADAPT", "SSNAL_NO_GF_CYCLE",
                          "SSNAL_GF_BETA", "SSNAL_NO_GF_REUSE", "SSNAL_NO_GF_FACE")
  if (control_entry %in% c("ssnal_groupfused_path_cpp", ".groupfused_glm", "group_newton_path_cpp"))
    environment_keys <- c(environment_keys, "SPARSENAL_GROUP_SELECTION", "SPARSENAL_GROUP_PCG",
                          "SPARSENAL_GROUP_PAIR", "SPARSENAL_GROUP_GRAM", "SSNAL_ENGINE_GAP", "SSNAL_GLM_GROUP_NEWTON")
  environment <- Sys.getenv(environment_keys,unset=NA_character_)
  environment <- environment[!is.na(environment)]
  usage <- stats::setNames(rep(TRUE,length(effective)),names(effective))
  if (control_entry == ".groupfused_glm" &&
      any(result$diagnostics$algorithms %in% c("group-selection-newton", "sparse-group-selection-newton")))
    usage[intersect(c("max_irls", "max_outer", "max_inner"), names(usage))] <- FALSE
  if (control_entry == "ssnal_groupfused_path_cpp" &&
      any(grepl("groupfused-nested", result$diagnostics$algorithms, fixed = TRUE))) {
    effective$nested_max_iter <- 40L
    usage["nested_max_iter"] <- TRUE
    if (all(result$diagnostics$algorithms == "groupfused-nested"))
      usage[intersect(c("max_outer", "max_inner", "sigma0"), names(usage))] <- FALSE
  }
  if (control_entry == "ssnal_groupfused_path_cpp" &&
      all(result$diagnostics$algorithms == "groupfused-face"))
    usage[intersect(c("max_outer", "max_inner", "sigma0"), names(usage))] <- FALSE
  if (control_entry == "ssnal_groupfused_path_cpp" &&
      any(result$diagnostics$algorithms == "groupfused-partition")) {
    effective$partition_max_releases <- 24L
    effective$partition_max_outer <- 60L
    effective$partition_max_inner <- 50L
    usage[c("partition_max_releases", "partition_max_outer", "partition_max_inner")] <- TRUE
    if (all(result$diagnostics$algorithms == "groupfused-partition"))
      usage[intersect(c("max_outer", "max_inner"), names(usage))] <- FALSE
  }
  if (isTRUE(result$cd_attempted)) {
    effective$cd_max_sweeps <- args$cd_max_sweeps %||% 10000L
    effective$cd_path_sweep_budget <- result$cd_path_sweep_budget
    wide_cd <- entry_point == "sparse_ssnal_sieve_path_cpp" && isTRUE(args$cd_budget_growth)
    effective$cd_movement_tolerance <- min(if (wide_cd) 1e-8 else 1e-9, .01*args$tol)
    usage[c("cd_max_sweeps","cd_path_sweep_budget","cd_movement_tolerance")] <- TRUE
    if (isTRUE(result$cd_accepted))
      usage[intersect(c("max_outer","max_inner","sigma_scale","sigma_max","sigma_init"),names(usage))] <- FALSE
  }
  glm_entry <- sub("^sparse_", "", entry_point)
  if (startsWith(glm_entry,"glm_")) {
    is_sgl <- grepl("sgl",entry_point)
    coordinate_glm <- glm_entry %in% c("glm_solve_path_cpp","glm_sieve_path_cpp",
      "glm_mcp_path_cpp","glm_ssl_path_cpp","glm_twin_path_cpp")
    bounded <- coordinate_glm && isTRUE(args$code %in% c(6L,8L,9L)) &&
      glm_entry %in% c("glm_solve_path_cpp","glm_sieve_path_cpp")
    cd <- (is_sgl && isTRUE(args$sgl_inner==1L)) ||
      (coordinate_glm && isTRUE(args$glm_method==2L)) || bounded
    if (cd) effective$cd_max_sweeps <- as.integer(max(1,.native_atoi(
      Sys.getenv(if (grepl("sgl",entry_point)) "SSNAL_SGL_CD_MAXSWEEP" else "SSNAL_GLM_CD_MAXSWEEP",
                 unset="1000"))))
    if (is_sgl && !cd) effective$sigma_max <- 1e6
    if (cd && !bounded) usage[intersect(c("max_outer","max_inner","sigma_scale","sigma_max"),names(usage))] <- FALSE
    if (bounded) {
      effective$admm_max_iter <- min(as.double(effective$max_irls)*effective$max_outer,.Machine$integer.max)
      effective$cd_max_sweeps <- effective$max_inner
      effective$admm_rho <- 1
      usage[intersect(c("sigma_scale","sigma_max","sigma_init"),names(usage))] <- FALSE
    }
  }
  attr(result,"solver_controls") <- effective
  attr(result,"entry_point") <- entry_point
  attr(result,"solver_environment") <- environment
  attr(result,"solver_control_usage") <- usage
  attr(result,"solver_start") <- list(path_continuation=TRUE,
    supplied_warm_beta_used=!is.null(args$warm_beta),
    supplied_warm_coefficients_used=!is.null(args$x_warm))
  result
}
