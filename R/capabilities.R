# The registry describes implemented formulas and support, not empirical speed
# claims. Workflow-specific, data-dependent checks (rank, curvature, convergence)
# remain necessary after a combination passes these structural checks.
.penalty_contracts <- list(
  lasso = list(coordinates="standardized", raw=FALSE, r=TRUE, alo=TRUE,
               polyhedral=TRUE, structure="none", prox="exact soft threshold"),
  genlasso = list(coordinates="raw-analysis", raw=TRUE, r=TRUE, alo=TRUE,
                  polyhedral=TRUE, structure="D", prox="exact L1 / dual-box projection"),
  genmcp = list(coordinates="raw-analysis", raw=TRUE, r=FALSE, alo=FALSE,
                polyhedral=FALSE, structure="D", prox="MCP graph; convex LLA majorizers"),
  sgl = list(coordinates="standardized", raw=FALSE, r=FALSE, alo=TRUE,
             polyhedral=FALSE, structure="groups", prox="exact sparse-group shrinkage"),
  groupmcp = list(coordinates="standardized", raw=FALSE, r=FALSE, alo=FALSE,
                  polyhedral=FALSE, structure="groups", prox="exact group-MCP block minimizer"),
  grouptwin.a = list(coordinates="standardized", raw=FALSE, r=FALSE, alo=FALSE,
                     polyhedral=FALSE, structure="groups", prox="global group block minimizer (candidate comparison)"),
  grouptwin.b = list(coordinates="standardized", raw=FALSE, r=FALSE, alo=FALSE,
                     polyhedral=FALSE, structure="groups", prox="global group block minimizer (candidate comparison)"),
  groupfusedmcp = list(coordinates="raw-analysis", raw=TRUE, r=FALSE, alo=FALSE,
                       polyhedral=FALSE, structure="D + d.groups", prox="group MCP of D beta; convex LLA majorizers"),
  groupfused = list(coordinates="raw-analysis", raw=TRUE, r=FALSE, alo=TRUE,
                    polyhedral=FALSE, structure="D + d.groups", prox="exact group-ball projection"),
  mcp = list(coordinates="standardized", raw=FALSE, r=FALSE, alo=FALSE,
             polyhedral=FALSE, structure="none", prox="exact scalar MCP prox at admissible step"),
  ssl = list(coordinates="standardized", raw=FALSE, r=FALSE, alo=FALSE,
             polyhedral=FALSE, structure="none", prox="global scalar SSL minimizer"),
  twin.a = list(coordinates="standardized", raw=FALSE, r=FALSE, alo=FALSE,
                polyhedral=FALSE, structure="none", prox="global scalar candidate comparison"),
  twin.b = list(coordinates="standardized", raw=FALSE, r=FALSE, alo=FALSE,
                polyhedral=FALSE, structure="none", prox="global scalar candidate comparison"),
  gentwin.a = list(coordinates="raw-analysis", raw=TRUE, r=FALSE, alo=FALSE, polyhedral=FALSE,
                   structure="D", prox="TWIN of D beta; majorize-minimize stages"),
  gentwin.b = list(coordinates="raw-analysis", raw=TRUE, r=FALSE, alo=FALSE, polyhedral=FALSE,
                   structure="D", prox="TWIN of D beta; majorize-minimize stages"),
  groupfusedtwin.a = list(coordinates="raw-analysis", raw=TRUE, r=FALSE, alo=FALSE, polyhedral=FALSE,
                          structure="D + d.groups", prox="group TWIN of D beta; majorize-minimize stages"),
  groupfusedtwin.b = list(coordinates="raw-analysis", raw=TRUE, r=FALSE, alo=FALSE, polyhedral=FALSE,
                          structure="D + d.groups", prox="group TWIN of D beta; majorize-minimize stages")
)

.canonical_penalty <- function(penalty) {
  if (identical(penalty,"group")) "sgl" else penalty
}

.model_capability <- function(family, penalty, engine="cpp", design="dense",
                              latent=FALSE, penalty_factor=FALSE,
                              observation_options=FALSE) {
  penalty <- .canonical_penalty(penalty)
  fs <- glm_family_spec(family)
  if (fs$fallback) .native_family_error(fs$family$family,fs$family$link)
  pc <- .penalty_contracts[[penalty]]
  if (is.null(pc)) stop("Unknown penalty.",call.=FALSE)
  gi <- fs$code==0L
  bounded <- fs$code %in% c(6L,8L,9L)
  fit <- TRUE; reason <- ""
  if (penalty %in% c("groupfused","groupfusedmcp") && !gi &&
      (!fs$code %in% c(3L,7L) || design!="dense" || engine!="cpp")) {
    fit <- FALSE
    reason <- paste(penalty, "requires Gaussian identity or, for dense x and engine = 'cpp', binomial logit or Poisson log")
  } else if (penalty=="groupfusedmcp" && (design=="sparse" || engine!="cpp")) {
    fit <- FALSE; reason <- "groupfusedmcp currently requires a dense x (or, for Gaussian identity, x = NULL) and engine = 'cpp'"
  } else if (penalty %in% c("gentwin.a","gentwin.b") && (!gi || design!="identity" || engine!="cpp")) {
    fit <- FALSE; reason <- "gentwin currently requires Gaussian identity, x = NULL (denoising), and engine = 'cpp'"
  } else if (penalty %in% c("groupfusedtwin.a","groupfusedtwin.b") && (!gi || design=="sparse" || engine!="cpp")) {
    fit <- FALSE; reason <- paste("groupfusedtwin currently requires Gaussian identity, engine = 'cpp', and x = NULL",
                                  "(denoising) or a dense x with D from overlap_group_matrix()")
  } else if (penalty %in% c("grouptwin.a","grouptwin.b") && (!gi || design!="dense" || engine!="cpp")) {
    fit <- FALSE; reason <- "grouptwin currently requires Gaussian identity, a dense x, and engine = 'cpp'"
  } else if (penalty=="groupmcp" && (design!="dense" || engine!="cpp")) {
    fit <- FALSE; reason <- "groupmcp currently requires a dense x and engine = 'cpp'"
  } else if (engine=="r" && (!gi || !pc$r || latent || design!="dense" || penalty_factor)) {
    fit <- FALSE
    reason <- "engine = 'r' supports dense Gaussian identity lasso and genlasso only, without penalty.factor"
  } else if (design=="identity" && !(gi && penalty %in% c("genlasso","groupfused","genmcp","groupfusedmcp",
                                                         "gentwin.a","gentwin.b","groupfusedtwin.a","groupfusedtwin.b")) &&
             !(penalty=="genlasso" && !bounded)) {
    fit <- FALSE
    reason <- paste("x = NULL (denoising) requires genlasso (any family with an unbounded link)",
                    "or Gaussian identity groupfused or genmcp, and D")
  } else if (penalty_factor && !penalty %in% c("lasso","mcp","ssl","twin.a","twin.b")) {
    fit <- FALSE; reason <- "penalty.factor is supported for penalty = 'lasso', 'mcp', 'ssl', 'twin.a' and 'twin.b'"
  }
  sparse_analysis <- gi && engine == "cpp" &&
    penalty %in% c("genlasso", "groupfused")
  sparse_gl_genlasso <- engine == "cpp" && penalty == "genlasso" && !gi && !bounded
  sparse_genmcp <- engine == "cpp" && penalty == "genmcp" && !bounded
  sparse_lasso <- engine == "cpp" && (penalty == "lasso" ||
    (penalty %in% c("sgl", "mcp", "ssl", "twin.a", "twin.b") && !bounded))
  nonconvex <- penalty %in% c("mcp","genmcp","groupmcp","groupfusedmcp","ssl","twin.a","twin.b",
                              "grouptwin.a","grouptwin.b","gentwin.a","gentwin.b",
                              "groupfusedtwin.a","groupfusedtwin.b") ||
               !.family_eta_convex(fs)
  # x = NULL Poisson-log generalized lasso is tuned by Poisson thinning (R/cv-denoise.R).
  poisson_thin <- design=="identity" && penalty=="genlasso" &&
    identical(fs$family$family,"poisson") && identical(fs$family$link,"log")
  split_link <- (fs$family$family=="gaussian" && gi) ||
    (fs$family$family=="binomial" && fs$family$link=="logit") ||
    (fs$family$family %in% c("poisson","Gamma") && fs$family$link=="log")
  # ALO and randomized inference are implemented for the families up to the
  # Gamma (codes 0 to 12); inverse Gaussian, negative binomial and Tweedie
  # fits use explicit cross-validation.
  classic <- fs$code <= 12L
  # Family and link labels of the native code (Tweedie objects label their
  # links "mu^<power>"; the table names them).
  key <- names(.glm_family_codes)[match(fs$code,.glm_family_codes)]
  list(fit=fit, reason=reason, family_code=fs$code,
    family=.family_key_family(key), link=.family_key_link(key), penalty=penalty,
    engine=engine, design=design,
    storage=if (design=="identity") "implicit identity" else if (design=="sparse")
      if (sparse_lasso) "sparse with implicit centering; dense active/Gram blocks" else
      if (sparse_genmcp) "sparse with fill-guarded Gaussian fallback; implicit GLM transforms, sparse centered solves for graphs and other sparse penalties and dense Gram/active fallback" else
      if (sparse_gl_genlasso) "sparse with implicit GLM transforms, sparse centered solves for graphs and other sparse penalties and large wide Schur products; dense Gram/reduced blocks and bounded working fallback" else
      if (gi && penalty=="genlasso")
        "sparse with implicit large wide products; fill-guarded tall and small-wide dense fallback" else
      if (gi && penalty %in% c("groupfused","genlasso"))
        "sparse with fill-guarded dense fallback" else "densified"
      else "dense",
    observation_options=!penalty %in% c("gentwin.a","gentwin.b","groupfusedtwin.a","groupfusedtwin.b"),
    penalty_factor=penalty %in% c("lasso","mcp","ssl","twin.a","twin.b") && engine=="cpp",
    ridge=fit && penalty %in% c("lasso","mcp") && fs$code %in% c(0L,3L,7L,10L) && engine=="cpp" && design!="identity",
    standardize=!pc$raw, intercept=!(pc$raw && gi),
    coordinates=if (latent) "latent-standardized" else pc$coordinates,
    loss_normalization=if (pc$raw) "sum" else "mean",
    residual_type=if (nonconvex) "stationarity" else "optimality",
    required_structure=pc$structure, scalar_prox=pc$prox,
    cv=fit && (design!="identity" || gi || poisson_thin), predict=fit,
    cv_storage=if (design=="identity") (if (gi) "data thinning of the response (or SURE for the fused lasso)" else
      if (poisson_thin) "Poisson (multinomial) thinning of the counts" else "unsupported fixed domain") else
      if (design=="sparse" && gi && penalty=="genlasso" && engine=="cpp")
        "sparse row folds with implicit large wide products and fill-guarded dense fallback" else
      if (design=="sparse" && sparse_analysis)
        "sparse row folds with fill-guarded dense fallback" else
      if (design=="sparse" && sparse_lasso)
        "sparse row folds with implicit centering" else
      if (design=="sparse" && sparse_genmcp)
        "sparse row folds with guarded dense working blocks" else
      if (design=="sparse" && sparse_gl_genlasso)
        "sparse row folds with implicit GLM transforms, large wide Schur products and dense working blocks" else
      if (design=="sparse") "densified before row-fold fitting" else "dense",
    prediction_storage="sparse products for sparse newx; dense prediction matrix",
    overlapping_groups=penalty %in% c("sgl","groupmcp","grouptwin.b") && engine=="cpp",
    prediction_domain=if (design=="identity") "fixed coefficient domain; explicit design required" else "new rows with the same predictor columns",
    alo=fit && pc$alo && (gi || penalty!="groupfused") && design!="identity" && classic, bounded=bounded,
    alo_conditions=if (bounded) "certified fit, valid observed curvature, inactive likelihood-domain boundary, reliable leverage" else
      "certified fit, valid observed curvature, reliable leverage",
    polyhedral=fit && gi && pc$polyhedral && !penalty_factor && !observation_options,
    polyhedral_conditions="lambda fixed independently of y, identifiable selection geometry; known sigma for exact Gaussian validity",
    split=fit && split_link && (gi || !penalty %in% c("groupfused","groupfusedmcp")) && !observation_options &&
      (design!="identity" || (gi && penalty=="genlasso")),
    split_conditions="supported splitting link, no observation weights/offsets; estimated sigma/shape is approximate; identifiable inference refit")
}

# Cox proportional hazards rows (family = "cox", R/cox.R): lasso, MCP, the
# (sparse) group lasso and group MCP (overlapping groups included), twin.b
# (twin.a is refused) and the penalties of .cox_structured_penalties, on a dense
# x with the C++ engine; weights, offsets and strata; no ALO or post-selection
# inference.
# The columns are those of .model_capability.
.cox_capability <- function(penalty, engine = "cpp", design = "dense") {
  penalty <- .canonical_penalty(penalty)
  cap <- .model_capability(stats::binomial(), penalty, engine, design)
  structured <- penalty %in% .cox_structured_penalties
  fit <- (structured || penalty %in% c("lasso", "mcp", "sgl", "twin.b", "groupmcp")) && engine == "cpp" && design == "dense"
  cap$fit <- fit
  cap$reason <- if (fit) "" else
    paste("family = 'cox' supports penalty = 'lasso', 'mcp', 'sgl', 'group', 'groupmcp', 'twin.b', 'genlasso',",
          "'genmcp', 'groupfused' or 'groupfusedmcp' with a dense x and engine = 'cpp'")
  cap$family_code <- NA_integer_
  cap$family <- "cox"; cap$link <- "log hazard"
  cap$storage <- if (design == "identity") "implicit identity" else if (design == "sparse") "unsupported" else "dense"
  cap$observation_options <- TRUE
  cap$penalty_factor <- fit && !structured && !penalty %in% c("sgl", "groupmcp")
  cap$ridge <- FALSE
  cap$standardize <- !structured; cap$intercept <- FALSE
  cap$coordinates <- if (structured) "raw-analysis" else "standardized"
  cap$loss_normalization <- if (structured) "sum" else "mean"
  cap$residual_type <- if (penalty %in% c("lasso", "sgl", "genlasso", "groupfused")) "optimality" else "stationarity"
  cap$cv <- fit; cap$predict <- fit
  cap$cv_storage <- if (fit) "dense" else "unsupported"
  cap$overlapping_groups <- fit && penalty %in% c("sgl", "groupmcp")
  cap$alo <- FALSE; cap$bounded <- FALSE
  cap$alo_conditions <- "ALO is not available for family = 'cox'"
  cap$polyhedral <- FALSE; cap$split <- FALSE
  cap$split_conditions <- "post-selection inference is not available for family = 'cox'"
  cap$polyhedral_conditions <- cap$split_conditions
  cap
}

# Multi-response Gaussian rows (family = "mgaussian", R/mgaussian.R): the
# row-wise group lasso with one intercept per response, a dense x (a sparse x
# is densified) and the C++ engine; penalty.factor and observation weights, no
# offsets; no ALO or post-selection inference. The fit accepts
# penalty = "lasso" and, as names of the same row-wise group lasso (each
# predictor's K coefficients form one group), "group" and "sgl" (each of the 17 penalties was fitted, E5work/mgcap.R).
.mgaussian_capability <- function(penalty, engine = "cpp", design = "dense") {
  penalty <- .canonical_penalty(penalty)
  cap <- .model_capability(stats::gaussian(), penalty, engine, design)
  fit <- penalty %in% c("lasso", "sgl") && engine == "cpp" && design %in% c("dense", "sparse")
  cap$fit <- fit
  cap$reason <- if (fit) "" else
    "family = 'mgaussian' supports penalty = 'lasso' (the row-wise group lasso; 'group' and 'sgl' name the same fit) with a dense or sparse x and engine = 'cpp'"
  cap$family_code <- NA_integer_
  cap$family <- "mgaussian"; cap$link <- "identity"
  if (fit) {
    cap$required_structure <- "none (each predictor's K coefficients form one group; groups is not accepted)"
    cap$scalar_prox <- "exact row-wise group shrinkage"
  }
  cap$storage <- if (design == "identity") "implicit identity" else if (design == "sparse") "densified" else "dense"
  cap$observation_options <- FALSE
  cap$penalty_factor <- fit
  cap$ridge <- FALSE
  cap$standardize <- TRUE; cap$intercept <- TRUE
  cap$coordinates <- "standardized"; cap$loss_normalization <- "mean"
  cap$residual_type <- "optimality"
  cap$cv <- fit; cap$predict <- fit
  cap$cv_storage <- if (!fit) "unsupported" else if (design == "sparse") "densified before row-fold fitting" else "dense"
  cap$overlapping_groups <- FALSE
  cap$alo <- FALSE; cap$bounded <- FALSE
  cap$alo_conditions <- "ALO is not available for family = 'mgaussian'"
  cap$polyhedral <- FALSE; cap$split <- FALSE
  cap$split_conditions <- "post-selection inference is not available for family = 'mgaussian'"
  cap$polyhedral_conditions <- cap$split_conditions
  cap
}

.require_capability <- function(capability, workflow) {
  if (!isTRUE(capability[[workflow]])) {
    reason <- if (workflow=="fit") capability$reason else switch(workflow,
      cv="x = NULL denoising is tuned by data thinning or SURE, which require Gaussian identity (or Poisson log with penalty = 'genlasso')",
      alo="ALO is unavailable for this penalty or fixed-domain denoising; use explicit cross-validation for regression",
      split=if (capability$penalty %in% c("groupfused","groupfusedmcp") && !isTRUE(capability$family_code==0L))
        "randomized inference is unavailable for group-fused GLMs" else
        sprintf("randomized inference requires Gaussian identity, binomial logit, Poisson log, or Gamma log, without observation weights or offsets; the fitted link is '%s'",capability$link),
      polyhedral="polyhedral inference requires Gaussian identity lasso/genlasso without penalty.factor and a lambda fixed independently of y",
      "unsupported workflow")
    stop(sprintf("%s/%s with penalty '%s', engine '%s', design '%s': %s.",
      capability$family,capability$link,capability$penalty,capability$engine,
      capability$design,reason),call.=FALSE)
  }
  invisible(capability)
}

#' Supported model and workflow combinations
#'
#' Generates the capability matrix from the same registry used by fitting and
#' downstream workflows. A supported combination still requires valid inputs
#' and a certified numerical solution. Sparse input may be accepted and
#' densified: inspect `storage` rather than assuming sparse computation.
#'
#' @param penalty optional penalty names; `"group"` aliases `"sgl"`.
#' @param family optional family names or a family object; an object filters to
#'   its exact link. `NULL` includes every implemented GLM family/link pair,
#'   the Cox model (family `"cox"`, link column `"log hazard"`) and the
#'   multi-response Gaussian model (family `"mgaussian"`, link `"identity"`);
#'   names such as `"cox"` or `"mgaussian"` list only those rows.
#' @param engine optional subset of `"cpp"`, `"r"`.
#' @param design optional subset of `"dense"`, `"sparse"`, `"identity"`.
#' @return A data frame describing structural support, objective coordinates,
#'   observation options, support for the `ridge` argument, preprocessing, and
#'   conditional inference/ALO support. For supported fits,
#'   `observation_weights` and `offset` describe the two arguments
#'   separately. The column `observation_options` indicates support for
#'   both arguments. Individual fits can require strictly positive weights.
#'   Inference with supplied known nuisance parameters and inference using
#'   estimated nuisance parameters have different validity assumptions.
#' @export
#' @examples
#' sparsenal_capabilities(penalty = "genlasso", family = "gaussian", engine = "cpp")
sparsenal_capabilities <- function(penalty=NULL, family=NULL, engine=NULL, design=NULL) {
  penalties <- if (is.null(penalty)) names(.penalty_contracts) else
    unique(vapply(penalty,.canonical_penalty,character(1)))
  if (any(!penalties %in% names(.penalty_contracts))) stop("Unknown penalty.",call.=FALSE)
  engines <- if (is.null(engine)) c("cpp","r") else match.arg(engine,c("cpp","r"),several.ok=TRUE)
  designs <- if (is.null(design)) c("dense","sparse","identity") else
    match.arg(design,c("dense","sparse","identity"),several.ok=TRUE)
  keys <- names(.glm_family_codes)
  # Cox and multi-response Gaussian rows follow the GLM family/link rows: in
  # the default output, and when family names them; a family object
  # selects one GLM family/link pair.
  cox_rows <- is.null(family) || (is.character(family) && "cox" %in% family)
  mg_rows <- is.null(family) || (is.character(family) && "mgaussian" %in% family)
  if (!is.null(family)) {
    if (is.character(family)) keys <- keys[.family_key_family(keys) %in% family]
    else {
      fs <- glm_family_spec(family)
      if (fs$fallback) .native_family_error(fs$family$family,fs$family$link)
      keys <- names(.glm_family_codes)[.glm_family_codes == fs$code]
    }
    if (!length(keys) && !cox_rows && !mg_rows) stop("Unknown family.",call.=FALSE)
  }
  grid <- expand.grid(key=keys,penalty=penalties,engine=engines,design=designs,
                      stringsAsFactors=FALSE)
  # Negative binomial and Tweedie rows need MASS and statmod for a
  # representative family object (theta = 1, var.power = 1.5); they are
  # omitted when those packages are not installed.
  ok <- vapply(grid$key,function(k) !is.null(.family_from_key(k)),logical(1))
  grid <- grid[ok,,drop=FALSE]
  rows <- lapply(seq_len(nrow(grid)),function(i) {
    fc <- .family_from_key(grid$key[i])
    as.data.frame(.model_capability(fc,grid$penalty[i],grid$engine[i],grid$design[i]),
                  stringsAsFactors=FALSE)
  })
  cgrid <- expand.grid(penalty=penalties,engine=engines,design=designs,stringsAsFactors=FALSE)
  if (cox_rows)
    rows <- c(rows, lapply(seq_len(nrow(cgrid)),function(i)
      as.data.frame(.cox_capability(cgrid$penalty[i],cgrid$engine[i],cgrid$design[i]),
                    stringsAsFactors=FALSE)))
  if (mg_rows)
    rows <- c(rows, lapply(seq_len(nrow(cgrid)),function(i)
      as.data.frame(.mgaussian_capability(cgrid$penalty[i],cgrid$engine[i],cgrid$design[i]),
                    stringsAsFactors=FALSE)))
  out <- do.call(rbind,rows); rownames(out) <- NULL
  out$observation_weights <- out$fit & (out$observation_options | out$family == "mgaussian")
  out$offset <- out$fit & out$observation_options
  out
}
