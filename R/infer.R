#' Post-selection inference for a sparsenal fit
#'
#' A single fit-first entry point for post-selection inference. Given a fitted
#' `sparsenal` or `cv.sparsenal` object and the data it was fit on, `infer()`
#' selects an inference method and returns confidence intervals and p-values for
#' the selected coefficients (or fused segments).
#'
#' `method = "auto"` uses polyhedral selective inference for an eligible
#' Gaussian identity fit at a supplied lambda, assumed fixed independently of
#' the response. CV fits and response-generated paths use randomized-response
#' selection instead. The returned `method` records the route. Polyhedral
#' inference after CV is refused because its fixed-lambda selection event does
#' not account for adaptive tuning.
#'
#' After cross-validation, the set tested by `infer()` can differ from the
#' set in `coef(object, s = s)`. In the split method, `y` is randomized into a
#' selection copy and an inference copy (for a Gaussian response, by adding
#' noise; see [split_infer] for the other families). The whole selection,
#' including cross-validation and the rule named by `s`, is repeated on the
#' selection copy, and the selected coefficients are then estimated by an
#' unpenalized least-squares (or GLM) refit on the inference copy. The
#' selection copy carries less information than `y`, so its selected set and
#' its lambda generally differ from those of the fit on all of `y`. The fit's
#' own set cannot be tested on the same data: its predictors were selected
#' because they appeared associated with `y`, so ordinary tests on `y`
#' overstate their significance, and the inference copy is independent of a
#' selection only when that selection used the selection copy alone. The fit's
#' set is stored in `fit_selected` and, when it differs, printed for
#' comparison; it is not tested.
#'
#' For a [fit_additive()] result, `infer(object)` reports the stored independent
#' Gaussian row-refit projection tests. That method uses the row partition and
#' basis frozen during fitting; see [additive_methods] for its assumptions and
#' the distinction between predictive and inferential components.
#'
#' Inference is not available for Cox fits (`family = "cox"`) or
#' multi-response Gaussian fits (`family = "mgaussian"`); `infer()` stops with
#' an error saying so.
#'
#' @param object a fitted `sparsenal` or `cv.sparsenal` object.
#' @section Models with terms:
#' For a model with structured terms (see [formula_terms] and [penalty_terms]),
#' `infer(object, data = data)` repeats the whole selection on the selection
#' copy of the response and refits the selected structure to the inference copy
#' without a penalty. The selected structure has one coefficient for each set of
#' levels that share a coefficient, relative to the set with the reference
#' level; one slope for each segment of a trend with `order = 2`; and one
#' coefficient for each selected column, main effect or interaction. The
#' coefficients describe the best approximation to the mean by the selected
#' model, which was selected without the inference copy. A `direction` of a
#' term applies to the selection, and the refit does not impose it. `tests` has a joint
#' Wald test for each `fuse()` term, of the hypothesis that all its levels have
#' the same coefficient, and for each selected group with several columns, of the
#' hypothesis that its coefficients are zero.
#'
#' For a chain of first differences the prediction rule for empty
#' levels supplies no additional observations. The refit omits these
#' levels and uses an observed reference set if the original reference
#' level was empty.
#'
#' The Gaussian, binomial (logit) and Poisson (log) models are supported,
#' without observation weights. For the Gaussian model the copies are
#' independent when `sigma` is the noise level. By default it is estimated by
#' the least-squares fit on all columns when that fit leaves at least 50 residual
#' degrees of freedom, and otherwise from the model selected by
#' cross-validation; `sigma` can also be supplied. For binomial and Poisson
#' models the inference relies on the large-sample normal approximation and on
#' the assumed distribution of the response.
#'
#' @param x the design matrix the model was fit on. For a fit from a formula,
#'   the data frame can be given here or as `data`.
#' @param y the response the model was fit on; not needed with a data frame. For a Gaussian `x = NULL`
#'   `cv.sparsenal` fit tuned with an offset, pass the original response; the
#'   stored offset is subtracted (with a message).
#' @param method one of `"auto"`, `"split"`, `"polyhedral"`.
#' @param s which lambda to use. For a `cv.sparsenal` fit, `"lambda.min"`
#'   (default) or `"lambda.1se"`, or a numeric value. With the split method, a
#'   character `s` names the rule applied to the cross-validation repeated on
#'   the selection copy, so the selection lambda is that copy's `lambda.min` or
#'   `lambda.1se` (stored as `selection_lambda`) and generally differs from the
#'   fit's; a numeric `s` does not change the split selection, which then uses
#'   `lambda.min` (and is refused for a denoising fit tuned by data thinning or
#'   SURE). For a plain `sparsenal` path fit, a single numeric lambda: it
#'   is required for the polyhedral method, and for the split method it is used
#'   only as the selection lambda of a Gaussian generalized-lasso denoising fit
#'   (`x = NULL`). When `s` names a lambda on the fitted path, the fit's own
#'   selected set at that lambda is stored in `fit_selected` for comparison.
#' @param level the confidence level (default 0.95).
#' @param which for the generalized lasso, an optional subset of coordinates to
#'   report; ignored for other cases.
#' @param data for a fit from a formula, the data frame the model was fit on.
#' @param ... forwarded to the underlying engine (e.g. `sigma`, `nfolds`,
#'   `seed`, `noise_ratio`). For `print()`, ignored.
#' @return a `sparsenal_psi` object (see [split_infer], [lasso_infer],
#'   [genlasso_infer]) with two added fields. `selected` holds the tested set:
#'   column indices for coefficient penalties, or boundary rows of `D` for a
#'   Gaussian generalized lasso. `fit_selected` holds, in the same indexing, the
#'   set selected by the fit itself from all of `y` at the lambda named by `s`
#'   (named by predictor for coefficient penalties), or `NULL` when `s` does not
#'   name a lambda on the fitted path. It is kept for comparison and is not
#'   tested. For a model with terms, the result has the elements `table` (one row
#'   for each coefficient, with its interval), `tests` (the joint tests), `theta`
#'   and `vcov` (all coefficients of the selected model and their covariance),
#'   and `selection` (the cross-validated fit to the selection copy).
#' @seealso [split_infer], [lasso_infer], [genlasso_infer]
#' @examples
#' set.seed(1)
#' x <- matrix(rnorm(100 * 20), 100, 20)
#' y <- x %*% c(rep(1, 4), rep(0, 16)) + rnorm(100)
#'
#' # CV tuning: infer() selects on a randomized response.
#' cv <- cv.sparsenal(x, y, penalty = "lasso", nfolds = 5)
#' infer(cv, x, y)
#'
#' # A generalized-lasso fit needs no separate function or re-supplied D:
#' fit <- sparsenal(x, y, penalty = "genlasso", D = fusion_matrix_1d(20))
#' infer(fit, x, y, s = stats::median(fit$lambda))
#'
#' # A model with terms: the sets of merged levels are compared.
#' n <- 400
#' d <- data.frame(age = factor(sample(c("18-34", "35-49", "50-64", "65+"), n, TRUE), ordered = TRUE),
#'                 z1 = rnorm(n), z2 = rnorm(n))
#' d$y <- (d$age > "35-49") + d$z1 + rnorm(n)
#' cv <- cv.sparsenal(y ~ fuse(age) + z1 + z2, data = d, nfolds = 5)
#' infer(cv, data = d, seed = 2)
#' @export
infer <- function(object, ...) UseMethod("infer")

#' @rdname infer
#' @export
infer.sparsenal <- function(object, x = NULL, y = NULL,
                            method = c("auto", "split", "polyhedral"),
                            s = NULL, level = 0.95, which = NULL, data = NULL, ...) {
  method <- match.arg(method)
  if (is.character(s))
    stop("a string s (e.g. \"lambda.min\") is only valid for a cv.sparsenal ",
         "fit; for a plain sparsenal path fit, pass a single numeric lambda.")
  if (!is.null(object$terms)) return(.infer_terms(object, data %||% x, y, method = method, level = level, which = which, ...))
  if (is.data.frame(data %||% x) && !is.null(object$design)) { d <- .terms_infer_data(object, data %||% x, y); x <- d$x; y <- d$y }
  .infer_dispatch(object, x, y, method = method, s = s, level = level,
                  which = which, ...)
}

# Cox and multi-response Gaussian fits: neither randomized (split)
# nor polyhedral inference is implemented for these families.
.infer_family_unavailable <- function(fit) {
  stop(sprintf(paste0("infer() is not available for family = '%s' (penalty '%s'): post-selection ",
                      "inference requires a Gaussian identity, binomial logit, Poisson log or Gamma log fit."),
               fit$family, fit$penalty %||% "lasso"), call. = FALSE)
}

#' @rdname infer
#' @export
infer.sparsenal_cox <- function(object, ...) .infer_family_unavailable(object)

#' @rdname infer
#' @export
infer.sparsenal_mgaussian <- function(object, ...) .infer_family_unavailable(object)

#' @rdname infer
#' @export
infer.cv.sparsenal <- function(object, x = NULL, y = NULL,
                               method = c("auto", "split", "polyhedral"),
                               s = c("lambda.min", "lambda.1se"),
                               level = 0.95, which = NULL, data = NULL, ...) {
  method <- match.arg(method)
  if ("select_s" %in% names(list(...)))
    stop("For a cv.sparsenal fit, the selection rule is set by s; pass s = \"lambda.min\" ",
         "or s = \"lambda.1se\" instead of select_s.", call. = FALSE)
  fit <- object$sparsenal.fit
  if (inherits(fit, c("sparsenal_cox", "sparsenal_mgaussian"))) .infer_family_unavailable(fit)
  if (!is.null(fit$terms)) return(.infer_terms(fit, data %||% x, y, select_s = if (is.numeric(s)) "lambda.min" else match.arg(s),
                                               method = method, level = level, which = which, ...))
  if (is.data.frame(data %||% x) && !is.null(fit$design)) { d <- .terms_infer_data(fit, data %||% x, y); x <- d$x; y <- d$y }
  # A denoising fit tuned by thinning or SURE chose lambda from all of y, so
  # reusing it would make the selection depend on the inference copy V. The
  # tuning is instead repeated on the fission selection copy U (split_infer(),
  # tune = object$method), so the selection depends on U only.
  if (object$method %in% c("thin", "sure")) {
    if (identical(method, "polyhedral"))
      stop("Polyhedral inference needs lambda fixed independently of y; use method = 'split'.", call. = FALSE)
    if (is.numeric(s))
      stop("A numeric s chosen after tuning on y is not independent of the inference copy; ",
           "use s = 'lambda.min' or 'lambda.1se', which are re-tuned on the selection copy.", call. = FALSE)
    if (identical(object$workflow_spec$family, "poisson"))
      stop("infer() is not available for a Poisson thinning fit (x = NULL, family = 'poisson'): ",
           "Poisson fission is not wired into this path. Gaussian denoising fits are supported.", call. = FALSE)
    if (!is.null(object$workflow_spec$offset)) {
      off <- object$workflow_spec$offset
      if (length(off) != length(y))
        stop(sprintf("y has length %d but the stored offset has length %d.", length(y), length(off)), call. = FALSE)
      message("The fit was tuned on y - offset; subtracting the stored offset (workflow_spec$offset) from y.")
      y <- as.numeric(y) - off
    }
    dots <- list(...)
    if (is.null(dots$sigma))
      stop("Inference after tuning a denoising fit needs a known sigma (pass sigma = ...).", call. = FALSE)
    fit <- object$sparsenal.fit
    args <- .fit_spec_selection_args(fit)
    args <- args[setdiff(names(args), c("lambda", "weights", "offset"))]
    K <- object$workflow_spec$nfolds %||% 5L
    message("Lambda is re-tuned by ", if (object$method == "thin") "data thinning" else "SURE",
            " on the fission selection copy, so the selection lambda differs from object$", match.arg(s), ".")
    res <- do.call(split_infer, c(list(x = NULL, y = y, family = "gaussian", penalty = fit$penalty,
                                       tune = object$method, nfolds = K, select_s = match.arg(s),
                                       level = level), utils::modifyList(args, dots)))
    res$selected <- res$boundary
    res$fit_selected <- .fit_selected_set(fit, object[[match.arg(s)]], "split",
                                          fused_tol = dots$fused_tol %||% 1e-6)
    return(res)
  }
  lam <- if (is.numeric(s)) s[1] else object[[match.arg(s)]]
  .infer_dispatch(fit, x, y, method = method, s = lam, level = level,
                  which = which, adaptive_tuning = TRUE,
                  select_s = if (is.numeric(s)) NULL else match.arg(s), ...)
}

# Core dispatcher: resolve the method, call the engine, harmonize the return.
.infer_dispatch <- function(fit, x, y, method, s, level, which,
                            adaptive_tuning = FALSE, select_s = NULL, ...) {
  if (is.null(fit$fit_spec))
    stop("This fit predates resolved model specifications; refit it before inference.",call.=FALSE)
  penalty <- if (is.null(fit$penalty)) "lasso" else fit$penalty
  family  <- fit$family
  spec <- fit$fit_spec
  p_fit <- spec$dimensions[["p"]]
  if (!is.null(x) && !is.null(p_fit)) {
    if (is.null(dim(x)) || ncol(x) != p_fit)
      stop(sprintf("x has %s columns but the fit has %d predictors.",
                   if (is.null(dim(x))) "no" else ncol(x), p_fit), call. = FALSE)
    if (nrow(x) != length(y))
      stop(sprintf("x has %d rows but y has length %d.", nrow(x), length(y)), call. = FALSE)
  }
  qualifies <- if (!is.null(spec$capability)) spec$capability$polyhedral else
    identical(family, "gaussian") &&
    identical(spec$family$link, "identity") &&
    penalty %in% c("lasso", "genlasso") && is.null(spec$penalty.factor)
  # The conditioning set of the polyhedral method is that of the L1 penalty.
  if (qualifies && !is.null(spec$ridge)) {
    if (identical(method, "polyhedral"))
      stop("Polyhedral inference is not available with ridge; use method = 'split'.", call. = FALSE)
    qualifies <- FALSE
  }
  if (adaptive_tuning && identical(method,"polyhedral"))
    stop("Polyhedral inference at a CV-selected lambda does not account for tuning; use method = 'split', or lasso_infer/genlasso_infer at a lambda fixed independently of y.",call.=FALSE)

  resolved <- switch(method,
    auto = if (qualifies && !adaptive_tuning && spec$lambda_source=="supplied") "polyhedral" else "split",
    polyhedral = {
      if (!qualifies)
        stop(sprintf(paste0("method = 'polyhedral' requires a gaussian family ",
                            "and a lasso or genlasso penalty; this fit is %s/%s. ",
                            "Use method = 'split' (or 'auto')."), family, penalty))
      "polyhedral"
    },
    split = "split")

  args <- .fit_spec_selection_args(fit)
  overrides <- list(...)
  protected <- c("family","penalty","terms","other","standardize","D","gamma","tau","groups","overlap","d.groups","alpha","ridge",
                 "group.weights","penalty.factor","lambda1","theta","weights","offset")
  for (key in intersect(protected,names(overrides))) {
    if (!identical(overrides[[key]],spec[[key]]))
      stop(sprintf("Inference cannot override fitted model setting '%s'; refit the model instead.",key),call.=FALSE)
  }
  args <- utils::modifyList(args,overrides)
  if (resolved == "polyhedral") {
    args$tol <- min(args$tol,1e-8)
    if (spec$lambda_source=="generated")
      warning("The original lambda path depended on y; polyhedral validity requires the requested s to be fixed independently of y.",call.=FALSE)
    if (is.null(s))
      stop(paste0("a plain sparsenal path fit has no selected lambda; pass ",
                  "s = <value> (a single lambda) for polyhedral inference, or ",
                  "fit with cv.sparsenal."))
    if (penalty == "lasso") {
      if (!is.null(which))
        stop("`which` is only supported for the genlasso polyhedral method")
      res <- do.call(lasso_infer,c(list(x=x,y=y,lambda=s,level=level),args))
    } else {  # genlasso
      args$D <- fit$D
      args$gamma <- fit$gamma
      res <- do.call(genlasso_infer,c(list(x=x,y=y,lambda=s,which=which,level=level),args))
    }
  } else {  # split
    if (!is.null(spec$capability)) .require_capability(spec$capability,"split")
    fam_split <- if (identical(family, "Gamma")) "gamma" else family
    split_args <- list(x = x, y = y, family = fam_split, penalty = penalty,
                       level = level, model_family = spec$family)
    # Denoising has no row-fold CV: the structural refit selects at the given s,
    # which must not have been chosen from y.
    if (is.null(x) && penalty == "genlasso" && is.null(args$lambda) && !is.null(s)) {
      split_args$lambda <- s
      if (identical(spec$lambda_source, "generated"))
        warning("The selection lambda comes from a path generated on y; fission validity requires it to be fixed without y.", call. = FALSE)
    }
    # A cross-validated fit with a design matrix re-tunes on the selection
    # copy; select_s says which of its lambda.min and lambda.1se to select at.
    if (!is.null(x) && !is.null(select_s)) split_args$select_s <- select_s
    res <- do.call(split_infer,c(split_args,args))
  }

  # Harmonize: expose a single `selected` field (active coords for coefficient
  # penalties, boundary D-rows for genlasso), keeping the engine's own field.
  res$selected <- if (!is.null(res$boundary)) res$boundary else res$active
  res$fit_selected <- .fit_selected_set(fit, s, resolved, fused_tol = args$fused_tol %||% 1e-6)
  res
}

# The set selected by the fit itself, from all of y, at lambda `lam`, in the
# indexing of the `selected` field of the `route` result: boundary rows of D
# for the Gaussian generalized lasso (rows of rbind(gamma I, D) for the
# polyhedral route with gamma > 0, as in genlasso_infer()), and column indices,
# named by predictor, otherwise. NULL when lam is not a lambda on the path.
.fit_selected_set <- function(fit, lam, route, fused_tol = 1e-6) {
  if (is.null(lam) || !is.numeric(lam) || length(lam) != 1L || !is.finite(lam) ||
      is.null(fit$beta) || is.null(fit$lambda)) return(NULL)
  j <- which(abs(fit$lambda - lam) <= 1e-10 * max(abs(lam), .Machine$double.xmin))
  if (!length(j)) return(NULL)
  beta <- as.numeric(as.matrix(fit$beta[, j[1], drop = FALSE]))
  penalty <- if (is.null(fit$penalty)) "lasso" else fit$penalty
  structural <- if (identical(route, "polyhedral")) identical(penalty, "genlasso")
                else identical(fit$family, "gaussian") && penalty %in% c("genlasso", "genmcp")
  if (!structural) {
    sel <- which(abs(beta) > 1e-8)
    nm <- rownames(fit$beta)
    names(sel) <- if (!is.null(nm)) nm[sel] else paste0("V", sel)
    return(sel)
  }
  if (is.null(fit$D)) return(NULL)
  D <- fit$D
  tol <- fused_tol
  if (identical(route, "polyhedral")) {
    gam <- if (is.null(fit$gamma)) 0 else fit$gamma
    if (gam > 0) D <- rbind(gam * Matrix::Diagonal(length(beta)), D)
    tol <- 1e-8
  }
  which(abs(as.numeric(D %*% beta)) > tol)
}
