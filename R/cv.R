#' Warm-started K-fold cross-validation for `sparsenal`
#'
#' Selects the penalty parameter `lambda` by K-fold cross-validation. A single
#' full-data fit is computed first; its `lambda` sequence becomes the master
#' grid used by every fold (so fold losses are comparable column-by-column).
#' Each fold then fits its own path from a cold start, routed by `sieve`
#' (default `"auto"`): Adaptive Sieving where it wins, the oracle path
#' elsewhere. Both reproduce the oracle path to solver tolerance, so the
#' cross-validation losses are unchanged by the routing choice.
#'
#' @param x design matrix (n x p), or a formula with `data`; see
#'   [formula_terms].
#' @param y response vector (length n).
#' @param penalty "lasso" (default), "genlasso", "genmcp", "sgl" ("group" is an alias
#'   defaulting `alpha = 0`) for the sparse group lasso, "groupfused" for the
#'   group fused lasso (needs `D` + `d.groups`), or one of the non-convex
#'   penalties "mcp", "groupmcp", "groupfusedmcp", "ssl", "twin.a", "twin.b",
#'   "grouptwin.a", "grouptwin.b". For the non-convex
#'   penalties, only `lambda` (or `lambda0` for `"ssl"`) is cross-validated;
#'   their shape parameters (`gamma` for MCP, `tau` for TWIN, `lambda1`/`theta`
#'   for SSL) are held fixed at the value supplied (or its default) across every
#'   fold, matching [sparsenal()]'s own path semantics. `method = "alo"` is
#'   unavailable for the non-convex penalties (ALO's Newton correction assumes
#'   a convex prox); use `method = "exact"` (the default).
#' @param family family specification: a name string, family generator, or
#'   `family` object (see [sparsenal()]).
#'   `family = "mgaussian"` runs exact K-fold cross-validation of the
#'   multi-response Gaussian lasso (`y` an n x K matrix), with the squared error
#'   (or, for `type.measure = "mae"`, the absolute error) summed over the
#'   responses. Each training fit uses its own weighted means and scales.
#'   The validation error averages the losses over observations using the
#'   supplied weights. Each fold must have positive total weight. A value
#'   of lambda qualifies for selection if the fit on all observations and
#'   every training fit pass their numerical checks and the validation
#'   mean and standard error are finite. The result has class
#'   `cv.sparsenal_mgaussian`. This family does not support offsets.
#'   `family = "cox"` runs exact K-fold cross-validation of the Cox lasso, MCP,
#'   group lasso, sparse group lasso, group MCP, `twin.b` (with `tau`),
#'   generalized lasso, generalized MCP, group fused lasso or group fused MCP
#'   with folds balanced on event status (within each stratum);
#'   `type.measure = "deviance"` (default)
#'   is the Verweij and van Houwelingen partial likelihood deviance (full-data
#'   deviance minus training deviance at the training coefficients, per unit
#'   of held-out weight, as `cv.glmnet`), `"C"` is Harrell's concordance of the
#'   held-out linear predictor (larger is better), and `"deviance.lp"` is the
#'   deviance of the full data at the assembled cross-validated linear
#'   predictors (ncvreg's default); `strata`, `ties` and `fdev` pass through `...`
#'   (`fdev` shapes the full-data path, whose lambda sequence every fold then
#'   solves whole; by default it applies to the lasso and the group penalties
#'   but not to MCP, group MCP or `twin.b`, as in [sparsenal()]); the result has
#'   class `cv.sparsenal_cox`. Both selection rules require a certificate
#'   on the full sample and every training fold, a finite score and a
#'   finite standard error. `eligible` identifies these values of lambda.
#'   `fold_diagnostics$certified` has one row per lambda and one column
#'   per fold. `fold_uncertified` gives the count of failures in each fold.
#' @param lambda optional user lambda sequence for the full-data fit. For
#'   `penalty = "ssl"` this seeds the `lambda0` ladder (SSL's own path
#'   parameter); `lambda1` stays fixed (see above).
#' @param nfolds number of folds (default 10); ignored if `foldid` is supplied.
#'   For `x = NULL` it is the number of thinning parts (default 5).
#' @param foldid optional integer vector of fold assignments (length n).
#' @param type.measure loss measure: "default", "mse", "mae", "deviance",
#'   "class" (binomial), or "auc" (binomial). "default" uses "mse" for
#'   Gaussian and "deviance" otherwise. With `x = NULL` only "mse" (Gaussian)
#'   and "deviance" (Poisson) are available.
#' @param method cross-validation engine: `"exact"` (default) runs warm-started
#'   K-fold CV; `"alo"` computes the whole CV curve from a single full-data fit
#'   via the approximate-leave-one-out (ALO) one-Newton-step correction
#'   (`nfolds`/`foldid` are ignored). When the ALO leverage is unreliable (a
#'   leverage near 1), the call warns and falls back to exact K-fold, reporting
#'   `method = "alo->exact-fallback"`. With `x = NULL` (Gaussian denoising)
#'   no row can be held out, because every observation is its own coefficient;
#'   `"thin"` (the default there) tunes lambda by data thinning and `"sure"`
#'   by Stein's unbiased risk estimate for the Gaussian fused lasso. See Details.
#' @param sigma noise standard deviation for `x = NULL` tuning. `NULL` (the
#'   default) estimates it by the median absolute deviation of the scaled
#'   differences `(D y)_i / ||D_i||`; the estimate is stored in
#'   `workflow_spec$sigma`. Supply it when it is known: an underestimate makes
#'   both selectors undersmooth. Not used (and refused) for Poisson thinning.
#' @param parallel run folds in parallel via [parallel::mclapply()] (fork).
#'   Defaults to `FALSE`. Each forked worker can end up copying much of the
#'   R session's memory (R's garbage collector writes to pages the workers
#'   share), so memory use can grow with the number of workers and the size
#'   of the session. Set `parallel = TRUE` when memory is ample. It
#'   transparently falls back to serial `lapply` when forking is unavailable
#'   or unhelpful -- on Windows, when the
#'   `parallel` package is missing, when only one core is usable, or when there
#'   are too few folds (`nfolds < 2`). Cores are capped at
#'   `min(nfolds, parallel::detectCores() - 1)`. Because fold assignment
#'   (`foldid`) is fixed *before* dispatch and each fold's fit is deterministic
#'   given its training rows, the parallel and serial paths produce the same
#'   `cvm`, `cvsd`, `lambda.min` and `lambda.1se`, up to rounding error with
#'   BLAS libraries whose results depend on memory alignment.
#' @param threads threads for the folds of exact K-fold cross-validation:
#'   `"auto"` (the default), or a positive integer; `1` runs serially. The
#'   folds' R code still runs in turn, but their native solves run
#'   concurrently on threads of the same R process, without forking. Threads
#'   reach the Gaussian lasso (on a dense `x`, including adaptive sieving on
#'   wide designs, and on a sparse `x`) and the GLM lasso without
#'   `penalty.factor` (path and certificate, dense or sparse `x`); other
#'   models run serially at any value. `"auto"` uses threads only on those
#'   routes, for the Gaussian lasso on a dense `x` only when the columns
#'   number more than twice the training rows (adaptive sieving) or the
#'   training rows number fewer than three times the columns (taller designs
#'   solve too quickly to gain), and only when the training rows times the
#'   columns reach 5000. It then uses `min(nfolds, physical cores / 2, 4)`
#'   threads, at most 2 when `_R_CHECK_LIMIT_CORES_` is set, at most
#'   `OMP_THREAD_LIMIT` when that is set, and fewer (down to 1) when the
#'   threads times an upper bound on the memory of one fold would exceed
#'   2 GiB. With `D` the bytes of a dense training-fold design and `G` those
#'   of a `p` x `p` matrix (counted when `p` is at most 3000), the bound is
#'   `2 D` for the Gaussian lasso through adaptive sieving, `4 D + 2 G` for
#'   the other dense Gaussian routes, `4 D` plus the GLM certificate's
#'   support columns for a GLM, and 4 times the training rows as a sparse
#'   matrix plus `2 G` for a sparse `x` (`2 D`, or the sparse rows once, more
#'   with `SSNAL_CV_NATIVE_OVERHEAD=0`). These bound the peak memory measured
#'   per additional concurrent fold on seven test designs. The cross-validation estimates, fold diagnostics and fold
#'   specifications are the same as the serial ones, up to rounding error with
#'   BLAS libraries whose results depend on memory alignment; only
#'   `workflow_spec$threads` records the difference. Memory grows with the
#'   number of folds held at once: each holds its training design,
#'   standardized once for all of its native calls, the working matrices of
#'   its solver and certificate, and for a sparse `x` a native copy of the
#'   design. `SSNAL_CV_NATIVE_OVERHEAD=0` selects a slower fold
#'   preprocessing and held-out scoring. With `parallel = TRUE`, `"auto"`
#'   resolves to 1, and an explicit `threads > 1` overrides `parallel`.
#'   Threads stay off while the solver profiling environment variables
#'   (`SSNAL_DIAG`, `SSNAL_GLM_PROF`, `SSNAL_KERNEL_PROF`) are set. A user
#'   interrupt is seen within 100 ms by the coordinating thread and stops the
#'   GLM solves at their next check; a Gaussian lasso fold finishes its solve
#'   first.
#' @param ... other arguments of the model, as in [sparsenal()], for example
#'   `ridge`, `groups`, `D`, `gamma`, `penalty.factor`, `weights`, `offset`,
#'   `nlambda`, `lambda.min.ratio` or `control`. They apply to the fit to all the
#'   data and to the fit in each fold. An argument that the penalty does not use is
#'   an error. With `x = NULL`, `offset` is available for the Gaussian family with
#'   the identity link and the Poisson with the log link (see Details).
#' @details **Denoising (`x = NULL`, Gaussian identity).** Data thinning splits
#'   the response into `K = nfolds` parts, `y = y_1 + ... + y_K`, by adding
#'   Gaussian noise of variance `sigma^2 / K` to each share `y / K` and removing
#'   its average across parts. Given the signal `mu`, the parts are independent
#'   `N(mu / K, sigma^2 / K)`, so the model is fit to `K / (K - 1) (y - y_k)`,
#'   which has mean `mu` and noise variance `sigma^2 K / (K - 1)` and keeps every
#'   vertex of the graph, and scored against `K y_k`, which is independent of
#'   that fit. Its held-out squared error differs from the error against `mu` by
#'   a constant in lambda. The lambda minimizing it is tuned for the inflated
#'   noise level, so `lambda.min` (and `lambda.1se`) are mapped by
#'   `sqrt((K - 1) / K)`, which is exact when the best lambda is proportional to
#'   the noise standard deviation, and rounded to the nearest grid value;
#'   the minimum of `cvm` therefore need not sit at `lambda.min`. The thinned
#'   parts are stored in `workflow_spec$thinned`. `"sure"` evaluates
#'   `||y - beta||^2 + 2 sigma^2 df - p sigma^2` per coordinate, with `df` the
#'   number of fused regions, which is the unbiased degrees of freedom of the
#'   fused lasso on a graph incidence `D`; it is unavailable for the nonconvex
#'   penalties, whose fits are discontinuous in `y`. Both use `sigma`; with an
#'   estimate the thinned parts are only approximately independent, and an
#'   underestimate correlates training and test noise. In a simulation study
#'   (chains, grids and k-nearest-neighbor graphs, `p` up to 1000) the
#'   thinning selection had median mean squared error 1.0 to 1.2 times the
#'   best value on the path for the fused lasso, generalized MCP and graph
#'   TWIN, with occasional selections near three times it for the nonconvex
#'   penalties. The 1-SE rule tends to oversmooth. The selected lambda depends
#'   on all of `y`, so [infer()] does not reuse it: given a known `sigma`, it
#'   repeats the tuning on the fission selection copy ([split_infer()] with
#'   `tune`), which keeps the selection independent of the inference copy.
#'   With an offset `o`, Gaussian tuning is that of `y - o`, and the returned
#'   fit is the fit to `y - o`; [infer()] subtracts the stored offset from the
#'   `y` it is given.
#'
#'   **Poisson denoising (`x = NULL`, `family = poisson()`, `penalty =
#'   "genlasso"`, `gamma = 0`).** The counts are split by drawing
#'   `(y_i1, ..., y_iK)` from a Multinomial(`y_i`; 1/K, ..., 1/K), so that given
#'   the rates `mu` the parts are independent Poisson(`mu / K`) with no noise
#'   level to estimate (the Poisson decomposition of data fission; Leiner, Duan,
#'   Wasserman and Ramdas, 2025, JASA). Fold `k` fits `y - y_k` with offset
#'   `o + log((K - 1) / K)`, so the fitted log rate keeps its full-data
#'   meaning, and scores `y_k` by Poisson deviance against
#'   `exp(o + u) / K`, an unbiased estimate (up to a constant in lambda) of the
#'   Poisson Kullback-Leibler risk of the training fit. Because the Poisson loss
#'   is not divided by `n`, a training lambda `l` corresponds exactly to
#'   `K l / (K - 1)` on the full-data scale (at dispersion `K / (K - 1)`);
#'   correcting the dispersion as in the Gaussian case gives the map
#'   `sqrt(K / (K - 1))` applied to `lambda.min` and `lambda.1se`, rounded to
#'   the grid. `offset` must be finite (drop zero-exposure coordinates). Other
#'   families, observation weights, `method = "sure"`, and the other Poisson
#'   denoising penalties stop with an error. In both families the offset is
#'   stored in `workflow_spec$offset` (with `workflow_spec$offset_handling`);
#'   response-scale predictions from `sparsenal.fit` need `newoffset = offset`
#'   (for Gaussian, add the offset back). [infer()] is not available for
#'   Poisson thinning fits.
#'
#'   Only lambdas certified on the full data and every training fold
#'   are eligible for selection. A fit that fails its numerical checks
#'   gives a warning. If `fold.stop` ends the fold paths early, later
#'   penalties have no validation estimate. These entries also have
#'   `cvm = NA` and `eligible = FALSE`. See `workflow_spec$fold_stop` for
#'   the number of penalties fitted in each fold. If no penalty is eligible,
#'   the call stops with an error. Inspect `eligible` and `fold_diagnostics`
#'   when increasing solver budgets or changing a grid. ALO additionally requires
#'   valid observed curvature and held-out predictions; otherwise it falls
#'   back to exact K-fold validation.
#'   `fold_diagnostics$paths` and `$specifications` retain each training fit's
#'   complete diagnostics and resolved specification. `workflow_spec` records
#'   requested/actual validation methods, fallback reasons, fold assignment,
#'   and parallel execution. Use [sparsenal_diagnostics()] with `folds = TRUE`
#'   to inspect full-data and fold results together.
#'   Gaussian generalized-lasso and group-fusion fits retain sparse designs in
#'   the full-data and training-fold calls. Each fold applies its own native
#'   shape/fill guard and can fall back to dense linear algebra.
#'   Non-Gaussian generalized lasso also preserves sparse row folds for native
#'   unbounded links, with implicit weighted centering. Its coefficient Grams
#'   and sieving reductions remain dense; wide/larger working problems fall back.
#'   Native lasso,
#'   sparse-group, MCP, SSL and TWIN fitting and CV use implicit sparse centering for Gaussian identity and
#'   all supported GLM links for lasso; sparse-group and the other coordinate
#'   penalties retain dense routes for the three bounded links.
#'   Active Newton blocks and coefficient Grams
#'   can still be dense. Generalized lasso and generalized MCP also retain
#'   dense routes for bounded links. Prediction uses sparse
#'   products when supplied a sparse design.
#' @return an object of class `cv.sparsenal` with components `lambda`, `cvm`,
#'   `cvsd`, `cvup`, `cvlo`, `lambda.min`, `lambda.1se`, `index`, `nzero`,
#'   `name`, `type.measure`, `method`, `sparsenal.fit`, and `call`. For
#'   `method = "alo"` (when ALO is reliable) it also carries `max_Hii`, the
#'   per-lambda maximum active-set leverage used by the reliability guard.
#'   With an MCP or TWIN penalty the path can jump from zero to a model with many
#'   coefficients. At each `lambda` where the fit to all the data is zero, `cvm`
#'   is the error of the zero model. If a training fold retains penalized
#'   effects, the package refits at larger penalties and verifies that the
#'   penalized effects vanish and the auxiliary fits are certified. A zero
#'   model retains unpenalized effects. For instance, two slopes with a
#'   penalty on their difference must agree but may both be nonzero. If
#'   verification fails, these scores are `NA`. When refits are needed,
#'   `fold_diagnostics$zero_model` records the last penalty, the number
#'   of attempts and the verification result.
#' @examples
#' set.seed(1)
#' n <- 100; p <- 20
#' x <- matrix(rnorm(n * p), n, p)
#' y <- as.numeric(x[, 1:3] %*% c(2, -2, 1) + rnorm(n))
#' cvfit <- cv.sparsenal(x, y, nfolds = 5)
#' cvfit                          # CV summary at lambda.min / lambda.1se
#' cvfit$lambda.min               # CV-selected lambda (min CV error)
#' coef(cvfit, s = "lambda.min")  # coefficients at the selected lambda
#' head(predict(cvfit, x, s = "lambda.min"))
#'
#' # Denoising a piecewise-constant signal on a chain: lambda by data thinning
#' yd <- rep(c(0, 2, -1), each = 40) + rnorm(120, sd = 0.5)
#' cvd <- cv.sparsenal(NULL, yd, penalty = "genlasso", D = fusion_matrix_1d(120))
#' cvd$lambda.min
#' cvd$workflow_spec$sigma       # estimated noise sd
#' @export
cv.sparsenal <- function(x, y, family = "gaussian", penalty = "lasso", lambda = NULL, ...,
                         nfolds = 10, foldid = NULL, type.measure = "default",
                         method = c("exact", "alo", "thin", "sure"), sigma = NULL,
                         parallel = FALSE, threads = "auto") {
  call <- match.call()
  if (.is_formula_call(x, match.call(expand.dots = FALSE)$...))
    return(.formula_fit(call, parent.frame(), cv.sparsenal))
  dots <- list(...)
  if (!is.null(dots[["data"]])) stop("data requires a formula as the first argument", call. = FALSE)
  args <- .supplied_arguments(call, environment(), dots, names(formals(cv.sparsenal)))
  args <- .multiplier_arguments(args[names(args) != "data"])
  fit <- .call_by_name(".cv_sparsenal_fit", .model_arguments(args, cv = TRUE))
  fit$call <- call
  fit
}

# Cross-validation, with the arguments as a flat list (R/arguments.R).
.cv_sparsenal_fit <- function(x, y, penalty = c("lasso", "genlasso", "genmcp", "sgl", "group",
                                           "groupfused", "mcp", "ssl",
                                           "twin.a", "twin.b", "groupmcp", "groupfusedmcp",
                                           "grouptwin.a", "grouptwin.b", "gentwin.a", "gentwin.b",
                                           "groupfusedtwin.a", "groupfusedtwin.b"),
                         family = "gaussian", D = NULL, gamma = 0,
                         tau = 0.15, lambda1 = 1, theta = NULL,
                         groups = NULL, alpha = 0, ridge = 0, group.weights = NULL,
                         d.groups = NULL, d.weights = NULL, penalty.factor = NULL,
                         weights = NULL, offset = NULL, nlambda = 100,
                         lambda = NULL, lambda.min.ratio = NULL, nfolds = 10,
                         foldid = NULL, type.measure = "default",
                         method = c("exact", "alo", "thin", "sure"), sigma = NULL,
                         sieve = "auto", parallel = FALSE, threads = "auto",
                         fold.stop = "auto", overlap = c("latent", "direct"),
                         terms = NULL, other = c("penalized", "unpenalized"), ...) {
  if (is.character(family) && length(family) == 1L && identical(family, "mgaussian")) {
    if (!is.null(offset))
      stop("family = 'mgaussian' does not support offsets", call. = FALSE)
    mg_bad <- setdiff(names(match.call())[-1L], c("x", "y", "family", "penalty", "penalty.factor", "nlambda",
      "lambda", "lambda.min.ratio", "nfolds", "foldid", "type.measure", "method", "parallel", "threads", "weights", "offset"))
    mg_bad <- mg_bad[mg_bad %in% names(formals(.cv_sparsenal_fit)) & mg_bad != "..."]
    if (length(mg_bad))
      stop(sprintf("family = 'mgaussian' does not support the argument(s) %s in cv.sparsenal (only the row-wise group lasso is available)",
                   paste(mg_bad, collapse = ", ")), call. = FALSE)
    if (isTRUE(parallel) || !identical(threads, "auto"))
      warning("family = 'mgaussian' cross-validation runs serially; parallel and threads are ignored", call. = FALSE)
    if (!missing(method) && !identical(method[1L], "exact"))
      stop("family = 'mgaussian' supports method = 'exact' only", call. = FALSE)
    return(.cv_mgaussian(x, y, weights = weights, lambda = lambda, nfolds = nfolds, foldid = foldid,
                         type.measure = type.measure, nlambda = nlambda,
                         lambda.min.ratio = lambda.min.ratio, call = match.call(),
                         penalty = if (missing(penalty)) "lasso" else penalty,
                         penalty.factor = penalty.factor, ...))
  }
  if (is.character(family) && length(family) == 1L && identical(family, "cox")) {
    cox_ok <- c("x", "y", "family", "penalty", "gamma", "penalty.factor", "weights", "offset",
                "nlambda", "lambda", "lambda.min.ratio", "nfolds", "foldid", "type.measure",
                "method", "parallel", "threads", "strata", "ties", "standardize", "tol", "glm_method",
                "control", "groups", "alpha", "group.weights", "tau", "fdev", "engine",
                "D", "d.groups", "d.weights", "overlap", "terms", "other")
    cox_bad <- setdiff(setdiff(names(match.call())[-1L], cox_ok), "")
    if (length(cox_bad))
      stop(sprintf("family = 'cox' does not support the argument(s) %s in cv.sparsenal",
                   paste(cox_bad, collapse = ", ")), call. = FALSE)
    if (isTRUE(parallel) || !identical(threads, "auto"))
      warning("family = 'cox' cross-validation runs serially; parallel and threads are ignored", call. = FALSE)
    if (!missing(method) && !identical(method[1L], "exact"))
      stop("family = 'cox' supports method = 'exact' only", call. = FALSE)
    cox_dots <- list(...)
    if (!is.null(cox_dots$engine) && !identical(tolower(cox_dots$engine[1L]), "cpp"))
      stop("family = 'cox' requires engine = 'cpp'", call. = FALSE)
    fit_args <- c(list(penalty = if (missing(penalty)) "lasso" else match.arg(penalty),
                       penalty.factor = penalty.factor, groups = groups, alpha = alpha,
                       group.weights = group.weights),
                  if (!missing(gamma)) list(gamma = gamma),
                  if (!missing(tau)) list(tau = tau),
                  list(D = D, d.groups = d.groups, d.weights = d.weights),
                  if (!missing(overlap)) list(overlap = match.arg(overlap)),
                  if (!is.null(terms)) list(terms = terms, other = match.arg(other)),
                  cox_dots[intersect(names(cox_dots), c("standardize", "tol", "glm_method", "control", "fdev", "ties"))])
    return(.cv_cox(x, y, weights = weights, offset = offset, strata = cox_dots$strata,
                   lambda = lambda, nfolds = nfolds, foldid = foldid, type.measure = type.measure,
                   nlambda = nlambda, lambda.min.ratio = lambda.min.ratio, call = match.call(),
                   fit_args = fit_args))
  }
  penalty <- match.arg(penalty)
  term_args <- if (!is.null(terms)) list(terms = terms, other = match.arg(other))
  if (!is.null(terms)) {
    if (is.null(x)) stop("terms require a design matrix x", call. = FALSE)
    penalty <- .terms_penalty(penalty)
  }
  if (identical(penalty, "group")) penalty <- "sgl"
  threads_requested <- .cv_threads_check(threads)
  direct <- !missing(overlap) && .is_direct_overlap(overlap, groups, penalty)
  # The threaded folds replay the native calls of the coordinate descent routes.
  if (direct || !is.null(terms) || !identical(as.numeric(ridge), 0)) threads_requested <- 1L
  # Convex lasso and (sparse) group lasso folds can continue a path from its
  # last solution (one-column warm_beta), with the same solutions. Latent
  # overlapping groups would start each part cold.
  resumable <- penalty %in% c("lasso", "sgl") && !is.null(x) && !is.list(groups) &&
    !identical(family, "negbin")
  # Each part repeats a setup of a few milliseconds, so "auto" is limited to
  # problems whose paths cost much more than that.
  if (identical(fold.stop, "auto")) {
    size <- if (!resumable) 0 else as.double(nrow(x)) * ncol(x)
    fold.stop <- resumable &&
      if (penalty == "sgl") size >= 4e4 && (ncol(x) > nrow(x) || !.is_gaussian_identity(.fit_family_object(family)))
      else size >= 1e5 && !.is_gaussian_identity(.fit_family_object(family))
  }
  fold_patience <- .cv_fold_stop_check(fold.stop)
  if (fold_patience > 0L && is.null(x))
    stop("fold.stop applies to exact K-fold cross-validation with a design x; x = NULL tuning has no training folds.",
         call. = FALSE)
  if (fold_patience > 0L && identical(penalty, "ssl"))
    stop(paste0("fold.stop is not available for penalty = 'ssl'. Its lambda0 grid increases, so lambda.1se ",
                "(the largest lambda0 within one standard error) lies after lambda.min, among the values ",
                "fold.stop leaves unfitted, and the costly end of the ladder is at its start, which a ",
                "prefix that does not satisfy the rule refits."), call. = FALSE)
  method_missing <- missing(method)
  method <- match.arg(method)
  struct_twin <- penalty %in% c("gentwin.a", "gentwin.b", "groupfusedtwin.a", "groupfusedtwin.b")
  if (struct_twin && is.null(x) && missing(tau)) tau <- "auto"
  if (struct_twin && is.null(x) && missing(nlambda)) nlambda <- 30L
  tau_search <- struct_twin && is.null(x) && (identical(tau, "auto") || length(tau) > 1L)
  if (!tau_search && (is.character(tau) || length(tau) != 1L))
    stop("tau = 'auto' or a vector of values is available for structured TWIN with x = NULL; otherwise tau is a single number.",
         call. = FALSE)
  if (tau_search && !identical(tau, "auto") && (!is.numeric(tau) || any(!is.finite(tau)) || any(tau <= 0)))
    stop("tau must be 'auto' or positive finite values", call. = FALSE)
  if (is.null(x)) {
    # Denoising: rows cannot be held out, so lambda is tuned by data thinning
    # or, for the fused lasso, SURE (R/cv-denoise.R).
    if (method_missing) method <- "thin"
    if (!method %in% c("thin", "sure"))
      stop("With x = NULL (denoising) every observation is its own coefficient, so rows cannot be held out; ",
           "use method = 'thin' (data thinning) or 'sure' (fused lasso).", call. = FALSE)
    if (missing(nfolds)) nfolds <- 5L
    if (!is.null(foldid)) stop("foldid does not apply to x = NULL; data thinning splits the response, not the rows.", call. = FALSE)
    if (!is.null(weights))
      stop("Observation weights are not yet supported for tuning x = NULL denoising; the supported observation ",
           "option is an offset (Gaussian identity or Poisson log).", call. = FALSE)
    denoise_offset <- NULL
    fs_denoise <- glm_family_spec(family)
    if (fs_denoise$fallback) .native_family_error(fs_denoise$family$family, fs_denoise$family$link)
    denoise_family <- if (fs_denoise$code == 0L) "gaussian" else
      if (identical(fs_denoise$family$family, "poisson")) "poisson" else NA_character_
    if (is.na(denoise_family))
      stop(sprintf(paste0("x = NULL tuning (data thinning, SURE) and offsets require Gaussian identity, or Poisson ",
                          "with the log link and penalty = 'genlasso' (gamma = 0); got %s/%s."),
                   fs_denoise$family$family, fs_denoise$family$link), call. = FALSE)
    if (!is.null(offset)) {
      offset <- as.numeric(offset)
      if (length(offset) != length(y) || anyNA(offset) || any(!is.finite(offset)))
        stop(sprintf("offset must be a finite numeric vector of length length(y) = %d.", length(y)), call. = FALSE)
    }
    if (identical(denoise_family, "gaussian")) {
      if (!type.measure %in% c("default", "mse"))
        stop("x = NULL tuning estimates mean squared error; type.measure must be 'default' or 'mse'.", call. = FALSE)
      # Identity link: an offset only shifts the response, so tune y - offset
      # (R/cv-denoise.R). The returned fit is the fit to y - offset.
      if (!is.null(offset)) { y <- as.numeric(y) - offset; denoise_offset <- offset; offset <- NULL }
    } else {
      if (!identical(fs_denoise$family$link, "log"))
        stop(sprintf("Poisson thinning for x = NULL requires the log link (the training offset log((K - 1) / K) rescales the mean); got link '%s'.",
                     fs_denoise$family$link), call. = FALSE)
      if (!identical(penalty, "genlasso"))
        stop(sprintf("x = NULL tuning with family = 'poisson' supports penalty = 'genlasso' (gamma = 0) only, the Poisson denoising fit sparsenal() provides; got penalty = '%s'.",
                     penalty), call. = FALSE)
      if (!isTRUE(all.equal(gamma, 0)))
        stop("x = NULL tuning with family = 'poisson' requires gamma = 0 (the generalized lasso).", call. = FALSE)
      if (identical(method, "sure"))
        stop("method = 'sure' is the Gaussian fused-lasso selector; for family = 'poisson' use method = 'thin' (Poisson thinning).",
             call. = FALSE)
      if (!type.measure %in% c("default", "deviance"))
        stop("Poisson thinning scores held-out Poisson deviance; type.measure must be 'default' or 'deviance'.", call. = FALSE)
      if (!is.null(sigma))
        stop("sigma does not apply to Poisson thinning, which needs no noise level; omit it.", call. = FALSE)
      yy <- suppressWarnings(as.numeric(y))
      if (anyNA(yy) || any(!is.finite(yy)) || any(yy < 0) || any(yy != round(yy)))
        stop("Poisson thinning requires y to be nonnegative integer counts.", call. = FALSE)
    }
  } else if (method %in% c("thin", "sure")) {
    stop("method = 'thin' and 'sure' tune x = NULL denoising; with a design use 'exact' or 'alo'.", call. = FALSE)
  }
  requested_method <- method
  workflow_fallback <- NULL
  is_ssl  <- identical(penalty, "ssl")
  is_twin <- penalty %in% c("twin.a", "twin.b", "grouptwin.a", "grouptwin.b",
                            "gentwin.a", "gentwin.b", "groupfusedtwin.a", "groupfusedtwin.b")
  is_nonconvex <- is_ssl || is_twin || penalty %in% c("mcp", "genmcp", "groupmcp", "groupfusedmcp")
  if (is_nonconvex && identical(method, "alo")) {
    stop("ALO is not available for the non-convex penalties (mcp/genmcp/groupmcp/ssl/twin); ",
         "use method = 'exact'.", call. = FALSE)
  }
  # MCP requires gamma > 1; the cv default gamma = 0 is the genlasso default, so
  # substitute the sparsenal() MCP default when the user did not supply gamma.
  if (penalty %in% c("mcp", "genmcp", "groupmcp", "groupfusedmcp") && missing(gamma)) gamma <- 3
  dots <- list(...)
  input_design <- if (is.null(x)) "identity" else
    if (methods::is(x,"sparseMatrix")) "sparse" else "dense"
  capability <- .model_capability(family,penalty,tolower(dots$engine[1] %||% "cpp"),
    input_design,latent=is.list(groups),penalty_factor=!is.null(penalty.factor),
    observation_options=!is.null(weights) || !is.null(offset))
  .require_capability(capability,"fit")
  .require_capability(capability,"cv")
  if (method=="alo" && direct)
    stop("method = 'alo' is not available for overlap = 'direct'; use method = 'exact'.", call. = FALSE)
  if (method=="alo" && !identical(as.numeric(ridge), 0))
    stop("method = 'alo' is not available with ridge; use method = 'exact'.", call. = FALSE)
  if (method=="alo" && !is.null(terms)) stop("method = 'alo' is not available with terms; use method = 'exact'.", call. = FALSE)
  if (method=="alo") .require_capability(capability,"alo")
  # Preserve row slices for native sparse analysis penalties and lasso. Each
  # fold resolves its own preprocessing or Gram-fill decision.
  preserve_sparse <- capability$engine == "cpp" &&
    ((capability$family_code == 0L && penalty == "groupfused") ||
       penalty == "lasso" ||
       (penalty %in% c("genlasso", "genmcp", "sgl", "mcp", "ssl", "twin.a", "twin.b") && !capability$bounded))
  indexed <- inherits(x, "sparsenal_indexed_formula")
  if (!is.null(x)) {
    if (!indexed) x <- .validate_x(x, preserve_sparse = preserve_sparse)
    y <- .validate_y(y, .family_name(family))
    n <- if (indexed) x$n else nrow(x)
    if (length(y) != n)
      stop(sprintf("length(y) = %d does not match the number of rows of x = %d",
                   length(y), n), call. = FALSE)
  } else {
    y <- .validate_y(y, .family_name(family))
    n <- length(y)
  }

  resolved <- cv_resolve_measure(family, type.measure)

  # Forward lambda.min.ratio under sparsenal()'s argument name only when set.
  lmr_args <- if (is.null(lambda.min.ratio)) list()
              else list(lambda_min_ratio = lambda.min.ratio)
  # weights/offset enter sparsenal() via `...` and are only consumed by the GLM
  # and genlasso-GLM branches; the Gaussian lasso/genlasso branches forward `...`
  # straight to the C++ solver, which rejects extra named args. So only pass
  # weights/offset when the user actually supplied them.
  wo_args <- c(if (!is.null(weights)) list(weights = weights),
               if (!is.null(offset))  list(offset = offset))

  # SGL penalty args threaded to the full fit AND every fold fit (and the ALO
  # path picks them up from the fit object). Only forwarded for penalty = "sgl".
  sgl_args <- if (penalty %in% c("sgl", "groupmcp", "grouptwin.a", "grouptwin.b"))
    c(list(groups = groups, alpha = alpha),
      if (!is.null(group.weights)) list(group.weights = group.weights),
      if (direct) list(overlap = "direct"))
    else list()

  # Group-fused penalty args threaded to the full fit AND every fold fit (and the
  # ALO path picks D/d.groups/group.weights up from the fit object). d.groups has
  # length m = nrow(D) (a partition of the D-ROWS, NOT a length-p column grouping);
  # D is unchanged across folds (the row-based fold split only subsets x/y rows).
  gf_args <- if (penalty %in% c("groupfused", "groupfusedmcp", "groupfusedtwin.a", "groupfusedtwin.b"))
    c(list(d.groups = d.groups),
      if (!is.null(group.weights)) list(group.weights = group.weights))
    else list()

  # Row weights of D for the generalized lasso and generalized MCP.
  if (!is.null(d.weights) && penalty %in% c("genlasso", "genmcp", "gentwin.a", "gentwin.b"))
    gf_args <- c(gf_args, list(d.weights = d.weights))

  # Non-convex penalty shape args (tau for TWIN, lambda1/theta for SSL) threaded
  # to the full fit AND every fold fit. Held fixed across CV -- not tuned.
  nc_args <- if (is_twin) list(tau = tau)
             else if (is_ssl) c(list(lambda1 = lambda1),
                                if (!is.null(theta)) list(theta = theta))
             else list()

  # SSL's path parameter is lambda0; all other penalties use lambda.
  path_arg <- function(grid) if (is_ssl) list(lambda0 = grid) else list(lambda = grid)

  # penalty.factor (per-coefficient weights, lasso) is a fixed length-p vector,
  # independent of the fold split, so the SAME vector goes to the full fit and
  # every fold. Threaded only when supplied (NULL leaves the byte-identical path).
  pf_args <- if (!is.null(penalty.factor)) list(penalty.factor = penalty.factor)
             else list()

  # Structured TWIN denoising: tau is in the units of D beta, so by default it
  # is tuned with lambda over tau = c sigma_hat (R/cv-denoise.R).
  if (tau_search) {
    if (!identical(method, "thin"))
      stop("Searching over tau requires method = 'thin'.", call. = FALSE)
    if (is.null(sigma)) sigma <- .denoise_sigma(y, .as_dgC_matrix(D))
    if (length(sigma) != 1L || !is.numeric(sigma) || !is.finite(sigma) || sigma <= 0)
      stop("sigma must be a single positive number", call. = FALSE)
    mult <- if (identical(tau, "auto")) .twin_tau_multipliers else rep(NA_real_, length(tau))
    taus <- if (identical(tau, "auto")) mult * sigma else as.numeric(tau)
    fit_tau <- function(tv) do.call(.sparsenal_fit, c(list(x = NULL, y = y, penalty = penalty, family = family,
                                                     D = D, nlambda = nlambda, sieve = sieve, tau = tv),
                                                path_arg(lambda), gf_args, lmr_args, dots))
    return(.cv_denoise_record_offset(
      .cv_denoise_tau(fit_tau, taus, mult, y, D, penalty, nfolds, sigma, parallel,
                      match.call(), capability, requested_method), denoise_offset, offset))
  }

  # The default grid is sensitive to rounding when a training set has
  # no observations at one of the levels. Check the split before the
  # full fit so the original grid can be computed in a single pass.
  folds <- NULL
  if (indexed && is.null(lambda)) {
    folds <- .cv_partition(n, nfolds, foldid)
    obs <- .validate_observation_args(weights, offset, n)
    if (.cv_absent_level(x, folds$foldid, obs$weights)) x <- .terms_expand(x)
  }

  # 1. Full-data fit -> master lambda grid + warm-start coefficients.
  full <- do.call(.sparsenal_fit, c(list(x = x, y = y, penalty = penalty,
                                    family = family, D = D, gamma = gamma,
                                    nlambda = nlambda, sieve = sieve),
                               path_arg(lambda),  # lambda = lambda, or lambda0 = lambda for ssl
                               sgl_args, gf_args, nc_args, wo_args, lmr_args,
                               pf_args, term_args, if (!identical(as.numeric(ridge), 0)) list(ridge = ridge), dots))
  master <- full$lambda
  nl <- length(master)

  if (is.null(x))
    return(.cv_denoise_record_offset(
      .cv_denoise(full, y, D, penalty, gamma, method, nfolds, sigma, parallel,
                  match.call(), capability, requested_method, offset = offset), denoise_offset, offset))

  # 1b. ALO fast path: compute the whole CV curve from `full` alone.
  if (identical(method, "alo")) {
    ac <- alo_curve(full, x, y, weights = weights, family = family,
                    D = D, gamma = gamma, type.measure = resolved)
    if (isTRUE(ac$reliable)) {
      return(.cv_build(master, ac$cvm, ac$cvsd, full, resolved,
                       method = "alo", call = match.call(),
                       max_Hii = ac$max_Hii,
                       workflow=list(requested_method=requested_method,actual_method="alo",
                         fallback_reason=NULL,capability=capability)))
    }
    warning(sprintf("ALO unreliable (%s); falling back to exact K-fold",ac$reason),call.=FALSE)
    method <- "alo->exact-fallback"
    workflow_fallback <- ac$reason
  }

  # 2. Folds.
  if (is.null(folds)) folds <- .cv_partition(n, nfolds, foldid)
  foldid <- folds$foldid
  nfolds <- folds$nfolds

  # 3. Per-fold fit + held-out loss.
  # Every fold must solve the complete master grid. User-supplied truncation
  # controls may shape the full-data master path, but cannot independently cut
  # validation folds at different positions.
  fold_dots <- .fit_spec_selection_args(full)
  fold_dots$weights <- NULL; fold_dots$offset <- NULL
  fold_dots$fdev <- 0
  fold_dots$devmax <- 2
  fold_dots$dfmax <- -1L
  fit_fold <- function(k, grid, start = NULL) {
    train <- foldid != k
    wo_k <- c(if (!is.null(weights)) list(weights = weights[train]),
              if (!is.null(offset))  list(offset = offset[train]))
    # The training design (R/cv-heldout.R): the rows of a dense x as an index
    # where the fit standardizes them in place, otherwise x[train, ]; and the
    # held-out loss formed natively where covered, otherwise by predict() and
    # cv_measure().
    # family = "negbin": the folds' "theta is infinite" warnings are muffled
    # here and summarized once after the folds (nb_inf below).
    withCallingHandlers(.mcp_descent_fold_quiet(do.call(.sparsenal_fit,
                     c(list(x = .cv_fold_design(x, train, penalty, fold_dots$engine %||% "cpp"),
                            y = y[train],
                            penalty = penalty,
                            family = if (isTRUE(full$fit_spec$theta_estimated)) "negbin" else
                              full$fit_spec$family),
                       path_arg(grid),   # lambda = grid, or lambda0 = grid for ssl
                       if (!is.null(start)) list(warm_beta = start),
                       wo_k, fold_dots))),
      sparsenal_terms_message = function(m) invokeRestart("muffleMessage"),
      sparsenal_negbin_theta_infinite = function(w) invokeRestart("muffleWarning"))
  }
  # Fit fold k at master[from:m]. `start`, the fold's coefficients at
  # master[from - 1], continues its path (fold.stop).
  one_fold <- function(k, m = nl, from = 1L, start = NULL) {
    train <- foldid != k
    npt <- m - from + 1L
    fit_k <- fit_fold(k, master[from:m], start)
    loss <- .cv_fold_loss(fit_k, x, !train, y, offset, weights, family, resolved)
    invalid_eta <- attr(loss, "invalid_eta") %||% integer(length(loss))
    if (length(loss) != npt) {
      stop(sprintf(
        "internal CV error: fold %d returned %d losses for a %d-lambda master grid",
        k, length(loss), npt
      ), call. = FALSE)
    }
    # fold.stop: values outside the fitted range have no estimate yet.
    pad <- function(v, fill) c(rep(fill, from - 1L), v, rep(fill, nl - m))
    list(loss = pad(loss, NA_real_), range = from:m,
         mass = if (is.null(weights)) sum(!train) else sum(weights[!train]),
         certified = pad(fit_k$certified, FALSE), converged = pad(fit_k$converged, FALSE),
         kkt = pad(fit_k$kkt, NA_real_), diagnostics=fit_k$diagnostics,
         specification=fit_k$fit_spec,
         nb_inf = sum(is.infinite(fit_k$nb_theta %||% numeric(0))),
         invalid_eta = pad(invalid_eta, 0L), zero = pad(.cv_zero_fit(fit_k), TRUE),
         last = if (m < nl && npt > 0L && resumable)
           structure(as.matrix(fit_k$beta[, npt]), a0 = fit_k$a0[npt]))
  }

  # Threads for the folds' native solves (R/cv-threads.R): "auto" resolves to a
  # count only on the threaded routes and above the measured size threshold.
  threads <- .cv_threads_resolve(threads_requested, x = x, penalty = penalty,
    family = full$fit_spec$family, n_train = n - max(tabulate(foldid)),
    nfolds = nfolds, penalty.factor = penalty.factor, sieve = sieve, parallel = parallel)
  # family = "negbin": a fold makes a data-dependent sequence of native calls
  # (one per alternation round), which the threaded replay of .cv_fold_loop
  # would re-run once per call; its folds run serially.
  if (isTRUE(full$fit_spec$theta_estimated)) threads <- 1L

  # Parallel fold execution (fork) where safe; serial fallback otherwise.
  # `foldid` is already fixed above, and `one_fold(k)` is a pure function of its
  # training rows (no RNG), so the parallel and serial paths return identical
  # per-fold losses in identical order -- only wall-clock time changes.
  use_parallel <- isTRUE(parallel) &&
    requireNamespace("parallel", quietly = TRUE) &&
    .Platform$OS.type != "windows" &&
    nfolds >= 2L
  ncores <- 1L
  parallel_fallback <- NULL
  if (isTRUE(full$fit_spec$theta_estimated) && !is.character(threads_requested) &&
      isTRUE(threads_requested > 1))
    parallel_fallback <- "family = 'negbin' folds run without threads"
  if (use_parallel && threads > 1L) {
    use_parallel <- FALSE
    parallel_fallback <- "threads > 1 requested; folds run on threads instead of forked processes"
  }
  if (isTRUE(parallel) && !use_parallel && is.null(parallel_fallback))
    parallel_fallback <- if (.Platform$OS.type=="windows") "fork unavailable on Windows" else "parallel execution unavailable or unhelpful"
  if (use_parallel) {
    ncores <- .cv_fork_count(nfolds)
    if (ncores < 2L) { use_parallel <- FALSE; parallel_fallback <- "only one usable core" }
  }
  .cvt$cross <- .lasso_cv_cross(full, x, weights, penalty)
  on.exit(.cvt$cross <- NULL, add = TRUE)
  run_folds <- function(m, from = 1L, prior = NULL) {
  one_fold_m <- function(k) one_fold(k, m, from, prior[[k]]$last)
  if (use_parallel) {
    fl <- parallel::mclapply(seq_len(nfolds), one_fold_m, mc.cores = ncores)
    # mclapply reports a forked worker's failure as a try-error in that slot
    # (rather than aborting). If any fold failed in the fork, re-run serially so
    # the real error surfaces and results stay correct.
    if (any(vapply(fl, inherits, logical(1), what = "try-error"))) {
      use_parallel <<- FALSE
      parallel_fallback <<- "forked worker failed; all folds rerun serially"
      lapply(seq_len(nfolds), one_fold_m)
    } else fl
  } else {
    .cv_fold_loop(nfolds, one_fold_m, threads)
  }
  }
  fold_stop <- NULL
  if (fold_patience == 0L) {
    fold_losses <- run_folds(nl)
  } else {
    # fold.stop: fit a prefix of the grid; double it until the rule holds.
    # Resumable folds continue from their last solution, half as far again at
    # each step; other folds are refitted from the start on a doubled prefix.
    m <- min(nl, max(2L * fold_patience + 1L, ceiling((if (resumable) 0.2 else 0.3) * nl)))
    prefixes <- integer()
    fold_losses <- NULL
    repeat {
      fold_losses <- if (is.null(fold_losses) || !resumable) run_folds(m) else
        .cv_fold_append(fold_losses, run_folds(m, prefixes[length(prefixes)] + 1L, fold_losses))
      prefixes <- c(prefixes, m)
      if (m >= nl || .cv_fold_stop_reached(fold_losses, m, full$certified, fold_patience,
                                             cv_measure_decreasing(resolved))) break
      m <- min(nl, if (resumable) ceiling(1.5 * m) else 2L * m)
    }
    fold_stop <- list(patience = fold_patience, fitted = m, prefixes = prefixes,
                      stopped = m < nl)
  }
  thread_stats <- attr(fold_losses, "threads")

  # 4. Aggregate by held-out observation mass. Equal averaging of fold means is
  # biased when fold sizes or prior-weight totals differ.
  cvraw <- matrix(vapply(fold_losses, `[[`, numeric(nl), "loss"), nrow=nl)
  fold_mass <- vapply(fold_losses, `[[`, numeric(1), "mass")
  zero_at <- .cv_zero_at(penalty, .cv_zero_fit(full),
                         matrix(vapply(fold_losses, `[[`, logical(nl), "zero"), nrow = nl))
  zero <- NULL
  if (length(zero_at)) {
    zero <- .cv_zero_search(master, function(lam) {
      loss <- numeric(nfolds)
      invalid <- integer(nfolds)
      for (k in seq_len(nfolds)) {
        f <- fit_fold(k, lam)
        if (!isTRUE(f$certified[1L]) || !isTRUE(.cv_zero_fit(f)[1L]))
          return(list(ok = FALSE))
        value <- .cv_fold_loss(f, x, foldid == k, y, offset, weights, family, resolved)
        invalid[k] <- attr(value, "invalid_eta") %||% 0L
        loss[k] <- if (invalid[k] == 0L) value else NA_real_
      }
      list(ok = TRUE, loss = loss, invalid = invalid)
    })
    cvraw[zero_at, ] <- if (zero$ok) rep(zero$loss, each = length(zero_at)) else NA_real_
  }
  fold_certified <- matrix(vapply(fold_losses, `[[`, logical(nl), "certified"), nrow=nl)
  fold_converged <- matrix(vapply(fold_losses, `[[`, logical(nl), "converged"), nrow=nl)
  fold_kkt <- matrix(vapply(fold_losses, `[[`, numeric(nl), "kkt"), nrow=nl)
  eligible <- full$certified & apply(fold_certified, 1L, all)
  nb_inf <- vapply(fold_losses, function(f) f$nb_inf %||% 0L, numeric(1))
  if (any(nb_inf > 0))
    warning(sprintf(paste0("cv.sparsenal (family = 'negbin'): theta is infinite (the Poisson ",
                           "limit) at %d fold-lambda pairs in %d of %d training folds; those fold ",
                           "points are Poisson fits."), as.integer(sum(nb_inf)), sum(nb_inf > 0),
                    length(nb_inf)), call. = FALSE)
  # Values omitted by fold.stop have FALSE padding in fold_certified.
  # A failure of the full fit still matters beyond the fitted fold paths.
  failed <- !eligible
  if (isTRUE(fold_stop$stopped))
    failed <- failed & (seq_along(master) <= fold_stop$fitted | !full$certified)
  if (any(failed) && any(eligible)) {
    out <- signif(range(master[failed]), 3)
    warning(sprintf(paste0("cv.sparsenal: %d of %d lambda values, between %s and %s, are not certified on the full data ",
                           "or on some training fold; their cvm is NA and they are excluded from lambda.min and lambda.1se. ",
                           "Inspect eligible and fold_diagnostics."), sum(failed), nl, out[1L], out[2L]), call. = FALSE)
  }
  # held-out points where the fit defines no mean (.cv_fold_loss):
  # reason per fold and lambda, 0 valid, 1 non-finite linear predictor, 2
  # linear predictor outside the link domain, 3 mean outside the mean space
  invalid_eta <- matrix(vapply(fold_losses, function(f) as.integer(f$invalid_eta %||% integer(nl)), integer(nl)),
                        nrow=nl)
  if (length(zero_at)) {
    if (!zero$ok) eligible[zero_at] <- FALSE else {
      # These scores use the auxiliary predictions, so their domains
      # must be checked on those same predictions.
      invalid_eta[zero_at, ] <- rep(zero$invalid, each = length(zero_at))
      if (any(!is.finite(zero$loss))) eligible[zero_at] <- FALSE
    }
  }
  bad_lam <- rowSums(invalid_eta > 0L) > 0L
  summary <- .cv_weighted_summary(cvraw, fold_mass)
  cvm <- summary$mean
  cvsd <- summary$se
  cvm[bad_lam] <- NA_real_; cvsd[bad_lam] <- NA_real_

  res <- .cv_build(master, cvm, cvsd, full, resolved, method = method,
            call = match.call(), eligible = eligible,
            fold_diagnostics = list(kkt = fold_kkt, converged = fold_converged,
                                    certified = fold_certified,
                                    zero_model = zero$diagnostics,
                                    paths=lapply(fold_losses,`[[`,"diagnostics"),
                                    specifications=lapply(fold_losses,`[[`,"specification")),
            workflow=list(requested_method=requested_method,actual_method=method,
              fallback_reason=workflow_fallback,capability=capability,
              parallel_requested=isTRUE(parallel),parallel_used=use_parallel,
              parallel_fallback_reason=parallel_fallback,foldid=foldid,
              threads=thread_stats %||% c(threads = 1L),
              threads_requested=threads_requested, fold_stop = fold_stop))
  if (any(bad_lam)) .cv_heldout_warning(invalid_eta, master, res$index, full)
  res
}

# One warning per cv.sparsenal call for the lambdas whose held-out loss is
# undefined in some fold, with the count per reason, the
# lambda range, and a note when lambda.min or lambda.1se is next to such a
# lambda (the curve may still have been falling there).
.cv_heldout_warning <- function(invalid, master, index, full) {
  bad <- rowSums(invalid > 0L) > 0L
  cnt <- vapply(1:3, function(r) sum(rowSums(invalid == r) > 0L), numeric(1))
  fam <- full$fit_spec$family
  link <- fam$link %||% full$link %||% "identity"
  fname <- fam$family %||% full$family %||% "gaussian"
  why <- c(sprintf("%d with a non-finite held-out linear predictor", cnt[1]),
           sprintf("%d with a held-out linear predictor outside the domain of the %s link", cnt[2], link),
           sprintf("%d with a held-out mean outside the mean space of the %s family", cnt[3], fname))[cnt > 0]
  near <- unique(unlist(lapply(index, function(i) if (length(i) && is.finite(i))
    intersect(c(i - 1L, i + 1L), which(bad)) else integer(0))))
  warning(sprintf(paste0("cv.sparsenal: %d of %d lambda values have an undefined held-out loss in at least one fold ",
                         "(%s; lambda %s to %s), where the fit defines no mean for some held-out observations; ",
                         "their cvm and cvsd are NA and they are excluded from lambda.min and lambda.1se.%s"),
                  sum(bad), length(master), paste(why, collapse = ", "),
                  signif(min(master[bad]), 3), signif(max(master[bad]), 3),
                  if (length(near)) paste0(" The selected lambda is next to an excluded value, so the minimum of ",
                                           "the cross-validation curve may lie among the excluded lambdas.") else ""),
          call. = FALSE)
}

# fold.stop argument: FALSE -> 0 (off), TRUE -> patience 5, positive integer.
.cv_fold_stop_check <- function(fold.stop) {
  if (isFALSE(fold.stop)) return(0L)
  if (isTRUE(fold.stop)) return(5L)
  if (is.numeric(fold.stop) && length(fold.stop) == 1L && is.finite(fold.stop) &&
      fold.stop >= 1 && fold.stop == round(fold.stop)) return(as.integer(fold.stop))
  stop("fold.stop must be \"auto\", TRUE, FALSE or a positive integer (the patience in grid values).", call. = FALSE)
}

# Join the results of consecutive parts of each fold's path.
.cv_fold_append <- function(a, b) {
  out <- Map(function(u, v) {
    filled <- seq_along(v$loss) %in% v$range
    for (nm in c("loss", "certified", "converged", "kkt", "invalid_eta", "zero"))
      u[[nm]][filled] <- v[[nm]][filled]
    u$diagnostics <- rbind(u$diagnostics, v$diagnostics)
    if (!is.null(u$diagnostics$point)) u$diagnostics$point <- seq_len(nrow(u$diagnostics))
    u$specification$lambda <- c(u$specification$lambda, v$specification$lambda)
    u$specification$requested_path_length <- length(u$specification$lambda)
    u$range <- c(u$range, v$range)
    u["last"] <- list(v$last)
    u
  }, a, b)
  attr(out, "threads") <- attr(b, "threads") %||% attr(a, "threads")
  out
}

# fold.stop rule on a fitted prefix of m grid values (see cv.sparsenal).
.cv_fold_stop_reached <- function(fold_losses, m, full_certified, patience, decreasing) {
  idx <- seq_len(m)
  sg <- if (decreasing) 1 else -1
  loss <- sg * matrix(vapply(fold_losses, function(f) f$loss[idx], numeric(m)), nrow = m)
  cert <- matrix(vapply(fold_losses, function(f) f$certified[idx], logical(m)), nrow = m)
  mass <- vapply(fold_losses, `[[`, numeric(1), "mass")
  ok <- full_certified[idx] & apply(cert, 1L, all) & apply(is.finite(loss), 1L, all)
  tail <- (m - patience + 1L):m
  if (tail[1L] < 2L || !all(ok[tail])) return(FALSE)
  sm <- .cv_weighted_summary(loss, mass)
  z <- ifelse(ok, sm$mean, Inf)
  imin <- which.min(z)
  if (imin >= tail[1L] || !is.finite(sm$se[imin])) return(FALSE)
  if (!all(sm$mean[tail] > sm$mean[imin] + sm$se[imin])) return(FALSE)
  for (k in seq_len(ncol(loss))) {
    lk <- ifelse(ok, loss[, k], Inf)
    kmin <- which.min(lk)
    if (kmin >= tail[1L] || !all(loss[tail, k] > lk[kmin])) return(FALSE)
  }
  TRUE
}

# Weighted fold-level standard error: sd/sqrt(K) for equal fold masses and
# invariant to a common rescaling of masses. Retain ordinary finite arithmetic
# for compatibility, but scale losses before squaring if it over/underflows.
# Finite losses around 1e200 have finite means and SEs despite infinite squares.
.cv_weighted_summary <- function(loss, mass) {
  mean <- as.numeric(loss %*% mass / sum(mass))
  mass_sum <- sum(mass)
  mass_sq_sum <- sum(mass^2)
  n_eff <- mass_sum^2 / mass_sq_sum
  denom <- mass_sum - mass_sq_sum / mass_sum
  ordinary <- ncol(loss) >= 2L && is.finite(denom) && denom > 0 &&
    is.finite(n_eff) && n_eff > 0
  se <- vapply(seq_len(nrow(loss)), function(j) {
    if (!ordinary) return(NA_real_)
    sqrt(sum(mass * (loss[j, ] - mean[j])^2) / denom / n_eff)
  }, numeric(1))
  # Pairwise mass products avoid cancellation in 1 - sum(alpha^2).
  alpha <- mass / max(mass)
  alpha <- alpha / sum(alpha)
  pair_mass <- if (length(alpha) >= 2L)
    2 * sum(alpha[-1L] * cumsum(alpha)[-length(alpha)]) else 0
  inverse_n_eff <- sum(alpha^2)
  for (j in seq_len(nrow(loss))) {
    z <- loss[j, ]
    if (!all(is.finite(z))) next
    if (is.finite(mean[j]) && is.finite(se[j]) &&
        (se[j] != 0 || all(z == z[1L])) &&
        !(mean[j]==0 && any(z!=0) && all(mass*z==0))) next
    if (all(z == z[1L])) {
      mean[j] <- z[1L]
      se[j] <- if (pair_mass > 0) 0 else NA_real_
      next
    }
    scale <- max(abs(z))
    if (scale == 0) {
      mean[j] <- 0
      se[j] <- if (pair_mass > 0) 0 else NA_real_
      next
    }
    scaled <- z / scale
    center <- sum(alpha * scaled)
    mean[j] <- scale * center
    se[j] <- if (pair_mass > 0)
      scale * sqrt(sum(alpha * (scaled - center)^2) / pair_mass * inverse_n_eff)
      else NA_real_
  }
  list(mean=mean, se=se)
}

# The largest user-supplied lambda can be arbitrarily small. A large
# multiple of it is a trial value only. Accept the auxiliary fit only
# if all training fits satisfy the zero constraint and are certified.
.cv_zero_search <- function(master, fit) {
  lambda <- max(master)
  if (lambda == 0) lambda <- 1
  for (i in seq_len(6L)) {
    next_lambda <- lambda * if (i == 1L) 1000 else 100
    if (is.finite(next_lambda)) lambda <- next_lambda else if (i > 1L) break
    out <- tryCatch(fit(lambda), error = function(e)
      list(ok = FALSE, message = conditionMessage(e)))
    out$diagnostics <- list(lambda = lambda, attempts = i, verified = out$ok)
    if (out$ok) return(out)
    if (!is.null(out$message)) break
  }
  warning("Unable to verify the zero model on every training fold. Its scores are NA.",
          if (!is.null(out$message)) paste0(" ", out$message), call. = FALSE)
  out
}

# A path of a folded concave penalty can jump from zero to a model with many
# coefficients, and the folds may have jumped at a lambda where the fit to all
# the data is still zero. There the cross-validation error is that of the zero
# model in every fold (.cv_zero_at gives the lambdas concerned).
.cv_jump_penalties <- c("mcp", "genmcp", "groupmcp", "groupfusedmcp",
                        "twin.a", "twin.b", "grouptwin.a", "grouptwin.b",
                        "gentwin.a", "gentwin.b", "groupfusedtwin.a", "groupfusedtwin.b")

# A zero fit has no penalized effects. Free slopes and common levels can
# be nonzero. A penalty value cannot decide this: its size depends on
# lambda, and a TWIN penalty can decrease away from zero.
.cv_zero_fit <- function(fit) {
  if (!fit$penalty %in% .cv_jump_penalties) return(rep(FALSE, length(fit$lambda)))
  op <- fit$term_penalty
  b <- as.matrix(fit$latent %||% fit$beta)
  if (!is.null(op) || !is.null(fit$D)) {
    if (!is.null(op)) {
      D <- op$D
      if (is.null(fit$latent)) b <- b[op$from, , drop = FALSE]
      keep <- op$w[op$id] > 0
    } else {
      D <- fit$D
      keep <- if (is.null(fit$d.groups)) (fit$d.weights %||% rep(1, nrow(D))) > 0 else
        fit$group.weights[fit$d.groups + 1L] > 0
    }
    if (!all(keep)) D <- D[keep, , drop = FALSE]
    # Allow rounding in a cancellation, separately for each contrast
    # and lambda. A distant large coefficient cannot mask a small slope.
    v <- abs(.free_contrasts(D, b))
    scale <- as.matrix(abs(D) %*% abs(b))
    return(colSums(!is.finite(v) | !is.finite(scale) |
                     v > 32 * .Machine$double.eps * scale) == 0L)
  }
  gw <- fit$group.weights
  if (is.null(gw)) {
    keep <- (fit$penalty.factor %||% rep(1, nrow(b))) > 0
  } else if (is.list(fit$groups)) {
    # A direct group uses the original columns. In a latent group
    # it is the corresponding copies that must vanish.
    keep <- if (is.null(fit$latent))
      seq_len(nrow(b)) %in% unlist(fit$groups[gw > 0], use.names = FALSE) else
      rep(gw > 0, lengths(fit$groups))
  } else keep <- gw[as.integer(factor(fit$groups))] > 0
  if (!all(keep)) b <- b[keep, , drop = FALSE]
  colSums(!is.finite(b) | b != 0) == 0L
}

.cv_zero_at <- function(penalty, full_zero, fold_zero) {
  which(penalty %in% .cv_jump_penalties & full_zero & rowSums(!fold_zero) > 0)
}


# Lambda selection (lambda.min / lambda.1se with measure-direction handling) and
# assembly of the `cv.sparsenal` return object. Shared by the exact K-fold path,
# the ALO fast path, and the ALO->exact fallback so they return an identical
# object shape.
.cv_build <- function(master, cvm, cvsd, full, resolved, method, call,
                      max_Hii = NULL, eligible = full$certified,
                      fold_diagnostics = NULL, workflow=NULL, lambda_map = 1) {
  eligible <- eligible & is.finite(cvm) & is.finite(cvsd)
  if (!any(eligible)) {
    # Group TWIN twin.a on linearly dependent group columns has no minimizer
    # at these lambdas; larger budgets cannot certify them.
    if (any(full$stopping_reason == "unbounded_descent", na.rm = TRUE))
      stop("No lambda is certified: at ", sum(full$stopping_reason == "unbounded_descent", na.rm = TRUE),
           " lambda values the full-data fit is on a ray of unbounded descent, because groups contain linearly ",
           "dependent columns (for example all levels of a factor) and twin.a has no minimizer there. ",
           "Drop one level per factor (or other dependent columns), or use the twin.b shape.", call. = FALSE)
    stop("No lambda is certified on the full data and all validation folds; increase solver budgets or use a more regularized grid.",
         call. = FALSE)
  }
  cvm[!eligible] <- NA_real_
  cvsd[!eligible] <- NA_real_
  decreasing <- cv_measure_decreasing(resolved)
  if (decreasing) {
    imin <- which.min(cvm)
    thresh <- cvm[imin] + cvsd[imin]
    within <- which(cvm <= thresh)
  } else {
    imin <- which.max(cvm)               # "best" index (largest AUC)
    thresh <- cvm[imin] - cvsd[imin]
    within <- which(cvm >= thresh)
  }
  lambda.min <- master[imin]
  # lambda.1se = most-regularized model within 1 SE of the best. Regularization
  # increases with the path parameter for every penalty (larger lambda, or larger
  # lambda0 for SSL whose ladder is increasing), so the most-regularized index is
  # the one with the largest master value within tolerance -- ordering-agnostic.
  i1se <- within[which.max(master[within])]
  # Data thinning tunes lambda at an inflated noise level; map the selections
  # to the full-data level and round to the nearest eligible grid value.
  if (lambda_map != 1) {
    ok <- which(eligible)
    remap <- function(i) ok[which.min(abs(log(master[ok]) - log(master[i] * lambda_map)))]
    imin <- remap(imin); i1se <- remap(i1se)
    lambda.min <- master[imin]
  }
  lambda.1se <- master[i1se]

  structure(c(list(lambda = master, cvm = cvm, cvsd = cvsd,
                 cvup = cvm + cvsd, cvlo = cvm - cvsd,
                 lambda.min = lambda.min, lambda.1se = lambda.1se,
                 index = c(min = imin, `1se` = i1se),
                 nzero = full$df,
                 # family = "negbin" folds score -2 log-likelihood at each
                 # lambda's own theta (cv_measure), not the deviance.
                 name = if (isTRUE(full$fit_spec$theta_estimated) && identical(resolved, "deviance"))
                   "-2 Log-likelihood (negative binomial)" else cv_measure_name(resolved),
                 type.measure = resolved, method = method,
                 eligible = eligible, fold_diagnostics = fold_diagnostics,
                 workflow_spec=workflow),
                 if (!is.null(max_Hii)) list(max_Hii = max_Hii),
                 list(sparsenal.fit = full, call = call)),
            class = "cv.sparsenal")
}

.cv_partition <- function(n, nfolds, foldid) {
  if (is.null(foldid)) {
    if (length(nfolds) != 1L || !is.finite(nfolds) ||
        nfolds != as.integer(nfolds) || nfolds < 2L || nfolds > n)
      stop(sprintf("nfolds must be an integer between 2 and n = %d", n),
           call. = FALSE)
    nfolds <- as.integer(nfolds)
    foldid <- sample(rep(seq_len(nfolds), length.out = n))
  } else {
    if (length(foldid) != n || anyNA(foldid))
      stop(sprintf("foldid must have length n = %d and contain no missing values",
                   n), call. = FALSE)
    # Arbitrary labels are part of the public surface. Recode them to the
    # contiguous 1..K indices used by one_fold; the old seq_len(K) loop silently
    # skipped labels such as c(2,4,9).
    foldid <- match(foldid, unique(foldid))
    nfolds <- max(foldid)
    if (nfolds < 2L)
      stop("foldid must define at least two folds", call. = FALSE)
  }
  list(foldid = foldid, nfolds = nfolds)
}
