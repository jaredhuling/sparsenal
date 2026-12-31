#' Post-selection inference by randomized-response splitting (data fission)
#'
#' Selects a model using a randomized response `U` and estimates the selected
#' coefficients using a second response `V`. For Gaussian responses with known
#' variance, Poisson counts and Gamma responses with known shape, the two
#' responses are independent under the stated models. For binary outcomes
#' the refit uses the distribution of `V` given `U`. Estimating the Gaussian
#' variance or Gamma shape from the original response gives approximate
#' inference. See Rasines and Young (2023) for Gaussian splitting, Leiner et
#' al. (2025) for data fission and Neufeld et al. (2024) for thinning.
#'
#' @details
#' # Gaussian outcomes (`family = "gaussian"`)
#' Write `y = mu + eps`, `eps ~ N(0, sigma^2 I)`. Given independent noise
#' `w ~ N(0, sigma^2 I)`, define
#' \deqn{U = y + \gamma w \quad\text{(for selection)}, \qquad
#'       V = y - w/\gamma \quad\text{(for inference)},}
#' where `gamma = noise_ratio`. `U` and `V` are jointly Gaussian with
#' `Cov(U, V) = sigma^2 I - sigma^2 I = 0`, hence independent; both are
#' unbiased for `mu`, with `Var(V) = sigma^2 (1 + 1/gamma^2) I`. A model is
#' selected on `U` (any `sparsenal` penalty, tuned by cross-validation), and
#' the selected coefficients are estimated by ordinary least squares on `V`
#' restricted to the selected columns (plus an intercept), with standard
#' errors computed from the inflated variance `sigma^2 (1 + 1/gamma^2)`.
#' `gamma = 1` splits the noise budget evenly between selection and
#' inference. Increasing `gamma` adds more noise to the selection response
#' and reduces the variance of the inference response.
#'
#' With a fixed working noise standard deviation `s`, the covariance is
#' `Cov(U,V) = (sigma_true^2 - s^2) I`. Overestimating or underestimating the
#' true standard deviation breaks independence. Wider reported intervals do
#' not restore this missing premise: an arbitrary selector can exploit the
#' dependence. If `sigma` is estimated from `y`, the joint law is additionally
#' affected by that estimation. The default uses the upper endpoint of a nominal
#' chi-squared interval for the variance, transformed to the standard deviation
#' scale. This reference distribution is approximate after model selection.
#' The output reports `validity = "approximate plug-in"`.
#'
#' # Poisson outcomes (`family = "poisson"`)
#' For `y_i ~ Poisson(lambda_i)` independent across observations, draw
#' \deqn{U_i \mid y_i \sim \mathrm{Binomial}(y_i, \varepsilon), \qquad
#'       V_i = y_i - U_i,}
#' where `epsilon = thin_frac`. This gives `U_i ~ Poisson(epsilon *
#' lambda_i)` and `V_i ~ Poisson((1 - epsilon) * lambda_i)`, independent of
#' each other (Neufeld et al., 2024, Table 2). Under the log link the mean
#' of `V` has the same slopes as the original model and an intercept shifted
#' by `log(1 - thin_frac)`. The table reports the intercept on the scale of
#' the refit. Wald inference for the slopes requires a correctly specified
#' selected model and uses a large sample approximation.
#'
#' # Gamma outcomes (`family = "gamma"`)
#' For `y_i ~ Gamma(shape = alpha, rate = alpha/mu_i)` (mean-parameterized,
#' `alpha` constant across observations, as in a standard GLM dispersion),
#' draw
#' \deqn{B_i \sim \mathrm{Beta}(\varepsilon \hat\alpha, (1-\varepsilon)\hat\alpha)
#'       \quad\text{(independent of } y_i\text{)}, \qquad
#'       U_i = B_i y_i, \qquad V_i = (1 - B_i) y_i,}
#' where `epsilon = thin_frac` and `alpha_hat` is the (known or estimated)
#' shape. When `alpha_hat = alpha` this is the standard Beta-Gamma algebraic
#' identity: `U_i ~ Gamma(eps*alpha, alpha/mu_i)` and
#' `V_i ~ Gamma((1-eps)*alpha, alpha/mu_i)`, independent of each other
#' exactly (Neufeld et al., 2024, Table 2). The intercept reported for `V`
#' includes the shift `log(1 - thin_frac)`. The slopes have the
#' same interpretation as in the original model under the log link. This branch is restricted to the log link internally
#' (`Gamma(link = "log")`); `sparsenal`'s other supported Gamma links
#' (inverse, identity) do not reduce thinning to a pure intercept shift, so
#' there is no user-facing link argument here.
#'
#' `alpha` (the shape) must be known or estimated; unlike the Poisson
#' branch, this is a genuine nuisance parameter. A first-principles
#' calculation gives, for a fixed working shape `a`,
#' `Cov(U_i,V_i) = epsilon*(1-epsilon)*mu_i^2*(a-alpha)/(alpha*(a+1))`.
#' Either direction of misspecification breaks independence. The historical
#' lower-bound estimator remains available, but estimated-shape inference is
#' labeled approximate; an empirical calibration in particular designs does
#' not prove validity for arbitrary selection rules.
#'
#' The refit estimates the dispersion from `V` even when the shape used for
#' splitting is known. Both the two-sided tests and the confidence intervals
#' use the Student t distribution with the residual degrees of freedom from
#' this refit, following [stats::summary.glm()]. This approximation requires
#' a correctly specified selected model.
#'
#' # Binomial outcomes (`family = "binomial"`)
#' For `y_i ~ Bernoulli(theta_i)` (single-trial binary outcomes, standard
#' logistic regression), draw
#' \deqn{Z_i \sim \mathrm{Bernoulli}(\varepsilon), \qquad
#'       U_i = (1-Z_i) y_i + Z_i (1-y_i) \quad\text{(a flipped copy, for
#'       selection)}, \qquad V_i = y_i \quad\text{(the original response,
#'       unchanged, for inference)},}
#' where `epsilon = thin_frac`. Unlike the Poisson and Gamma branches, `V`
#' is not a new random draw: independent-parts thinning of a single
#' Bernoulli trial is provably impossible (Dharamshi, Neufeld, Motwani, Gao,
#' Witten & Bien 2025), so this branch instead works with the exact
#' conditional distribution of `V` given `U`, following Neufeld, Dharamshi,
#' Gao, Witten & Bien (2025). A model is selected on `U` by a
#' binomial-family `sparsenal` penalty fit, restricted internally to the
#' logit link; the selected coefficients are then estimated by an ordinary
#' logistic GLM refit of `V` on the active set, with an offset absorbing
#' the conditional shift,
#' \deqn{\text{offset}_i = \log\!\left(\frac{1-\varepsilon}{\varepsilon}\right)
#'       \text{ if } U_i = 1, \qquad
#'       \log\!\left(\frac{\varepsilon}{1-\varepsilon}\right)
#'       \text{ if } U_i = 0,}
#' which follows by applying Bayes' rule to the two possible values of `U_i`.
#' The offset preserves the original slopes when the selected logistic
#' model is correctly specified. The Wald intervals are approximate.
#'
#' At `thin_frac = 0.5` the selection copy is independent of the outcome
#' and contains no information about the regression. The default value
#' of `0.8` is the flip probability in the simulations of Neufeld et al.
#' (2025). As the flip probability approaches zero or one, the original
#' response becomes increasingly predictable from `U`, leaving less
#' information for conditional inference.
#'
#' @param x design matrix (n x p), original (unstandardized) scale. For
#'   Gaussian `penalty = "genlasso"`, `x = NULL` requests denoising
#'   (`y` has length `ncol(D)`); the selection is then a fit on `U` at a single
#'   `lambda` passed through `...`, which must be chosen without looking at `y`,
#'   and `sigma` must be supplied.
#' @param y response vector (length n). Must be non-negative integer counts
#'   when `family = "poisson"`, strictly positive when `family = "gamma"`,
#'   and strictly binary (`0`/`1`) when `family = "binomial"`.
#' @param family outcome family: `"gaussian"` (default), `"poisson"`,
#'   `"gamma"`, or `"binomial"`.
#' @param penalty penalty used for the selection step; any value accepted by
#'   [cv.sparsenal()] (default `"lasso"`).
#' @param noise_ratio the Gaussian split parameter `gamma` (default `1`, an
#'   even split); only used when `family = "gaussian"`. Named to avoid
#'   colliding with penalty-specific arguments also called `gamma` (e.g. the
#'   MCP concavity parameter) that are passed through `...`.
#' @param thin_frac the Poisson/Gamma thinning probability, or the binomial
#'   flip probability, `epsilon`; a number strictly between `0` and `1`.
#'   Defaults to `NULL`, resolved internally to `0.5` for
#'   `family` `"poisson"`/`"gamma"` (a balanced split) or `0.8` for
#'   `family = "binomial"` (`0.5` is
#'   degenerate for that family specifically, see Details). Not used for
#'   `family = "gaussian"`.
#' @param sigma known or plug-in Gaussian noise standard deviation;
#'   estimated via [psi_estimate_sigma_conservative()] if `NULL` (default).
#'   Only used when `family = "gaussian"`.
#' @param shape known or plug-in Gamma shape parameter; estimated via
#'   [psi_estimate_shape_conservative()] if `NULL` (default). Only used when
#'   `family = "gamma"`.
#' @param level confidence level strictly between 0 and 1 (default `0.95`).
#' @param select_s which path value to read the selection from after fitting
#'   `cv.sparsenal` on `U`: `"lambda.min"` (default) or `"lambda.1se"`.
#' @param active optional vector of distinct positive integer column indices.
#'   Supplying these indices bypasses the
#'   internal `cv.sparsenal` selection step. Specify the indices in advance
#'   or use a selector based on `U` and independent randomization. Using
#'   the original response to choose these indices invalidates the split.
#' @param nfolds number of CV folds for the internal selection step.
#' @param seed optional integer seed for the randomization draw, for
#'   reproducibility.
#' @param model_family family object preserving the selection model's link.
#'   Supported links are Gaussian identity, Poisson log, Gamma log, and
#'   binomial logit. Other links, prior weights, and user offsets are refused
#'   rather than discarded during inference.
#' @param fused_tol for Gaussian `penalty = "genlasso"` or `"genmcp"`, the
#'   absolute tolerance below which a row of `D beta(U)` counts as fused when
#'   reading the selected structure (default `1e-6`, as in
#'   [structure_summary()]). Any value gives valid inference, because the
#'   structure is a function of `U` alone.
#' @param tune for Gaussian denoising (`x = NULL`), how to choose lambda for the
#'   selection: `"none"` (default) uses the supplied `lambda`, which must be
#'   chosen without looking at `y`; `"thin"` tunes it on `U` by data thinning
#'   and `"sure"` (fused lasso) by SURE, as in [cv.sparsenal()] with
#'   `x = NULL`, using `U`'s noise standard deviation
#'   `sigma * sqrt(1 + noise_ratio^2)` and `nfolds` thinning parts (default 5
#'   here). The tuning draws follow the fission draw, so `seed` fixes both, and
#'   the selection depends on `U` and independent randomization only; with a
#'   known `sigma` the intervals for the selected regions are exact given the
#'   selection. In a simulation study (chains and grids, 2000 replicates per
#'   setting) their coverage was 0.949 to 0.951 at the 95% level.
#' @param ... passed to [cv.sparsenal()] for the internal selection fit (e.g.
#'   `gamma` for MCP, `tau` for the TWIN penalties, `lambda1` for `"ssl"`).
#'
#' @section Structural refit for the generalized lasso:
#' For `family = "gaussian"` with `penalty = "genlasso"` or `"genmcp"`, the
#' refit is not on a coefficient support. The fit on `U` selects the fused rows
#' of `D` (and, for `genlasso` with `gamma > 0`, the coordinates fitted at
#' zero); `N(U)` spans the coefficients that keep those rows fused, and `V` is
#' regressed on `X N(U)` (on `N(U)` when `x = NULL`) without an intercept, as
#' in the fitted model. Given `U`, the estimate `theta` is exactly
#' `N((A'A)^{-1} A' mu, sigma_V^2 (A'A)^{-1})` with `A = X N(U)`, so the
#' reported intervals and [split_contrast()] intervals are exact for any
#' selection that depends on `U` only, including a CV-tuned `lambda` and
#' `genmcp`, provided `sigma` is the true noise level. For a graph incidence
#' `D` the terms are the selected fused regions: `theta` holds the region means
#' of `mu` when `x = NULL`, and region-shared coefficients otherwise. The result
#' then carries `theta`, `vcov`, and `structure` (fused and boundary rows,
#' basis, region membership and sizes) instead of `active`.
#'
#' @return An object of class `c("split_infer", "sparsenal_psi")`: a list
#'   with `table` (a data frame with columns `term`, `estimate`,
#'   `std.error`, `statistic`, `p.value`, `conf.low`, `conf.high`), `active`
#'   (selected column indices), `selection_lambda` (the lambda at which the
#'   selection copy `U` was fit, or `NULL` when `active` is supplied),
#'   `select_s` (the rule, `"lambda.min"` or `"lambda.1se"`, applied to the
#'   tuning on `U`, or `NULL` when no lambda was tuned on `U`), `family`,
#'   `level`, `call`, and either
#'   `sigma`/`sigma_V`/`noise_ratio` (`family = "gaussian"`), `thin_frac`
#'   (`family = "poisson"` or `"binomial"`), or `shape`/`thin_frac`
#'   (`family = "gamma"`).
#'
#' @references
#' Rasines, D. G. and Young, G. A. (2023). Splitting strategies for
#' post-selection inference. *Biometrika*, 110(3), 597-614.
#'
#' Meinshausen, N., Meier, L. and Buhlmann, P. (2009). P-values for
#' high-dimensional regression. *JASA*, 104(488), 1671-1681.
#'
#' Leiner, J., Duan, B., Wasserman, L. and Ramdas, A. (2025).
#' Data fission: splitting a single data point. \doi{10.1080/01621459.2023.2270748}
#'
#' Neufeld, A., Dharamshi, A., Gao, L. L. and Witten, D. (2024).
#' Data thinning for convolution-closed distributions. *Journal of Machine
#' Learning Research*, 25(57), 1 to 35. \url{https://jmlr.org/papers/v25/23-0446.html}
#'
#' Neufeld, A., Dharamshi, A., Gao, L. L., Witten, D. and Bien, J. (2025).
#' Discussion of "Data fission: splitting a single data point".
#' \doi{10.1080/01621459.2024.2421998}
#'
#' Dharamshi, A., Neufeld, A., Motwani, K., Gao, L. L., Witten, D. and Bien,
#' J. (2025). Generalized data thinning using sufficient statistics.
#' \doi{10.1080/01621459.2024.2353948}
#'
#' @seealso [infer], the unified fit-first entry point that dispatches to this engine.
#'
#' @examples
#' set.seed(1)
#' n <- 200; p <- 50
#' x <- matrix(rnorm(n * p), n, p)
#' beta <- c(2, -2, 1.5, rep(0, p - 3))
#' y <- as.numeric(x %*% beta) + rnorm(n)
#' fit <- split_infer(x, y, penalty = "lasso")
#' print(fit)
#'
#' @export
split_infer <- function(x, y, family = c("gaussian", "poisson", "gamma", "binomial"), penalty = "lasso",
                        noise_ratio = 1, thin_frac = NULL, sigma = NULL, shape = NULL,
                        level = 0.95, select_s = c("lambda.min", "lambda.1se"),
                        active = NULL, nfolds = 10, seed = NULL,
                        model_family = NULL, fused_tol = 1e-6,
                        tune = c("none", "thin", "sure"), ...) {
  family <- match.arg(family)
  if (!is.numeric(level) || length(level) != 1L || !is.finite(level) ||
      level <= 0 || level >= 1)
    stop("level must be a single number strictly between 0 and 1.", call. = FALSE)
  tune <- match.arg(tune)
  if (tune != "none" && !is.null(x))
    stop("tune applies to x = NULL denoising; with a design, lambda is tuned by cross-validation on U.", call. = FALSE)
  dots <- .model_arguments(c(list(penalty = penalty), list(...)), cv = TRUE, check = FALSE)
  penalty <- dots$penalty; dots$penalty <- NULL
  # Gaussian generalized lasso / generalized MCP: refit on the selected
  # structure (the null space of the fused rows) instead of a coefficient support.
  structural <- family == "gaussian" && penalty %in% c("genlasso", "genmcp")
  if (is.null(model_family)) model_family <- if (family=="gamma") stats::Gamma(link="log")
                                           else .fit_family_object(family)
  model_family <- .fit_family_object(model_family)
  expected_link <- switch(family,gaussian="identity",poisson="log",gamma="log",binomial="logit")
  if (!identical(model_family$link,expected_link))
    stop(sprintf("Randomized inference currently supports family '%s' with link '%s'; the fitted link is '%s'.",family,expected_link,model_family$link),call.=FALSE)
  if (!is.null(dots$weights) || !is.null(dots$offset))
    stop("Randomized inference does not yet support fitted observation weights or offsets; these settings cannot be silently discarded.",call.=FALSE)
  capability <- .model_capability(model_family,penalty,
    engine=tolower((dots$engine %||% "cpp")[1]),
    design=if (is.null(x)) "identity" else if (methods::is(x,"sparseMatrix")) "sparse" else "dense",
    latent=is.list(dots$groups),penalty_factor=!is.null(dots$penalty.factor))
  .require_capability(capability,"split")
  if (is.null(x) && !structural)
    stop("x = NULL is supported only for Gaussian penalty = 'genlasso' (structural refit).", call. = FALSE)
  if (structural) {
    if (is.null(dots$D)) stop(sprintf("penalty = '%s' requires D.", penalty), call. = FALSE)
    if (!is.null(active))
      stop("`active` does not apply to the structural refit for genlasso/genmcp; the selected structure is read from the fit on U.", call. = FALSE)
    if (!is.numeric(fused_tol) || length(fused_tol) != 1L || !is.finite(fused_tol) || fused_tol < 0)
      stop("fused_tol must be a finite nonnegative number.", call. = FALSE)
    if (is.null(x) && tune != "none") {
      if (!is.null(dots$lambda))
        stop("Supply either lambda or tune for x = NULL, not both.", call. = FALSE)
      if (is.null(sigma))
        stop("Tuning lambda on the selection copy needs a known sigma for x = NULL.", call. = FALSE)
      if (missing(nfolds)) nfolds <- 5L
    } else if (is.null(x)) {
      if (is.null(dots$lambda) || length(dots$lambda) != 1L || !is.finite(dots$lambda) || dots$lambda <= 0)
        stop(paste("x = NULL (denoising) needs a single lambda > 0 chosen without looking at y",
                   "(the selection must depend on U only), or tune = 'thin' / 'sure' to tune it on U."), call. = FALSE)
      if (is.null(sigma))
        stop(paste("x = NULL (denoising) needs a known sigma: with one observation per",
                   "coordinate there is no residual-based estimate."), call. = FALSE)
    }
  }
  nuisance_supplied <- if (family=="gaussian") !is.null(sigma) else if (family=="gamma") !is.null(shape) else TRUE
  select_s <- match.arg(select_s)
  y <- as.numeric(y)
  if (is.null(x)) {
    n <- ncol(dots$D)
    if (length(y) != n) stop("length(y) must equal ncol(D) when x = NULL.", call. = FALSE)
  } else {
    x <- .validate_x(x,preserve_sparse=TRUE)
    n <- nrow(x)
  }
  if (length(y) != n || any(!is.finite(y)))
    stop("y must contain one finite value per observation.", call. = FALSE)
  if (!is.null(active) &&
      (!is.numeric(active) || !is.null(dim(active)) || any(!is.finite(active)) ||
       any(active < 1 | active > ncol(x) | active != trunc(active)) || anyDuplicated(active)))
    stop("active must contain distinct positive integer column indices of x.", call. = FALSE)
  mc <- match.call()

  # Seed before any draw, including the CV folds of a sigma or shape estimate.
  if (!is.null(seed)) {
    old_seed <- if (exists(".Random.seed", envir = .GlobalEnv)) .Random.seed else NULL
    # Restore the caller's RNG state, or remove the state set.seed() created.
    on.exit(if (!is.null(old_seed)) assign(".Random.seed", old_seed, envir = .GlobalEnv)
            else if (exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE))
              rm(".Random.seed", envir = .GlobalEnv), add = TRUE)
    set.seed(seed)
  }

  if (is.null(thin_frac)) {
    thin_frac <- if (family == "binomial") 0.8 else 0.5
  }

  if (family == "gaussian") {
    if (noise_ratio <= 0) stop("noise_ratio must be positive.")
    if (is.null(sigma)) {
      sigma <- psi_estimate_sigma_conservative(x, y, penalty = penalty, nfolds = nfolds, ...)
    }
    if (!is.finite(sigma) || sigma <= 0) stop("Estimated/supplied sigma is not a positive finite number.")
  } else {
    if (family == "poisson") {
      if (any(y < 0) || any(y != round(y))) {
        stop("y must be non-negative integer counts when family = \"poisson\".")
      }
    } else if (family == "gamma") {
      if (any(y <= 0)) {
        stop("y must be strictly positive when family = \"gamma\".")
      }
    } else {
      if (!all(y %in% c(0, 1))) {
        stop("y must be binary (0/1) when family = \"binomial\".")
      }
    }
    if (!is.finite(thin_frac) || thin_frac <= 0 || thin_frac >= 1) {
      stop("thin_frac must be a number strictly between 0 and 1.")
    }
    if (family == "gamma") {
      if (is.null(shape)) {
        shape <- psi_estimate_shape_conservative(x, y, penalty = penalty, nfolds = nfolds, ...)
      }
      if (!is.finite(shape) || shape <= 0) stop("Estimated/supplied shape is not a positive finite number.")
    }
  }

  if (family == "gaussian") {
    w <- stats::rnorm(n, sd = sigma)
    U <- y + noise_ratio * w
    V <- y - w / noise_ratio
    sigma_V <- sigma * sqrt(1 + 1 / noise_ratio^2)
  } else if (family == "poisson") {
    U <- stats::rbinom(n, size = y, prob = thin_frac)
    V <- y - U
  } else if (family == "gamma") {
    B <- stats::rbeta(n, thin_frac * shape, (1 - thin_frac) * shape)
    U <- B * y
    V <- (1 - B) * y
  } else {
    Z <- stats::rbinom(n, 1, thin_frac)
    U <- (1 - Z) * y + Z * (1 - y)
    V <- y
    offset_vec <- ifelse(U == 1,
                         log((1 - thin_frac) / thin_frac),
                         log(thin_frac / (1 - thin_frac)))
  }

  fam_fields <- if (family == "gaussian") {
    list(sigma = sigma, sigma_V = sigma_V, noise_ratio = noise_ratio)
  } else if (family == "gamma") {
    list(thin_frac = thin_frac, shape = shape)
  } else {
    list(thin_frac = thin_frac)
  }
  wrap_out <- function(tbl, active) {
    out <- c(list(method = "split", table = tbl, active = active,
                  family = family, link = model_family$link, level = level, call = mc,
                  nuisance_source = if (nuisance_supplied) "supplied" else "estimated",
                  split_independence = if (family=="binomial") "conditional construction"
                                       else if (nuisance_supplied) "conditional on correct nuisance inputs"
                                       else "not guaranteed with estimated nuisance",
                  validity = if (!nuisance_supplied) "approximate plug-in"
                             else if (family=="gaussian") "conditional Gaussian"
                             else "asymptotic Wald",
                  selection_lambda = selection_lambda,
                  select_s = selection_rule,
                  capability = capability,
                  selection_spec = selection_spec), fam_fields)
    class(out) <- c("split_infer", "sparsenal_psi")
    out
  }

  fam_arg <- model_family
  selection_lambda <- NULL
  selection_rule <- NULL
  selection_spec <- NULL

  if (structural) {
    return(.split_structural(x, U, V, D = dots$D, penalty = penalty, sigma_V = sigma_V,
      level = level, select_s = select_s, nfolds = nfolds, fused_tol = fused_tol,
      fam_arg = fam_arg, dots = dots, wrap_out = wrap_out, tune = tune,
      sigma_U = if (family == "gaussian") sigma * sqrt(1 + noise_ratio^2) else NULL))
  }

  if (is.null(active)) {
    cvfit <- .cv_sparsenal_quiet(x = x, y = U, family = fam_arg, penalty = penalty, nfolds = nfolds, ...)
    b <- as.numeric(coef(cvfit, s = select_s))
    active <- which(abs(b[-1]) > 1e-8)
    selection_lambda <- cvfit[[select_s]]
    selection_rule <- select_s
    selection_spec <- cvfit$sparsenal.fit$fit_spec
  } else {
    active <- as.integer(active)
  }

  colnms <- colnames(x)
  term_names <- if (!is.null(colnms)) colnms[active] else paste0("V", active)

  empty_table <- data.frame(
    term = character(0), estimate = numeric(0), std.error = numeric(0),
    statistic = numeric(0), p.value = numeric(0),
    conf.low = numeric(0), conf.high = numeric(0))

  if (length(active) == 0) {
    return(wrap_out(empty_table, integer(0)))
  }
  if (length(active) >= n - 1) {
    stop("Selected active set (", length(active), " variables) leaves too few ",
         "degrees of freedom for inference on the inference split (n = ", n, ").")
  }

  q <- stats::qnorm((1 - level) / 2, lower.tail = FALSE)

  if (family == "gaussian") {
    Xd <- cbind(1, as.matrix(x[, active, drop = FALSE]))
    qrX <- qr(Xd)
    # qr.R is in pivoted column order, so a rank-deficient refit would pair
    # coefficients with the wrong standard errors.
    if (qrX$rank < ncol(Xd))
      stop(sprintf("the selected variables are linearly dependent on the inference split: rank %d < %d refit terms.",
                   qrX$rank, ncol(Xd)), call. = FALSE)
    coefs <- qr.coef(qrX, V)
    XtXinv <- chol2inv(qr.R(qrX))
    se <- sigma_V * sqrt(diag(XtXinv))
    z <- coefs / se
    pval <- 2 * stats::pnorm(-abs(z))
    ci_lo <- coefs - q * se
    ci_hi <- coefs + q * se
    tbl <- data.frame(term = c("(Intercept)", term_names), estimate = coefs,
                      std.error = se, statistic = z, p.value = pval,
                      conf.low = ci_lo, conf.high = ci_hi, row.names = NULL)
  } else {
    Xd <- as.matrix(x[, active, drop = FALSE])
    colnames(Xd) <- term_names
    resp_name <- "V"
    while (resp_name %in% term_names) resp_name <- paste0(".", resp_name)
    df_v <- stats::setNames(data.frame(V, Xd, check.names = FALSE), c(resp_name, term_names))
    fm <- stats::as.formula(paste(resp_name, "~ ."))
    refit_family <- if (family == "poisson") stats::poisson()
                   else if (family == "gamma") stats::Gamma(link = "log")
                   else stats::binomial()
    fit_v <- if (family == "binomial") {
      stats::glm(fm, data = df_v, family = refit_family, offset = offset_vec)
    } else {
      stats::glm(fm, data = df_v, family = refit_family)
    }
    if (!isTRUE(fit_v$converged))
      stop("The selected GLM did not converge on the inference split.", call. = FALSE)
    if (fit_v$rank != length(active) + 1L)
      stop("The selected GLM is rank-deficient on the inference split.", call. = FALSE)
    # summary.glm estimates the Gamma dispersion from the refit on V.
    # Use the same reference distribution for the interval and the test.
    if (family == "gamma")
      q <- stats::qt((1 - level) / 2, df = fit_v$df.residual, lower.tail = FALSE)
    co <- summary(fit_v)$coefficients
    coefs <- unname(co[, "Estimate"])
    se <- unname(co[, "Std. Error"])
    z <- unname(co[, if (family == "gamma") "t value" else "z value"])
    pval <- unname(co[, if (family == "gamma") "Pr(>|t|)" else "Pr(>|z|)"])
    ci_lo <- coefs - q * se
    ci_hi <- coefs + q * se
    tbl <- data.frame(term = rownames(co), estimate = coefs, std.error = se,
                      statistic = z, p.value = pval, conf.low = ci_lo,
                      conf.high = ci_hi, row.names = NULL)
  }

  wrap_out(tbl, active)
}

# Structural fission refit (Gaussian genlasso / genmcp). The structure is read
# from a fit on U alone: the fused rows Bc = {r : |(D beta(U))_r| <= fused_tol}
# (plus, for genlasso with gamma > 0, the coordinates fitted at zero), and
# N(U) spans the null space of those constraint rows. Given U, A = X N(U) (or
# N(U) when x = NULL) is fixed and V ~ N(mu, sigma_V^2 I) is independent of U,
# so theta_hat = (A'A)^{-1} A'V ~ N((A'A)^{-1} A' mu, sigma_V^2 (A'A)^{-1})
# exactly: every contrast of theta chosen from U has an exact z-interval for
# its projection target (Leiner, Duan, Wasserman and Ramdas, 2023, Section 6).
# For an incidence D, N(U) holds the indicators of the fused regions and
# theta_l is the mean of mu over region l (denoising) or the coefficient
# shared by region l in the regression of mu on the region-summed columns.
.split_structural <- function(x, U, V, D, penalty, sigma_V, level, select_s, nfolds,
                              fused_tol, fam_arg, dots, wrap_out, tune = "none", sigma_U = NULL) {
  Ds <- .as_dgC_matrix(D); p <- ncol(Ds)
  sel_args <- dots[setdiff(names(dots), c("D", "lambda"))]
  selection_tuning <- NULL
  selection_rule <- select_s  # NULL below when lambda is supplied, not tuned on U
  if (is.null(x) && tune != "none") {
    # lambda tuned on U alone (data thinning or SURE with U's noise sd
    # sigma sqrt(1 + noise_ratio^2)). The tuning draws follow the fission draw,
    # so the selection is a function of U and independent randomization, and
    # therefore independent of V; given the selected regions the refit on V is
    # exact Gaussian with known sigma.
    cvfit <- do.call(.cv_sparsenal_quiet, c(list(x = NULL, y = U, penalty = penalty, D = Ds, method = tune,
                                          nfolds = nfolds, sigma = sigma_U), sel_args))
    j <- cvfit$index[if (identical(select_s, "lambda.min")) "min" else "1se"]
    beta <- as.numeric(as.matrix(cvfit$sparsenal.fit$beta)[, j])
    selection_lambda <- cvfit$lambda[j]; selection_spec <- cvfit$sparsenal.fit$fit_spec
    selection_tuning <- list(method = tune, nfolds = if (tune == "thin") nfolds else NULL,
                             sigma_U = sigma_U, select_s = select_s)
  } else if (is.null(x)) {
    lam <- dots$lambda
    fitU <- do.call(.sparsenal_quiet, c(list(x = NULL, y = U, penalty = penalty, D = Ds, lambda = lam), sel_args))
    beta <- as.numeric(as.matrix(fitU$beta)[, 1])
    selection_lambda <- lam; selection_spec <- fitU$fit_spec
    selection_rule <- NULL
  } else {
    cv_args <- c(list(x = x, y = U, family = fam_arg, penalty = penalty, D = Ds, nfolds = nfolds),
                 sel_args, if (!is.null(dots$lambda)) list(lambda = dots$lambda))
    cvfit <- do.call(.cv_sparsenal_quiet, cv_args)
    beta <- as.numeric(coef(cvfit, s = select_s))[-1]
    selection_lambda <- cvfit[[select_s]]; selection_spec <- cvfit$sparsenal.fit$fit_spec
  }
  if (length(beta) != p) stop("internal: selected coefficient length does not match ncol(D).", call. = FALSE)
  Db <- as.numeric(Ds %*% beta)
  fused <- which(abs(Db) <= fused_tol)
  C <- Ds[fused, , drop = FALSE]
  gam <- if (identical(penalty, "genlasso") && !is.null(dots$gamma)) dots$gamma else 0
  zero <- if (gam > 0) which(abs(beta) <= fused_tol) else integer(0)
  if (length(zero))
    C <- rbind(C, Matrix::sparseMatrix(i = seq_along(zero), j = zero, x = 1, dims = c(length(zero), p)))
  N <- if (nrow(C) == 0) Matrix::Diagonal(p) else .sparse_null_basis(C)
  if (is.null(N)) stop("could not form a basis for the selected structure.", call. = FALSE)
  N <- methods::as(N, "CsparseMatrix")
  q <- ncol(N)
  if (q == 0) stop("the selected structure leaves no free parameters (every coordinate fused to zero).", call. = FALSE)
  A <- if (is.null(x)) as.matrix(N) else as.matrix(x %*% N)
  qrA <- qr(A)
  if (qrA$rank < q)
    stop(sprintf("the selected structure is not identifiable on this design: rank(X N) = %d < %d basis terms.",
                 qrA$rank, q), call. = FALSE)
  theta <- as.numeric(qr.coef(qrA, V))
  Rinv <- backsolve(qr.R(qrA), diag(q))
  piv <- qrA$pivot
  vc_piv <- sigma_V^2 * tcrossprod(Rinv)
  vcov <- matrix(0, q, q); vcov[piv, piv] <- vc_piv
  # Region membership when every basis column is a 0/1 indicator with disjoint support.
  Nm <- methods::as(N, "TsparseMatrix")
  indicator <- all(abs(Nm@x - 1) < 1e-12) && !anyDuplicated(Nm@i)
  region <- if (indicator) { r <- integer(p); r[Nm@i + 1L] <- Nm@j + 1L; r } else NULL
  terms <- if (indicator) paste0("region", seq_len(q)) else paste0("basis", seq_len(q))
  tbl <- .split_z_table(terms, theta, sqrt(diag(vcov)), level)
  out <- wrap_out(tbl, integer(0))
  out$active <- NULL
  out$structure <- list(fused_rows = fused, boundary = setdiff(seq_len(nrow(Ds)), fused),
                        zero_coordinates = zero, basis = N, region = region,
                        region_size = if (indicator) as.integer(tabulate(region, q)) else NULL,
                        fused_tol = fused_tol)
  out$boundary <- out$structure$boundary
  out$theta <- stats::setNames(theta, terms)
  out$vcov <- vcov; dimnames(out$vcov) <- list(terms, terms)
  out$selection_lambda <- selection_lambda
  out$select_s <- selection_rule
  out$selection_spec <- selection_spec
  out$selection_tuning <- selection_tuning
  out$target <- if (is.null(x)) "projection of mu onto the selected structure (region means for graph D)"
                else "coefficients of mu regressed on X N(U), the selected structure"
  out
}

.split_z_table <- function(terms, est, se, level) {
  q <- stats::qnorm((1 - level) / 2, lower.tail = FALSE)
  z <- est / se
  data.frame(term = terms, estimate = est, std.error = se, statistic = z,
             p.value = 2 * stats::pnorm(-abs(z)), conf.low = est - q * se,
             conf.high = est + q * se, row.names = NULL)
}

#' Contrasts of a structural fission refit
#'
#' For a Gaussian `split_infer()` fit with `penalty = "genlasso"` or
#' `"genmcp"`, the refit estimates `theta`, the coefficients of the mean on
#' the structure selected from the selection copy `U`. Any contrast `L theta`
#' whose rows are chosen from `U` (for example a difference between two
#' selected regions, or a window around a selected boundary) has an exact
#' Gaussian interval when `sigma` is known, because the refit copy `V` is
#' independent of `U`.
#'
#' @param object a `split_infer` object from the structural refit, or the result
#'   of [infer()] for a model with terms.
#' @param L a contrast vector of length `length(object$theta)`, or a matrix
#'   with that many columns (one contrast per row). Row names label the output.
#' @param level confidence level (default: the level of `object`).
#' @return A data frame with columns `term`, `estimate`, `std.error`,
#'   `statistic`, `p.value`, `conf.low`, `conf.high`, testing `L theta = 0`.
#' @examples
#' set.seed(1)
#' mu <- rep(c(0, 1.5, 0), each = 30)
#' y <- mu + rnorm(90)
#' fit <- split_infer(NULL, y, penalty = "genlasso", D = fusion_matrix_1d(90),
#'                    lambda = 8, sigma = 1, seed = 2)
#' fit$table
#' k <- length(fit$theta)
#' if (k >= 2) split_contrast(fit, c(-1, 1, rep(0, k - 2)))
#' @export
split_contrast <- function(object, L, level = object$level) {
  if (!inherits(object, "split_infer") || is.null(object$theta))
    stop("`object` must be a structural split_infer fit (Gaussian genlasso or genmcp) or infer() for a model with terms.", call. = FALSE)
  q <- length(object$theta)
  if (is.null(dim(L))) L <- matrix(L, nrow = 1)
  L <- as.matrix(L)
  if (ncol(L) != q || any(!is.finite(L)))
    stop(sprintf("L must have %d finite columns, one per term of object$theta.", q), call. = FALSE)
  est <- as.numeric(L %*% object$theta)
  se <- sqrt(pmax(0, rowSums((L %*% object$vcov) * L)))
  terms <- if (!is.null(rownames(L))) rownames(L) else paste0("contrast", seq_len(nrow(L)))
  .split_z_table(terms, est, se, level)
}
