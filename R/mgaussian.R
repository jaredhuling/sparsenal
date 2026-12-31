# Multi-response Gaussian family, family = "mgaussian".
#
# The response is an n x K matrix Y, the model is Y = 1 a0' + X B with B a
# p x K coefficient matrix, and the penalty is the sum over predictors of the
# 2-norm of that predictor's row of B (glmnet's family = "mgaussian"):
#
#   (1 / 2n) ||Q^(1/2)(Y - 1 a0' - X B)||_F^2 + lambda sum_j w_j ||B_j.||_2 .
# Q is diagonal with observation weights scaled to sum to n. In the
# reference construction each weight is repeated K times.
#
# Two routes solve it, both on centered (and optionally scaled) X and Y:
#  * native (default): exact block coordinate descent on the n x p design,
#    src/utilities.cpp (closed-form group soft-threshold per predictor, strong
#    rules, certified KKT); the (nK) x (pK) design is never formed.
#  * reference (SPARSENAL_NO_MGAUSSIAN_CD=1, or solver controls in `...`): with
#    Z = X (x) I_K (rows by observation, the K coefficients of a predictor
#    adjacent) and b = vec(t(B)), the objective is K times the Gaussian group
#    lasso objective (1 / 2N) ||vec(t(Y)) - Z b||^2 + (lambda / K) sum_j w_j
#    ||b_{G_j}|| with N = nK, so the existing group engine is called with
#    lambda / K and the path is multiplied by K. Z is dense (fast block
#    coordinate descent route) while it fits under its byte cap, otherwise
#    sparse (SSNAL, far slower); above the sparse cap the fit is refused.

.mg_default_max_bytes <- 2e9

.mg_max_bytes <- function() {
  v <- getOption("sparsenal.mgaussian_max_bytes", .mg_default_max_bytes)
  if (!is.numeric(v) || length(v) != 1L || !is.finite(v) || v <= 0)
    stop("option sparsenal.mgaussian_max_bytes must be one positive number of bytes", call. = FALSE)
  v
}

# Bytes of the sparse block-diagonal design (12 bytes per stored entry in a
# dgCMatrix: an 8-byte value and a 4-byte row index).
.mg_expanded_bytes <- function(n, p, K) 12 * as.numeric(n) * as.numeric(p) * as.numeric(K)

# Bytes of the dense (nK) x (pK) design, used only when it is small enough for
# the block coordinate descent route.
.mg_dense_bytes <- function(n, p, K) 8 * as.numeric(n) * as.numeric(K)^2 * as.numeric(p)

.mg_max_dense_bytes <- function() {
  v <- getOption("sparsenal.mgaussian_dense_bytes", 4e8)
  if (!is.numeric(v) || length(v) != 1L || !is.finite(v) || v < 0)
    stop("option sparsenal.mgaussian_dense_bytes must be one nonnegative number of bytes", call. = FALSE)
  v
}

.mg_check_size <- function(n, p, K) {
  need <- .mg_expanded_bytes(n, p, K)
  cap <- .mg_max_bytes()
  if (need > cap)
    stop(sprintf(paste0("family = 'mgaussian' forms the (nK) x (pK) block-diagonal design ",
                        "sparsely; for n = %d, p = %d, K = %d it needs about %.2f GB, above the ",
                        "cap of %.2f GB. Reduce n, p or K, or raise the cap with ",
                        "options(sparsenal.mgaussian_max_bytes = )."),
                 as.integer(n), as.integer(p), as.integer(K), need / 1e9, cap / 1e9), call. = FALSE)
  invisible(need)
}

.mg_validate <- function(x, y) {
  if (is.null(x)) stop("family = 'mgaussian' requires a design matrix x", call. = FALSE)
  if (methods::is(x, "sparseMatrix")) {
    if (as.numeric(nrow(x)) * ncol(x) * 8 > .mg_max_bytes())
      stop("x is a sparse matrix too large to centre densely under sparsenal.mgaussian_max_bytes", call. = FALSE)
    x <- as.matrix(x)
  }
  if (is.data.frame(x)) x <- as.matrix(x)
  if (!is.matrix(x) || !is.numeric(x)) stop("x must be a numeric matrix", call. = FALSE)
  if (is.data.frame(y)) y <- as.matrix(y)
  if (!is.matrix(y) || !is.numeric(y))
    stop("family = 'mgaussian' requires y to be a numeric matrix with one column per response", call. = FALSE)
  if (ncol(y) < 2L)
    stop("family = 'mgaussian' requires at least two response columns; use family = 'gaussian' for one response", call. = FALSE)
  if (nrow(y) != nrow(x))
    stop(sprintf("y has %d rows but x has %d", nrow(y), nrow(x)), call. = FALSE)
  if (any(!is.finite(x))) stop("x must not contain missing or infinite values", call. = FALSE)
  if (any(!is.finite(y))) stop("y must not contain missing or infinite values", call. = FALSE)
  if (nrow(x) < 2L) stop("at least two observations are required", call. = FALSE)
  list(x = x, y = y)
}

.sparsenal_mgaussian <- function(x, y, lambda = NULL, nlambda = 100, lambda.min.ratio = NULL,
                                 standardize = TRUE, standardize.response = FALSE,
                                 penalty = "lasso", penalty.factor = NULL, weights = NULL, tol = 1e-6,
                                 dfmax = NULL, pmax = NULL, fdev = NULL, devmax = NULL, call = NULL, ...) {
  if (!is.character(penalty) || length(penalty) != 1L || !penalty %in% c("lasso", "group", "sgl"))
    stop("family = 'mgaussian' supports the row-wise group lasso only (penalty = 'lasso', the default); ",
         "other penalties are not yet available with this family", call. = FALSE)
  if (identical(penalty, "sgl")) penalty <- "group"
  if (!is.logical(standardize) || length(standardize) != 1L || is.na(standardize))
    stop("standardize must be TRUE or FALSE", call. = FALSE)
  if (!is.logical(standardize.response) || length(standardize.response) != 1L || is.na(standardize.response))
    stop("standardize.response must be TRUE or FALSE", call. = FALSE)
  dots <- list(...)
  if ("intercept" %in% names(dots))
    stop("family = 'mgaussian' always fits one intercept per response; intercept = FALSE is not ",
         "supported (sparsenal has no intercept argument for any family)", call. = FALSE)
  bad <- intersect(names(dots), c("offset", "groups", "alpha", "group.weights", "D", "gamma", "tau"))
  if (length(bad))
    stop(sprintf("family = 'mgaussian' does not accept %s",
                 paste(bad, collapse = ", ")), call. = FALSE)
  v <- .mg_validate(x, y)
  x <- v$x; y <- v$y
  n <- nrow(x); p <- ncol(x); K <- ncol(y)
  if (p < 1L) stop("x must have at least one column", call. = FALSE)
  native <- !identical(Sys.getenv("SPARSENAL_NO_MGAUSSIAN_CD"), "1") && !length(dots)
  if (!native) .mg_check_size(n, p, K)
  xnames <- colnames(x); ynames <- colnames(y)
  if (is.null(ynames)) ynames <- paste0("y", seq_len(K))
  if (!is.null(penalty.factor) && any(!is.finite(penalty.factor)))
    stop("penalty.factor must be finite for family = 'mgaussian'", call. = FALSE)
  # glmnet convention: rescaled to sum to p, as for the other penalties.
  pf <- .resolve_penalty_factor(penalty.factor, p) %||% rep(1, p)
  if (!is.null(lambda) && (!is.numeric(lambda) || !length(lambda) || any(!is.finite(lambda)) || any(lambda < 0)))
    stop("lambda must be finite nonnegative values", call. = FALSE)

  # With Q = diag(n * weights / sum(weights)), the native solver takes
  # sqrt(Q) times the centered columns. The reference solver fits its own
  # intercept, so give it Q as observation weights to preserve centering.
  weights <- .validate_observation_args(weights, NULL, n)$weights
  rw <- NULL
  if (!is.null(weights)) {
    rw <- weights / max(weights)
    rw <- rw * (n / sum(rw))
  }
  mapping <- if (any(pf == 0)) .free_design(x, "lasso", NULL, 0, NULL, pf, NULL,
                                             NULL, 0, TRUE, rw, NULL)
  if (!is.null(mapping)) {
    original <- x
    x <- mapping$x
  }
  xst <- if (native) .gaussian_standardize(x, numeric(n), standardize, rw) else
    standardize_inputs(x, numeric(n), standardize, rw)
  xs <- xst$Xs; xbar <- xst$center; sx <- xst$scale
  yst <- standardize_inputs(y, numeric(n), FALSE, rw)
  ybar <- yst$center; yc <- yst$Xs
  wy <- if (is.null(rw)) yc else sqrt(rw) * yc
  sy <- if (standardize.response) sqrt(colMeans(wy^2)) else rep(1, K)
  if (any(!is.finite(sy) | sy <= 0)) stop("standardize.response = TRUE requires every response column to vary", call. = FALSE)
  ys <- sweep(if (native) wy else yc, 2L, sy, "/")

  if (native) {
    # Native exact block coordinate descent on the n x p design; the
    # (nK) x (pK) design is never formed (src/utilities.cpp).
    auto <- is.null(lambda)
    lam_in <- if (auto) numeric(0) else sort(as.numeric(lambda), decreasing = TRUE)
    ratio <- lambda.min.ratio %||% (if (n < p) 1e-2 else 1e-4)
    if (is.null(fdev)) fdev <- if (auto) 1e-5 else 0
    if (is.null(devmax)) devmax <- if (auto) 0.999 else 2
    if (is.null(dfmax) || !auto) dfmax <- -1L
    if (is.null(pmax) || !auto) pmax <- p
    # sparsenal.mgaussian_cov_mode is an internal A/B and test switch for the
    # update mode: 0 residual, 1 covariance, -1 (default) automatic.
    .validate_path_controls(NULL, nlambda, ratio, tol, NULL, fdev, devmax)
    res <- mgaussian_bcd_path_cpp(xs, ys, lam_in, as.integer(nlambda), ratio, pf, tol,
                                  100000L, fdev, devmax, as.integer(dfmax), as.integer(pmax),
                                  as.integer(getOption("sparsenal.mgaussian_cov_mode", -1L)))
    lam <- res$lambda
    L <- length(lam)
    # Check the reported diagnostics at the returned point. A free
    # predictor or zero lambda requires dual equalities, so the scaled
    # residual certificate is unavailable in those cases.
    check_gap <- all(pf > 0) & lam > 0
    converged <- is.finite(res$kkt) & res$kkt <= tol
    certified <- converged & is.finite(res$objective) &
      (!check_gap | (is.finite(res$gap) & res$gap <= tol))
    res$gap[!check_gap] <- NA_real_
    Bs <- res$beta
    engine <- list(npasses = res$npasses, kkt = res$kkt, gap = res$gap,
                   certified = certified, converged = converged,
                   objective = res$objective, tol = tol)
    rssk <- res$rss_by_response
    route <- "native-bcd"
  } else {
  dense <- .mg_dense_bytes(n, p, K) <= .mg_max_dense_bytes()
  # Coordinates are ordered predictor by predictor (the K coefficients of
  # predictor j are adjacent) and rows observation by observation, so Z =
  # X (x) I_K has contiguous groups and the stacked response is vec(t(Y)). A
  # dense Z with contiguous groups takes the engine's exact block coordinate
  # descent; a sparse Z is solved by SSNAL with adaptive sieving, far slower
  # once many predictors are active. This is the reference route.
  Z <- if (dense) kronecker(xs, diag(K)) else
    Matrix::kronecker(methods::as(xs, "CsparseMatrix"), Matrix::Diagonal(K))
  args <- c(list(x = Z, y = as.numeric(t(ys)), family = "gaussian", penalty = "group",
                 groups = rep(seq_len(p), each = K), group.weights = pf,
                 standardize = FALSE, tol = tol),
            if (!is.null(rw)) list(weights = rep(rw, each = K)),
            if (is.null(lambda)) list(nlambda = nlambda, lambda.min.ratio = lambda.min.ratio)
            else list(lambda = sort(as.numeric(lambda), decreasing = TRUE) / K),
            if (!is.null(dfmax)) list(dfmax = as.integer(dfmax) * K),
            if (!is.null(pmax)) list(pmax = as.integer(pmax) * K),
            if (!is.null(fdev)) list(fdev = fdev), if (!is.null(devmax)) list(devmax = devmax),
            dots)
  inner <- do.call(.sparsenal_fit, args)
  rm(Z, args)
  L <- ncol(inner$beta)
  lam <- inner$lambda * K
  Bs <- aperm(array(inner$beta, c(K, p, L)), c(2L, 1L, 3L))
  engine <- list(npasses = inner$npasses, kkt = inner$kkt, gap = inner$gap,
                 certified = inner$certified, converged = inner$converged,
                 objective = K * inner$objective, tol = inner$tol)
  route <- "wrapper-group"
  }
  Bo <- Bs
  for (k in seq_len(K)) Bo[, k, ] <- Bs[, k, ] * (sy[k] / sx)
  a0 <- matrix(0, K, L)
  for (k in seq_len(K)) a0[k, ] <- ybar[k] - as.numeric(crossprod(xbar, Bo[, k, ]))
  if (!is.null(mapping)) {
    recovered <- .mg_recover(mapping, original, y, Bo, Bs, a0,
      if (native) xs else sqrt(rw %||% 1) * xs, sy, wy, rw, pf, lam, engine, standardize)
    Bo <- recovered$Bo; a0 <- recovered$a0; engine <- recovered$engine
  }
  beta <- lapply(seq_len(K), function(k) {
    m <- matrix(Bo[, k, ], p, L); dimnames(m) <- list(xnames, NULL); m
  })
  names(beta) <- ynames
  dimnames(a0) <- list(ynames, NULL)
  df <- as.integer(vapply(seq_len(L), function(l) sum(rowSums(Bo[, , l, drop = FALSE]^2) > 0), numeric(1)))
  nulldev <- sum(wy^2)
  dev <- if (!is.null(mapping)) recovered$dev else if (route == "native-bcd") as.numeric(rssk %*% sy^2) else   # exact, from the solver
    vapply(seq_len(L), function(l) {
      r <- yc - xs %*% (sx * matrix(Bo[, , l], p, K))
      sum((rw %||% 1) * r^2)
    }, numeric(1))
  structure(list(a0 = a0, beta = beta, lambda = lam, df = df, dim = c(p = p, K = K),
                 dev.ratio = 1 - dev / nulldev, nulldev = nulldev, n = n, weights = weights,
                 npasses = engine$npasses, kkt = engine$kkt, gap = engine$gap,
                 certified = engine$certified, converged = engine$converged,
                 objective = engine$objective, route = route,
                 family = "mgaussian", penalty = penalty, standardize = standardize,
                 standardize.response = standardize.response, penalty.factor = pf,
                 tol = engine$tol, call = call, free_recovery = !is.null(mapping)),
            class = "sparsenal_mgaussian")
}

.mg_lambda_columns <- function(object, s) {
  if (is.null(s)) return(seq_along(object$lambda))
  if (!is.numeric(s) || !length(s) || any(!is.finite(s)) || any(s < 0))
    stop("s must be finite nonnegative lambda value(s).", call. = FALSE)
  .nearest_lambda(object$lambda, s)
}

#' Coefficients of a multi-response Gaussian sparsenal fit
#'
#' @param object a `sparsenal_mgaussian` object from `sparsenal(x, y, family = "mgaussian")`.
#' @param s optional lambda value(s); each is matched to the nearest fitted lambda
#'   as in [coef.sparsenal()]. Defaults to the whole path.
#' @param ... ignored.
#' @return a list with one element per response, named by the columns of `y`.
#'   Each element is a matrix with rows `(Intercept)` and the predictors and one
#'   column per selected lambda, on the original scale of `x` and `y`.
#' @export
coef.sparsenal_mgaussian <- function(object, s = NULL, ...) {
  cols <- .mg_lambda_columns(object, s)
  out_list <- lapply(seq_along(object$beta), function(k) {
    b <- object$beta[[k]][, cols, drop = FALSE]
    out <- rbind(object$a0[k, cols], b)
    rn <- rownames(object$beta[[k]]) %||% paste0("V", seq_len(object$dim[["p"]]))
    dimnames(out) <- list(c("(Intercept)", rn), NULL)
    out
  })
  stats::setNames(out_list, names(object$beta))
}

#' Predict from a multi-response Gaussian sparsenal fit
#'
#' @param object a `sparsenal_mgaussian` object.
#' @param newx Numeric matrix with the same predictors in training order.
#'   Prediction multiplies a numeric sparse Matrix directly by the fitted
#'   coefficients. The predictions are dense. Fitting still requires space
#'   for the centered dense training design.
#' @param s optional lambda value(s); defaults to the whole path.
#' @param type `"link"` or `"response"` (identical for the Gaussian family),
#'   `"coefficients"` (as [coef.sparsenal_mgaussian()]) or `"nonzero"` (a list, one
#'   element per selected lambda, of the predictors whose coefficient row is nonzero).
#' @param ... ignored.
#' @return For `"link"` and `"response"`, an array with dimensions
#'   `nrow(newx)` x K x number of selected lambda, in glmnet's layout; the lambda
#'   dimension is dropped when one lambda is selected, giving an n x K matrix.
#' @export
predict.sparsenal_mgaussian <- function(object, newx, s = NULL,
                                        type = c("link", "response", "coefficients", "nonzero"), ...) {
  type <- match.arg(type)
  cols <- .mg_lambda_columns(object, s)
  if (type == "coefficients") return(coef(object, s = s))
  if (type == "nonzero") {
    nz <- lapply(cols, function(l) which(Reduce(`+`, lapply(object$beta, function(b) abs(b[, l]))) > 0))
    names(nz) <- as.character(object$lambda[cols])
    return(nz)
  }
  sparse <- methods::is(newx, "sparseMatrix")
  numeric_design <- if (sparse) methods::is(newx, "dMatrix") else is.matrix(newx) && is.numeric(newx)
  if (!numeric_design)
    stop("newx must be a numeric matrix", call. = FALSE)
  p <- object$dim[["p"]]; K <- object$dim[["K"]]
  if (ncol(newx) != p)
    stop(sprintf("newx has %d columns but the model was fit on %d predictors", ncol(newx), p), call. = FALSE)
  out <- array(0, c(nrow(newx), K, length(cols)),
               dimnames = list(rownames(newx), names(object$beta), NULL))
  for (k in seq_len(K)) {
    if (isTRUE(object$free_recovery)) {
      out[, k, ] <- .free_predict(newx, object$beta[[k]][, cols, drop = FALSE], object$a0[k, cols])
      next
    }
    # Keep the design sparse. Only the n by length(cols) result is dense.
    eta <- newx %*% object$beta[[k]][, cols, drop = FALSE]
    if (sparse) eta <- as.matrix(eta)
    out[, k, ] <- sweep(eta, 2L, object$a0[k, cols], "+")
  }
  if (length(cols) == 1L) out <- matrix(out, nrow(newx), K, dimnames = dimnames(out)[1:2])
  out
}

#' Print a multi-response Gaussian sparsenal fit
#'
#' @param x a `sparsenal_mgaussian` object.
#' @param digits significant digits for the lambda column.
#' @param ... ignored.
#' @details Reports, per path point, the number of predictors with a nonzero
#'   coefficient row (a predictor is active when its coefficient is nonzero for
#'   at least one response) and the training fraction of the null sum of squares
#'   explained.
#' @return The fit, invisibly.
#' @export
print.sparsenal_mgaussian <- function(x, digits = 4, ...) {
  cat(sprintf("sparsenal fit: family = mgaussian, penalty = row-wise group lasso\n"))
  cat(sprintf("  %d predictors, %d responses, %d fitted path points\n",
              x$dim[["p"]], x$dim[["K"]], length(x$lambda)))
  tab <- data.frame(lambda = signif(x$lambda, digits), `Active predictors` = x$df,
                    `Training deviance explained (%)` = round(100 * x$dev.ratio, 2),
                    check.names = FALSE)
  print(tab, row.names = FALSE)
  if (!is.null(x$certified))
    cat(sprintf("  Certificates passed at %d of %d path points (max KKT residual %.2g).\n",
                sum(x$certified %in% TRUE), length(x$certified), max(x$kkt, na.rm = TRUE)))
  invisible(x)
}

#' Plot coefficient paths of a multi-response Gaussian sparsenal fit
#'
#' @param x a `sparsenal_mgaussian` object.
#' @param type.coef `"2norm"` (default) draws one line per predictor, the 2-norm
#'   of its K coefficients, the quantity the penalty acts on. `"coef"` draws the
#'   coefficients themselves, one panel per response.
#' @param ... overrides for `main`, `sub`, `xlab`, `ylab`, `xlim`, `ylim`.
#' @return A `ggplot` object. Requires the optional ggplot2 package.
#' @export
plot.sparsenal_mgaussian <- function(x, type.coef = c("2norm", "coef"), ...) {
  .plot_require_ggplot2("sparsenal fits")
  type.coef <- match.arg(type.coef)
  p <- x$dim[["p"]]; K <- x$dim[["K"]]; L <- length(x$lambda)
  nm <- rownames(x$beta[[1L]]) %||% as.character(seq_len(p))
  loglam <- log(x$lambda)
  options <- .sn_plot_options(list(...), list(
    main = "Coefficient paths: multi-response Gaussian",
    sub = if (type.coef == "2norm") "One line per predictor: the 2-norm of its coefficients over the responses; intercepts omitted."
          else "One line per predictor in each response panel; intercepts omitted.",
    xlab = "log(lambda) (natural log; larger = stronger penalty)",
    ylab = if (type.coef == "2norm") "2-norm of the coefficient row (model scale)" else "Coefficient value (model scale)"))
  if (type.coef == "2norm") {
    v <- sqrt(Reduce(`+`, lapply(x$beta, function(b) b^2)))
    active <- which(rowSums(v > 0) > 0L)
    d <- data.frame(coefficient = rep(nm[active], each = L), x = rep(loglam, times = length(active)),
                    estimate = as.vector(t(v[active, , drop = FALSE])),
                    shade = rep(.sn_coefficient_styles(length(active))$shade, each = L),
                 line = rep(.sn_coefficient_styles(length(active))$line, each = L))
    d$response <- "all"
  } else {
    parts <- lapply(seq_len(K), function(k) {
      b <- x$beta[[k]]; active <- which(rowSums(b != 0) > 0L)
      data.frame(coefficient = rep(nm[active], each = L), x = rep(loglam, times = length(active)),
                 estimate = as.vector(t(b[active, , drop = FALSE])),
                 shade = rep(.sn_coefficient_styles(length(active))$shade, each = L),
                 line = rep(.sn_coefficient_styles(length(active))$line, each = L),
                 response = names(x$beta)[k])
    })
    d <- do.call(rbind, parts)
  }
  g <- ggplot2::ggplot(d, ggplot2::aes(x = .data$x, y = .data$estimate, group = interaction(.data$coefficient, .data$response),
                                       colour = .data$shade, linetype = .data$line)) +
    ggplot2::geom_hline(yintercept = 0, colour = .sn_plot_colors[["rule"]], linewidth = 0.3)
  g <- g + if (L == 1L) ggplot2::geom_point(size = 1.8, na.rm = TRUE) else ggplot2::geom_path(linewidth = 0.55, na.rm = TRUE)
  if (type.coef == "coef") g <- g + ggplot2::facet_wrap(~ response)
  g + .sn_coefficient_scales() +
    .sn_plot_labs(options) + .sn_plot_limits(options) + .sn_plot_theme()
}

# Exact K-fold cross-validation for family = "mgaussian". The measure is the
# squared error (or absolute error) summed over the responses, averaged over
# observations, as glmnet's cv.glmnet for mgaussian. Standardization happens
# inside each training fold, and every fold is fitted on the full-data lambda
# path.
.cv_mgaussian <- function(x, y, lambda = NULL, nfolds = 10, foldid = NULL,
                          type.measure = "default", nlambda = 100, lambda.min.ratio = NULL,
                          weights = NULL, call = NULL, ...) {
  type.measure <- match.arg(type.measure, c("default", "mse", "deviance", "mae"))
  measure <- if (type.measure == "mae") "mae" else "mse"
  v <- .mg_validate(x, y)
  x <- v$x; y <- v$y
  n <- nrow(x)
  full <- .sparsenal_mgaussian(x, y, lambda = lambda, nlambda = nlambda, weights = weights,
                               lambda.min.ratio = lambda.min.ratio, call = call, ...)
  lam <- full$lambda
  weights <- full$weights
  mass <- if (is.null(weights)) rep(1, n) else weights / max(weights)
  if (is.null(foldid)) {
    if (!is.numeric(nfolds) || length(nfolds) != 1L || !is.finite(nfolds) ||
        nfolds != floor(nfolds) || nfolds < 3 || nfolds > n)
      stop("nfolds must be between 3 and the number of observations", call. = FALSE)
    if (sum(mass > 0) < nfolds)
      stop("each fold needs positive total weight", call. = FALSE)
    foldid <- integer(n)
    foldid[mass > 0] <- sample(rep(seq_len(nfolds), length.out = sum(mass > 0)))
    foldid[mass == 0] <- rep_len(seq_len(nfolds), sum(mass == 0))
  } else {
    if (length(foldid) != n) stop("foldid must have one entry per observation", call. = FALSE)
    if (anyNA(foldid)) stop("foldid must not contain missing values", call. = FALSE)
    foldid <- as.integer(factor(foldid))
    nfolds <- max(foldid)
    if (nfolds < 3L) stop("foldid must define at least three folds", call. = FALSE)
  }
  L <- length(lam)
  fm <- matrix(NA_real_, nfolds, L)
  fw <- as.numeric(rowsum(mass, foldid))
  if (any(fw <= 0)) stop("each fold needs positive total weight", call. = FALSE)
  passed <- matrix(FALSE, L, nfolds)
  paths <- vector("list", nfolds)
  for (f in seq_len(nfolds)) {
    te <- which(foldid == f)
    if (!length(te) || length(te) == n) stop("every fold must be a proper nonempty subset", call. = FALSE)
    fit <- .sparsenal_mgaussian(x[-te, , drop = FALSE], y[-te, , drop = FALSE], lambda = lam,
                               weights = weights[-te], ...)
    if (length(fit$lambda) != L || any(abs(fit$lambda - lam) > 8 * .Machine$double.eps * abs(lam)))
      stop("incomplete multi-response fold path", call. = FALSE)
    passed[, f] <- fit$certified
    paths[[f]] <- .family_driver_diagnostics(fit)
    pr <- predict(fit, x[te, , drop = FALSE], s = lam)
    if (length(dim(pr)) == 2L) pr <- array(pr, c(dim(pr), 1L))
    for (l in seq_len(L)) {
      e <- y[te, , drop = FALSE] - pr[, , l]
      loss <- rowSums(if (measure == "mae") abs(e) else e^2)
      fm[f, l] <- stats::weighted.mean(loss, mass[te])
    }
  }
  cvm <- colSums(fm * fw) / sum(fw)
  cvsd <- sqrt(colSums(sweep(sweep(fm, 2L, cvm, "-")^2, 1L, fw, "*")) / sum(fw) / (nfolds - 1))
  eligible <- full$certified & apply(passed, 1L, all) & is.finite(cvm) & is.finite(cvsd)
  if (!any(eligible)) stop("no lambda certified on the full data and every training fold", call. = FALSE)
  cvm[!eligible] <- cvsd[!eligible] <- NA_real_
  imin <- which.min(cvm)
  within <- which(cvm <= cvm[imin] + cvsd[imin])
  i1se <- within[which.max(lam[within])]
  structure(list(lambda = lam, cvm = cvm, cvsd = cvsd, cvup = cvm + cvsd, cvlo = cvm - cvsd,
                 lambda.min = lam[imin], lambda.1se = lam[i1se],
                 index = c(min = imin, `1se` = i1se), nzero = full$df,
                 name = if (measure == "mae") "Mean absolute error summed over responses"
                        else "Mean squared error summed over responses",
                 type.measure = measure, method = "exact", foldid = foldid,
                 eligible = eligible, fold_diagnostics = list(certified = passed, paths = paths),
                 sparsenal.fit = full, call = call),
            class = c("cv.sparsenal_mgaussian", "cv.sparsenal"))
}

#' Print a cross-validated multi-response Gaussian sparsenal fit
#'
#' @param x a `cv.sparsenal_mgaussian` object from `cv.sparsenal(x, y, family = "mgaussian")`.
#' @param ... ignored.
#' @return The object, invisibly.
#' @export
print.cv.sparsenal_mgaussian <- function(x, ...) {
  cat("K-fold cross-validation for sparsenal (mgaussian / row-wise group lasso)\n")
  cat("Measure: ", x$name, " (lower is better)\n", sep = "")
  idx <- as.integer(x$index[c("min", "1se")])
  tab <- data.frame(lambda = signif(c(x$lambda.min, x$lambda.1se), 4), `Path point` = idx,
                    `Mean measure` = signif(x$cvm[idx], 4), `SE` = signif(x$cvsd[idx], 4),
                    `Active predictors` = x$nzero[idx], check.names = FALSE)
  rownames(tab) <- c("lambda.min", "lambda.1se")
  print(tab)
  cat("  lambda.min: smallest mean measure; lambda.1se: largest lambda within 1 SE of it.\n")
  invisible(x)
}

#' Plot a cross-validation curve for a multi-response Gaussian sparsenal fit
#'
#' @param x a `cv.sparsenal_mgaussian` object.
#' @param ... overrides for `main`, `sub`, `xlab`, `ylab`, `xlim`, `ylim`.
#' @return A `ggplot` object. Requires the optional ggplot2 package.
#' @export
plot.cv.sparsenal_mgaussian <- function(x, ...) {
  .plot_require_ggplot2("cross-validation results")
  options <- .sn_plot_options(list(...), list(
    main = "Cross-validation: multi-response Gaussian",
    sub = "Mean +/- 1 SE across folds; solid and dashed lines mark lambda.min and lambda.1se.",
    xlab = "log(lambda) (natural log; larger = stronger penalty)", ylab = x$name))
  d <- data.frame(x = log(x$lambda), cvm = x$cvm, cvlo = x$cvlo, cvup = x$cvup)
  ggplot2::ggplot(d, ggplot2::aes(x = .data$x, y = .data$cvm)) +
    ggplot2::geom_errorbar(ggplot2::aes(ymin = .data$cvlo, ymax = .data$cvup), width = 0, na.rm = TRUE,
                           colour = .sn_plot_colors[["ink_muted"]]) +
    ggplot2::geom_point(size = 1.6, na.rm = TRUE) +
    ggplot2::geom_vline(xintercept = log(x$lambda.min), linetype = "solid", linewidth = 0.3) +
    ggplot2::geom_vline(xintercept = log(x$lambda.1se), linetype = "dashed", linewidth = 0.3) +
    .sn_plot_labs(options) + .sn_plot_limits(options) + .sn_plot_theme()
}

# The original coefficients and intercept are rounded separately. Compute
# predictions with compensation, and certify the actual returned point.
# In the weighted and response-scaled coordinates project the residual onto
# the orthogonal complement of the free columns (including the intercept).
# Scaling the projection enforces the row norm dual constraints. This gives
# a feasible dual even when the full design is wide.
.mg_recover <- function(m, x, y, Bo, Bs, a0, xs, sy, wy, rw, pf, lam, engine,
                        standardize) {
  n <- nrow(x); p <- ncol(x); K <- ncol(y)
  L <- length(lam); A <- m$A; keep <- m$L
  root <- sqrt(rw %||% rep(1, n))
  s <- .gaussian_standardize(x[, A, drop = FALSE], numeric(n), standardize, rw)
  original <- xs
  original[, A] <- s$Xs
  norm <- function(B) sqrt(rowSums(B^2))
  gscale <- max(norm(crossprod(original, .sweep_cols(wy, sy, "/")) / n))
  if (gscale <= 0) gscale <- 1
  free <- xs[, A[m$keep], drop = FALSE]
  if (m$limited) {
    free[] <- 0
    free[m$ok, ] <- root[m$ok] * m$design[, length(keep) + seq_along(m$keep), drop = FALSE]
  }
  Q <- qr(cbind(free, root), LAPACK = TRUE)
  active <- seq_len(length(m$keep) + 1L)
  Q <- qr.Q(Q)[, active, drop = FALSE]
  obj <- gap <- dev <- stat <- rep(Inf, L)
  for (l in seq_len(L)) {
    b <- matrix(Bo[, , l], p, K)
    v <- b[A, , drop = FALSE]
    b[A, ] <- .compensated_product(m$T, v, numeric())
    Bo[, , l] <- b
    a <- as.numeric(.compensated_product(cbind(t(v), a0[, l]),
                          matrix(c(m$shift, 1), ncol = 1L), numeric()))
    pred <- .free_predict(x, b, a)
    a0[, l] <- a + colSums(root^2 * (y - pred)) / n
    r <- root * (y - .free_predict(x, b, a0[, l]))
    dev[l] <- sum(r^2)
    r <- .sweep_cols(r, sy, "/")
    if (any(!is.finite(r))) next
    B <- matrix(Bs[, , l], p, K)
    size <- norm(B)
    radius <- lam[l] * pf
    obj[l] <- sum(r^2) / (2 * n) + sum(radius * size)
    score <- crossprod(original, r) / n
    err <- pmax(0, norm(score) - radius)
    nonzero <- size > 0 & pf > 0
    err[nonzero] <- norm(score[nonzero, , drop = FALSE] -
         B[nonzero, , drop = FALSE] * (radius[nonzero] / size[nonzero]))
    stat[l] <- max(err, abs(crossprod(root, r)) / n) / gscale
    dual <- r - Q %*% crossprod(Q, r)
    G <- crossprod(xs, dual) / n
    ratio <- max(0, norm(G)[keep] / pf[keep])
    factor <- if (ratio > lam[l]) lam[l] / ratio else 1
    dual <- dual * factor
    G <- G * factor
    if (max(abs(crossprod(Q, dual))) > 16 * .Machine$double.eps * n *
        max(1, max(abs(dual)))) next
    # Charge the difference between the recovered predictor and the
    # transformed penalized part directly, including arithmetic error.
    fit <- .sweep_cols(wy, sy, "/") - r
    ip <- rowSums(B * G)
    charge <- abs(sum(fit * dual) / n - sum(ip[keep]))
    gap[l] <- (sum((r - dual)^2) / (2 * n) + charge +
      sum(pmax(0, radius[keep] * size[keep] - ip[keep]))) / max(1e-300, obj[l])
  }
  engine$kkt <- pmax(engine$kkt, stat)
  engine$objective <- obj
  engine$gap <- pmax(ifelse(is.na(engine$gap), 0, engine$gap), gap)
  ok <- is.finite(obj) & is.finite(engine$kkt) & engine$kkt <= engine$tol &
    is.finite(engine$gap) & engine$gap <= engine$tol
  engine$certified <- engine$certified & ok
  engine$converged <- engine$converged & ok
  list(Bo = Bo, a0 = a0, dev = dev, engine = engine)
}
