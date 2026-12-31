# Column-wise X[, j] op v[j] for a dense double matrix. The same elementwise
# arithmetic as sweep(X, 2, v, op), so the result is bit-identical, without
# sweep's aperm() of a full n x p array. Other inputs (non-double X or v, or
# v not of length ncol(X)) go to sweep() itself. options(sparsenal.lean =
# FALSE) restores sweep() everywhere (an off switch).
.sweep_cols <- function(X, v, op = "-") {
  if (isFALSE(getOption("sparsenal.lean")) || !is.matrix(X) || !is.double(X) ||
      !is.double(v) || length(v) != ncol(X)) return(sweep(X, 2, v, op))
  v <- rep(v, each = nrow(X))
  switch(op, "-" = X - v, "/" = X / v, "+" = X + v, "*" = X * v,
         stop("unsupported operator", call. = FALSE))
}

# Dense x %*% B over the rows of B that hold a nonzero, n s L work instead of
# n p L (s nonzero rows; the sparse paths of a fit have s much smaller than
# p). A row of zeros adds exact zeros to every inner product. With R's
# reference BLAS the remaining terms are accumulated in the same order, so the
# product is bit-identical to x %*% B; optimized BLAS libraries (OpenBLAS,
# Accelerate, MKL) block the inner dimension, so there it agrees to rounding.
# Sparse x and products with nonfinite entries keep the full product.
.xbeta <- function(x, B) {
  B <- as.matrix(B)
  if (isFALSE(getOption("sparsenal.lean")) || !is.matrix(x) || !is.double(x) ||
      nrow(B) != ncol(x)) return(as.matrix(x %*% B))
  nz <- which(rowSums(B != 0) > 0)
  if (length(nz) == nrow(B) || anyNA(B)) return(as.matrix(x %*% B))
  out <- x[, nz, drop = FALSE] %*% B[nz, , drop = FALSE]
  if (!length(nz)) out[] <- 0
  out
}

# The linear predictors of a path on the rows it was fitted to. They agree
# with .xbeta() up to rounding.
.fit_xbeta <- function(x, B) {
  if (isFALSE(getOption("sparsenal.lean")) || !is.matrix(x) || !is.double(x)) return(.xbeta(x, B))
  support_product_cpp(x, as.matrix(B))
}

#' Standardize design matrix and response (glmnet convention)
#'
#' Centers columns of `X` and scales them to population sd (mean of squares = 1),
#' and centers `y`. Records centers/scales for back-transformation.
#'
#' @param X numeric matrix (n x p).
#' @param y numeric response (length n).
#' @param standardize scale centered columns to population sd (default TRUE).
#' @param weights optional prior weights for centering and scaling.
#' @return list with `Xs`, `yc`, `center`, `scale`, `ybar`.
#' @keywords internal
standardize_inputs <- function(X, y, standardize = TRUE, weights = NULL) {
  # Training rows of a cross-validation fold given as an index (R/cv-heldout.R).
  if (inherits(X, "sparsenal_fold_rows")) {
    if (.native_standardize_ok(X, weights)) {
      st <- .cv_fold_rows_standardize(X, weights, standardize, NULL, 1)
      ybar <- if (is.null(weights)) mean(y) else sum(weights * y) / sum(weights)
      return(list(Xs = st$X, yc = y - ybar, center = st$center, scale = st$scale, ybar = ybar))
    }
    X <- .cv_fold_rows_x(X)
  }
  if (.native_standardize_ok(X, weights)) {
    st <- .native_names(dense_standardize_cpp(X, weights, standardize, NULL, 1), X, weights,
                        standardize)
    ybar <- if (is.null(weights)) mean(y) else sum(weights * y) / sum(weights)
    return(list(Xs = st$X, yc = y - ybar, center = st$center, scale = st$scale, ybar = ybar))
  }
  n <- nrow(X)
  center <- if (is.null(weights)) colMeans(X) else
    as.numeric(crossprod(weights, X)) / sum(weights)
  # Match native centering for exact constants, including columns that
  # vary only on observations with weight zero.
  keep <- if (is.null(weights)) seq_len(n) else which(weights > 0)
  if (length(keep)) {
    first <- X[keep[1L], ]
    for (j in which(center != first)) {
      if (all(X[keep, j] == first[j])) center[j] <- first[j]
    }
  }
  Xc <- .sweep_cols(X, center, "-")
  scale <- if (!standardize) rep(1, ncol(X)) else if (is.null(weights))
    sqrt(colMeans(Xc^2)) else
    sqrt(as.numeric(crossprod(weights, Xc^2)) / sum(weights))
  scale[scale == 0] <- 1            # guard constant columns
  Xs <- .sweep_cols(Xc, scale, "/")
  ybar <- if (is.null(weights)) mean(y) else sum(weights * y) / sum(weights)
  list(Xs = Xs, yc = y - ybar, center = center, scale = scale, ybar = ybar)
}

# The names the R arithmetic attaches: the design
# keeps the dimnames of x (X - v, X / v); without weights colMeans() names the
# center, and the scale when it is computed; with weights as.numeric() drops
# them, and the unit scale of standardize = FALSE is unnamed.
.native_names <- function(st, X, weights, standardize) {
  if (!is.null(dimnames(X))) dimnames(st$X) <- dimnames(X)
  cn <- colnames(X)
  if (is.null(weights) && !is.null(cn)) {
    names(st$center) <- cn
    if (standardize) names(st$scale) <- cn
  }
  st
}

# Native one-pass standardization (src/utilities.cpp): centering,
# scaling and, for the Gaussian engines, the row weights and the 1/sqrt(n)
# of the engine design in one compiled pass over a dense double x, shared by
# every dense route and every cross-validation fold. Without weights it is
# bit-identical to the R expressions below it; with weights the weighted sums
# agree to rounding (they are accumulated in long double, where R's crossprod
# uses BLAS). SSNAL_NATIVE_STANDARDIZE=0 or options(sparsenal.lean = FALSE)
# restores the R arithmetic (comparison only).
.native_standardize_ok <- function(X, weights = NULL) {
  nr <- NULL
  if (inherits(X, "sparsenal_fold_rows")) { nr <- length(X$rows); X <- X$x }
  nr <- nr %||% nrow(X)
  is.matrix(X) && is.double(X) && (is.null(weights) || (is.double(weights) && length(weights) == nr)) &&
    !isFALSE(getOption("sparsenal.lean")) && !identical(Sys.getenv("SSNAL_NATIVE_STANDARDIZE"), "0")
}

#' Map standardized-scale coefficients back to original scale
#'
#' @param beta_std numeric vector of standardized-scale coefficients.
#' @param s output of [standardize_inputs()].
#' @return list with `beta` (original scale) and `a0` (intercept).
#' @keywords internal
unstandardize_coefs <- function(beta_std, s) {
  beta <- beta_std / s$scale
  a0 <- s$ybar - sum(s$center * beta)
  list(beta = beta, a0 = a0)
}

# Gaussian standardized-scale preprocessing. Without observation weights this
# is the historical unweighted transform. With weights rw (sum(rw) = n), the
# center, scale and ybar are weighted and the rows of Xs and yc carry
# sqrt(rw), so (1/2n)||yc - Xs b||^2 is the weighted least-squares loss with
# the intercept profiled out. Sparse designs keep X and record the per-row
# scale sqrt(rw / n) for the native implicit design.
.gaussian_standardize <- function(x, y, standardize, rw = NULL, sparse = FALSE, design = FALSE) {
  # design = TRUE (dense x): return the engine design A = Xs / sqrt(n) (rows
  # times sqrt(rw) with weights) as s$A instead of s$Xs, formed in the same
  # native pass (no n x p intermediate and no second pass for the division).
  fold <- inherits(x, "sparsenal_fold_rows")   # fold training rows (R/cv-heldout.R)
  if (fold && (sparse || !.native_standardize_ok(x, rw))) { x <- .cv_fold_rows_x(x); fold <- FALSE }
  if (!sparse && .native_standardize_ok(x, rw)) {
    n <- if (fold) length(x$rows) else nrow(x)
    sq <- if (is.null(rw)) NULL else sqrt(rw)
    st <- if (fold) .cv_fold_rows_standardize(x, rw, standardize, sq, if (design) sqrt(n) else 1) else
      .native_names(dense_standardize_cpp(x, rw, standardize, sq, if (design) sqrt(n) else 1),
                    x, rw, standardize)
    ybar <- if (is.null(rw)) mean(y) else sum(rw * y) / sum(rw)
    # Elements in the order of the R arithmetic below (identical() objects).
    s <- list(Xs = st$X, yc = y - ybar, center = st$center, scale = st$scale, ybar = ybar)
    if (!is.null(rw)) { s$yc <- sq * s$yc; s$row_sqrt <- sq }
    if (design) { s$Xs <- NULL; s$A <- st$X }
    return(s)
  }
  s <- .gaussian_standardize_r(x, y, standardize, rw, sparse)
  if (design && !sparse) { s$A <- s$Xs / sqrt(nrow(x)); s$Xs <- NULL }
  s
}

# The R arithmetic of .gaussian_standardize (also the sparse route).
.gaussian_standardize_r <- function(x, y, standardize, rw = NULL, sparse = FALSE) {
  if (is.null(rw)) {
    if (sparse) return(.sparse_standardize_inputs(x, y, standardize))
    if (standardize) return(standardize_inputs(x, y))
    cm <- colMeans(x)
    return(list(Xs = .sweep_cols(x, cm, "-"), yc = y - mean(y), center = cm,
                scale = rep(1, ncol(x)), ybar = mean(y)))
  }
  sq <- sqrt(rw)
  if (sparse) {
    s <- .sparse_standardize_inputs(x, y, standardize, rw)
    s$yc <- sq * s$yc
    s$row_scale <- sq / sqrt(nrow(x))
  } else {
    s <- standardize_inputs(x, y, standardize, rw)
    s$Xs <- s$Xs * sq
    s$yc <- sq * s$yc
  }
  s$row_sqrt <- sq
  s
}

# Sparse Gaussian products need the response multiplied by the row weights
# sqrt(rw) once more, since X'(row_scale * b) is formed from the raw CSC.
.sparse_row_response <- function(s, b) if (is.null(s$row_sqrt)) b else s$row_sqrt * b

# Sparse lasso preprocessing records the same coordinate system without
# allocating Xs. Native products apply the center and scale implicitly.
.sparse_standardize_inputs <- function(X, y, standardize = TRUE, weights = NULL) {
  w <- weights %||% rep(1, nrow(X))
  s <- sparse_standardize_cpp(X, as.double(w), standardize)
  s$ybar <- if (is.null(weights)) mean(y) else sum(w * y) / sum(w)
  s$yc <- y - s$ybar
  s
}

.sparse_standardized_columns <- function(X, s, keep) {
  sweep(sweep(as.matrix(X[, keep, drop = FALSE]), 2, s$center[keep], "-"),
        2, s$scale[keep], "/")
}

.sparse_gaussian_lambda_max <- function(X, b, s, pf = NULL) {
  if (!is.null(pf) && any(pf == 0)) {
    Z <- .sparse_standardized_columns(X, s, pf == 0) / sqrt(nrow(X))
    if (!is.null(s$row_sqrt)) Z <- Z * s$row_sqrt
    b <- qr.resid(qr(Z), b)
  }
  b <- .sparse_row_response(s, b)
  g <- abs((as.numeric(crossprod(X, b)) - s$center * sum(b)) /
             (s$scale * sqrt(nrow(X))))
  if (is.null(pf)) return(max(g))
  keep <- pf > 0 & is.finite(pf)
  max(g[keep] / pf[keep])
}

.sparse_glm_lambda_max <- function(X, y, spec, weights, offset, s, pf = NULL) {
  g <- .glm_head_gradient(X, y, spec, weights, offset,
    if (is.null(pf)) NULL else pf == 0, center = s$center, scale = s$scale)
  if (is.null(pf)) return(max(abs(g)))
  keep <- pf > 0 & is.finite(pf)
  max(abs(g[keep]) / pf[keep])
}

# Dispatch the same solver and controls over an explicit or implicit design.
# Sparse wrappers receive raw CSC data plus the recorded coordinate transform.
.design_solver_call <- function(fun, control, A, s, ...,
                                entry_point = deparse(substitute(fun))) {
  extra <- list()
  if (methods::is(A, "sparseMatrix")) {
    entry_point <- paste0("sparse_", entry_point)
    fun <- get(entry_point, envir = asNamespace("sparsenal"))
    extra <- list(center = s$center, scale = s$scale)
    if (!is.null(s$row_scale)) extra$row_scale <- s$row_scale
  }
  do.call(.solver_call, c(list(fun = fun, control = control, A), list(...),
                         extra, list(entry_point = entry_point)))
}

.sparse_sgl_lambda_max <- function(X, y, standardize, gid, w, alpha,
                                  spec = NULL, weights = NULL, offset = NULL,
                                  colmap = NULL, lambda = NULL) {
  if (!is.null(lambda)) return(0) # an explicit grid does not need a head fit
  s <- .sparse_standardize_inputs(X, y, standardize, weights)
  free <- .sgl_free_columns(ncol(X), gid, w, alpha, colmap)
  g <- if (is.null(spec)) {
    # Only the unpenalized columns need to be centered explicitly.
    if (is.null(free)) {
      yw <- if (is.null(weights)) s$yc else weights * s$yc
    } else {
      root <- sqrt(weights %||% 1)
      Z <- .sparse_standardized_columns(X, s, free)
      yw <- root * qr.resid(qr(root * Z), root * s$yc)
    }
    (as.numeric(crossprod(X, yw)) - s$center * sum(yw)) / (s$scale * nrow(X))
  } else {
    .glm_head_gradient(X, y, spec, weights, offset, free, center = s$center, scale = s$scale)
  }
  if (!is.null(colmap)) g <- g[colmap + 1L]
  .lambda_max_sgl_from_grad(g, gid, w, alpha)
}
