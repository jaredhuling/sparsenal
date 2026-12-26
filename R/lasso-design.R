# Gaussian lasso on a dense design read in place (src/gaussian_paths.cpp).
# Returns the quantities of lasso_design_path_cpp and, as `s`, the elements of
# .gaussian_standardize() that the fit uses, or NULL when a standardized copy
# is needed: x is not a double matrix, a column mean is large relative to its
# standard deviation, or SSNAL_LASSO_DESIGN=0. x may be the training rows of a
# cross-validation fold (R/cv-heldout.R), which are not copied.
.lasso_design <- function(x, y, rw = NULL, standardize = TRUE) {
  if (identical(Sys.getenv("SSNAL_LASSO_DESIGN"), "0") || !.native_standardize_ok(x, rw)) return(NULL)
  fold <- inherits(x, "sparsenal_fold_rows")
  X <- if (fold) x$x else x
  rows <- if (fold) as.integer(x$rows)
  y <- as.numeric(y)
  key <- list(y, rw, standardize)
  st <- .cvt$current                       # a fold on threads reuses it in its later rounds
  if (!is.null(st) && identical(st$fold_design$key, key)) return(st$fold_design$value)
  d <- .lasso_design_cpp(X, y, rw, standardize, rows)
  out <- NULL
  if (d$ok) {
    cn <- colnames(X)
    if (is.null(rw) && !is.null(cn)) { names(d$center) <- cn; if (standardize) names(d$scale) <- cn }
    s <- list(yc = y - d$ybar, center = d$center, scale = d$scale, ybar = d$ybar)
    if (!is.null(rw)) { s$row_sqrt <- sqrt(rw); s$yc <- s$row_sqrt * s$yc }
    out <- list(x = X, b = d$b, atb = d$atb, center = d$center, scale = d$scale, row = d$row, used = d$used, s = s)
    shared <- .cvt$cross
    if (fold && !is.null(shared) && identical(shared$x, X)) out$cross <- shared$cross
  }
  if (!is.null(st)) st$fold_design <- list(key = key, value = out)
  out
}

# Path of the MCP (variant < 0) or a TWIN penalty on this design, certified, or
# NULL when a point is not. SSNAL_COORDINATE_DESIGN=0 returns NULL, as do the
# switches that turn coordinate descent off (SSNAL_MCP_CD=0, SSNAL_TWIN_CD=0).
.coordinate_design_path <- function(design, lambda, gamma = 0, variant = -1L, tau = 0, tol, fdev, devmax, nulldev,
                                    standardize, pf = NULL, control = list(), dfmax = -1L, pmax = -1L) {
  off <- c("SSNAL_COORDINATE_DESIGN", if (variant < 0) "SSNAL_MCP_CD" else "SSNAL_TWIN_CD")
  if (is.null(design) || any(Sys.getenv(off) == "0")) return(NULL)
  path <- .solver_call(coordinate_design_path_cpp, control, x = design$x, b = design$b, atb = design$atb,
                       center = design$center, scale = design$scale, row = design$row, used = design$used,
                       lambda = lambda, gamma = gamma, variant = as.integer(variant), tau = tau, tol = tol, fdev = fdev,
                       devmax = devmax, nulldev = nulldev, standardized = standardize, pf = pf,
                       dfmax = dfmax, pmax = pmax)
  if (all(path$kkt <= tol & path$local_gap <= tol)) path
}

# Scores A'r of the standardized design, r the response projected off the
# unpenalized columns.
.lasso_design_scores <- function(design, pf = NULL) {
  open <- pf == 0
  if (!any(open)) return(design$atb)
  root <- sqrt(design$used)
  row <- if (is.null(design$row)) rep(1, nrow(design$x)) else design$row
  Z <- sweep(design$x[, open, drop = FALSE], 2, design$center[open]) * row
  r <- qr.resid(qr(sweep(Z, 2, design$scale[open] * root, "/")), design$b) * row
  (as.numeric(crossprod(design$x, r)) - design$center * sum(r)) / (design$scale * root)
}

# Largest useful lambda, as lambda_max() for the standardized design.
.lasso_design_lambda_max <- function(design, pf = NULL) {
  g <- abs(.lasso_design_scores(design, pf))
  if (is.null(pf)) return(max(g))
  keep <- pf > 0 & is.finite(pf)
  max(g[keep] / pf[keep])
}

# Cross-products of all rows for the folds of cv.sparsenal(). A fold subtracts
# its held-out rows, at a cost of n_k p^2 instead of (n - n_k) u^2 for a path
# that selects u predictors. Formed when the full-data path selects at least
# half of the predictors; NULL otherwise.
.lasso_cv_cross <- function(full, x, weights, penalty) {
  if (!identical(penalty, "lasso") || !.is_gaussian_identity(full$fit_spec$family) ||
      !is.matrix(x) || !is.double(x) || ncol(x) > 3000L || 2 * nrow(x) < ncol(x) ||
      !.native_standardize_ok(x, weights) ||
      any(Sys.getenv(c("SSNAL_LASSO_DESIGN", "SSNAL_LASSO_CV_GRAM")) == "0")) return(NULL)
  if (2 * sum(rowSums(as.matrix(full$beta) != 0) > 0) < ncol(x)) return(NULL)
  list(x = x, cross = .lasso_cross_cpp(x, weights))
}
