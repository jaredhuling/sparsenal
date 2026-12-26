# The ridge part of the lasso and the MCP (elastic net). With c_j the penalty
# factors and b_j the coefficients of the standardized predictors, the penalty is
#   sum_j {P(b_j; lambda (1 - ridge) c_j) + lambda ridge c_j b_j^2 / (2 u)},
# P(b; l) = l |b| for the lasso and the MCP otherwise, and u the standard
# deviation (divisor n) of a Gaussian response minus its offset, 1 for the
# other likelihoods. With this u the solution for c y at c lambda is c times
# that for y at lambda. The solvers are in inst/include/ridge_path.h.

# The error for models without a ridge part. `code` is the family code.
.check_ridge <- function(ridge, penalty, code, engine = "cpp", design = "dense", control = list()) {
  if (!is.numeric(ridge) || length(ridge) != 1L || !is.finite(ridge) || ridge < 0 || ridge > 1)
    stop("ridge must be a single number in [0, 1), the share of the penalty in its squared part", call. = FALSE)
  if (ridge == 0) return(invisible())
  if (ridge == 1)
    stop(paste("ridge = 1 is ridge regression, which selects no predictors and has no largest useful lambda.",
               "Use a value below 1, such as ridge = 0.99."), call. = FALSE)
  if (!penalty %in% c("lasso", "mcp"))
    stop(sprintf("ridge is available for penalty = 'lasso' and 'mcp' on single coefficients; got penalty = '%s'.", penalty),
         call. = FALSE)
  if (!code %in% c(0L, 3L, 7L, 10L))
    stop(paste("ridge is available for the Gaussian likelihood with identity link, the binomial with logit link, and the",
               "Poisson and Gamma with log link."), call. = FALSE)
  if (identical(design, "identity")) stop("ridge requires a design matrix x.", call. = FALSE)
  if (!identical(engine, "cpp")) stop("ridge requires engine = 'cpp'.", call. = FALSE)
  if (length(control))
    stop(sprintf("Solver control(s) %s do not apply to this model route.", paste(names(control), collapse = ", ")),
         call. = FALSE)
}

# Standard deviation u of the response, from the centered response `yc` of the
# standardization, which is multiplied by the square roots of the weights.
.ridge_unit <- function(yc) {
  u <- sqrt(sum(yc^2) / length(yc))
  if (is.finite(u) && u > 0) u else 1
}

# Gaussian path. `design`: from .lasso_design(), or NULL; A, b, s: the
# standardized (dense) or original (sparse) design, the scaled response and the
# centers and scales. gamma = 0 is the lasso. rule: dfmax, pmax, fdev, devmax
# and the null deviance.
.ridge_gaussian_path <- function(design, A, b, s, n, lambda, ridge, gamma, pf, tol, rule, standardize, start = NULL) {
  unit <- .ridge_unit(s$yc)
  if (is.null(design) && methods::is(A, "sparseMatrix")) {
    # A column whose mean is large relative to its spread loses accuracy when
    # the mean is subtracted from products with the stored entries.
    spread <- sqrt(pmax(as.numeric(Matrix::colMeans(A^2)) - as.numeric(Matrix::colMeans(A))^2, 0))
    if (any(spread <= 1e-4 * abs(s$center) & s$center != 0)) {
      A <- .sweep_cols(.sweep_cols(as.matrix(A), s$center, "-"), s$scale * sqrt(n), "/")
      if (!is.null(s$row_sqrt)) A <- A * s$row_sqrt
    } else {
      rb <- .sparse_row_response(s, b)
      design <- list(x = methods::as(A, "CsparseMatrix"), b = b, center = as.double(s$center), scale = as.double(s$scale),
                     atb = (as.numeric(Matrix::crossprod(A, rb)) - s$center * sum(rb)) / (s$scale * sqrt(n)),
                     row = s$row_sqrt, used = n)
    }
  }
  if (is.null(design))
    design <- list(x = A, b = as.double(b), atb = as.numeric(crossprod(A, b)), center = rep(0, ncol(A)),
                   scale = rep(1 / sqrt(n), ncol(A)), row = NULL, used = n)
  .solver_call(ridge_gaussian_path_cpp, list(), x = design$x, b = design$b, atb = design$atb,
               center = as.double(design$center), scale = as.double(design$scale), row = design$row, used = design$used,
               lambda = lambda * (1 - ridge), tilt = ridge / ((1 - ridge) * unit), gamma = gamma, tol = tol,
               stop = as.double(rule), standardized = standardize, pf = pf, x_init = start)
}

# Path for the logistic, Poisson and Gamma likelihoods.
.ridge_glm_path <- function(A, s, y, spec, weights, offset, lambda, ridge, gamma, pf, tol, rule, start = NULL) {
  sparse <- methods::is(A, "sparseMatrix")
  if (is.null(start)) start <- if (!is.null(pf) && any(pf == 0))
    .glm_head_start(A, y, spec, weights, offset, pf == 0, if (sparse) s$center, if (sparse) s$scale) else
    list(a0 = .glm_null_intercept(y, spec, weights, offset))
  .solver_call(ridge_glm_path_cpp, list(), x = if (sparse) methods::as(A, "CsparseMatrix") else A,
               center = if (sparse) as.double(s$center), scale = if (sparse) as.double(s$scale), y = as.double(y),
               weights = as.double(weights), offset = as.double(offset), code = spec$code,
               lambda = lambda * (1 - ridge), tilt = ridge / (1 - ridge), gamma = gamma, tol = tol,
               stop = as.double(rule), a0_init = as.double(start$a0), pf = pf,
               x_init = if (length(start$x)) as.double(start$x) else if (length(start$beta)) as.double(start$beta))
}

.ridge_label <- function(fit) if (is.null(fit$fit_spec$ridge)) "" else sprintf(", ridge = %s", format(fit$fit_spec$ridge))
