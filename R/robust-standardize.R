# standardize = TRUE in fit_robust() and cv_robust(): the fit is computed with
# columns that have standard deviation 1, and the coefficients are returned on
# the scale of x. A penalty on D always applies to the original scale, as in
# sparsenal(). With an intercept a dense x is centered as well, which changes
# the intercept only and improves the conditioning of the Newton systems; a
# sparse x is scaled without centering.

# list(x, center, scale), or NULL when x is used as supplied. Input that the
# fit rejects is passed on, so that its own error is shown.
.robust_standardization <- function(args, standardize) {
  standardize <- standardize %||% getOption("sparsenal.robust_standardize", TRUE)
  if (!is.logical(standardize) || length(standardize) != 1L || is.na(standardize))
    stop("standardize must be TRUE or FALSE", call. = FALSE)
  penalty <- args[["penalty"]][1L] %||% "lasso"
  if (!standardize || !penalty %in% c("lasso", "mcp", "twin.a", "twin.b", "group", "groupmcp", "grouptwin.a", "grouptwin.b"))
    return(NULL)
  input <- tryCatch(.robust_validate_x_y(args[["x"]], args[["y"]], keep_dense = TRUE), error = function(e) NULL)
  if (is.null(input)) return(NULL)
  x <- input$x; n <- nrow(x)
  w <- args[["weights"]]
  if (!is.null(w) && (!is.numeric(w) || length(w) != n || anyNA(w) || any(!is.finite(w)) || any(w < 0) || !any(w > 0))) return(NULL)
  w <- if (is.null(w)) rep(1 / n, n) else as.numeric(w) / sum(w)
  intercept <- !identical(args[["intercept"]], FALSE)
  dense <- is.matrix(x)
  center <- if (intercept) as.numeric(Matrix::crossprod(x, w)) else numeric(ncol(x))
  scale <- if (dense) {
    v <- numeric(ncol(x))
    for (j in seq_along(v)) v[j] <- sum(w * (x[, j] - center[j])^2)
    sqrt(v)
  } else sqrt(pmax(0, as.numeric(Matrix::crossprod(x^2, w)) - center^2))
  # a constant column has a standard deviation at rounding level
  scale[!(scale > 1e-10 * (abs(center) + sqrt(as.numeric(Matrix::crossprod(x^2, w)))))] <- 1
  if (!dense) center[] <- 0
  # Rounding two nearly equal free columns separately can change
  # their difference. These columns carry no penalty. Keep their raw
  # values until the change of basis, including for the calibration fit.
  gw <- args[["group.weights"]]
  if (startsWith(penalty, "group") && is.numeric(gw) && isTRUE(any(gw == 0))) {
    sp <- tryCatch(.robust_penalty_spec(x, "group", NULL, args[["groups"]], NULL, gw),
                   error = function(e) NULL)
    if (!is.null(sp)) {
      A <- which(sp$group.weights[sp$id] == 0)
      if (length(.free_screen(x, NULL, A, w, intercept, n, ncol(x), .Machine$double.eps^0.25))) {
        center[A] <- 0
        scale[A] <- 1
      }
    }
  }
  z <- if (dense) .sweep_cols(.sweep_cols(x, center, "-"), scale, "/") else x %*% Matrix::Diagonal(x = 1 / scale)
  dimnames(z) <- list(rownames(x), input$x_names)
  list(x = z, center = center, scale = scale)
}

# The fit with its coefficients on the scale of x. The audit, the penalty level
# and the Huber threshold refer to the standardized columns.
.robust_unstandardize <- function(fit, s) {
  one <- function(f) {
    if (!is.list(f)) return(f)
    if (!is.null(f$beta) && !is.matrix(f$beta) && length(f$beta) == length(s$scale)) {
      f$beta[] <- f$beta / s$scale
      if (!is.null(f$intercept)) f$intercept <- f$intercept - sum(s$center * f$beta)
      if (length(f$beta_full) == length(s$scale) + 1L) f$beta_full <- c(f$intercept, unname(f$beta))
      else if (length(f$beta_full) == length(s$scale)) f$beta_full <- unname(f$beta)
    }
    if (!is.null(f$scale_contract)) f$scale_contract <- contract(f$scale_contract)
    f
  }
  contract <- function(k) {
    b <- k$pilot_beta
    if (length(b) == length(s$scale) + 1L) {
      b[-1L] <- b[-1L] / s$scale; b[1L] <- b[1L] - sum(s$center * b[-1L]); k$pilot_beta <- b
    } else if (length(b) == length(s$scale)) k$pilot_beta <- b / s$scale
    k
  }
  if (inherits(fit, "sparsenal_robust_path")) {
    fit$beta <- fit$beta / s$scale
    fit$intercept <- fit$intercept - colSums(s$center * fit$beta)
    fit$fits <- lapply(fit$fits, one)
    if (!is.null(fit$scale_contract)) fit$scale_contract <- contract(fit$scale_contract)
  } else if (inherits(fit, "sparsenal_robust_cv")) {
    fit$fold_fits <- lapply(fit$fold_fits, function(z) lapply(z, one))
    fit$scale_contracts <- lapply(fit$scale_contracts, contract)
    if (!is.null(fit$final_fit)) fit$final_fit <- one(fit$final_fit)
    if (!is.null(fit$final_scale_contract)) fit$final_scale_contract <- contract(fit$final_scale_contract)
    for (runs in intersect(c("kappa_runs", "tau_runs"), names(fit)))
      fit[[runs]] <- lapply(fit[[runs]], .robust_unstandardize, s = s)
  } else fit <- one(fit)
  fit$standardize <- TRUE
  fit
}
