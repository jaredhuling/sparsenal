# Units of a Gaussian response. The solvers compare residuals with 1 + (norms of
# the data and the solution), so a response with a standard deviation far below
# one is fitted less accurately than the same response in larger units.
# With y replaced by c y, the solution at (c lambda, c tau) is c beta for the
# penalties below. (The TWIN penalties are lambda times a function of beta / tau,
# so their lambda scales by c^2.) Multiplication by a power of two is exact, so
# converting to other units and back does not round.

# Returns the power of two by which to multiply y, or 1. The spike-and-slab
# lasso is left alone, because its slab rate lambda1 is stated in the units of y.
.response_unit <- function(y, offset, penalty) {
  penalty <- penalty[1L]
  if (!is.numeric(y) || !length(y) || !is.null(dim(y)) && NCOL(y) != 1L ||
      !is.character(penalty) || identical(penalty, "ssl")) return(1)
  r <- as.numeric(y)
  if (is.numeric(offset) && length(offset) %in% c(1L, length(r))) r <- r - offset
  if (!all(is.finite(r))) return(1)
  # The penalties on the raw scale have no intercept.
  raw <- grepl("^(gen|groupfused)", penalty)
  m <- max(abs(r))
  if (!(m > 0)) return(1)
  s <- m * sqrt(mean(((r - if (raw) 0 else mean(r)) / m)^2))
  # At the level of rounding in y - mean(y) there is nothing to resolve.
  if (!(s > 64 * .Machine$double.eps * m) || s >= 2^-5 || s < 2^-500) return(1)
  2^-floor(log2(s))
}

.twin_penalty <- function(penalty) grepl("twin", penalty[1L], fixed = TRUE)

.scale_response_args <- function(args, unit) {
  # [[ ]] throughout: args$lambda would match lambda_min_ratio.
  twin <- !is.null(args[["penalty"]]) && .twin_penalty(args[["penalty"]])
  args[["y"]] <- args[["y"]] * unit
  for (nm in c("offset", if (twin) "tau")) if (!is.null(args[[nm]])) args[[nm]] <- args[[nm]] * unit
  if (!is.null(args[["lambda"]])) args[["lambda"]] <- args[["lambda"]] * if (twin) unit^2 else unit
  if (!is.null(args[["warm_beta"]])) {
    icpt <- attr(args[["warm_beta"]], "a0")
    args[["warm_beta"]] <- args[["warm_beta"]] * unit
    if (!is.null(icpt)) attr(args[["warm_beta"]], "a0") <- icpt * unit
  }
  args
}

.unscale_response_fit <- function(fit, unit) {
  twin <- .twin_penalty(fit[["penalty"]])
  linear <- c("beta", "a0", "dual", "z", "dual_z2", if (twin) "tau")
  quadratic <- c("deviance", "nulldev", "objective", "loss", "penalty_value", "penalty_objective",
                 "joint_objective", "conditional_objective")
  lam <- if (twin) unit^2 else unit
  change <- function(x, names, by) {
    for (nm in intersect(names, names(x))) if (is.numeric(x[[nm]]) || methods::is(x[[nm]], "Matrix"))
      x[[nm]] <- x[[nm]] / by
    x
  }
  fit <- change(change(change(fit, linear, unit), quadratic, unit^2), "lambda", lam)
  if (is.matrix(fit[["gamma"]])) fit[["gamma"]] <- fit[["gamma"]] / unit      # latent group coefficients
  if (is.matrix(fit[["latent"]])) fit[["latent"]] <- fit[["latent"]] / unit
  d <- fit[["diagnostics"]]
  if (!is.null(d)) fit[["diagnostics"]] <- change(change(d, c(setdiff(quadratic, "penalty_value"), "penalty"), unit^2), "lambda", lam)
  sp <- fit[["fit_spec"]]
  sp <- change(change(sp, c("offset", if (twin) "tau"), unit), "lambda", lam)
  sp$resolved <- change(sp$resolved, "offset", unit)
  if (twin) sp$resolved$penalty_parameters <- change(sp$resolved$penalty_parameters, "tau", unit)
  sp$response_unit <- 1 / unit
  fit[["fit_spec"]] <- sp
  fit
}
