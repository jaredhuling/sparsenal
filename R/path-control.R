# Null-model deviance (intercept-only) for the %Dev / fraction-deviance metric.
# Gaussian: RSS of the mean model. GLM: deviance at the null intercept.
.compute_nulldev <- function(y, family, weights = NULL, offset = NULL) {
  y <- as.numeric(y)
  n <- length(y)
  w <- if (is.null(weights)) rep(1, n) else as.numeric(weights)
  off <- if (is.null(offset)) rep(0, n) else as.numeric(offset)
  fam_nm <- .family_name(family)
  if (.is_gaussian_identity(family) || is.na(fam_nm)) {
    ybar <- sum(w * y) / sum(w)
    return(sum(w * (y - ybar)^2))
  }
  spec <- glm_family_spec(family)
  a0 <- .glm_null_intercept(y, spec, w, off)
  mu0 <- spec$family$linkinv(a0 + off)
  sum(spec$family$dev.resids(y, mu0, w))
}

# R-side replica of the C++ PathStop::should_stop stepping logic (see
# inst/include/path_stop.h), applied POST HOC to a path an engine already
# solved in full. Needed because Adaptive Sieving (ssnal_sieve_path_cpp) does
# not thread PathStop itself -- wiring truncation into ITS C++ loop is
# out of scope for the present design (which instruments only the oracle
# ssnal_solve_path_cpp loops) -- yet AS is documented/tested to reproduce the
# oracle path exactly, so once the oracle path truncates by default, AS must
# reach the identical stopping decision or the two diverge. AS already
# returns beta/deviance for the FULL untruncated path, so this costs no extra
# solving: it just re-derives where an in-engine PathStop would have stopped,
# line for line matching path_stop.h's semantics (same short-circuit order,
# same dr_prev update rule, same mnlam floor). Returns the 1-indexed nfit
# (columns to keep), or NULL if no rule ever fires.
#
# `mnlam` mirrors PathStop::mnlam (default 5, matching glmnet.control()$mnlam):
# no rule -- dfmax/pmax included -- may fire until at least `mnlam` lambdas
# have been solved. This MUST stay decision-for-decision identical to the C++
# struct or the AS path (which relies on this replica) would diverge from the
# oracle path it is supposed to reproduce exactly.
.path_stop_nfit <- function(beta_std, deviance, dfmax, pmax, fdev, devmax, nulldev,
                            mnlam = 5L, trusted = NULL, fdev_hold = NULL) {
  nl <- ncol(beta_std)
  if (is.null(nl) || nl == 0L) return(NULL)
  counts <- colSums(beta_std != 0)
  # The number of predictors ever selected is counted only where it can
  # exceed pmax.
  count_ever <- pmax >= 0 && min(nrow(beta_std), sum(counts)) > pmax
  seen <- rep(FALSE, nrow(beta_std))
  ever_active <- 0
  dr_prev <- 0
  for (j in seq_len(nl)) {
    df <- counts[j]
    if (count_ever) {
      seen <- seen | beta_std[, j] != 0
      ever_active <- sum(seen)
    }
    # An uncertified point neither fires a deviance rule nor becomes the fdev
    # baseline (PathStop::should_stop, path_stop.h).
    have_dr <- nulldev > 0 && (is.null(trusted) || isTRUE(trusted[j]))
    dr <- if (have_dr) 1 - deviance[j] / nulldev else 0
    if (j < mnlam) {
      if (have_dr) dr_prev <- dr
      next
    }
    if (dfmax >= 0 && df > dfmax) return(j)
    if (pmax  >= 0 && ever_active > pmax) return(j)
    if (have_dr) {
      if (devmax < 1 && dr > devmax) return(j)
      # fdev_hold: the generalized lasso while its path is in the first face
      # (PathStop::first_face, path_stop.h; .genlasso_first_face below).
      hold <- !is.null(fdev_hold) && isTRUE(fdev_hold[j])
      if (fdev > 0 && !hold && dr > 0 && (dr - dr_prev) < fdev * dr) { dr_prev <- dr; return(j) }
      dr_prev <- dr
    }
  }
  NULL
}

# Path stop read on the points a fit returns. The engines apply
# PathStop to their own iterates, before the polish and the gap (or local-gap)
# refinement replace them; an iterate that stalls while passing its KKT test
# shows almost no deviance gain, so fdev could end a path whose returned points
# still gain far more than the threshold. Here the deviance rules (fdev,
# devmax) are evaluated on the returned points (trusted: .path_trusted), while
# dfmax and pmax read `beta_engine`: the engine's iterates, except on the
# Gaussian lasso, whose C++ polish replaces the iterates before R sees them,
# so there they read the polished points (a dfmax stop whose polished point
# no longer exceeds dfmax then costs a second pass that ends at the same
# point).
# Returns k, the number of points to keep, and refit = TRUE when the engine
# stopped early on a deviance rule that the returned points do not confirm;
# the caller then re-solves the path with the deviance rules off and calls
# this again, which keeps the path up to the first point where the rules
# fire on returned points. The kept path is then the prefix of the path
# solved without the deviance rules: bit for bit, except (1) the tall Gaussian
# lasso, whose speculative Gram attempt can end in another solver when the
# path is truncated (ssnal_engine.h; agreement to solver precision), and (2)
# the generalized lasso's second pass, whose new points get a fresh BVLS work
# budget in .genlasso_gap_certify (they can only be refined further).
.refined_path_stop <- function(nl, beta_engine, beta, dev, trusted, dfmax, pmax, fdev, devmax,
                               nulldev, fdev_hold = NULL, mnlam = 5L) {
  k <- ncol(as.matrix(beta))
  # As in C++ (PathStop: nulldev > 0 is false for NaN), a non-finite null
  # deviance turns the deviance rules off, and a point with a non-finite
  # deviance neither fires them nor becomes the baseline.
  if (!is.finite(nulldev) || nulldev <= 0) nulldev <- 0
  if (any(!is.finite(dev))) {
    trusted <- (if (is.null(trusted)) rep(TRUE, k) else trusted) & is.finite(dev)
    dev[!is.finite(dev)] <- 0
  }
  k_df <- .path_stop_nfit(as.matrix(beta_engine), numeric(k), dfmax, pmax, 0, 2, 0, mnlam)
  k_dev <- .path_stop_nfit(matrix(0, 1L, k), dev, -1, -1, fdev, devmax, nulldev, mnlam,
                           trusted = trusted, fdev_hold = fdev_hold)
  ks <- c(k_df, k_dev)
  if (length(ks)) list(k = min(c(ks, k)), refit = FALSE) else list(k = k, refit = k < nl)
}

# Trusted points for the stop rules where the engine passes PathStop a
# `trusted` flag (the generalized and nonconvex structured penalties): the
# residual test, as the engines read their own iterates, applied to the
# returned points. The lasso engines trust every point (trusted = NULL).
# The gap is not required: a point the refinement could not certify keeps
# the engine's trust, and a saturated GLM point (devmax) whose local gap is
# undefined still ends the path, as it did before the refinement existed.
.path_trusted <- function(kkt, tol) is.finite(kkt) & kkt <= tol

# Stopping rules read on the returned path of a penalty whose solver has no
# path stop (the sparse group and group lasso, the group fused
# lasso, the generalized lasso with a non-Gaussian family, MCP, SSL and TWIN).
# The path is solved and certified in full, so the kept points are those of
# the full path. dfmax and pmax count the nonzero coefficients of the returned
# points (not for SSL). `fit` is the result built from the full path: its deviance
# is that of the returned coefficients with the observation weights and
# offset of the fit, and the null deviance is computed on the same terms over
# the observations with positive weight. Trust is the residual test, as for
# the solvers that pass PathStop a trusted flag (.path_trusted). For the SSL
# ladder (rule$ladder) a step is one rung of the lambda0 ladder, along which
# the fit becomes sparser and the deviance ratio falls; fdev then ends the
# ladder at the first rung whose deviance ratio differs from the previous
# rung's by less than fdev times its own (the ladder has settled), and devmax
# does not apply. rule$fdev_hold (the generalized lasso) holds fdev while
# the path is in its first faces. Returns the number of points to keep.
.returned_path_stop <- function(fit, rule, y, mnlam = 5L) {
  nl <- length(fit$lambda)
  fdev <- rule$fdev %||% 0; devmax <- rule$devmax %||% 2
  dfmax <- rule$dfmax %||% -1L; pmax <- rule$pmax %||% -1L
  size <- (dfmax >= 0 && dfmax < NROW(fit$beta)) || (pmax >= 0 && pmax < NROW(fit$beta))
  if (!nl || (fdev <= 0 && devmax >= 1 && !size)) return(nl)
  spec <- fit$fit_spec
  w <- spec$resolved$observation_weights; off <- spec$resolved$offset
  keep <- w > 0
  yy <- if (.is_gaussian_identity(spec$family)) y - off else y
  nulldev <- .compute_nulldev(yy[keep], spec$family, w[keep], off[keep])
  dev <- fit$deviance
  trusted <- .path_trusted(fit$kkt, spec$tol)
  if (!isTRUE(rule$ladder))
    return(.refined_path_stop(nl, if (size) as.matrix(fit$beta) else matrix(0, 1L, nl), matrix(0, 1L, nl),
                              dev, trusted, if (size) dfmax else -1L, if (size) pmax else -1L,
                              fdev, devmax, nulldev, fdev_hold = rule$fdev_hold,
                              mnlam = mnlam)$k)
  if (!is.finite(nulldev) || nulldev <= 0 || fdev <= 0) return(nl)
  dr_prev <- 0
  for (j in seq_len(nl)) {
    if (!isTRUE(trusted[j]) || !is.finite(dev[j])) next
    dr <- 1 - dev[j] / nulldev
    if (j >= mnlam && dr > 0 && abs(dr - dr_prev) < fdev * dr) return(j)
    dr_prev <- dr
  }
  nl
}

# Cut the per-point entries of a fit's fields (or of a solver's result) to
# the first k of nl points. Only named per-point entries are cut: other
# entries (D, groups, penalty.factor, a Gram matrix) can have nl rows or
# columns by coincidence.
.trim_point_fields <- function(x, k, nl) {
  if (is.null(x)) return(x)
  keep <- seq_len(k)
  for (nm in intersect(names(x), c("beta", "gamma", "latent", "dual", "z", "dual_z2"))) {
    v <- x[[nm]]
    if (!is.null(dim(v)) && length(dim(v)) == 2L && ncol(v) == nl)
      x[[nm]] <- v[, keep, drop = FALSE]
  }
  vec <- c("lambda", "lambda0", "a0", "df", "npasses", "iter", "kkt", "gap", "local_gap",
           "polished", "refined", "deviance", "dev", "theta", "converged", "cd_fallback",
           "kkt_stationarity", "kkt_complementarity", "kkt_feasibility",
           "solver_converged", "solver_termination_reason", "objective",
           "zeroed", "zero_rejected")
  for (nm in intersect(names(x), vec)) {
    v <- x[[nm]]
    if (is.null(dim(v)) && length(v) == nl) x[[nm]] <- v[keep]
  }
  if (is.data.frame(x$diagnostics) && nrow(x$diagnostics) == nl)
    x$diagnostics <- x$diagnostics[keep, , drop = FALSE]
  x
}


# Trim a path result to the lambdas the engine actually solved. Truncation
# removes work rather than altering arithmetic, so retained columns are
# bit-identical to an untruncated fit.
#
# Field set is a superset across callers: the Gaussian branches return
# beta/deviance/kkt/npasses; the GLM branches return
# beta/a0/dev/npasses/kkt/converged (GLM's per-lambda intercept `a0` has no
# Gaussian analogue). Each field is trimmed
# only if present, so this stays a no-op on fields a given caller doesn't
# return rather than silently leaving one untrimmed (a length mismatch
# against the already-trimmed beta downstream).
.trim_path <- function(res, lambda, nfit) {
  if (is.null(nfit) || nfit <= 0L || nfit >= length(lambda))
    return(list(res = res, lambda = lambda))
  keep <- seq_len(nfit)
  res$beta     <- res$beta[, keep, drop = FALSE]
  if (!is.null(res$deviance)) res$deviance <- res$deviance[keep]
  if (!is.null(res$dev))      res$dev      <- res$dev[keep]
  if (!is.null(res$kkt))      res$kkt      <- res$kkt[keep]
  if (!is.null(res$converged)) res$converged <- res$converged[keep]
  if (!is.null(res$npasses))  res$npasses  <- res$npasses[keep]
  if (!is.null(res$a0))       res$a0       <- res$a0[keep]
  for (field in c("solver_route","solver_converged","solver_termination_reason",
                  "kkt_stationarity","kkt_complementarity","kkt_feasibility",
                  "gap","polished","gram_certificate"))
    if (!is.null(res[[field]])) res[[field]] <- res[[field]][keep]
  if (!is.null(res$loss_dual)) res$loss_dual <- res$loss_dual[,keep,drop=FALSE]
  if (!is.null(res$diagnostics)) res$diagnostics <- res$diagnostics[keep,,drop=FALSE]
  list(res = res, lambda = lambda[keep])
}

# A one-column warm_beta for a path of several lambdas is the start of the first
# lambda. Attribute "a0" is the intercept there. Returns both on the scale of
# the standardized design, or NULL.
.path_start <- function(warm_beta, nl, s, a0 = TRUE) {
  if (is.null(warm_beta) || nl < 2L || NCOL(warm_beta) != 1L) return(NULL)
  b <- as.numeric(warm_beta)
  icpt <- attr(warm_beta, "a0")
  list(beta = b * s$scale,
       a0 = if (a0 && !is.null(icpt)) icpt + sum(s$center * b))
}

.glm_path_resume_on <- function() !identical(Sys.getenv("SSNAL_GLM_PATH_RESUME"), "0")

# Whether the second pass of a GLM lasso sieve path can continue from the
# first pass: the first pass's engine output is kept, it solved a
# proper prefix of the same lambdas, no per-lambda warm start or start-state
# control is in use (either would make the continued state differ from the
# re-solved one), and the link has no closed domain (glm_has_convex_domain:
# there the gradient carried across lambdas is the last round's loss dual,
# which the continuation does not reconstruct).
.glm_path_resume_ok <- function(prev, lambda, wb, spec, control) {
  if (is.null(prev) || is.null(prev$path) || !.glm_path_resume_on()) return(FALSE)
  if (!is.null(wb) || any(c("sigma_init", "a0_init") %in% names(control))) return(FALSE)
  if (spec$code %in% c(6L, 8L, 9L) || is.null(prev$path$sigma_next)) return(FALSE)
  k0 <- length(prev$lambda)
  k0 >= 1L && k0 < length(lambda) && ncol(as.matrix(prev$path$beta)) == k0 &&
    identical(as.numeric(lambda[seq_len(k0)]), as.numeric(prev$lambda))
}

# Join the first pass's engine output (head, k0 points) and the continued
# engine output (tail) into the result a single pass over all lambdas returns.
# Per-point fields are concatenated in the order .trim_path cuts them; the
# solver attributes are the head's (the same controls apart from the start
# state the continuation passes).
.splice_path <- function(head, tail) {
  out <- tail
  k0 <- ncol(as.matrix(head$beta))
  out$beta <- cbind(as.matrix(head$beta), as.matrix(tail$beta))
  for (field in c("deviance", "dev", "kkt", "converged", "npasses", "a0", "solver_route",
                  "solver_converged", "solver_termination_reason", "kkt_stationarity",
                  "kkt_complementarity", "kkt_feasibility", "gap", "polished", "gram_certificate"))
    if (!is.null(head[[field]]) && !is.null(tail[[field]])) out[[field]] <- c(head[[field]], tail[[field]])
  if (!is.null(head$loss_dual) && !is.null(tail$loss_dual))
    out$loss_dual <- cbind(head$loss_dual, tail$loss_dual)
  if (!is.null(head$diagnostics) && !is.null(tail$diagnostics))
  {
    out$diagnostics <- rbind(head$diagnostics, tail$diagnostics)
    if (!is.null(out$diagnostics$point)) out$diagnostics$point <- seq_len(nrow(out$diagnostics))
    rownames(out$diagnostics) <- NULL
  }
  if (!is.null(tail$nfit)) out$nfit <- k0 + as.integer(tail$nfit)
  for (a in c("solver_controls", "entry_point", "solver_environment", "solver_control_usage", "solver_start"))
    attr(out, a) <- attr(head, a)
  out
}
