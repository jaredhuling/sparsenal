# The Huber drivers keep the unnormalized user weights and the analysis
# operator. Only zero weight groups can supply free columns with D = I.
.robust_free_map <- function(x, D, spec, intercept, weights) {
  dw <- if (!is.null(spec$id) && any(spec$group.weights == 0))
    as.numeric(spec$group.weights[spec$id])
  .free_design(x, "genlasso", D, 0, dw, NULL, NULL, NULL, 0, intercept, weights, NULL)
}

.robust_recover <- function(f, m, x, y, spec, penalty, lambda, delta, weights,
                            intercept, gamma, tau, tol) {
  if (is.null(m) || inherits(f, "error") || is.null(f$beta)) return(f)
  rec <- .free_back(m, matrix(f$beta, ncol = 1L), as.numeric(f$intercept))
  beta <- f$beta <- as.numeric(rec$beta)
  a <- rec$a0
  if (!all(is.finite(c(beta, a)))) {
    f$status <- "numerical_failure"
    f$audit$valid <- FALSE
    return(f)
  }
  pred <- as.numeric(.free_predict(x, rec$beta, a))
  pos <- m$ok
  if (intercept) {
    for (i in seq_len(6L)) {
      r <- y - pred
      denom <- sum(weights[abs(r) < delta])
      if (!(denom > 0)) break
      b <- a + sum(weights * pmin(delta, pmax(-delta, r))) / denom
      if (!is.finite(b) || b == a) break
      a <- b
      pred <- as.numeric(.free_predict(x, rec$beta, a))
    }
  }
  r <- y - pred
  f$free_recovery <- TRUE
  f$intercept <- a
  f$beta_full <- c(if (intercept) a, beta)
  f$fitted <- pred; f$residual <- r
  f$outlier <- .robust_soft_threshold(r, delta)
  spec <- .robust_mcp_spec(spec)
  D <- spec$D; id <- spec$id
  v <- as.numeric(.free_contrasts(D, beta))
  gw <- as.numeric(spec$group.weights)
  t <- .robust_group_norms(v, id, length(gw))
  rad <- lambda * gw
  value <- sum(rad * t)
  mc <- penalty %in% names(.robust_mcp_base)
  tw <- penalty %in% names(.robust_twin_base)
  if (mc) {
    curvature <- .robust_mcp_curvature(x, weights, intercept, spec, penalty == "mcp",
                                      penalty %in% c("genmcp", "groupfusedmcp"))
    rad <- lambda * .robust_mcp_slope(t, lambda, gw, curvature, gamma)
    value <- sum(.robust_mcp_value(t, lambda, gw, curvature, gamma))
  } else if (tw) {
    variant <- .robust_twin_variant(penalty)
    tt <- .robust_twin_tau(x, weights, intercept, spec, penalty %in% c("twin.a", "twin.b"), tau)
    sh <- .robust_twin_shape(t, tt, variant)
    rad <- lambda * (tt / 2) * gw * sh$d1
    value <- lambda * sum((tt / 2) * gw * sh$rho)
  }
  loss <- sum(weights * .robust_huber_loss(r, delta))
  obj <- loss + value
  # The convex subproblem at the last stage can have a different
  # objective. Keep its audit and recheck the touching model here.
  prior <- f$audit
  if (mc || tw) {
    f$nonconvex$objective <- obj
    f$nonconvex$stage_audit <- prior
  }
  w <- weights[pos]; rp <- r[pos]
  U <- -w * pmax(-delta, pmin(delta, rp))
  model <- list(score = matrix(U, ncol = 1L), radius = rad,
    step = function(j, H, error) {
      # A clipped row is on a face of the dual box. The interior rows
      # alone often span the constraints. Keep the clipped rows fixed.
      inside <- abs(rp) < delta
      if (sum(inside) < ncol(H)) return(NULL)
      q <- qr(H[inside, , drop = FALSE], LAPACK = TRUE)
      d <- abs(diag(q$qr))
      if (min(d) <= 1e-10 * max(d)) return(NULL)
      change <- numeric(length(w))
      change[inside] <- qr.qy(q, c(backsolve(qr.R(q), error[q$pivot], transpose = TRUE),
                                     numeric(sum(inside) - ncol(H))))
      s <- U + change
      if (any(!is.finite(s)) || any(abs(s) > w * delta)) return(NULL)
      list(delta = change, fy = sum(change^2 / w) / 2)
    })
  tmp <- list(beta = rec$beta, lambda = lambda, D = D, d.groups = id - 1L,
    group.weights = gw, fit_spec = list(family = list(family = "huber"),
    penalty = "huber", resolved = list(offset = numeric(length(y)), observation_weights = weights)))
  check <- .free_check(m, tmp, x, y, matrix(pred, ncol = 1L), list(objective = obj), model)
  good <- !is.null(check) && is.finite(check$gap) && is.finite(check$kkt)
  ok <- FALSE
  if (good) {
    z <- check$z
    station <- if (mc) .robust_mcp_stationarity(v, z, lambda, spec, curvature, gamma) else
      if (tw) .robust_twin_stationarity(v, z, lambda, spec, tt, variant) else check$complementarity
    if (mc || tw) f$nonconvex$stationarity <- station
    kkt <- max(station, check$kkt)
    gap <- check$gap * obj
    aug <- sum(weights * (0.5 * (r - f$outlier)^2 + delta * abs(f$outlier))) + value
    ok <- isTRUE(identical(f$status, "validated_numerically") && isTRUE(prior$valid) &&
                 is.finite(kkt) && kkt <= tol && check$gap <= tol &&
                 check$equality <= tol && abs(aug - obj) / (1 + abs(obj)) <= tol)
    f$audit <- utils::modifyList(prior %||% list(), list(
      valid = ok, kkt = kkt, objective = obj, augmented_objective = aug,
      augmentation_identity_gap = aug - obj, outlier_soft_threshold_residual = 0,
      stationarity = check$raw_stationarity, stationarity_scaled = check$scaled,
      face = station, box = check$ball, ball = check$ball,
      complementarity = check$slack, numerical_dual_gap = gap,
      relative_dual_gap = gap / (1 + abs(obj)), dual_value = obj - gap,
      dual_equality_residual = check$equality, dual_box_residual = 0, dual_scale = 1,
      projection_converged = TRUE, projection_iterations = 1L,
      projection_residual = check$equality, projection_reason = "free_direction_qr",
      penalty_dual = z, numerical_penalty_dual = z, numerical_dual_score = -check$dual,
      score = weights * pmax(-delta, pmin(delta, r)),
      penalty_dual_source = "stationarity in the original penalty coordinates",
      audit_storage_contract = "dense QR on a bounded design"))
  } else {
    f$audit <- list(valid = FALSE, objective = obj, kkt = Inf, relative_dual_gap = Inf,
                    projection_converged = FALSE, projection_reason = "free_direction_unresolved")
  }
  if (!ok) f$status <- "numerical_failure"
  f
}

.robust_predict_values <- function(f, x) {
  if (isTRUE(f$free_recovery))
    as.numeric(.free_predict(x, matrix(f$beta, ncol = 1L), f$intercept)) else
    as.numeric(f$intercept + x %*% f$beta)
}
