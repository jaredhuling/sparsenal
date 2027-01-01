# The Huber drivers keep the unnormalized user weights and the analysis
# operator. Only zero weight groups can supply free columns with D = I.
.robust_free_map <- function(x, D, spec, intercept, weights) {
  dw <- if (!is.null(spec$id) && any(spec$group.weights == 0))
    as.numeric(spec$group.weights[spec$id])
  m <- .free_design(x, "genlasso", D, 0, dw, NULL, NULL, NULL, 0,
                    intercept, weights, NULL, factor_design = FALSE)
  if (!is.null(m)) {
    m$scale <- .robust_column_scale(x, weights %||% rep(1, nrow(x)))
    # One cache per training design. Neither residuals nor scores are
    # shared across points or folds.
    if (ncol(m$design) >= 32L && nrow(m$design) >= ncol(m$design) &&
        !identical(Sys.getenv("SSNAL_HUBER_PROJECTION"), "0"))
      m$projection <- new.env(parent = emptyenv())
  }
  m
}

# Let I contain the residuals strictly inside the Huber threshold.
# Keeping the other scores fixed, solve H[I, ]' d = e for the correction
# of minimum Euclidean norm. The Gram calculation proposes the correction
# only. The score equation, box constraints and gap are checked on the
# original rows. Fall back to pivoted QR if the calculation is unstable.
.robust_free_step <- function(H, inside, error, cache) {
  p <- ncol(H)
  if (is.null(cache) || p < 32L || sum(inside) < p) return(NULL)
  gram <- function(i) .robust_weighted_gram_cpp(H, i, rep(1, length(i)))
  outside <- which(!inside)
  R <- if (!length(outside)) cache$factor
  if (is.null(R)) {
    if (2L * length(outside) >= nrow(H)) {
      A <- gram(which(inside))
    } else {
      if (is.null(cache$gram)) cache$gram <- gram(seq_len(nrow(H)))
      A <- cache$gram
      if (length(outside)) {
        A <- A - gram(outside)
        # Large clipped rows can dominate a column. Avoid cancellation
        # by forming the product directly on the interior rows.
        if (!isTRUE(all(diag(A) > 1e-6 * diag(cache$gram)))) A <- gram(which(inside))
      }
    }
    if (!all(is.finite(A))) return(NULL)
    R <- .robust_chol_upper_cpp(A)
    if (is.null(R) || !isTRUE(rcond(R, triangular = TRUE) > 1e-5)) return(NULL)
    if (!length(outside)) cache$factor <- R
  }
  u <- backsolve(R, backsolve(R, error, transpose = TRUE))
  d <- as.numeric(.dense_mult(H, u))
  d[outside] <- 0
  if (any(!is.finite(d))) return(NULL)
  d
}


.robust_recover <- function(f, m, x, y, spec, penalty, lambda, delta, weights,
                            intercept, gamma, tau, tol) {
  if (is.null(m) || inherits(f, "error") || is.null(f$beta)) return(f)
  rec <- .free_back(m, matrix(f$beta, ncol = 1L), as.numeric(f$intercept))
  cs <- m$scale %||% .robust_column_scale(x, weights)
  # A correction can restore first order accuracy at a small cost in
  # the objective. Keep the first point unless the second passes the
  # entire audit and the change in objective is negligible.
  assess <- function(rec, propose) {
    .robust_recover_at(f, m, x, y, spec, penalty, lambda, delta, weights,
                       intercept, gamma, tau, tol, rec, propose, cs)
  }
  initial <- assess(rec, TRUE)
  # Only a failed check with a valid original solve supplies a search.
  # Remove the temporary closure before returning any fitted object.
  search <- initial$search
  initial$search <- NULL
  if (is.null(search)) return(initial)
  base <- initial$audit$objective
  limit <- min(1e-9, tol^1.5) * (1 + abs(base))
  # First try the immediate neighbours. The more expensive constrained
  # search eliminates the intercept and is used only if that step fails.
  for (bound in if (intercept) list(NULL, limit) else list(NULL)) {
    trial <- search(bound)
    if (is.null(trial)) next
    adjusted <- assess(trial, FALSE)
    if (isTRUE(adjusted$audit$valid) &&
        isTRUE(adjusted$audit$objective <= base + limit)) return(adjusted)
  }
  initial
}

.robust_recover_at <- function(f, m, x, y, spec, penalty, lambda, delta, weights,
                               intercept, gamma, tau, tol, rec, propose, cs) {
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
  fast <- FALSE
  allow <- !is.null(m$projection)
  model <- list(score = matrix(U, ncol = 1L), radius = rad, scale = cs,
    step = function(j, H, error) {
      # A clipped row is on a face of the dual box. The interior rows
      # alone often span the constraints. Keep the clipped rows fixed.
      inside <- abs(rp) < delta
      if (sum(inside) < ncol(H)) return(NULL)
      if (allow) {
        d <- .robust_free_step(H, inside, error, m$projection)
        if (!is.null(d) && isTRUE(all(abs(U + d) <= w * delta))) {
          fast <<- TRUE
          return(list(delta = d, fy = sum(d^2 / w) / 2))
        }
      }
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
  verify <- function() .free_check(m, tmp, x, y, matrix(pred, ncol = 1L),
                                    list(objective = obj), model, matrix(v))
  check <- verify()
  if (fast && !isTRUE(!is.null(check) && check$kkt <= tol && check$gap <= tol &&
                      check$equality <= tol)) {
    allow <- fast <- FALSE
    check <- verify()
  }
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
    # All of these entries are scalars or vectors. Keep the solver's
    # other diagnostics and replace the original scale checks together.
    checked <- list(
      valid = ok, kkt = kkt, objective = obj, augmented_objective = aug,
      augmentation_identity_gap = aug - obj, outlier_soft_threshold_residual = 0,
      stationarity = check$raw_stationarity, stationarity_scaled = check$scaled,
      face = station, box = check$ball, ball = check$ball,
      complementarity = check$slack, numerical_dual_gap = gap,
      relative_dual_gap = gap / (1 + abs(obj)), dual_value = obj - gap,
      dual_equality_residual = check$equality, dual_box_residual = 0, dual_scale = 1,
      projection_converged = TRUE, projection_iterations = 1L,
      projection_residual = check$equality,
      projection_reason = if (fast) "free_direction_gram" else "free_direction_qr",
      penalty_dual = z, numerical_penalty_dual = z, numerical_dual_score = -check$dual,
      score = weights * pmax(-delta, pmin(delta, r)),
      penalty_dual_source = "stationarity in the original penalty coordinates",
      audit_storage_contract = if (fast) "dense Gram on a bounded design" else "dense QR on a bounded design")
    f$audit <- prior %||% list()
    f$audit[names(checked)] <- checked
  } else {
    f$audit <- list(valid = FALSE, objective = obj, kkt = Inf, relative_dual_gap = Inf,
                    projection_converged = FALSE, projection_reason = "free_direction_unresolved")
  }
  if (propose && good && !ok && isTRUE(prior$valid) &&
      identical(f$status, "validated_numerically") && lambda > 0 && check$gap <= tol) {
    second <- numeric(length(gw))
    if (mc) second <- ifelse(rad > 0, -curvature / gamma, 0)
    if (tw) {
      h <- t / tt
      c0 <- lambda * gw / tt
      second <- if (variant == 0L)
        ifelse(h <= 4 / 3, -c0, -2 * rad / t) else
        ifelse(h < 1.5, -c0, ifelse(h < 2, c0, 0))
    }
    f$search <- function(limit)
      .robust_round_step(m, x, beta, a, r, weights, delta, spec, t, v,
                         rad, second, z, intercept, tol, cs, limit)
  }
  if (!ok) f$status <- "numerical_failure"
  f
}

.robust_predict_values <- function(f, x) {
  if (isTRUE(f$free_recovery))
    as.numeric(.free_predict(x, matrix(f$beta, ncol = 1L), f$intercept)) else
    as.numeric(f$intercept + x %*% f$beta)
}

# A recovered solution can have two large unpenalized levels of
# opposite sign. The error from rounding their sum can exceed the
# stationarity tolerance, even when the duality gap is small. Form
# a trial point on the same face, then audit it from the beginning.
.robust_round_step <- function(m, x, b, a, r, weights, delta, spec, t, v,
                               rad, second, z, intercept, tol,
                               cs = .robust_column_scale(x, weights), limit = NULL) {
  p <- ncol(x)
  if (m$limited || p > 128L || nrow(spec$D) > 256L || is.null(m$N)) return(NULL)
  large <- which(abs(b[m$A]) > max(sqrt(max(abs(b))), .Machine$double.eps^(-0.25)))
  if (length(large) != 2L) return(NULL)
  level <- b[m$A[large]]
  if (abs(abs(level[1] / level[2]) - 1) > .Machine$double.eps^0.25) return(NULL)
  common <- as.numeric(m$N[, large, drop = FALSE] %*% sign(level))
  weak <- as.numeric(.free_predict(x, matrix(common), 0))
  if (!isTRUE(max(abs(weak)) > 0 && max(abs(weak)) < .Machine$double.eps^0.25 * max(abs(x))))
    return(NULL)

  # Remove inactive coefficients and tie the two endpoints of an
  # inactive difference. Limit the search to disjoint constraints.
  id <- spec$id
  gw <- spec$group.weights
  D <- as.matrix(spec$D)
  zero <- D[t[id] == 0 & gw[id] > 0, , drop = FALSE]
  if (any(colSums(zero != 0) > 1) || any(rowSums(zero != 0) > 2)) return(NULL)
  lift <- diag(p)
  for (i in seq_len(nrow(zero))) {
    cols <- which(zero[i, ] != 0)
    j <- intersect(cols, m$L)
    if (length(j) != 1L) return(NULL)
    if (length(cols) == 2L) {
      if (sum(zero[i, ]) != 0) return(NULL)
      lift[j, setdiff(cols, j)] <- 1
    }
    lift[j, j] <- 0
  }
  pick <- which(diag(lift) > 0)
  lift <- lift[, pick, drop = FALSE]
  big <- which(colSums(lift[common != 0, , drop = FALSE]) > 0)
  nd <- length(big) - 1L
  if (nd < 1L || nd > 3L) return(NULL)

  # The common shift of the two levels is effectively continuous.
  # Their offsets are discrete, in units of the spacing of the
  # stored coefficients. The first search tries at most 5^3 shifts.
  U <- lift[, -big, drop = FALSE]
  fixed <- lift[, big[-1L], drop = FALSE]
  basis <- cbind(U, common, fixed)
  idx <- ncol(U) + 1L + seq_len(nd)
  unit <- 2^floor(log2(abs(b[pick[big[-1L]]]))) * .Machine$double.eps
  if (any(!is.finite(unit) | unit <= 0)) return(NULL)

  # A radial penalty has tangential curvature rho'(t) / t and
  # radial curvature rho''(t). Apply this Hessian to D times the
  # trial basis without forming a dense matrix of second derivatives.
  C <- D %*% basis
  H <- matrix(0, nrow(C), ncol(C))
  for (k in which(t > 0 & gw > 0)) {
    j <- which(id == k)
    dir <- v[j] / t[k]
    first <- rad[k] / t[k]
    J <- C[j, , drop = FALSE]
    H[j, ] <- first * J + (second[k] - first) * tcrossprod(dir, as.numeric(crossprod(J, dir)))
  }
  A <- crossprod(D, H)
  g <- as.numeric(crossprod(D, z))
  X <- as.matrix(x)
  Xr <- cbind(X %*% U, weak, X %*% fixed)
  if (intercept) {
    X <- cbind(X, 1)
    Xr <- cbind(Xr, 1)
    lift <- cbind(rbind(lift, 0), c(numeric(p), 1))
    A <- rbind(cbind(A, 0), 0)
    g <- c(g, 0)
    cs <- c(cs, 1)
    pick <- c(pick, p + 1L)
  }
  score <- as.numeric(crossprod(X, weights * pmax(-delta, pmin(delta, r))))
  target <- tol * (1 + max(abs(score) / cs))
  g <- as.numeric(crossprod(lift, g - score))
  A <- crossprod(lift, A + crossprod(X, (weights * (abs(r) < delta)) * Xr))
  if (!all(is.finite(c(A, g, target)))) return(NULL)

  if (!is.null(limit)) {
    step <- .robust_offset_step(A, g, idx, unit, cs[pick], Xr, weights, target, limit)
    if (is.null(step)) return(NULL)
  } else {
    # For each discrete move, minimize the linearized score error
    # over the remaining coordinates with the same QR factorization.
    shifts <- if (nd == 1L) matrix(-2:2 * unit, nrow = 1L) else
      t(as.matrix(expand.grid(rep(list(-2:2), nd)))) * unit
    rhs <- -(g + A[, idx, drop = FALSE] %*% shifts) / cs[pick]
    M <- A[, -idx, drop = FALSE] / cs[pick]
    sc <- sqrt(colSums(M^2))
    if (any(!is.finite(sc) | sc == 0) || any(!is.finite(rhs))) return(NULL)
    q <- qr(.sweep_cols(M, sc, "/"), tol = 1e-10)
    if (q$rank < ncol(M)) return(NULL)
    steps <- matrix(0, ncol(A), ncol(shifts))
    steps[idx, ] <- shifts
    steps[-idx, ] <- qr.coef(q, rhs) / sc
    if (any(!is.finite(steps))) return(NULL)
    residual <- apply(abs(M %*% steps[-idx, , drop = FALSE] - rhs), 2, max)
    eligible <- which(residual < target)
    if (!length(eligible)) return(NULL)
    # Of the predicted passes, prefer the smallest change in fitted
    # values. Only a fresh check at the rounded point can accept it.
    moves <- steps[, eligible, drop = FALSE]
    change <- colSums(moves * (crossprod(Xr, weights * Xr) %*% moves))
    if (any(!is.finite(change))) return(NULL)
    step <- moves[, which.min(change)]
  }
  beta <- b + drop(basis[, -idx, drop = FALSE] %*% step[seq_len(ncol(U) + 1L)])
  beta <- beta + drop(fixed %*% step[idx])
  if (intercept) a <- a + step[ncol(basis) + 1L]
  if (!all(is.finite(c(beta, a)))) return(NULL)
  # Rounding must preserve the zero and nonzero groups on this face.
  trial <- as.numeric(.free_contrasts(spec$D, beta))
  sizes <- .robust_group_norms(trial, id, length(gw))
  if (!isTRUE(all((sizes > 0) == (t > 0)))) return(NULL)
  list(beta = matrix(beta, ncol = 1L), a0 = as.numeric(a))
}

# Conditional on a discrete shift h of at most three large coefficients,
# M d = b - N h + e are the linearized score equations. Denote by Q a
# basis for the orthogonal complement of M. A residual |e| <= c can
# exist only if |Q'(b - N h)| <= c colSums(abs(Q)). Intersect those
# intervals before enumerating the last coordinate of h.
.robust_offset_grid <- function(b, N, Q, unit, cap) {
  k <- length(unit)
  width <- c(2L, 32L, 20L)[k]
  a <- as.numeric(crossprod(Q, b))
  B <- .sweep_cols(crossprod(Q, N), unit, "*")
  radius <- cap * colSums(abs(Q))
  if (!all(is.finite(c(a, B, radius)))) return(NULL)
  last <- which.max(colSums(B^2))
  first <- setdiff(seq_len(k), last)
  trial <- if (k == 1L) matrix(numeric(), 0L, 1L) else
    t(as.matrix(expand.grid(rep(list(seq.int(-width, width)), k - 1L))))
  value <- a - B[, first, drop = FALSE] %*% trial
  lo <- rep(-width, ncol(trial))
  hi <- rep(width, ncol(trial))
  for (i in seq_len(nrow(B))) {
    coef <- B[i, last]
    if (coef == 0) {
      hi[abs(value[i, ]) > radius[i]] <- -Inf
    } else {
      at <- value[i, ] / coef
      span <- radius[i] / abs(coef)
      lo <- pmax(lo, ceiling(at - span))
      hi <- pmin(hi, floor(at + span))
    }
  }
  ok <- which(lo <= hi)
  if (!length(ok)) return(NULL)
  len <- hi[ok] - lo[ok] + 1L
  if (!all(is.finite(len)) || sum(len) > 4096L) return(NULL)
  shifts <- matrix(0, k, sum(len))
  if (k > 1L) shifts[first, ] <- trial[, rep(ok, len), drop = FALSE]
  shifts[last, ] <- rep(lo[ok], len) + sequence(len) - 1L
  unit * shifts
}

# With an intercept, eliminate its score before distributing the error
# over the coefficient equations. On this face M has full column rank.
# The BVLS solver in genlasso_dual_bvls.h (Stark and Parker, 1995)
# searches the residual box. Its small prediction term favors changes
# that can pass the independent objective check at the rounded point.
.robust_offset_step <- function(A, g, idx, unit, cs, Xr, weights, target, limit) {
  M <- A[, -idx, drop = FALSE] / cs
  R <- cbind(-g, A[, idx, drop = FALSE]) / cs
  n <- nrow(M)
  p <- ncol(M)
  if (n < 2L || p < 2L || M[n, p] <= 0 || !(limit > 0)) return(NULL)
  ratio <- M[-n, p] / M[n, p]
  rhs <- R[-n, , drop = FALSE] - tcrossprod(ratio, R[n, ])
  H <- M[-n, -p, drop = FALSE] - tcrossprod(ratio, M[n, -p])
  scale <- sqrt(colSums(H^2))
  if (!all(is.finite(scale) & scale > 0) || !all(is.finite(rhs))) return(NULL)
  qrH <- qr(.sweep_cols(H, scale, "/"), tol = 1e-10)
  if (qrH$rank < p - 1L) return(NULL)
  Q <- qr.Q(qrH, complete = TRUE)[, p:(n - 1L), drop = FALSE]
  cap <- .98 * target
  shifts <- .robust_offset_grid(rhs[, 1], rhs[, -1, drop = FALSE], Q, unit, cap)
  if (is.null(shifts)) return(NULL)
  Y <- rhs[, 1] - rhs[, -1, drop = FALSE] %*% shifts
  Z <- -crossprod(Q, Y)
  # Every possible error vector has the same projection r. Thus
  # ||r||^2 = r'e <= cap ||r||_1. Discard shifts that violate this.
  r <- Q %*% Z
  pick <- which(colSums(r^2) <= cap * colSums(abs(r)))
  if (!length(pick)) return(NULL)
  sol <- qr.coef(qrH, Y[, pick, drop = FALSE]) / scale
  if (length(pick) > 64L) {
    which_keep <- order(abs(sol[p - 1L, ]))[seq_len(64L)]
    sol <- sol[, which_keep, drop = FALSE]
    pick <- pick[which_keep]
  }
  steps <- matrix(0, ncol(A), length(pick))
  steps[idx, ] <- shifts[, pick, drop = FALSE]
  add <- R[n, 1] - R[n, -1L, drop = FALSE] %*% steps[idx, , drop = FALSE]
  steps[-idx, ] <- rbind(sol, (add - M[n, -p, drop = FALSE] %*% sol) / M[n, p])
  W <- qr.coef(qrH, diag(n - 1L)) * (cap / scale)
  deriv <- matrix(0, ncol(A), n - 1L)
  deriv[-idx, ] <- rbind(W, -(M[n, -p, drop = FALSE] %*% W) / M[n, p])
  rp <- qr(sqrt(weights) * Xr, LAPACK = TRUE)
  Rpred <- qr.R(rp)[, order(rp$pivot), drop = FALSE] * (.001 / sqrt(limit))
  B <- rbind(t(Q), Rpred %*% deriv)
  rhs <- rbind(Z[, pick, drop = FALSE] / cap, -Rpred %*% steps)
  if (!all(is.finite(c(B, rhs)))) return(NULL)
  best <- NULL
  cost <- Inf
  bound <- rep(1, n - 1L)
  budget <- 1e7
  for (j in seq_along(pick)) {
    if (budget <= 0) break
    fit <- ncg_bvls_cpp(B, rhs[, j], -bound, bound, numeric(n - 1L), max_flops = budget)
    budget <- budget - fit$flops_used
    delta <- as.numeric(deriv %*% fit$u)
    s <- steps[, j] + delta
    error <- max(abs(H %*% s[seq_len(p - 1L)] - Y[, pick[j]]))
    change <- sum((Rpred %*% s)^2)
    if (isTRUE(error < target && change < cost)) {
      best <- s
      cost <- change
    }
  }
  best
}
