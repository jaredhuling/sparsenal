# A common change of variables for nearly dependent unpenalized directions.
# For the separation of free and penalized coordinates in the full row rank
# generalized lasso see Tibshirani and Taylor (2011), section 3. Here the
# operator is left intact. For indicator columns N with D N = 0, select
# one anchor A per component, so that N[A, ] = I. In coordinates
# b = E_L d + N t, L the remaining rows, D b = D[, L] d. Replace t by
# T v, adding shift'v to the intercept if present. For a solver coefficient
# r we have v = r[A], d = r[L] - N[L, ] v. The transformed design must
# satisfy Xnew[, L] = X[, L] and Xnew N = X N T + 1 shift'. Thus D r = D b.
# The same identity holds for unpenalized coordinates and whole groups.
#
# Only the exceptional route forms the dense transformed design. Use the
# positive weight rows for rank, and include the intercept in the test.
.free_design <- function(x, penalty, D, gamma, dw, pf, groups, gw, alpha,
                         intercept, weights, family, dg = NULL) {
  n <- nrow(x); p <- ncol(x)
  raw <- penalty %in% c("genlasso", "genmcp", "groupfused", "groupfusedmcp",
                        "gentwin.a", "gentwin.b", "groupfusedtwin.a", "groupfusedtwin.b")
  if (as.double(n) * p > 2e6 || p > 2048L || n < 2L) return(NULL)
  A <- integer()
  if (raw) {
    if (is.null(D) || !is.null(attr(gw, "path")) || !is.null(attr(gw, "direction")) ||
        (penalty == "genlasso" && !isTRUE(gamma == 0))) return(NULL)
    if (!inherits(D, "dgCMatrix")) D <- .as_dgC_matrix(D)
    if (ncol(D) != p || nrow(D) > 4 * p) return(NULL)
    if (!is.null(gw) && !is.null(dg) && isTRUE(any(gw == 0)))
      dw <- gw[as.integer(factor(dg))]
    if (length(dw) == nrow(D) && isTRUE(any(dw == 0)))
      D <- D[which(dw > 0), , drop = FALSE]
  } else {
    D <- NULL
    if (!is.null(pf)) {
      if (!is.numeric(pf) || length(pf) != p || anyNA(pf)) return(NULL)
      A <- which(pf == 0)
    } else {
      if (is.list(groups) || !isTRUE(alpha == 0) || length(groups) != p ||
          !is.numeric(gw) || anyNA(gw)) return(NULL)
      A <- which(gw[as.integer(factor(groups))] == 0)
    }
    if (!length(A)) return(NULL)
  }
  if (!is.matrix(x) && !inherits(x, "dgCMatrix")) x <- .as_dgC_matrix(x)
  id <- .free_screen(x, D, A, weights, intercept, n, p)
  if (!length(id)) return(NULL)
  k <- max(id)
  ok <- if (is.null(weights)) seq_len(n) else which(weights > 0)
  if (length(ok) < k + intercept || n * as.double(k) * p > 7.5e7) return(NULL)
  A <- match(seq_len(k), id)
  N <- if (raw) Matrix::sparseMatrix(i = which(id > 0L), j = id[id > 0L], x = 1,
                                     dims = c(p, k))
  if (raw && any(D %*% N != 0)) return(NULL)
  B <- if (raw) as.matrix(x[ok, , drop = FALSE] %*% N) else as.matrix(x[ok, A, drop = FALSE])
  test <- function(M) {
    center <- if (intercept) colMeans(M) else numeric(ncol(M))
    V <- if (intercept) .sweep_cols(M, center) else M
    q <- qr(V, LAPACK = TRUE)
    d <- abs(diag(q$qr))
    if (!all(is.finite(d)) || min(d) > 1e-5 * max(max(d), sqrt(nrow(M)), max(abs(M)))) return(NULL)
    list(q = q, d = d, center = center)
  }
  scan <- test(B)
  if (is.null(scan)) return(NULL)
  if (!is.null(family)) {
    fs <- glm_family_spec(family)
    if (fs$code < 0L || !.family_eta_convex(fs)) return(NULL)
  }
  X <- as.matrix(x)
  multiply <- function(R, a) {
    if (raw) .compensated_product(X, as.matrix(N %*% R), a) else
      .compensated_product(X[, A, drop = FALSE], R, a)
  }
  # Remove exact copies, sign changes and constant columns only when
  # they coexist with an ill conditioned direction. Verify the relation
  # against the input columns, including rows of zero weight. Never
  # discard a small, nonzero direction on the basis of its QR diagonal.
  keep <- seq_len(k)
  reduce <- diag(k)
  constant <- numeric(k)
  if (min(scan$d) <= 32 * .Machine$double.eps * max(1, scan$d)) {
    for (j in seq_len(k)) {
      b <- B[, j]
      idx <- keep[keep < j]
      rel <- numeric(k)
      if (all(b == b[1]) && (intercept || b[1] == 0)) {
        constant[j] <- b[1]
      } else {
        idx <- idx[abs(B[1, idx]) == abs(b[1])]
        for (i in idx) {
          if (all(B[, i] == b)) { rel[i] <- 1; break }
          if (all(B[, i] == -b)) { rel[i] <- -1; break }
        }
        if (!any(rel != 0)) next
      }
      r <- -rel
      r[j] <- 1
      if (all(multiply(matrix(r, ncol = 1L), -constant[j]) == 0)) {
        keep <- keep[keep != j]
        reduce[, j] <- rel
      } else constant[j] <- 0
    }
    if (!length(keep)) return(NULL)
    if (length(keep) < k) scan <- test(B[, keep, drop = FALSE])
    if (is.null(scan)) return(NULL)
    # Linear combinations of columns may also be exact. The full
    # QR suggests small integer relations. Only a vanishing residual
    # in the original observations permits their removal.
    if (min(scan$d) < 32 * .Machine$double.eps * max(scan$d)) {
      rank <- sum(scan$d > 32 * .Machine$double.eps * max(scan$d))
      perm <- keep[scan$q$pivot]
      keep0 <- perm[seq_len(rank)]
      others <- setdiff(perm, keep0)
      if (rank && length(others)) {
        R <- qr.R(scan$q)
        coef <- backsolve(R[seq_len(rank), seq_len(rank), drop = FALSE],
                          R[seq_len(rank), rank + seq_along(others), drop = FALSE])
        for (h in seq_along(others)) {
          j <- others[h]
          z <- round(coef[, h])
          if (any(!is.finite(z)) || any(abs(z) > 128) || !any(z != 0)) next
          r <- numeric(k)
          r[keep0] <- -z
          r[j] <- 1
          a <- if (intercept) round(sum(r * B[1, ])) else 0
          if (!all(multiply(matrix(r, ncol = 1L), -a) == 0)) next
          constant <- constant + a * reduce[j, ]
          reduce <- reduce - tcrossprod(r, reduce[j, ])
          keep <- keep[keep != j]
        }
        if (length(keep) < length(perm)) scan <- test(B[, keep, drop = FALSE])
        if (is.null(scan)) return(NULL)
      }
    }
  }
  if (any(scan$d == 0)) return(NULL)
  # The QR of the rounded product proposes T. Recompute the columns
  # directly from X, including the low parts of each product and sum.
  # Using qr.Q here could give the model a spurious predictor.
  T <- inverse <- matrix(0, k, k)
  T[keep, keep] <- backsolve(qr.R(scan$q), diag(sqrt(length(ok)), length(keep)))[
    order(scan$q$pivot), , drop = FALSE]
  inverse[keep, ] <- (qr.R(scan$q) / sqrt(length(ok))) %*%
    reduce[keep[scan$q$pivot], , drop = FALSE]
  if (!all(is.finite(T)) || max(abs(T)) > 1e18) return(NULL)
  shift <- if (intercept) -as.numeric(scan$center %*% T[keep, , drop = FALSE]) else numeric(k)
  L <- setdiff(seq_len(p), A)
  C <- multiply(T, shift)
  design <- cbind(X[ok, L, drop = FALSE], C[ok, keep, drop = FALSE])

  if (intercept) design <- cbind(design, 1)
  if (!all(is.finite(design))) return(NULL)
  # An exact alias must not introduce a predictor. Check the rank
  # of the reconstructed free columns first. The penalized columns
  # need not be independent in a wide or rank deficient design.
  free <- design[, -seq_along(L), drop = FALSE]
  if (!length(L)) free <- design
  good <- function(q) {
    d <- abs(diag(q$qr))
    all(is.finite(d)) && min(d) > 1e-7 * max(1, max(d))
  }
  if (!good(qr(free, LAPACK = TRUE))) return(NULL)
  fac <- if (nrow(design) >= ncol(design)) qr(design, LAPACK = TRUE)
  if (!is.null(fac) && !good(fac)) fac <- NULL
  if (raw && length(L)) C <- C - as.matrix(X[, L, drop = FALSE] %*% N[L, , drop = FALSE])
  X[, A] <- C
  if (methods::is(x, "sparseMatrix")) X <- .as_dgC_matrix(X)
  # A column assembled from rounding errors alone can lead to
  # coefficients of order 1 / eps. Compare the size of a perturbation
  # of the original inputs by a few ulps with each reconstructed
  # column, using the same observations as for the rank test. If the
  # perturbation can account for the whole column, keep the original
  # parameterization and still check the normalized equations.
  J <- T[, keep, drop = FALSE]
  bound <- if (raw) abs(as.matrix(x[ok, , drop = FALSE])) %*% abs(as.matrix(N %*% J)) else
    abs(B) %*% abs(J)
  bound <- .sweep_cols(bound, abs(shift[keep]), "+")
  ratio <- 2 * .Machine$double.eps * sqrt(colSums(bound^2)) /
    sqrt(colSums(free[, seq_along(keep), drop = FALSE]^2))
  limited <- any(!is.finite(ratio) | ratio >= 1)
  if (limited) {
    T <- inverse <- diag(k)
    shift <- constant <- numeric(k)
    X <- x
  }

  list(x = X, N = N, limited = limited, keep = keep, constant = constant,
       T = T, inverse = inverse, shift = shift, A = A, L = L, fac = fac, ok = ok,
       intercept = intercept, raw = raw, design = design)
}

# Training and prediction use the same arithmetic. Sparse prediction is
# blocked by rows so a new data set does not require a dense copy.
.free_predict <- function(x, b, a) {
  b <- as.matrix(b)
  if (is.matrix(x)) z <- .compensated_product(x, b, as.double(a)) else {
    z <- matrix(0, nrow(x), ncol(b))
    size <- max(1L, floor(1e6 / ncol(x)))
    if (nrow(x)) for (i in seq(1, nrow(x), by = size)) {
      rows <- i:min(nrow(x), i + size - 1L)
      z[rows, ] <- .compensated_product(as.matrix(x[rows, , drop = FALSE]), b, as.double(a))
    }
  }
  dimnames(z) <- list(rownames(x), colnames(b))
  z
}

# Apply a fitted map to rows outside the factorization. Used by the
# calibration step, which must not contribute to the pilot QR.
.free_apply <- function(m, x) {
  if (m$limited) return(x)
  X <- as.matrix(x)
  C <- if (m$raw) .compensated_product(X, as.matrix(m$N %*% m$T), m$shift) else
    .compensated_product(X[, m$A, drop = FALSE], m$T, m$shift)
  L <- m$L
  if (m$raw && length(L)) C <- C - as.matrix(X[, L, drop = FALSE] %*% m$N[L, , drop = FALSE])
  X[, m$A] <- C
  if (methods::is(x, "sparseMatrix")) .as_dgC_matrix(X) else X
}


# For opposite entries in a row, multiply the difference once. Two
# separately rounded products can lose a small but nonzero contrast.
.free_contrasts <- function(D, b) {
  trip <- methods::as(.as_dgC_matrix(D), "TsparseMatrix")
  i <- trip@i + 1L
  j <- trip@j + 1L
  v <- trip@x
  b <- as.matrix(b)
  out <- matrix(0, nrow(D), ncol(b))
  counts <- tabulate(i, nrow(D))
  if (any(counts > 2L)) return(as.matrix(D %*% b))
  first <- match(seq_len(nrow(D)), i)
  pair <- which(counts == 2L)
  if (length(pair)) {
    l <- first[pair]
    h <- length(i) + 1L - match(pair, rev(i))
    if (!all(v[l] == -v[h])) return(as.matrix(D %*% b))
    out[pair, ] <- v[l] * (b[j[l], , drop = FALSE] - b[j[h], , drop = FALSE])
  }
  single <- which(counts == 1L)
  if (length(single)) {
    l <- first[single]
    out[single, ] <- v[l] * b[j[l], , drop = FALSE]
  }
  out
}


# Derivative of one half the unit deviance with respect to eta.
# Work in the link's own domain, including the one sided limits for the
# three closed domains. This check is independent of IRLS weights.
.free_score <- function(e, y, s) {
  k <- s$code
  if (k == 4L) {
    a <- stats::dnorm(e, log = TRUE)
    return((1 - y) * exp(a - stats::pnorm(e, lower.tail = FALSE, log.p = TRUE)) -
               y * exp(a - stats::pnorm(e, log.p = TRUE)))
  }
  if (k == 5L) {
    v <- exp(e)
    return((1 - y) * v - y * v / expm1(v))
  }
  if (k == 6L) {
    a <- ifelse(y == 1, -1, (1 - y) * exp(e) / (-expm1(e)) - y)
    a[e > 0 | (e == 0 & y < 1)] <- NA_real_
    return(a)
  }
  if (k %in% c(8L, 9L)) {
    a <- if (k == 8L) 1 - ifelse(y == 0, 0, y / e) else 2 * (e - ifelse(y == 0, 0, y / e))
    a[e < 0 | (e == 0 & y > 0)] <- NA_real_
    return(a)
  }
  if (k == 10L) return(1 - y * exp(-e))
  if (k == 17L) return(s$theta * (exp(e) - y) / (s$theta + exp(e)))
  if (k == 20L) return((exp(e) - y) * exp((1 - s$var_power) * e))
  e[e <= 0] <- NA_real_
  if (k == 11L) return(y - 1 / e)
  if (k == 13L) return((y - 1 / sqrt(e)) / 2)
  if (k == 16L) return(y * e - 1)
  if (k == 22L) return((y - 1 / e) * e^(s$var_power - 2))
  stop("No score is available for this link.", call. = FALSE)
}

# For a convex loss phi let u = phi'(e), v = u + d. If the derivative
# at t crosses v, a maximizer of v*s - phi(s) lies between e and t.
# The supporting line at e bounds the Fenchel gap by |d| |t - e|.
# The finite endpoint of a closed domain can also end the bracket.
# A missing bracket cannot supply a certificate.
.free_link_bound <- function(e, y, w, u, d, s) {
  hit <- which(d != 0)
  dir <- sign(d)
  h <- 1e-9 * pmax(1, abs(e))
  target <- u + d
  total <- 0
  for (iter in seq_len(40L)) {
    if (!length(hit)) return(total)
    i <- hit
    t <- e[i] + dir[i] * h[i]
    edge <- rep(FALSE, length(i))
    if (s$code == 6L) {
      edge <- t >= 0 & y[i] == 1
      t[t >= 0] <- e[i][t >= 0] / 2
    } else if (s$code %in% c(8L, 9L, 11L, 13L, 16L, 22L)) {
      edge <- t <= 0 & y[i] == 0 & s$code %in% c(8L, 9L)
      t[t <= 0] <- e[i][t <= 0] / 2
    }
    t[edge] <- 0
    score <- w[i] * .free_score(t, y[i], s)
    if (any(!is.finite(score))) return(Inf)
    done <- edge | dir[i] * (score - target[i]) >= 0
    total <- total + sum(abs(d[i][done] * (t[done] - e[i][done])))
    hit <- i[!done]
    h[hit] <- 4 * h[hit]
  }
  Inf
}

# The intercept is unpenalized. Its score is monotone. Near a finite
# boundary a single rounding of b can put the predictor on the wrong
# side of the domain. Find the root or endpoint with b held fixed.
.free_intercept <- function(e, y, w, a, fs, span = e) {
  if (any(!is.finite(e))) return(0)
  tiny <- 4 * .Machine$double.eps * max(1, abs(a), abs(span))
  k <- fs$code
  lo <- if (k %in% c(8L, 9L, 11L, 13L, 16L, 22L)) tiny - min(span) else -Inf
  hi <- if (k == 6L) -tiny - max(span) else Inf
  score <- function(t) sum(w * .free_score(e + t, y, fs))
  start <- min(hi, max(lo, 0))
  val <- score(start)
  if (!is.finite(val) || val == 0) return(start)
  for (j in 0:40) {
    b <- min(hi, max(lo, start - sign(val) * 2^(j - 24)))
    if (b == start) return(start)
    edge <- score(b)
    if (!is.finite(edge)) return(start)
    if (sign(val) != sign(edge)) return(stats::uniroot(score, sort(c(b, start)), tol = 1e-14)$root)
    if (b == hi || b == lo) return(b)
  }
  start
}

# Binomial log (y = 1) and Poisson identity (y = 0) are linear on
# half lines. Their derivatives can only move in the outward normal
# direction in a dual solution. The same normal is available at zero
# for Poisson square root when y = 0. Estimate the nonnegative normal
# multipliers and inactive penalty multipliers together. A subsequent
# solve enforces equality using only the strictly curved loss rows.
.free_boundary <- function(H, e, y, u, code, J, z, move, tol) {
  sign <- if (code == 6L) 1 else -1
  flat <- if (code == 6L) y == 1 else if (code == 8L) y == 0 else rep(FALSE, length(y))
  edge <- which((flat | (code == 9L & y == 0)) & abs(e) <= tol * (1 + max(abs(e))))
  normal <- numeric(length(u))
  if (length(edge)) {
    active <- z
    active[move] <- 0
    rhs <- -as.numeric(crossprod(H, u) + crossprod(J, active))
    fit <- qr(cbind(sign * t(H[edge, , drop = FALSE]), t(J[move, , drop = FALSE])))
    coef <- qr.coef(fit, rhs)
    coef[is.na(coef)] <- 0
    normal[edge] <- sign * pmax(0, coef[seq_along(edge)])
    z[move] <- coef[length(edge) + seq_along(move)]
  }
  list(normal = normal, z = z, movable = !flat,
       error = max(0, abs(e[normal != 0])) / (1 + max(abs(e))))
}

# A redundant operator can admit many multipliers for the same
# coefficient score. Fix the derivatives of active groups and choose
# inactive multipliers to minimize the remaining squared residual.
# Let M = D[inactive, L]. The diagonal of |M| |M|' 1 majorizes M M'
# by diagonal dominance. Taking the largest entry in each group gives
# each ball a scalar step, so its projection is still radial. This
# matters when the operator contains terms in very different units.
# Every iterate is feasible. Check the original certificate afterwards.
.free_multipliers <- function(DL, grad, z, active, id, rad, norm) {
  rows <- which(!active[id] & rad[id] > 0)
  if (!length(rows) || !ncol(DL)) return(z)
  err <- as.numeric(crossprod(DL, z)) + grad
  goal <- 1e-10 * max(1, abs(grad))
  if (max(abs(err)) <= goal) return(z)
  M <- DL[rows, , drop = FALSE]
  R <- abs(M)
  L <- as.numeric(R %*% colSums(R))
  if (anyDuplicated(id[rows])) L <- stats::ave(L, id[rows], FUN = max)
  if (any(!is.finite(L))) return(z)
  L[L <= 0] <- 1
  Z <- z
  old <- sum(err^2)
  nstep <- min(250L, floor(1e7 / length(M)))
  for (i in seq_len(nstep)) {
    Z[rows] <- z[rows] - as.numeric(M %*% err) / L
    t <- norm(Z)
    ratio <- pmin(1, rad / pmax(t, .Machine$double.xmin))
    Z[rows] <- Z[rows] * ratio[id[rows]]
    delta <- Z[rows] - z[rows]
    err <- err + as.numeric(crossprod(M, delta))
    now <- sum(err^2)
    if (!is.finite(now) || now >= old) break
    z <- Z
    if (now <= goal^2 || old - now < 1e-12 * old) break
    old <- now
  }
  z
}

# Certificate at the stored coefficients. Let H = [X_L, C, 1] be the
# design in the free coordinates, omitting 1 if appropriate.
# A dual vector u for the loss and z for the penalty must satisfy
# H'u = (-D_L'z, 0, 0). The coefficient penalties use the diagonal
# matrix of scales as D. Project the loss gradient onto these equations
# with one triangular solve per lambda. The same QR serves the whole path.
# For the group norm with radius r_g, the dual contribution is
# r_g ||v_g|| - z_g'v_g. For a nonconvex penalty r_g is the slope
# of the touching majorant. A decreasing TWIN group uses its exact
# derivative, so the quadratic majorant contributes zero.
.free_check <- function(m, f, x, y, eta, metrics, loss = NULL, contrasts = NULL) {
  spec <- f$fit_spec; pen <- spec$penalty
  raw <- m$raw; L <- m$L; H <- m$design; pos <- m$ok
  fam <- spec$family$family; gauss <- fam == "gaussian"
  w <- spec$resolved$observation_weights[pos] / if (raw) 1 else length(y)
  full <- eta + spec$resolved$offset
  y <- y[pos]; eta <- eta[pos, , drop = FALSE] + spec$resolved$offset[pos]
  code <- spec$capability$family_code %||% -1L
  other <- is.null(loss) && !code %in% c(0L, 3L, 7L)
  if (other) {
    fs <- glm_family_spec(spec$family)
    U <- w * matrix(.free_score(as.numeric(eta), rep(y, ncol(eta)), fs), nrow(eta))
  } else if (is.null(loss)) {
    mu <- switch(fam, gaussian = eta, binomial = stats::plogis(eta), poisson = exp(eta))
    U <- w * (mu - y)
  } else U <- loss$score
  bounded <- isTRUE(spec$capability$bounded)
  gr <- crossprod(H, U)
  q <- m$fac; R <- if (!is.null(q)) qr.R(q)
  p <- ncol(x); nl <- ncol(U)
  scale <- spec$scale; beta <- as.matrix(f$beta)
  lam <- f$lambda
  ridge <- spec$ridge %||% 0
  unit <- if (ridge > 0 && gauss) {
    rw <- spec$resolved$observation_weights[pos]
    r <- y - spec$resolved$offset[pos]
    .ridge_unit(sqrt(rw * length(m$ok) / sum(rw)) * (r - sum(rw * r) / sum(rw)))
  } else 1
  g <- if (raw) f$d.groups else f$groups
  if (raw) {
    V <- contrasts %||% .free_contrasts(f$D, beta)
    gw0 <- f$group.weights %||% f$d.weights %||% rep(1, nrow(V))
    usable <- if (is.null(g)) gw0 > 0 else gw0[g + 1L] > 0
    DL <- as.matrix(f$D[, L, drop = FALSE])
    init <- matrix(0, nrow(DL), nl)
    if (length(L)) {
      qrD <- qr(DL[usable, , drop = FALSE], LAPACK = TRUE)
      if (ncol(DL) > sum(usable) || !isTRUE(rcond(qr.R(qrD)) > 1e-10)) return(NULL)
      init[usable, ] <- qr.Q(qrD) %*% backsolve(qr.R(qrD), -gr[qrD$pivot, , drop = FALSE], transpose = TRUE)
    }
  } else {
    V <- beta * scale
    init <- matrix(0, p, nl)
    init[L, ] <- -gr[seq_along(L), , drop = FALSE] / scale[L]
  }
  gw <- f$group.weights %||% f$d.weights %||% f$penalty.factor %||% rep(1, nrow(V))
  id <- if (is.null(g)) seq_len(nrow(V)) else g + 1L
  norm <- function(u) if (is.null(g)) abs(u) else .group_norms(u, g, length(gw))
  exclude <- is.infinite(gw)
  mcp <- grepl("mcp", pen, fixed = TRUE)
  twin <- grepl("twin", pen, fixed = TRUE)
  gamma <- spec$gamma_effective %||% spec$gamma
  curvature <- spec$curvature %||% if (mcp && raw)
    .mcp_mean_curvature(x, spec$resolved$observation_weights, m$intercept, p) else 1
  kkt <- gap <- rep(Inf, nl)
  stat <- comp <- feas <- rep(Inf, nl)
  # Original gradients, in the units of the coefficient or analysis penalty.
  B <- if (raw) beta else V
  G <- as.matrix(Matrix::crossprod(x[pos, , drop = FALSE], U))
  if (!raw) G <- (G - tcrossprod(spec$center, colSums(U))) / scale
  witness <- NULL
  for (j in seq_len(nl)) {
    if (code == 6L && !isTRUE(all(full[, j] < 0))) next
    if (code %in% c(8L, 9L, 11L, 13L, 16L, 22L) && !isTRUE(all(full[, j] > 0))) next
    v <- V[, j]; t <- norm(v); u <- U[, j]; l <- lam[j]
    if (!all(is.finite(c(v, u, t, l, init[, j])))) next
    rad <- loss$radius %||% (l * (1 - ridge) * gw)
    if (mcp) rad <- pmax(0, rad - curvature * t / gamma)
    if (ridge > 0) rad <- rad + l * ridge * gw * t / unit
    if (twin) rad <- rad * .ncg_twin_rhop(t, spec$tau, as.integer(endsWith(pen, ".b")))
    if (pen == "ssl") {
      th <- f$theta[j]; l1 <- f$lambda1
      post <- stats::plogis(stats::qlogis(th) + log(l1 / l) + (l - l1) * gw * t)
      rad <- gw * (l1 * post + l * (1 - post)) / nrow(x)
    }
    if (any(t[exclude] > 0)) next
    rad[exclude] <- 0
    if (!all(is.finite(rad))) next
    z <- init[, j]
    # An active group has a specified derivative. For an inactive
    # group the closest point in the dual ball is sufficient.
    zn <- norm(z)
    sc <- pmax(rad, 0) / pmax(zn, .Machine$double.xmin)
    z <- z * pmin(1, sc)[id]
    active <- t > 0
    on <- active[id]
    z[exclude[id]] <- init[exclude[id], j]
    z[on] <- rad[id[on]] * (v[on] / t[id[on]])
    if (raw && !bounded && sum(usable) > length(L) && !any(exclude))
      z <- .free_multipliers(DL, gr[seq_along(L), j], z, active, id, rad, norm)
    # For closed domains, unlike an ordinary GLM, some loss scores
    # cannot be perturbed in both directions.
    base <- u
    boundary <- 0
    if (bounded) {
      J <- matrix(0, length(z), ncol(H))
      if (raw) J[, seq_along(L)] <- DL else
        J[cbind(L, seq_along(L))] <- scale[L]
      move <- which(!on & (rad[id] > 0 | exclude[id]))
      at <- .free_boundary(H, eta[, j], y, u, code, J, z, move, spec$tol)
      u <- u + at$normal
      boundary <- at$error
      gr[, j] <- crossprod(H, u)
      gj <- as.numeric(Matrix::crossprod(x[pos, , drop = FALSE], u))
      G[, j] <- if (raw) gj else (gj - spec$center * sum(u)) / scale
      z <- at$z
      size <- norm(z)
      trim <- !active & !exclude & size > rad
      if (any(trim)) {
        shrink <- rep(1, length(rad))
        shrink[trim] <- rad[trim] / size[trim]
        z <- z * shrink[id]
      }
    }
    if (!all(is.finite(z))) next
    Dz <- if (raw) as.numeric(Matrix::crossprod(f$D, z)) else z
    goal <- numeric(ncol(H))
    goal[seq_along(L)] <- if (raw) -Dz[L] else -scale[L] * z[L]
    if (!is.null(loss)) {
      step <- loss$step(j, H, goal - gr[, j])
      if (is.null(step)) next
      delta <- step$delta
    } else if (bounded && any(!at$movable)) {
      if (sum(at$movable) < ncol(H)) next
      curv <- qr(H[at$movable, , drop = FALSE], LAPACK = TRUE)
      if (!isTRUE(rcond(qr.R(curv)) > 1e-10)) next
      change <- backsolve(qr.R(curv), (goal - gr[, j])[curv$pivot], transpose = TRUE)
      delta <- numeric(length(u))
      delta[at$movable] <- qr.qy(curv, c(change, numeric(sum(at$movable) - ncol(H))))
    } else if (is.null(q)) {
      # In a wide design inactive multipliers supply extra degrees of
      # freedom. Solve the joint affine equations for (u, z_inactive).
      # Retain the point only if all inactive multipliers fit their balls.
      move <- which(!on & (rad[id] > 0 | exclude[id]))
      if (!length(move) || nrow(H) + length(move) < ncol(H)) next
      J <- matrix(0, length(move), ncol(H))
      if (raw) J[, seq_along(L)] <- DL[move, , drop = FALSE] else
        J[cbind(seq_along(move), match(move, L))] <- scale[move]
      adj <- qr(rbind(H, J), LAPACK = TRUE)
      diagR <- abs(diag(adj$qr))
      if (min(diagR) < 1e-10 * max(1, max(diagR))) next
      err <- (goal - gr[, j])[adj$pivot]
      step <- qr.qy(adj, c(backsolve(qr.R(adj), err, transpose = TRUE),
                           numeric(nrow(adj$qr) - ncol(H))))
      delta <- step[seq_len(nrow(H))]
      z[move] <- z[move] + step[nrow(H) + seq_along(move)]
      size <- norm(z)
      inactive <- !active & !exclude
      if (any(size[inactive] > rad[inactive] + 1e-12 * pmax(1, rad[inactive]))) next
      over <- inactive & size > rad
      if (any(over)) {
        shrink <- rep(1, length(rad))
        shrink[over] <- rad[over] / size[over]
        z <- z * shrink[id]
      }
      Dz <- if (raw) as.numeric(Matrix::crossprod(f$D, z)) else z
      goal[seq_along(L)] <- if (raw) -Dz[L] else -scale[L] * z[L]
    } else {
      err <- (goal - gr[, j])[q$pivot]
      delta <- qr.qy(q, c(backsolve(R, err, transpose = TRUE), numeric(nrow(H) - ncol(H))))
    }
    dual <- u + delta
    # For canonical likelihoods, y + dual / w is the dual mean.
    # The loss part of the gap is the Gaussian squared error or
    # the KL divergence between the dual and the fitted means.
    if (!is.null(loss)) fy <- step$fy else if (other)
      fy <- .free_link_bound(eta[, j], y, w, base, dual - base, fs) else if (gauss)
      fy <- 0.5 * sum(delta^2 / w) else {
      a <- y + dual / w; b <- mu[, j]
      if (any(!is.finite(a)) || any(a < 0 | b <= 0) ||
          (fam == "binomial" && any(a > 1 | b >= 1))) next
      kl <- function(r, s) {
        val <- s - r; use <- r > 0
        val[use] <- val[use] + r[use] * log(r[use] / s[use])
        pmax(0, val)
      }
      h <- kl(a, b)
      if (fam == "binomial") h <- h + kl(1 - a, 1 - b)
      fy <- sum(w * h)
    }
    rem <- as.numeric(crossprod(H, dual)) - goal
    rscale <- as.numeric(crossprod(abs(H), abs(dual))) + abs(goal)
    if (any(!is.finite(rem)) || any(abs(rem) > 8 * .Machine$double.eps * nrow(H) *
          pmax(1, rscale))) next
    # Include the measured equality error in the gap. Evaluate
    # the pairing at the original predictor to include the rounding
    # incurred when returning from the free coordinates.
    charge <- abs(sum(dual * (eta[, j] - spec$resolved$offset[pos])) + sum(z * v))
    posrad <- pmax(0, rad)
    ip <- if (is.null(g)) z * v else as.numeric(rowsum(z * v, id, reorder = TRUE))
    slack <- sum(pmax(0, rad * t - ip))
    denom <- if (pen == "ssl") metrics$conditional_objective[j] else metrics$objective[j]
    if (!is.finite(denom) || denom <= 0) next
    gap[j] <- (fy + slack + charge) / denom
    # Recheck stationarity and the original contrast equations, in
    # addition to requiring a passing certificate from the solver.
    station <- G[, j] + Dz
    ig <- if (m$intercept) abs(sum(u)) else 0
    normal <- norm(v - (v + z) * pmax(0, 1 - posrad / pmax(norm(v + z), .Machine$double.xmin))[id])
    normal[rad < 0 | exclude] <- 0
    feas[j] <- max((pmax(0, norm(z) - abs(rad)) / (1 + abs(rad)))[!exclude], 0)
    stat[j] <- max(abs(station), ig) / (1 + max(abs(B[, j])))
    comp[j] <- max(normal / (1 + t), 0)
    if (mcp && raw) {
      par <- .ncg_par("mcp", f$D, id, gw, gamma, curvature)
      comp[j] <- .ncg_kkt_mcp_group(par, B[, j], G[, j], z, l, v, ig)
    } else if (!raw) {
      stat[j] <- max(sqrt(sum(station^2)), ig) / (1 + max(abs(B[, j])))
    } else if (pen == "groupfused" && !gauss) {
      comp[j] <- max(normal, 0)
      stat[j] <- max(stat[j], ig)
    }
    if (fam == "huber") {
      cs <- .robust_column_scale(x, spec$resolved$observation_weights)
      scaled <- max(abs(station) / cs, ig)
      witness <- list(z = z, dual = dual, slack = slack, equality = max(abs(rem)),
                      raw_stationarity = max(abs(station), ig), scaled = scaled,
                      ball = max(0, norm(z) - abs(rad)))
      stat[j] <- scaled / (1 + max(abs(G[, j]) / cs, ig))
    }
    kkt[j] <- max(stat[j], comp[j], feas[j], boundary, slack / (1 + denom))
  }
  c(list(kkt = kkt, gap = gap, stationarity = stat, complementarity = comp, feasibility = feas), witness)
}

.free_back <- function(m, beta, a0) {
  B <- as.matrix(beta)
  if (m$limited) return(list(beta = B, a0 = a0))
  v <- B[m$A, , drop = FALSE]
  level <- .compensated_product(m$T, v, numeric())
  if (m$raw) {
    remain <- m$N[m$L, , drop = FALSE]
    B[m$L, ] <- B[m$L, , drop = FALSE] - as.matrix(remain %*% v) + as.matrix(remain %*% level)
  }
  B[m$A, ] <- level
  if (m$intercept) a0 <- as.numeric(.compensated_product(cbind(t(v), a0),
    matrix(c(m$shift, 1), ncol = 1L), numeric()))
  list(beta = B, a0 = a0)
}

# Recover in the original units. A basis coefficient can be very large.
# Form b_L - N_L v before adding the common level to avoid losing the
# contrast in two separate roundings. Audit the stored, rounded path.
.free_fit <- function(m, args, x, y, gamma, penalty, weights, call) {
  if (!m$limited && !is.null(args$warm_beta)) {
    # Warm starts arrive in the original coordinates. Convert the free
    # levels and leave their differences from the other slopes unchanged.
    a <- attr(args$warm_beta, "a0")
    b <- as.matrix(args$warm_beta)
    if (nrow(b) != ncol(x)) stop("warm_beta must have one row per predictor.", call. = FALSE)
    base <- b[m$A, , drop = FALSE]
    v <- .compensated_product(m$inverse, base, numeric())
    if (m$raw) {
      N <- m$N[m$L, , drop = FALSE]
      b[m$L, ] <- b[m$L, , drop = FALSE] - as.matrix(N %*% base) + as.matrix(N %*% v)
    }
    b[m$A, ] <- v
    if (m$intercept && !is.null(a)) attr(b, "a0") <- a + as.numeric(crossprod(m$constant, base) - crossprod(m$shift, v))
    args$warm_beta <- b
  }
  args$x <- m$x
  args$.free_checked <- TRUE
  mc <- penalty %in% c("genmcp", "groupfusedmcp")
  if (mc) {
    # Preserve the MCP knot and concavity. They depend on c / gamma,
    # where c is the mean curvature of the original design.
    w <- weights %||% rep(1, length(y))
    cc <- function(z) .mcp_mean_curvature(z, w, m$intercept, ncol(x))
    args$gamma <- gamma * cc(m$x) / cc(x)
    lower <- if (penalty == "groupfusedmcp" && m$intercept) 0 else 1
    if (!is.finite(args$gamma) || args$gamma <= lower) return(NULL)
  }
  f <- .call_by_name(".sparsenal_fit", args)
  f$call <- call
  spec <- f$fit_spec
  if (mc) {
    f$gamma <- gamma
    spec$gamma <- spec$resolved$penalty_parameters$gamma <- gamma
  }
  if (!m$raw) {
    xx <- x[, m$A, drop = FALSE]
    ss <- if (methods::is(xx, "sparseMatrix"))
      .sparse_standardize_inputs(xx, y, spec$standardize, weights) else
      standardize_inputs(xx, y, spec$standardize, weights)
    spec$scale[m$A] <- ss$scale
    spec$center[m$A] <- ss$center
    spec$resolved$scale <- spec$scale
    spec$resolved$center <- spec$center
  }
  .free_complete(m, f, spec, x, y, penalty)
}

.free_complete <- function(m, f, spec, x, y, penalty) {
  rec <- .free_back(m, f$beta, f$a0)
  B <- f$beta <- rec$beta
  f$a0 <- rec$a0
  if (startsWith(penalty, "groupfused")) f$df <- .groupfused_df(f$D, B, penalty == "groupfused") else
    f$df <- colSums(abs(B * spec$scale) > 1e-10)
  spec$free_recovery <- TRUE
  f$fit_spec <- spec
  eta <- .free_predict(x, B, f$a0)
  # Rounding the recovered slopes changes the intercept score. Minimize
  # in this one unpenalized direction again, with the slopes held fixed.
  if (m$intercept) {
    w <- spec$resolved$observation_weights
    use <- which(w > 0)
    y0 <- y[use]; w <- w[use]
    e <- eta[use, , drop = FALSE] + spec$resolved$offset[use]
    if (!spec$capability$family_code %in% c(0L, 3L, 7L)) {
      fs <- glm_family_spec(spec$family)
      span <- if (fs$code %in% c(6L, 8L, 9L, 11L, 13L, 16L, 22L))
        eta + spec$resolved$offset else e
      add <- vapply(seq_along(f$a0), function(j)
        .free_intercept(e[, j], y0, w, f$a0[j], fs, span[, j]), numeric(1))
    } else if (spec$family$family == "gaussian") add <- colSums(w * (y0 - e)) / sum(w) else
    if (spec$family$family == "poisson") add <- log(sum(w * y0) / colSums(w * exp(e))) else {
      add <- numeric(ncol(e))
      for (iter in seq_len(5L)) {
        mu <- stats::plogis(.sweep_cols(e, add, "+"))
        step <- colSums(w * (y0 - mu)) / colSums(w * mu * (1 - mu))
        step[!is.finite(step)] <- 0
        add <- add + step
        if (max(abs(step), 0) < 1e-14) break
      }
    }
    add[!is.finite(add)] <- 0
    f$a0 <- f$a0 + add
    eta <- .free_predict(x, B, f$a0)
  }
  if (spec$capability$family_code %in% c(6L, 8L, 9L, 11L, 13L, 16L, 22L)) {
    sign <- if (spec$capability$family_code == 6L) -1 else 1
    low <- apply(sign * (eta + spec$resolved$offset), 2L, min)
    outside <- is.finite(low) & low <= 0
    if (any(outside)) {
      f$a0[outside] <- f$a0[outside] + sign * (32 * .Machine$double.eps *
        (1 + abs(f$a0[outside])) - low[outside])
      eta <- .free_predict(x, B, f$a0)
    }
  }
  V <- if (m$raw) .free_contrasts(f$D, B)
  metrics <- .fit_objectives(f, spec, list(x = x, y = y), linear_predictor = eta, contrasts = V)
  tested <- .free_check(m, f, x, y, eta, metrics, contrasts = V)
  if (is.null(tested)) tested <- list(kkt = Inf, gap = Inf, stationarity = Inf,
                                       complementarity = Inf, feasibility = Inf)
  orig <- f$certified
  f$kkt <- pmax(f$kkt, tested$kkt)
  if (!is.null(f$kkt_stationarity)) {
    f$kkt_stationarity <- pmax(f$kkt_stationarity, tested$stationarity)
    f$kkt_complementarity <- pmax(f$kkt_complementarity, tested$complementarity)
    f$kkt_feasibility <- pmax(f$kkt_feasibility, tested$feasibility)
  }
  name <- if (!is.null(f$local_gap) || penalty %in% c("ssl", "mcp", "groupmcp",
    "genmcp", "groupfusedmcp") || grepl("twin", penalty, fixed = TRUE)) "local_gap" else "gap"
  native <- f[[name]] %||% rep(Inf, length(orig))
  # The native closed domain check returns NA when it only checks the
  # KKT equations. Use the new gap in addition to that check.
  if (spec$capability$bounded) native[is.na(native) & !is.nan(native)] <- 0
  f[[name]] <- pmax(native, tested$gap)
  for (nm in setdiff(names(metrics), "penalty")) f[[nm]] <- metrics[[nm]]
  f$penalty_value <- metrics$penalty
  if (!is.null(f$nulldev) && is.finite(f$nulldev) && f$nulldev > 0)
    f$dev.ratio <- 1 - metrics$deviance / f$nulldev
  passed <- is.finite(f$kkt) & is.finite(f[[name]]) & is.finite(f$objective) &
            f$kkt <= spec$tol & f[[name]] <= spec$tol
  for (nm in c("converged", "joint_converged", "coefficient_converged", "certified"))
    f[[nm]] <- f[[nm]] & passed
  f$joint_converged <- f$joint_converged & metrics$theta_converged
  if (penalty == "ssl" && is.null(spec$theta)) {
    f$converged <- f$converged & f$joint_converged
    f$certified <- f$certified & f$joint_converged
  }
  info <- .fit_diagnostic_table(f, spec, NULL)
  f$diagnostics[names(info)] <- info
  f$diagnostics$solver_route <- paste0(f$solver_algorithms,
     if (m$limited) "+free-QR-check" else "+free-QR")
  f$solver_route <- f$solver_algorithms <- f$diagnostics$solver_route
  f$stopping_reason <- f$diagnostics$stopping_reason
  if (any(orig & !passed)) warning(sprintf(
    if (m$limited) paste("Unpenalized directions differ at the scale of rounding.",
      "The original coefficients did not pass the certificate at %d of %d penalty values.",
      "Remove redundant columns or specify their common values exactly.") else
      "The certificate in the original coordinates failed at %d of %d penalty values. Inspect fit$certified.",
    sum(orig & !passed), length(orig)), call. = FALSE)
  f
}


# For a direct overlap or a formula, the solver sees centered columns
# and an analysis operator on its own scale. Undo this deterministic
# transformation first. At penalty n*lambda the reported MCP has slope
# n*lambda*w at zero and curvature n/gamma per squared contrast.
.free_outer <- function(f, m, x, y, D, scale, center, w, off, gamma,
                        ybar = 0, inp = NULL) {
  n <- nrow(x)
  penalty <- f$penalty
  f$D <- .as_dgC_matrix(D)
  f$beta <- as.matrix(f$beta) / scale
  if (!is.null(inp)) {
    return(.free_cox_recover(m, f, x, inp, gamma, penalty, inp$weights, sum(inp$weights)))
  }
  f$a0 <- f$a0 + ybar - as.numeric(crossprod(center, f$beta))
  spec <- f$fit_spec
  spec$resolved$observation_weights <- w %||% rep(1, n)
  spec$resolved$offset <- off %||% numeric(n)
  spec$gamma <- gamma
  if (penalty == "groupfusedmcp") {
    spec$curvature <- n
    spec$gamma_effective <- gamma
  }
  f$fit_spec <- spec
  .free_complete(m, f, spec, x, y, penalty)
}
