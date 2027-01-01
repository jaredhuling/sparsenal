# A common change of variables for nearly dependent unpenalized directions.
# For the separation of free and penalized coordinates in the full row rank
# generalized lasso see Tibshirani and Taylor (2011), section 3. Here the
# operator is left intact. For a basis N with D N = 0, select
# anchors A such that N[A, ] = I. In coordinates
# b = E_L d + N t, L the remaining rows, D b = D[, L] d. Replace t by
# T v, adding shift'v to the intercept if present. For a solver coefficient
# r we have v = r[A], d = r[L] - N[L, ] v. The transformed design must
# satisfy Xnew[, L] = X[, L] and Xnew N = X N T + 1 shift'. Thus D r = D b.
# The same identity holds for unpenalized coordinates and whole groups.
#
# Only the exceptional route forms the dense transformed design. Use the
# positive weight rows for rank, and include the intercept in the test.
.free_design <- function(x, penalty, D, gamma, dw, pf, groups, gw, alpha,
                         intercept, weights, family, dg = NULL, full_rows = FALSE,
                         cutoff = .Machine$double.eps^0.25, trend_ok = FALSE,
                         factor_design = TRUE) {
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
  id <- .free_screen(x, D, A, weights, intercept, n, p, cutoff)
  trend <- !length(id)
  if (trend) {
    if (!raw || !trend_ok) return(NULL)
    basis <- .free_trend_basis(D, n, weights, intercept)
    if (is.null(basis)) return(NULL)
    N <- basis$N
    A <- basis$A
    k <- length(A)
  } else {
    k <- max(id)
    A <- match(seq_len(k), id)
    N <- if (raw) Matrix::sparseMatrix(i = which(id > 0L), j = id[id > 0L], x = 1,
                                       dims = c(p, k))
  }
  ok <- if (is.null(weights)) seq_len(n) else which(weights > 0)
  # For an operator made of selections and pair differences, the
  # screen in free_product.cpp bounds k by 512. The bound on n*p
  # above also limits the size of each reconstructed design.
  if ((!raw || trend) && n * as.double(k) * p > 7.5e7) return(NULL)
  full <- raw && full_rows && length(ok) <= k + intercept
  if (!full && length(ok) < k + intercept) return(NULL)
  if (raw && any(D %*% N != 0)) return(NULL)
  if (full) {
    out <- .free_full_rows(x, N, ok, intercept)
    if (!is.null(out) || length(ok) < k + intercept) return(out)
  }
  B <- if (raw) as.matrix(x[ok, , drop = FALSE] %*% N) else as.matrix(x[ok, A, drop = FALSE])
  test <- function(M, required = FALSE) {
    center <- if (intercept) colMeans(M) else numeric(ncol(M))
    V <- if (intercept) .sweep_cols(M, center) else M
    q <- qr(V, LAPACK = TRUE)
    d <- abs(diag(q$qr))
    # At an eps^(1/4) ratio, squaring the design in normal equations
    # can lose half the working precision. This triggers a change of
    # basis only. It never declares a small column to be redundant.
    if (!all(is.finite(d)) || (!required && min(d) > cutoff *
        max(max(d), sqrt(nrow(M)), max(abs(M))))) return(NULL)
    list(q = q, d = d, center = center)
  }
  scan <- test(B)
  if (is.null(scan)) return(NULL)
  if (!is.null(family) && !(is.character(family) &&
      family %in% c("gaussian", "binomial", "poisson"))) {
    fs <- glm_family_spec(family)
    if (fs$code < 0L || !.family_eta_convex(fs)) return(NULL)
  }
  X <- as.matrix(x)
  multiply <- function(R, a) {
    if (trend) return(.free_trend_product(X, N, R, a))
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
  affine <- FALSE
  if (min(scan$d) <= 32 * .Machine$double.eps * max(1, scan$d)) {
    check_pairs <- penalty %in% c("sgl", "group") && isTRUE(alpha == 0) &&
      intercept && .is_gaussian_identity(family)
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
        if (check_pairs && j > 1L && !any(rel != 0)) {
          pair <- .free_affine(X, A, B, keep[keep < j], j)
          if (!is.null(pair)) {
            keep <- keep[keep != j]
            reduce[, j] <- 0
            reduce[pair$i, j] <- pair$scale
            constant[j] <- pair$shift
            affine <- TRUE
            next
          }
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
    # Centering and weighting may obscure an exact affine relation.
    # Use the verified basis in that case even when it is well conditioned.
    if (length(keep) < k) scan <- test(B[, keep, drop = FALSE], affine)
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
        if (length(keep) < length(perm)) scan <- test(B[, keep, drop = FALSE], affine)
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
  free <- C[ok, keep, drop = FALSE]
  if (intercept) free <- cbind(free, 1)
  # Omit the row subscript when all rows participate.
  design <- if (length(ok) == n) cbind(X[, L, drop = FALSE], free) else
    cbind(X[ok, L, drop = FALSE], free)
  if (!all(is.finite(design))) return(NULL)
  # An exact alias must not introduce a predictor. Check the rank
  # of the reconstructed free columns first. The penalized columns
  # need not be independent in a wide or rank deficient design.
  if (is.null(.free_qr(free))) return(NULL)
  # Defer the larger coefficient QR until the active groups are known.
  # Huber projections restrict the design to the current interior
  # rows. A factorization of the full design is then unnecessary.
  fac <- if (raw && factor_design) .free_qr(design)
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

  list(x = X, N = N, trend = trend, limited = limited, keep = keep, constant = constant,
       T = T, inverse = inverse, shift = shift, A = A, L = L, fac = fac, ok = ok,
       intercept = intercept, raw = raw, design = design, affine = affine)
}

# Two columns can be proportional even when a third differs from
# their span by rounding. A pivoted QR may express both members of
# the pair through that third column. Verify the pair separately.
.free_affine <- function(X, A, B, idx, j) {
  if (!length(idx)) return(NULL)
  b <- B[, j]
  lo <- which.min(b)
  hi <- which.max(b)
  dy <- b[hi] - b[lo]
  if (!is.finite(dy) || dy == 0) return(NULL)
  dx <- B[hi, idx] - B[lo, idx]
  # Three rows propose pairs. Only an exactly zero compensated
  # residual on every input row, including rows of weight zero,
  # permits a reduction. Try both orders since 1/3 is rounded.
  mid <- which.min(abs(b - (b[lo] + dy / 2)))
  left <- dx * (b[mid] - b[lo])
  right <- dy * (B[mid, idx] - B[lo, idx])
  pick <- which(dx != 0 & abs(left - right) <= 1e-7 * pmax(abs(left), abs(right)))
  for (h in pick) {
    i <- idx[h]
    Z <- X[, A[c(i, j)], drop = FALSE]
    for (r in list(c(-dy / dx[h], 1), c(-1, dx[h] / dy))) {
      if (!all(is.finite(r)) || any(r == 0)) next
      a <- .compensated_product(Z[1, , drop = FALSE], matrix(r), 0)[1]
      slope <- -r[1] / r[2]
      shift <- a / r[2]
      if (!is.finite(slope) || !is.finite(shift)) next
      d <- .compensated_product(Z, matrix(r), -a)
      if (all(is.finite(d) & d == 0))
        return(list(i = i, scale = slope, shift = shift))
    }
  }
  NULL
}

.free_qr <- function(H) {
  if (nrow(H) < ncol(H)) return(NULL)
  q <- qr(H, LAPACK = TRUE)
  d <- abs(diag(q$qr))
  if (all(is.finite(d)) && min(d) > 1e-7 * max(1, max(d))) q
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
  if (!inherits(D, "dgCMatrix")) D <- .as_dgC_matrix(D)
  i <- D@i + 1L
  j <- rep.int(seq_len(ncol(D)), diff(D@p))
  v <- D@x
  b <- as.matrix(b)
  out <- matrix(0, nrow(D), ncol(b))
  counts <- tabulate(i, nrow(D))
  if (any(counts > 2L)) {
    if (ncol(D) <= 128L && nrow(D) <= 512L)
      return(.compensated_product(as.matrix(D), b, numeric()))
    return(as.matrix(D %*% b))
  }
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

# If several inactive groups share coefficients, their multipliers
# need not be unique. Project the score equations onto the range of M'
# and minimize squared distance to the product of balls in ker(M').
# For each ball the gradient of half the squared distance is the
# displacement from the radial projection. This only proposes a candidate.
.free_overlap_trial <- function(DL, grad, z, active, id, rad, norm) {
  rows <- which(!active[id] & rad[id] > 0)
  if (!length(rows) || length(rows) > 256L) return(z)
  M <- DL[rows, , drop = FALSE]
  a <- qr(M, LAPACK = TRUE)
  d <- abs(diag(a$qr))
  rank <- sum(d > 1e-10 * max(1, d))
  if (!rank || rank == nrow(M)) return(z)
  Q <- qr.Q(a, complete = TRUE)
  N <- Q[, -seq_len(rank), drop = FALSE]
  ind <- seq_len(rank)
  rhs <- -(grad + as.numeric(crossprod(DL, z)))[a$pivot[ind]]
  b <- z[rows] + as.numeric(Q[, ind, drop = FALSE] %*%
    backsolve(qr.R(a)[ind, ind, drop = FALSE], rhs, transpose = TRUE))
  if (any(!is.finite(b))) return(z)
  trial <- function(v, derivative = FALSE) {
    z[rows] <- b + as.numeric(N %*% v)
    n <- norm(z)
    excess <- pmax(n - rad, 0)
    if (!derivative) return(0.5 * sum(excess^2))
    diff <- z[rows] * (excess / pmax(n, .Machine$double.xmin))[id[rows]]
    as.numeric(crossprod(N, diff))
  }
  ans <- tryCatch(stats::optim(numeric(ncol(N)), trial,
     function(v) trial(v, TRUE), method = "BFGS",
     control = list(maxit = 60L, reltol = 1e-12)), error = function(e) NULL)
  if (is.null(ans) || !is.finite(ans$value)) return(z)
  z[rows] <- b + as.numeric(N %*% ans$par)
  z
}

# Each row must select a distinct column with coefficient 1 or -1.
# After taking one level per component this includes disjoint differences.
.free_signed_rows <- function(J) {
  at <- which(J != 0, arr.ind = TRUE, useNames = FALSE)
  if (nrow(at) != nrow(J) || anyDuplicated(at[, 1]) || anyDuplicated(at[, 2]) ||
      any(abs(J[at]) != 1)) return(NULL)
  idx <- match(seq_len(nrow(J)), at[, 1])
  list(col = at[idx, 2], sign = J[at][idx])
}

# A Euclidean projection may put a canonical GLM dual mean outside
# its domain. Retry H' du + J' dz = error with no cost for changing
# inactive multipliers. Eliminate dz by projecting on ker(J).
# Among those solutions minimize sum(du_i^2 / (w_i V(mu_i))), the
# quadratic term of the likelihood gap up to a constant. If a mean
# crosses its boundary, hold that score fixed in the next solve.
# Every candidate still needs the original feasibility and gap checks.
.free_dual_change <- function(H, J, error, u, y, w, mu, binary) {
  k <- ncol(H); n <- nrow(H)
  if (k > 512L || !nrow(J) || nrow(J) >= k || n + nrow(J) < k) return(NULL)
  # For signed coordinate rows, ker(J) consists of the remaining
  # coordinates. No orthogonal completion or matrix product is needed.
  pick <- .free_signed_rows(J)
  if (!is.null(pick)) {
    A <- H[, -pick$col, drop = FALSE]
    rhs <- error[-pick$col]
  } else {
    Q <- qr(t(J), LAPACK = TRUE)
    if (!isTRUE(rcond(qr.R(Q)) > 1e-10)) return(NULL)
    Z <- qr.Q(Q, complete = TRUE)[, -(seq_len(nrow(J))), drop = FALSE]
    A <- H %*% Z
    rhs <- as.numeric(crossprod(Z, error))
  }
  variance <- if (binary) mu * (1 - mu) else mu
  s <- sqrt(w * variance)
  if (!all(is.finite(s))) return(NULL)
  for (it in seq_len(5L)) {
    if (sum(s > 0) < ncol(A)) return(NULL)
    adj <- qr(A * s, LAPACK = TRUE)
    R <- qr.R(adj)
    if (!isTRUE(rcond(R) > 1e-10)) return(NULL)
    du <- s * qr.qy(adj, c(backsolve(R, rhs[adj$pivot], transpose = TRUE),
                           numeric(n - ncol(A))))
    a <- y + (u + du) / w
    if (!all(is.finite(a))) return(NULL)
    bad <- a < 0 | (binary & a > 1)
    if (!any(bad)) {
      rem <- as.numeric(error - crossprod(H, du))
      dz <- if (is.null(pick)) qr.coef(Q, rem) else rem[pick$col] * pick$sign
      if (!all(is.finite(dz))) return(NULL)
      return(list(delta = du, dz = dz))
    }
    if (!any(s[bad] > 0)) return(NULL)
    s[bad] <- 0
  }
  NULL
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
  code <- spec$capability$family_code %||% -1L
  if (!code %in% c(0L, 3L, 7L)) full <- eta + spec$resolved$offset
  if (length(pos) < length(y)) {
    y <- y[pos]
    eta <- eta[pos, , drop = FALSE]
  }
  if (any(spec$resolved$offset != 0)) eta <- eta + spec$resolved$offset[pos]
  other <- is.null(loss) && !code %in% c(0L, 3L, 7L)
  if (other) {
    fs <- glm_family_spec(spec$family)
    U <- w * matrix(.free_score(as.numeric(eta), rep(y, ncol(eta)), fs), nrow(eta))
  } else if (is.null(loss)) {
    mu <- switch(fam, gaussian = eta, binomial = stats::plogis(eta), poisson = exp(eta))
    U <- w * (mu - y)
  } else U <- loss$score
  bounded <- isTRUE(spec$capability$bounded)
  p <- ncol(x); nl <- ncol(U)
  large <- !raw && !bounded && is.null(loss) && !other && p >= 32L &&
    nrow(H) >= ncol(H) && nl >= 4L && length(U) * as.double(p) >= 1e5 &&
    length(U) <= 1e6
  gr <- if (large) .dense_crossprod(H, U) else crossprod(H, U)
  q <- m$fac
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
    DL <- if (prod(as.double(dim(f$D))) <= 1e5)
      as.matrix(f$D)[, L, drop = FALSE] else as.matrix(f$D[, L, drop = FALSE])
    init <- matrix(0, nrow(DL), nl)
    if (length(L)) {
      if (length(L) > sum(usable)) return(NULL)
      M <- DL[usable, , drop = FALSE]
      pick <- if (nrow(M) == ncol(M)) .free_signed_rows(M)
      if (!is.null(pick)) {
        # A signed permutation is its own inverse transpose.
        init[usable, ] <- -gr[pick$col, , drop = FALSE] * pick$sign
      } else {
        qrD <- qr(M, LAPACK = TRUE)
        RD <- qr.R(qrD)
        if (!isTRUE(rcond(RD) > 1e-10)) return(NULL)
        score <- gr
        if (!is.null(m$before) && !is.null(q)) {
          e <- m$before[pos, , drop = FALSE] + spec$resolved$offset[pos]
          mu0 <- switch(fam, gaussian = e, binomial = stats::plogis(e), poisson = exp(e))
          if (all(is.finite(mu0))) score <- crossprod(H, w * (mu0 - y))
        }
        init[usable, ] <- qr.Q(qrD) %*% backsolve(RD, -score[qrD$pivot, , drop = FALSE], transpose = TRUE)
      }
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
  if (large) {
    # The original and transformed designs agree on the penalized columns.
    G <- matrix(0, p, nl)
    G[L, ] <- gr[seq_along(L), , drop = FALSE]
    G[m$A, ] <- .dense_crossprod(x[pos, m$A, drop = FALSE], U)
  } else {
    original <- if (length(pos) == nrow(x)) x else x[pos, , drop = FALSE]
    G <- as.matrix(Matrix::crossprod(original, U))
  }
  if (!raw) G <- (G - tcrossprod(spec$center, colSums(U))) / scale
  # Use one matrix of group norms or one vector of norms with the
  # same radius calculation. All products retain the original scaling.
  radius <- function(t, j) {
    l <- lam[j]
    if (is.matrix(t)) l <- matrix(rep(l, each = nrow(t)), nrow(t))
    rad <- loss$radius %||% (l * (1 - ridge) * gw)
    if (mcp) rad <- pmax(rad - curvature * t / gamma, 0)
    if (ridge > 0) rad <- rad + l * ridge * gw * t / unit
    if (twin) rad <- rad * .ncg_twin_rhop(t, spec$tau, as.integer(endsWith(pen, ".b")))
    if (pen == "ssl") {
      th <- f$theta[j]; l1 <- f$lambda1
      post <- stats::plogis(stats::qlogis(th) + log(l1 / l) + (l - l1) * gw * t)
      rad <- gw * (l1 * post + l * (1 - post)) / nrow(x)
    }
    rad
  }
  # Limit the size of each matrix of scores to a million entries.
  # Any failed prerequisite or nonfinite column uses the scalar checks.
  if (nl >= 4L && !raw && nrow(H) >= ncol(H) && is.null(loss) && !other &&
      !bounded && !any(exclude) && pen != "ssl" && length(U) <= 1e6 &&
      all(is.finite(V)) && all(is.finite(U)) && all(is.finite(init)) &&
      all(is.finite(metrics$objective) & metrics$objective > 0) &&
      (is.null(g) || all(tabulate(id, length(gw)) > 0))) {
    block <- .free_coef_block(H, gr, G, V, init, U, mu, eta, y, w,
        spec$resolved$offset[pos], L, scale, g, id, radius, metrics$objective, fam, m$intercept,
        large, spec$tol)
    if (!is.null(block)) return(block)
  }
  if (large) {
    # If the reduced system cannot certify the path, repeat the
    # products with exactly the arithmetic used for individual points.
    gr <- crossprod(H, U)
    init[L, ] <- -gr[seq_along(L), , drop = FALSE] / scale[L]
    G <- as.matrix(Matrix::crossprod(x[pos, , drop = FALSE], U))
    G <- (G - tcrossprod(spec$center, colSums(U))) / scale
  }
  if (!raw && is.null(loss)) q <- .free_qr(H)
  R <- if (is.null(loss) && !is.null(q)) qr.R(q)
  absH <- NULL
  limit <- 8 * .Machine$double.eps * nrow(H)
  previous <- NULL
  witness <- NULL
  # If the active derivatives are incompatible with duplicate columns,
  # a feasible multiplier can still certify a norm or the touching MCP
  # majorant. Charge the loss of complementarity in the original gap.
  retry <- raw && is.null(q) && (is.null(loss) || fam == "cox") && !bounded && !other &&
    pen %in% c("groupfused", "groupfusedmcp") && !any(exclude) &&
    ncol(H) <= 512L && (nrow(H) + nrow(DL)) * as.double(ncol(H)) <= 2e6
  for (pass in seq_len(if (retry) 2L else 1L)) for (j in seq_len(nl)) {
    if (pass == 2L && is.finite(gap[j]) && is.finite(kkt[j])) next
    if (code == 6L && !isTRUE(all(full[, j] < 0))) next
    if (code %in% c(8L, 9L, 11L, 13L, 16L, 22L) && !isTRUE(all(full[, j] > 0))) next
    v <- V[, j]; t <- norm(v); u <- U[, j]; l <- lam[j]
    if (!all(is.finite(c(v, u, t, l, init[, j])))) next
    rad <- radius(t, j)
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
    # Rounding a large polynomial can move a zero difference by
    # several ulps. Use this only to propose the dual vector. All
    # residuals and the gap below use the actual returned contrasts.
    if (isTRUE(m$trend))
      active <- t > max(spec$tol, 16 * .Machine$double.eps * max(abs(B[, j])))
    on <- active[id]
    z[exclude[id]] <- init[exclude[id], j]
    z[on] <- rad[id[on]] * (v[on] / t[id[on]])
    if (!is.null(m$contrasts) && !is.null(q) && !is.null(g)) {
      v0 <- m$contrasts[, j]
      t0 <- norm(v0)
      # For a small active group the direction can change even if
      # its norm is stable. Prefer the original direction provided
      # it still satisfies the normal equation at the returned fit.
      trial <- rad[id] * v0 / pmax(t0[id], .Machine$double.xmin)
      size <- norm(v + trial)
      res <- norm(v - (v + trial) * pmax(0, 1 - rad / pmax(size, .Machine$double.xmin))[id])
      use <- on & is.finite(res[id]) & t0[id] > 0 & res[id] <= spec$tol
      z[use] <- trial[use]
    }
    if (raw && !bounded && sum(usable) > length(L) && !any(exclude))
      z <- .free_multipliers(DL, gr[seq_along(L), j], z, active, id, rad, norm)
    if (pass == 2L && sum(usable) > length(L)) {
      z <- .free_overlap_trial(DL, gr[seq_along(L), j], z, active, id, rad, norm)
      z <- z * pmin(1, rad / pmax(norm(z), .Machine$double.xmin))[id]
    }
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
      if (pass == 2L) {
        trial <- .free_cox_trial(H, DL, z, rad, id, active, norm)
        if (is.null(trial)) next
        z <- trial$z
        ix <- trial$ix
        Dz <- as.numeric(Matrix::crossprod(f$D, z))
        goal[seq_along(L)] <- -Dz[L]
        step <- loss$step(j, H[, ix, drop = FALSE], (goal - gr[, j])[ix])
      } else step <- loss$step(j, H, goal - gr[, j])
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
      move <- which((!on | pass == 2L) & (rad[id] > 0 | exclude[id]))
      if (!length(move) || (pass == 1L && nrow(H) + length(move) < ncol(H))) next
      # Consecutive points with the same movable rows share this QR.
      # On a retry let the loss score absorb more of the error
      # so an active group stays close to its prescribed derivative.
      weight <- if (pass == 1L) 1 else ifelse(on[move], 0.01, 1)
      if (pass == 2L || !identical(previous, move)) {
        J <- matrix(0, length(move), ncol(H))
        if (raw) J[, seq_along(L)] <- DL[move, , drop = FALSE] else
          J[cbind(seq_along(move), match(move, L))] <- scale[move]
        adj <- qr(rbind(H, J * weight), LAPACK = TRUE)
        diagR <- abs(diag(adj$qr))
        rank <- sum(diagR >= 1e-10 * max(1, max(diagR)))
        keep <- seq_len(rank)
        RA <- qr.R(adj)[keep, keep, drop = FALSE]
        previous <- move
      }
      # Solve an independent subset and check all equations below.
      if (!rank || (pass == 1L && rank < ncol(H))) next
      err <- (goal - gr[, j])[adj$pivot[keep]]
      step <- qr.qy(adj, c(backsolve(RA, err, transpose = TRUE),
                           numeric(nrow(adj$qr) - rank)))
      delta <- step[seq_len(nrow(H))]
      dz <- weight * step[nrow(H) + seq_along(move)]
      if (pass == 1L && !gauss && !other && !bounded) {
        a <- y + (u + delta) / w
        binary <- fam == "binomial"
        if (!all(is.finite(a))) next
        if (any(a < 0 | (binary & a > 1))) {
          trial <- .free_dual_change(H, J, goal - gr[, j], u, y, w, mu[, j], binary)
          if (is.null(trial)) next
          delta <- trial$delta
          dz <- trial$dz
        }
      }
      z[move] <- z[move] + dz
      size <- norm(z)
      if (pass == 2L) {
        # Common scaling preserves H' d + J' z = 0.
        posrad <- rad > 0
        factor <- max(1, size[posrad] / rad[posrad]) * (1 + 8 * .Machine$double.eps)
        if (!is.finite(factor)) next
        delta <- (u + delta) / factor - u
        z <- z / factor
      } else {
        inactive <- !active & !exclude
        if (any(size[inactive] > rad[inactive] + 1e-12 * pmax(1, rad[inactive]))) next
        over <- inactive & size > rad
        if (any(over)) {
          shrink <- rep(1, length(rad))
          shrink[over] <- rad[over] / size[over]
          z <- z * shrink[id]
        }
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
    if (any(!is.finite(rem))) next
    # The bound below is at least limit for every coordinate.
    if (any(abs(rem) > limit)) {
      if (is.null(absH)) absH <- abs(H)
      rscale <- as.numeric(crossprod(absH, abs(dual))) + abs(goal)
      if (any(abs(rem) > limit * pmax(1, rscale))) next
    }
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
      cs <- loss$scale %||% .robust_column_scale(x, spec$resolved$observation_weights)
      scaled <- max(abs(station) / cs, ig)
      witness <- list(z = z, dual = dual, slack = slack, equality = max(abs(rem)),
                      raw_stationarity = max(abs(station), ig), scaled = scaled,
                      ball = max(0, norm(z) - abs(rad)))
      stat[j] <- scaled / (1 + max(abs(G[, j]) / cs, ig))
    }
    kkt[j] <- max(stat[j], comp[j], feas[j], boundary, slack / (1 + denom))
  }
  out <- c(list(kkt = kkt, gap = gap, stationarity = stat, complementarity = comp,
                feasibility = feas), witness)
  # With dependent active columns there need not be a loss score
  # attaining every prescribed derivative. A feasible score still
  # gives a bound for a convex norm. Retry only undecided points.
  if (is.null(q) && !raw && is.null(loss) && !other && !bounded &&
      pen %in% c("lasso", "sgl", "group") && ridge == 0 && !any(exclude) &&
      length(L) && all(gw[id[L]] > 0) && all(is.finite(scale) & scale > 0)) {
    failed <- which(!is.finite(gap) | !is.finite(kkt))
    if (length(failed)) {
      project <- .free_project_scores(H, U[, failed, drop = FALSE], w, L, scale, g, id,
                      outer(gw, lam[failed]), V[, failed, drop = FALSE],
                      G[, failed, drop = FALSE], mu[, failed, drop = FALSE],
                      eta[, failed, drop = FALSE], y, spec$resolved$offset[pos],
                      metrics$objective[failed], fam, m$intercept)
      if (!is.null(project)) {
        ok <- which(project$kkt <= spec$tol & project$gap <= spec$tol)
        for (name in names(project)) out[[name]][failed[ok]] <- project[[name]][ok]
      }
    }
  }
  out
}

# For the unpenalized columns C, project u/sqrt(w) off sqrt(w) C.
# Then C' d = 0 for d = sqrt(w) times the residual. For a coefficient
# penalty the penalized equations determine z from d. Scale d and z
# together just enough to fit every group ball. The complementarity
# cost of a multiplier in the interior is included in the bound.
.free_project_scores <- function(H, U, w, L, scale, g, id, rad, V, G, mu, eta, y,
                                 off, denominator, fam, intercept) {
  if (!all(is.finite(U)) || !all(is.finite(V)) || !all(is.finite(rad) & rad >= 0) ||
      !all(is.finite(denominator) & denominator > 0) || any(w <= 0)) return(NULL)
  ip <- seq_along(L)
  sw <- sqrt(w)
  q <- .free_qr(sw * H[, -ip, drop = FALSE])
  if (is.null(q)) return(NULL)
  Q <- qr.Q(q)
  dual <- U - sw * (Q %*% crossprod(Q, U / sw))
  z <- matrix(0, nrow(V), ncol(V))
  z[L, ] <- -crossprod(H[, ip, drop = FALSE], dual) / scale[L]
  if (!all(is.finite(z))) return(NULL)
  size <- if (is.null(g)) abs(z) else sqrt(rowsum(z^2, id, reorder = TRUE))
  scale_by <- vapply(seq_len(ncol(V)), function(j) {
    pos <- rad[, j] > 0
    max(1, size[pos, j] / rad[pos, j])
  }, numeric(1))
  if (!all(is.finite(scale_by))) return(NULL)
  scale_by <- scale_by * (1 + 8 * .Machine$double.eps)
  dual <- .sweep_cols(dual, scale_by, "/")
  z <- .sweep_cols(z, scale_by, "/")
  goal <- matrix(0, ncol(H), ncol(V))
  goal[ip, ] <- -scale[L] * z[L, , drop = FALSE]
  .free_coef_bound(H, dual, dual - U, z, goal, crossprod(H, dual), G, V, U, mu, eta,
                   y, w, off, g, id, rad, denominator, fam, intercept)
}

# Loss and penalty scores for a full rank coefficient design.
# Column j is the check at lambda[j]. The QR factor, groups and
# column scales are common to the block. The active groups need not be.
.free_coef_block <- function(H, gr, G, V, init, U, mu, eta, y, w, off, L,
                             scale, g, id, radius, denominator, fam, intercept, large, tol) {
  n <- nrow(H)
  nl <- ncol(V)
  group_sum <- function(x) if (is.null(g)) x else rowsum(x, id, reorder = TRUE)
  size <- function(x) if (is.null(g)) abs(x) else sqrt(group_sum(x^2))
  by_row <- function(x) if (is.null(g)) x else x[id, , drop = FALSE]
  t <- size(V)
  rad <- radius(t, seq_len(nl))
  if (!all(is.finite(rad)) || !all(is.finite(t))) return(NULL)
  pos <- pmax(rad, 0)
  # Clip inactive multipliers to their balls. For active groups use
  # the exact derivative, including any negative slope of TWIN.
  zn <- size(init)
  z <- init * by_row(pmin(pos / pmax(zn, .Machine$double.xmin), 1))
  by_t <- by_row(t)
  nz <- by_t > 0
  z[nz] <- by_row(rad)[nz] * (V[nz] / by_t[nz])
  if (!all(is.finite(z))) return(NULL)

  goal <- matrix(0, ncol(H), nl)
  goal[seq_along(L), ] <- -scale[L] * z[L, , drop = FALSE]
  # Every group inactive throughout the path can take its multiplier
  # directly from the corrected score, provided the entire vector stays
  # inside its ball. Keep any group already touching the boundary.
  omit <- integer()
  if (large) {
    inside <- rowSums(t > 0 | zn >= pos) == 0L
    drop <- which(inside[id[L]])
    if (length(drop) > ncol(H) / 3) omit <- drop
  }
  limit <- 8 * .Machine$double.eps * n
  error <- goal - gr
  if (!all(is.finite(error))) return(NULL)
  # Sometimes the penalized scores already satisfy their equations
  # to roundoff. Project onto the free columns first. The full score
  # check below still includes every penalized column. If the small
  # projection disturbs a score, solve the coupled equations.
  small <- large && max(abs(error)) <= limit
  repeat {
    keep <- if (small) seq.int(length(L) + 1L, ncol(H)) else
      if (length(omit)) setdiff(seq_len(ncol(H)), omit) else seq_len(ncol(H))
    q <- .free_qr(if (length(keep) < ncol(H)) H[, keep, drop = FALSE] else H)
    if (is.null(q)) return(NULL)
    rhs <- error[keep[q$pivot], , drop = FALSE]
    change <- backsolve(qr.R(q), rhs, transpose = TRUE)
    delta <- qr.qy(q, rbind(change, matrix(0, n - length(keep), nl)))
    dual <- U + delta
    if (!all(is.finite(dual))) return(NULL)
    score <- if (large) .dense_crossprod(H, dual) else crossprod(H, dual)
    if (!small || isTRUE(all(abs(score - goal) <= limit))) break
    small <- FALSE
  }
  if (length(omit)) {
    rows <- L[omit]
    z[rows, ] <- -score[omit, , drop = FALSE] / scale[rows]
    if (!all(is.finite(z)) || any(size(z)[inside, , drop = FALSE] > pos[inside, , drop = FALSE]))
      return(NULL)
    goal[omit, ] <- -scale[rows] * z[rows, , drop = FALSE]
  }
  out <- .free_coef_bound(H, dual, delta, z, goal, score, G, V, U, mu, eta, y, w, off,
                          g, id, rad, denominator, fam, intercept, t, pos)
  if (large && !isTRUE(all(out$kkt <= tol & out$gap <= tol))) return(NULL)
  out
}

.free_coef_bound <- function(H, dual, delta, z, goal, score, G, V, U, mu, eta, y, w, off,
                             g, id, rad, denominator, fam, intercept,
                             t = NULL, pos = pmax(rad, 0)) {
  nl <- ncol(V)
  limit <- 8 * .Machine$double.eps * nrow(H)
  group_sum <- function(x) if (is.null(g)) x else rowsum(x, id, reorder = TRUE)
  size <- function(x) if (is.null(g)) abs(x) else sqrt(group_sum(x^2))
  by_row <- function(x) if (is.null(g)) x else x[id, , drop = FALSE]
  maximum <- function(x) vapply(seq_len(nl), function(j) max(x[, j], 0), numeric(1))
  if (is.null(t)) t <- size(V)
  rem <- abs(score - goal)
  if (!all(is.finite(rem)) || !all(is.finite(dual))) return(NULL)
  if (any(rem > limit) &&
      any(rem > limit * pmax(crossprod(abs(H), abs(dual)) + abs(goal), 1))) return(NULL)
  if (fam == "gaussian") fy <- 0.5 * colSums(delta^2 / w) else {
    a <- y + dual / w
    if (!all(is.finite(a)) || any(a < 0 | mu <= 0) ||
        (fam == "binomial" && any(a > 1 | mu >= 1))) return(NULL)
    kl <- function(r, s) {
      val <- s - r; use <- r > 0
      val[use] <- val[use] + r[use] * log(r[use] / s[use])
      pmax(val, 0)
    }
    h <- kl(a, mu)
    if (fam == "binomial") h <- h + kl(1 - a, 1 - mu)
    fy <- colSums(w * h)
  }
  charge <- abs(colSums(dual * (eta - off)) + colSums(z * V))
  slack <- colSums(pmax(rad * t - group_sum(z * V), 0))
  gap <- (fy + slack + charge) / denominator
  station <- sqrt(colSums((G + z)^2))
  if (intercept) station <- pmax(station, abs(colSums(U)))
  stat <- station / (1 + maximum(abs(V)))
  normal <- size(V - (V + z) * by_row(pmax(1 - pos / pmax(size(V + z), .Machine$double.xmin), 0)))
  normal[rad < 0] <- 0
  comp <- maximum(normal / (1 + t))
  feas <- maximum((size(z) - abs(rad)) / (1 + abs(rad)))
  kkt <- pmax(stat, comp, feas, slack / (1 + denominator))
  if (anyNA(kkt) || anyNA(gap)) return(NULL)
  list(kkt = unname(kkt), gap = unname(gap), stationarity = unname(stat),
       complementarity = unname(comp), feasibility = unname(feas))
}

.free_back <- function(m, beta, a0) {
  B <- as.matrix(beta)
  if (m$limited) return(list(beta = B, a0 = a0))
  v <- B[m$A, , drop = FALSE]
  level <- .compensated_product(m$T, v, numeric())
  if (m$raw) {
    remain <- m$N[m$L, , drop = FALSE]
    if (isTRUE(m$trend)) {
      B <- .compensated_product(cbind(diag(nrow(B)), m$N, -m$N),
                                rbind(B, level, v), numeric())
    } else {
      B[m$L, ] <- B[m$L, , drop = FALSE] - as.matrix(remain %*% v) + as.matrix(remain %*% level)
    }
  }
  B[m$A, ] <- level
  if (isTRUE(m$trend)) B <- .free_trend_round(m, B, as.matrix(beta))
  if (m$intercept) a0 <- as.numeric(.compensated_product(cbind(t(v), a0),
    matrix(c(m$shift, 1), ncol = 1L), numeric()))
  list(beta = B, a0 = a0)
}

# Apply the same change of coordinates to an optional starting point
# and to the curvature of an analysis MCP penalty. A single fit can
# then use the usual path construction and stopping rules.
.free_inputs <- function(m, x, y, warm_beta, gamma, penalty, weights) {
  if (!m$limited && !is.null(warm_beta)) {
    # Warm starts arrive in the original coordinates. Convert the free
    # levels and leave their differences from the other slopes unchanged.
    a <- attr(warm_beta, "a0")
    b <- as.matrix(warm_beta)
    if (nrow(b) != ncol(x)) stop("warm_beta must have one row per predictor.", call. = FALSE)
    base <- b[m$A, , drop = FALSE]
    v <- .compensated_product(m$inverse, base, numeric())
    if (m$raw) {
      N <- m$N[m$L, , drop = FALSE]
      if (isTRUE(m$trend)) {
        b <- .compensated_product(cbind(diag(nrow(b)), m$N, -m$N),
                                  rbind(b, v, base), numeric())
      } else {
        b[m$L, ] <- b[m$L, , drop = FALSE] - as.matrix(N %*% base) + as.matrix(N %*% v)
      }
    }
    b[m$A, ] <- v
    if (m$intercept && !is.null(a)) attr(b, "a0") <- a + as.numeric(crossprod(m$constant, base) - crossprod(m$shift, v))
    warm_beta <- b
  }
  mc <- penalty %in% c("genmcp", "groupfusedmcp")
  if (mc) {
    # Preserve the MCP knot and concavity. They depend on c / gamma,
    # where c is the mean curvature of the original design.
    w <- weights %||% rep(1, length(y))
    cc <- function(z) .mcp_mean_curvature(z, w, m$intercept, ncol(x))
    gamma <- gamma * cc(m$x) / cc(x)
    lower <- if (penalty == "groupfusedmcp" && m$intercept) 0 else 1
    if (!is.finite(gamma) || gamma <= lower) return(NULL)
  }
  list(warm_beta = warm_beta, gamma = gamma)
}

# Recover after path truncation. The original design and response
# precede the transformations for any observation weights and offsets.
.free_finish <- function(m, f) {
  x <- m$original
  y <- m$response
  spec <- f$fit_spec
  weights <- spec$weights
  penalty <- spec$penalty
  if (penalty %in% c("genmcp", "groupfusedmcp")) {
    f$gamma <- m$gamma
    spec$gamma <- spec$resolved$penalty_parameters$gamma <- m$gamma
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
  if (isTRUE(m$trend) && !m$limited) {
    m$contrasts <- .free_contrasts(f$D, f$beta)
    # The gradient evaluated before the large levels are rounded gives
    # a more accurate estimate of the inactive multipliers. The gap,
    # stationarity and normal equations still use the returned solution.
    m$before <- .free_predict(m$x, f$beta, f$a0)
  }
  rec <- .free_back(m, f$beta, f$a0)
  B <- f$beta <- rec$beta
  f$a0 <- rec$a0
  if (startsWith(penalty, "groupfused")) {
    if (!isTRUE(m$trend)) f$df <- .groupfused_df(f$D, B, penalty == "groupfused")
  } else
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
    e <- if (length(use) == nrow(eta)) eta else eta[use, , drop = FALSE]
    if (any(spec$resolved$offset != 0)) e <- e + spec$resolved$offset[use]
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
    a <- f$a0 + add
    if (!identical(a, f$a0)) eta <- .free_predict(x, B, a)
    f$a0 <- a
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
  if (isTRUE(m$trend) && startsWith(penalty, "groupfused"))
    f$df <- colSums(abs(V) > 1e-8)
  # With a strictly separating direction in ker(D), increasing that
  # direction lowers every binary loss without changing the penalty.
  # Test only actual binary responses. Offsets are not part of the ray.
  if (m$raw && isTRUE(spec$capability$family_code == 3L) &&
      all(y[m$ok] %in% c(0, 1))) {
    free <- which(colSums(abs(V)) == 0)
    if (length(free)) {
      margin <- (2 * y[m$ok] - 1) * eta[m$ok, free, drop = FALSE]
      size <- abs(as.matrix(x[m$ok, , drop = FALSE])) %*% abs(B[, free, drop = FALSE])
      bound <- 8 * .Machine$double.eps * ncol(x) * .sweep_cols(size, 1 + abs(f$a0[free]), "+")
      if (any(colSums(is.finite(margin) & margin > bound) == length(m$ok), na.rm = TRUE))
        stop("The unpenalized directions separate the two classes. No finite logistic fit exists.",
             call. = FALSE)
    }
  }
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
