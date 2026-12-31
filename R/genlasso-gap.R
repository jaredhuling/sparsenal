# Duality-gap certificate for the convex generalized lasso.
#
# Gaussian objective, on the raw scale and with no intercept (R/fit.R):
#   F(beta) = 1/2 ||b - A beta||^2 + lam (gamma ||beta||_1 + ||D beta||_1),
# A = x (b = y), or A = I (denoising), or A = diag(sqrt(w)), b = sqrt(w) y
# (weighted denoising). Write K = [I; D] with box weights gamma lam on the
# first p rows and lam on the others (gamma = 0: K = D). The group fused
# lasso replaces lam ||D beta||_1 by lam sum_g w_g ||(D beta)_g||_2 and the
# boxes of z2 by balls (helpers .gl_* below); every step holds for both.
#
# Weak duality. For any theta in R^n and any (z1, z2) with |z1| <= gamma lam,
# |z2| <= lam and A'theta = z1 + D'z2, every beta' satisfies, by Hoelder
# (lam gamma |beta'_j| >= z1_j beta'_j, lam |(D beta')_i| >= z2_i (D beta')_i),
#   F(beta') >= 1/2 ||b - A beta'||^2 + theta'A beta'
#            >= min_v {1/2 ||b - v||^2 + theta'v} = theta'b - 1/2 ||theta||^2 =: G(theta),
# so F(beta) - F* <= F(beta) - G(theta) for every such dual point.
#
# The gap at a dual point of the form theta = s (r - q). Let r = b - A beta,
# q in R^n any correction, theta_hat = r - q, v_hat = A'theta_hat, and let
# (z1, z2) decompose v_hat exactly (z1 + D'z2 = v_hat up to a rounding
# residual rho), with s in (0, 1] such that (s z1, s z2) lies in the boxes.
# Then theta = s theta_hat is dual feasible and, from b = r + A beta,
#   F(beta) - G(theta) = 1/2 ||r - theta||^2 + pen(beta) - theta'A beta
#     = 1/2 ||(1 - s) r + s q||^2 + sum_j (gamma lam |beta_j| - s z1_j beta_j)
#       + sum_i (lam |(D beta)_i| - s z2_i (D beta)_i) - s rho'beta,
# every term but the last nonnegative (|s z| within the boxes). theta is
# feasible only up to s rho, so F* >= G(theta) - s rho'beta* and the excess is
# at most the nonnegative terms plus s rho'(beta* - beta) (.gl_bound_q): for
# gamma > 0 charged rigorously as 2 s ||rho||_inf F(beta) / (gamma lam)
# (gamma lam ||beta||_1 and gamma lam ||beta*||_1 are at most F(beta)), where
# rho is the rounding of z1 = v_hat - D'z2; for gamma = 0 (z2 completed by
# row-space corrections, .genlasso_row_space_solver) rho must be
# at rounding level, its part in null(D) within twice the forward error bound
# of the products A'theta and D'z2 (.gl_round_scale), and it is charged as
# s sum |rho_j| |beta_j|, a backward error (the bound is exact for the
# gradient perturbed by rho). The rounding of the products A'theta and D'z2
# themselves is a backward error in either case. So the bound needs no
# assumption on A or D; for gamma = 0 (and, for GLM fits, through the
# intercept-score term) it holds up to a rounding-level backward error.
#
# Two choices of q are evaluated and the smaller bound is reported.
# (A) q = P r, P the orthogonal projector onto range(A N), N a basis of
#     null(D) (gamma = 0; q = 0 for gamma > 0), and z2 completed from the
#     solver's dual (the "hint"). Then the bound is
#     1/2 ||P r||^2 + 1/2 (1 - s)^2 ||theta_hat||^2 + ..., first order in the
#     error of beta and of the dual: (1 - s) is the relative overshoot of the
#     duals, multiplied by the penalty.
# (C) z clipped exactly into the boxes first (z2c from the hint, completed
#     for gamma = 0; z1c = clip(v - D'z2c), v = A'r), t = z1c + D'z2c and
#     e = v - t, the overshoot. q = A h with A'A h = P_R e, P_R the projector
#     onto range(A') (minimum-norm h), so that v_hat = t + rho_A with rho_A =
#     e - P_R e in null(A); for gamma = 0, A N delta is added so that v_hat is
#     orthogonal to null(D). Then z absorbs only rho_A. When A has full column
#     rank, rho_A = 0, s = 1, and theta = b - A beta~ with beta~ minimizing the
#     Lagrangian 1/2 ||b - A beta'||^2 + t'beta': the bound is
#     1/2 ||R^{-T} e||^2 + C(z), second order in the overshoot (only the
#     complementarity C is first order, and it vanishes at the solution). It
#     certifies accurate points on badly conditioned designs where (A) cannot.
#     For p > n or rank-deficient A only the component of the overshoot in
#     null(A) enters at first order. On a sparse tall design, first try
#     a sparse Cholesky correction and check the resulting bound. Otherwise
#     use the pivoted R factor of A (.gl_factor, n p <= 2e7).
#     For a diagonal A (denoising) it is e / sqrt(w), and (C) is tried first.
#
# Certification: relative gap = bound / F(beta) <= tol, in addition to the
# KKT residual; then (F(beta) - F*) / F* <= tol / (1 - tol).

# Problem data, once per path. The factorizations that construction (C) and
# the dual refinement need are built lazily, on the first point that needs
# them (.gl_factor), and the correction closures keep only the factors they
# use, so a path whose points all certify by (A) never factors the design
# (an eager QR cost 2.9 times the fit time and
# 630 MB on a tall n = 20000, p = 1000 design).
# `x`: NULL (denoising), dense or sparse design. `weights`: denoising weights.
.genlasso_gap_setup <- function(x, y, D, gamma, weights = NULL, refine_max_p = 2000L,
                               grp = NULL) {
  .gl_operator_setup(.gl_design_setup(x, y, ncol(D), weights, refine_max_p), D, gamma, grp)
}

# The design part of the setup, shared by every operator D used with the same
# design (the convex majorants of the nonconvex generalized penalties
# change D from point to point). `fcache` holds the design and its lazily built
# factorization (.gl_factor).
.gl_design_setup <- function(x, y, p, weights = NULL, refine_max_p = 2000L) {
  y <- as.double(y)
  st <- list(p = p, fcache = new.env(parent = emptyenv()))
  st$fcache$x <- x
  if (is.null(x)) {
    sw <- if (is.null(weights)) rep(1, p) else sqrt(as.double(weights))
    st$b <- sw * y
    st$A <- .gl_diag_op(sw); st$At <- st$A
    st$identity <- TRUE
    # The factorization of a diagonal design is the design itself.
    st$fcache$built <- TRUE
    st$fcache$fac <- list(corr = .gl_diag_corr(sw), rdiag = sw, c = st$b, full_rank = TRUE)
    st$refine <- p <= refine_max_p
    st$absAtb <- max(abs(sw * st$b), 0)
  } else {
    st$b <- y
    st$A <- .gl_mat_op(x); st$At <- .gl_mat_top(x)
    st$identity <- FALSE
    st$refine <- p <= refine_max_p
    acs <- .gl_abs_col_stats(x, y)
    st$absAtb <- max(acs$aty, 0)
    st$Acol1 <- max(acs$colsum, 0)
  }
  st$Atb_scale <- max(abs(st$At(st$b)), 0)
  st$nA <- if (is.null(x)) 1 else nrow(x)
  if (is.null(x)) st$Acol1 <- max(abs(st$A(rep(1, p))), 0)
  st
}

# The operator part: D, the penalty's form (boxes, or balls for `grp`), and for
# gamma = 0 a basis N of null(D) (computed, or passed in `N`) with the products
# the bounds use. The row-space solver is built on first use (.gl_solver)
# unless `solver` is given.
.gl_operator_setup <- function(st, D, gamma, grp = NULL, N = NULL, solver = NULL, nullprod = NULL) {
  D <- .as_dgC_matrix(D, allow_empty_rows = TRUE)
  st$D <- D; st$gamma <- gamma; st$m <- nrow(D); st$grp <- grp
  st$cache <- new.env(parent = emptyenv())
  st$Dcap <- if (st$m > 0) max(Matrix::colSums(abs(D))) else 0
  st$kD <- if (st$m > 0) max(diff(D@p)) else 0
  if (!is.null(solver)) st$solver <- solver
  if (gamma == 0) {
    # `nullprod` (.gl_null_products) is passed when several operators share
    # null(D).
    if (is.null(nullprod)) nullprod <- .gl_null_products(st, if (is.null(N)) .sparse_null_basis(D) else N)
    for (nm in setdiff(names(nullprod), "N")) st[[nm]] <- nullprod[[nm]]
    N <- nullprod$N
    st$null_ok <- !is.null(N)
    # The row-space solver (one sparse LU of [D'D N; N' 0]) is
    # also built on first use (.gl_solver): it cost 1 s at p = 10^4.
    st$cache$N <- N
  }
  st
}

# The score along a nearly dependent unpenalized column can be tiny
# while the score along its normalized residual is large. Check the
# latter as well before treating the dual as feasible. Compute a basis
# once, before any columns are dropped for the refit.
.gl_score_basis <- function(M, q) {
  k <- min(dim(M))
  if (!k || (q$rank == k && min(abs(diag(q$qr))) >
      sqrt(.Machine$double.eps) * max(abs(diag(q$qr))))) return(NULL)
  # Keep the full orthogonal basis, including numerically ambiguous
  # directions. Removing an extra direction can loosen the bound. A
  # rank threshold can instead discard a direction with a large score.
  # Ignore only columns that are identically zero or exact copies.
  keep <- which(colSums(abs(M)) > 0)
  if (!length(keep)) return(NULL)
  B <- M[, keep, drop = FALSE]
  if (q$rank < k) B <- B[, !duplicated(B, MARGIN = 2L), drop = FALSE]
  # On disconnected graphs, k free columns can involve only r <= k
  # observations. A QR of all k columns can insert arbitrary directions
  # outside those r rows. Projecting off the entire coordinate subspace
  # for those rows is conservative for any rank of the block. Remove
  # these rows from the remaining columns and repeat for nested supports.
  fixed <- integer()
  active <- seq_len(nrow(B))
  repeat {
    if (!length(active) || !ncol(B)) break
    size <- colSums(B != 0)
    small <- which(size <= min(32L, ncol(B)))
    if (!length(small)) break
    keys <- vapply(small, function(j) paste(which(B[, j] != 0), collapse = ","), "")
    id <- match(keys, unique(keys))
    subset <- small[tabulate(id)[id] >= size[small]]
    if (!length(subset)) break
    rows <- which(rowSums(B[, subset, drop = FALSE] != 0) > 0)
    fixed <- c(fixed, active[rows])
    keep <- setdiff(seq_along(active), rows)
    active <- active[keep]
    B <- B[keep, -subset, drop = FALSE]
  }
  if (!length(fixed)) return(qr.Q(qr(B, LAPACK = TRUE)))
  r <- length(fixed)
  k <- min(dim(B))
  Q <- matrix(0, nrow(M), r + k)
  Q[cbind(fixed, seq_len(r))] <- 1
  if (k) Q[active, r + seq_len(k)] <- qr.Q(qr(B, LAPACK = TRUE))
  Q
}

.gl_score_ok <- function(Q, u) {
  max(abs(crossprod(Q, u))) <=
    64 * .Machine$double.eps * length(u) * max(1, sqrt(sum(u^2)))
}

# The products of a basis N of null(D) with the design that the bounds use.
.gl_null_products <- function(st, N) {
  out <- list(N = N)
  x <- st$fcache$x
  if (!is.null(N) && ncol(N) > 0) {
    if (isTRUE(st$identity)) {
      # A = diag(sqrt(weights)). N and AN have the same disjoint
      # supports, but their orthogonal projectors generally differ.
      proj <- .component_projection(N, st$fcache$fac$rdiag)
      if (!is.null(proj)) {
        out$component_AN <- proj
        out$component_N <- .component_projection(N, rep(1, nrow(N)))
        return(out)
      }
    }
    # In regression the component sums X N need a factorization even
    # when N'N is diagonal. Keep N sparse for the coefficient projection.
    if (!is.null(x)) out$component_N <- .component_projection(N, rep(1, nrow(N)))
    out$Nmat <- if (is.null(out$component_N)) as.matrix(N) else N
    if (!is.null(st$fcache$qx)) {
      # A tall x with its QR x = Q (R P') held in st$fcache (qx,
      # Rfull = R P'): A N = Q_1 (R P' N), so the products are p x k and the
      # projection onto range(A N) is Q_1 P_{RN} Q_1', applied through qx.
      qx <- st$fcache$qx; Rf <- st$fcache$Rfull; n <- nrow(qx$qr); p <- ncol(Rf)
      RN <- as.matrix(Rf %*% out$Nmat)
      out$qrAN <- qr(RN)                       # the R factor of A N (up to Q_1)
      # A'A N delta = (R P')'(R P' N delta), as two products when needed
      out$AtANmul <- function(d) as.numeric(crossprod(Rf, RN %*% d))
      # Q_1 explicit (st$fcache$Q1, n p <= 5e6) makes the products BLAS calls;
      # otherwise they apply the Householder vectors of qx (the stratified block
      # design spent half its certificate time in
      # qr.qy and qr.qty).
      Q1 <- st$fcache$Q1
      emb <- if (!is.null(Q1)) function(v) as.numeric(Q1 %*% v) else function(v) qr.qy(qx, c(v, numeric(n - p)))
      qt1 <- if (!is.null(Q1)) function(r) as.numeric(crossprod(Q1, r)) else function(r) qr.qty(qx, r)[seq_len(p)]
      out$ANmul <- function(d) emb(as.numeric(RN %*% d))
      out$projAN <- function(r) emb(qr.fitted(out$qrAN, qt1(r)))
    } else {
      out$AN <- if (is.null(x)) st$A(out$Nmat) else .dense_mult(x, out$Nmat)
      out$qrAN <- qr(out$AN)
      out$score_basis <- .gl_score_basis(out$AN, out$qrAN)
      out$AtAN <- if (is.null(x)) st$At(out$AN) else .dense_crossprod(x, out$AN)   # A'A N
    }
    if (is.null(out$component_N)) out$qrN <- qr(out$Nmat)
  }
  out
}

# Column sums of |x| and |x|'|y|, without an n x p copy of abs(x) for a dense
# x (abs_col_stats_cpp); a sparse x copies only its nonzeros.
.gl_abs_col_stats <- function(x, y) {
  if (methods::is(x, "sparseMatrix")) {
    ax <- abs(methods::as(x, "CsparseMatrix"))
    return(list(colsum = Matrix::colSums(ax), aty = as.numeric(Matrix::crossprod(ax, abs(y)))))
  }
  if (!is.matrix(x) || !is.double(x)) x <- as.matrix(x) + 0
  abs_col_stats_cpp(x, as.double(y))
}

# Design operators, built in small environments so that they hold only what
# they use.
.gl_diag_op <- function(sw) function(v) sw * v
.gl_diag_corr <- function(sw) function(e) e / sw
.gl_mat_op <- function(x) function(beta) as.numeric(.dense_mult(x, beta))
.gl_mat_top <- function(x) function(r) as.numeric(.dense_crossprod(x, r))

# x %*% B and crossprod(x, B) as a base matrix. A dense double x uses the
# compiled products, for a dense or a dgCMatrix B; other types use Matrix.
.dense_mult <- function(x, B) {
  if (is.matrix(x) && is.double(x)) {
    if (inherits(B, "dgCMatrix")) return(dense_sparse_product_cpp(x, B))
    if (is.numeric(B)) { B <- as.matrix(B); storage.mode(B) <- "double"; return(dense_product_cpp(x, B, FALSE)) }
  }
  as.matrix(x %*% B)
}
.dense_crossprod <- function(x, B) {
  if (is.matrix(x) && is.double(x) && is.numeric(B)) {
    B <- as.matrix(B); storage.mode(B) <- "double"
    return(dense_product_cpp(x, B, TRUE))
  }
  as.matrix(Matrix::crossprod(x, B))
}

# The factorization of a design x (n x p), on first use; NULL when it is not
# formed (n p > 2e7). Column-pivoted LAPACK QR, x[, piv] = Q R. q = A h with
# A'A h = P_R e (construction C) needs no Q: with numerical rank r and
# R_r' = U T (QR of the p x r matrix R_r'), the minimum-norm h has
# h[piv] = U T^{-T} T^{-1} U' e[piv], then q = x h (one matvec and two
# triangular solves). When x has full column rank this is
# h[piv] = R^{-1} R^{-T} e[piv], and R, piv and c = R^{-T} (A'b)[piv] serve the
# dual refinement. A rank misjudged by the tolerance only loosens the bound
# (an overestimate amplifies q, an underestimate leaves more of e to be
# absorbed by z); it never invalidates it, because v_hat is recomputed from x.
.gl_factor <- function(st) {
  fc <- st$fcache
  if (isTRUE(fc$built)) return(fc$fac)
  fc$built <- TRUE
  x <- fc$x
  if (is.null(x)) return(NULL)
  n <- nrow(x); p <- st$p
  if (as.double(n) * p > 2e7) return(NULL)
  fac <- .gl_build_factor(x, st$b, p, n, fc$qx)
  fc$fac <- fac
  fac
}
.gl_build_factor <- function(x, b, p, n, q = NULL) {
  # The tall Gaussian majorant already holds the pivoted QR of this design.
  if (is.null(q)) q <- tryCatch(qr(as.matrix(x), LAPACK = TRUE), error = function(e) NULL)
  if (is.null(q)) return(NULL)
  R <- qr.R(q); piv <- q$pivot; rm(q)
  d <- abs(diag(R)); r <- sum(d > 1e-10 * max(d, 0))
  if (r == 0 || !all(is.finite(R))) return(NULL)
  Ax <- .gl_mat_op(x)
  if (r == p && n >= p && min(d) > 1e3 * .Machine$double.eps * p * max(d)) {
    Atb <- as.numeric(Matrix::crossprod(x, b))[piv]
    return(list(corr = .gl_corr_full(R, piv, Ax), Rfac = R, piv = piv,
                c = backsolve(R, Atb, transpose = TRUE), full_rank = TRUE))
  }
  qt <- qr(t(R[seq_len(r), , drop = FALSE]), tol = 0)
  if (!identical(qt$pivot, seq_len(r))) return(NULL)
  list(corr = .gl_corr_rank(qr.Q(qt), qr.R(qt), piv, Ax, p), full_rank = FALSE)
}
.gl_corr_full <- function(R, piv, Ax) function(e) {
  h <- numeric(length(e))
  h[piv] <- backsolve(R, backsolve(R, e[piv], transpose = TRUE))
  Ax(h)
}
.gl_corr_rank <- function(U, Tm, piv, Ax, p) function(e) {
  h <- numeric(p)
  w <- backsolve(Tm, as.numeric(crossprod(U, e[piv])))
  h[piv] <- as.numeric(U %*% backsolve(Tm, w, transpose = TRUE))
  Ax(h)
}

# gamma = 0: the decomposition D'z2 = v_hat must be exact to rounding. The
# part of the residual in null(D), which no z2 absorbs, is held to twice the
# forward error bound of the products that form it (Higham, Accuracy and
# Stability of Numerical Algorithms, 2nd ed., section 3.1: a dot product of
# length k is computed with error at most k eps sum |a_i b_i|):
# 2 eps (n_A ||A||_1 ||theta_hat||_inf + k_D ||D||_1 ||z2||_inf), with n_A the
# number of rows of A, k_D the largest number of nonzeros in a column of D,
# and ||.||_1 the largest column sum (1e-10 before,
# a tolerance rather than rounding). The part in row(D) is held to the same
# rounding scale (m4; it was 1e-12 of the scale of the
# products, about 4500 eps). What remains is charged as
# s sum |rho_j| |beta_j|, a backward error: the bound is exact for the
# problem whose gradient is perturbed by rho, of rounding size.
# For GLM fits `th` is the rounding scale of the computed scores
# (glm_score_scale in src/fusion_certificates.cpp), whose product with A forms v.
.gl_round_scale <- function(st, th, z2)
  2 * .Machine$double.eps * (st$nA * st$Acol1 * max(abs(th), 0) + st$kD * st$Dcap * max(abs(z2), 0))
.gl_rho_ok <- function(st, rho, vh, z2, th) {
  rn <- .gl_null_part(st, rho)
  sc <- .gl_round_scale(st, th, z2)
  max(abs(rn), 0) <= sc && max(abs(rho - rn), 0) <= sc
}

# delta with (A N)'(A N) delta = rN from the QR of A N (two triangular solves
# on its numerical rank, instead of a solve with the squared matrix).
.gl_an_normal_solve <- function(qrAN, rN) {
  k <- qrAN$rank; piv <- qrAN$pivot
  if (k == 0) return(numeric(length(rN)))
  R <- qr.R(qrAN)[seq_len(k), seq_len(k), drop = FALSE]
  d <- numeric(length(rN))
  w <- tryCatch(backsolve(R, backsolve(R, rN[piv[seq_len(k)]], transpose = TRUE)), error = function(e) NULL)
  if (is.null(w) || any(!is.finite(w))) return(NULL)
  d[piv[seq_len(k)]] <- w
  d
}

# Projection onto null(D) (gamma = 0); zero when null(D) = {0}.
.gl_null_part <- function(st, v) {
  if (!is.null(st$component_N)) return(st$component_N(v))
  if (is.null(st$qrN)) numeric(length(v)) else qr.fitted(st$qrN, v)
}

.gl_solver <- function(st) {
  if (is.null(st$cache)) return(NULL)
  if (!isTRUE(st$cache$solver_built)) {
    st$cache$solver_built <- TRUE
    st$cache$solver <- if (!is.null(st$cache$N)) .genlasso_row_space_solver(st$D, N = st$cache$N)
  }
  st$cache$solver
}

.genlasso_Dt <- function(st, z) as.numeric(Matrix::crossprod(st$D, z))

# The D part of the penalty: lam sum_i |(D beta)_i| (boxes |z2_i| <= lam), or,
# for the group fused lasso (st$grp = list(id, w), id the 1-based block of each
# row), lam sum_g w_g ||(D beta)_g||_2 (balls ||z2_g||_2 <= lam w_g). The
# Hoelder step of every bound holds for both: lam w_g ||u_g|| >= z_g'u_g.
.gl_pen2 <- function(st, Db, lam) {
  if (is.null(st$grp)) return(lam * sum(abs(Db)))
  lam * sum(st$grp$w * sqrt(as.numeric(rowsum(Db^2, st$grp$id, reorder = TRUE))))
}
# z2 projected onto its boxes or balls.
.gl_proj2 <- function(st, z, lam) {
  if (is.null(st$grp)) return(pmin(pmax(z, -lam), lam))
  nr <- sqrt(as.numeric(rowsum(z^2, st$grp$id, reorder = TRUE))); rad <- lam * st$grp$w
  sc <- ifelse(nr > rad, ifelse(nr > 0, rad / nr, 1), 1)
  z * sc[st$grp$id]
}
# Largest ratio |z2_i| / lam or ||z2_g|| / (lam w_g) (Inf for a zero radius
# with z2_g != 0).
.gl_ratio2 <- function(st, z, lam) {
  if (is.null(st$grp)) return(max(abs(z), 0) / lam)
  nr <- sqrt(as.numeric(rowsum(z^2, st$grp$id, reorder = TRUE))); rad <- lam * st$grp$w
  r <- ifelse(nr > 0, nr / rad, 0)
  max(r, 0)
}
# sum over rows (or blocks) of lam |u_i| - s z_i u_i (resp. lam w_g ||u_g|| - s z_g'u_g),
# each term nonnegative when s z is feasible; negative rounding is clipped to 0.
.gl_lin2 <- function(st, z, Db, lam, s) {
  if (is.null(st$grp)) return(sum(pmax(0, lam * abs(Db) - s * z * Db)))
  nr <- sqrt(as.numeric(rowsum(Db^2, st$grp$id, reorder = TRUE)))
  ip <- as.numeric(rowsum(z * Db, st$grp$id, reorder = TRUE))
  sum(pmax(0, lam * st$grp$w * nr - s * ip))
}

# Complete z2 so that D'z2 = v on row(D) (gamma = 0), from the hint.
# Stops once the residual on row(D) is at the rounding level of the product
# D'z2 (as .genlasso_head_dual_bound).
.genlasso_gap_complete <- function(st, v, z2, th = NULL) {
  # Stop at the rounding scale .gl_rho_ok will hold the residual to (when the
  # theta that formed v is given), otherwise at 64 eps of the products' size.
  rmax <- function(rr, z)
    max(abs(rr - .gl_null_part(st, rr)), 0) <=
      (if (!is.null(th)) .gl_round_scale(st, th, z) else
        64 * .Machine$double.eps * (max(abs(v), 0) + st$Dcap * max(abs(z), 0) + st$absAtb))
  rr <- v - .genlasso_Dt(st, z2); res <- max(abs(rr), 0)
  if (rmax(rr, z2) || st$m == 0L) return(z2)
  solver <- if (!is.null(st$solver)) st$solver else .gl_solver(st)
  if (is.null(solver)) return(z2)
  for (it in seq_len(4L)) {
    if (rmax(rr, z2)) break
    cu <- solver$solve(rr)
    if (is.null(cu) || any(!is.finite(cu))) break
    zn <- z2 + cu; rrn <- v - .genlasso_Dt(st, zn); rn <- max(abs(rrn), 0)
    if (!(rn < res)) break
    z2 <- zn; rr <- rrn; res <- rn
  }
  z2
}

# Bound at theta = s (r - q) (see the header): z2start is completed (gamma = 0)
# or projected (gamma > 0), z1 = v_hat - D'z2. Returns Inf when no exact
# decomposition is formed. The residual rho of the decomposition makes theta
# infeasible by s rho, so weak duality gives F* >= G(theta) - s rho'beta*, and
# with the identity (whose last term is -s rho'beta) the excess is at most the
# nonnegative terms plus s rho'(beta* - beta). For gamma > 0 this is charged
# rigorously: gamma lam ||beta||_1 <= F(beta) and gamma lam ||beta*||_1 <=
# F* <= F(beta), so |rho'(beta* - beta)| <= 2 ||rho||_inf F(beta) / (gamma lam).
# For gamma = 0 no bound on beta* exists (null(D) is unpenalized); rho is then
# required to be at rounding level (.gl_rho_ok) and charged as
# s sum |rho_j| |beta_j|, a backward error: the bound is exact for the problem
# whose gradient is perturbed by rho.
.gl_bound_q <- function(st, lam, beta, r, Db, q, z2start, F, vh = NULL) {
  gam <- st$gamma; p <- st$p
  th <- if (is.null(q)) r else r - q
  if (!is.null(st$score_basis) && !.gl_score_ok(st$score_basis, th)) return(Inf)
  if (is.null(vh)) vh <- st$At(th)
  if (gam > 0) {
    z2 <- .gl_proj2(st, z2start, lam)
    z1 <- vh - .genlasso_Dt(st, z2)
    mz <- max(abs(z1), 0) / (gam * lam)
  } else {
    if (!isTRUE(st$null_ok)) return(Inf)
    z2 <- .genlasso_gap_complete(st, vh, z2start, th)
    z1 <- numeric(p)
    mz <- .gl_ratio2(st, z2, lam)
  }
  rho <- vh - z1 - .genlasso_Dt(st, z2)
  if (gam == 0 && !.gl_rho_ok(st, rho, vh, z2, th)) return(Inf)
  s <- if (mz > 1) 1 / mz else 1
  dq <- if (is.null(q)) (1 - s) * r else (1 - s) * r + s * q
  charge <- if (gam > 0) 2 * s * max(abs(rho), 0) * F / (gam * lam) else s * sum(abs(rho) * abs(beta))
  bound <- 0.5 * sum(dq^2) + sum(pmax(0, gam * lam * abs(beta) - s * z1 * beta)) +
    .gl_lin2(st, z2, Db, lam, s) + charge
  if (is.finite(bound)) bound else Inf
}

# Construction (C) needs a correction q, not the QR factor itself. For a
# sparse tall design, try q = A h with A'A h = e. Recompute the dual score
# from the original design and keep the usual bound and feasibility checks.
# Any failed check falls through to the pivoted QR. Never pass this factor
# to the exact dual refinement, which needs a rank decision.
.gl_sparse_correction <- function(st, e) {
  fc <- st$fcache
  if (!isTRUE(fc$sparse_tried)) {
    fc$sparse_tried <- TRUE
    x <- fc$x
    if (st$p < 128L || !methods::is(x, "dgCMatrix") || nrow(x) < st$p ||
        as.double(nrow(x)) * st$p > 2e7 ||
        nzchar(Sys.getenv("SSNAL_NO_SPARSE_GAP"))) return(NULL)
    counts <- tabulate(x@i + 1L, nbins = nrow(x))
    if (sum(as.double(counts)^2) > 32 * nrow(x)) return(NULL)
    G <- Matrix::crossprod(x)
    if (length(G@x) > 8 * st$p || any(!is.finite(G@x))) return(NULL)
    # As in .genlasso_row_space_solver, estimate the fill before
    # factoring. CHOLMOD can choose a different ordering from Eigen.
    cap <- 16 * st$p
    fill <- tryCatch(chol_fill_estimate_cpp(methods::as(G, "generalMatrix"), cap),
                     error = function(err) Inf)
    if (!is.finite(fill) || fill > cap) return(NULL)
    fc$sparse_chol <- tryCatch(
      Matrix::Cholesky(G, perm = TRUE, LDL = FALSE, super = FALSE),
      warning = function(w) NULL, error = function(err) NULL)
  }
  if (is.null(fc$sparse_chol)) return(NULL)
  if (!all(is.finite(e))) return(NULL)
  h <- tryCatch(as.numeric(Matrix::solve(fc$sparse_chol, e, system = "A")),
                warning = function(w) NULL, error = function(err) NULL)
  if (is.null(h) || !all(is.finite(h))) return(NULL)
  q <- st$A(h)
  if (!all(is.finite(q))) return(NULL)
  error <- max(abs(st$At(q) - e))
  if (!is.finite(error) || error > 1e-9 * (1 + max(abs(e)))) return(NULL)
  q
}

# Relative duality gap at one point: list(relative, bound, objective).
# `z2hint`, `z1hint`: duals (solver, polish or refinement) in the sign
# convention A'(b - A beta) = z1 + D'z2. Order: for a diagonal design (C)
# first (free); otherwise (A) first, and (C) only when (A) did not certify,
# so the design is factored only for points that need it. `rv`: the point's
# residual r = b - A beta, score v = A'r and, for gamma = 0, the coefficients
# cA of the projection of r onto range(A N), when the caller has them for the
# whole path (.genlasso_gap_screen). `screen = TRUE` returns the bound of (A)
# (or of (C) for a diagonal design) without factoring the design.
.genlasso_gap_point <- function(st, lam, beta, z2hint = NULL, z1hint = NULL, tol = 0,
                                rv = NULL, screen = FALSE) {
  D <- st$D; gam <- st$gamma; m <- st$m; p <- st$p
  beta <- as.double(beta)
  r <- if (is.null(rv)) st$b - st$A(beta) else rv$r
  Db <- as.numeric(D %*% beta)
  F <- 0.5 * sum(r^2) + lam * gam * sum(abs(beta)) + .gl_pen2(st, Db, lam)
  bad <- list(relative = Inf, bound = Inf, objective = F)
  if (!is.finite(F) || !all(is.finite(beta))) return(bad)
  z2 <- if (length(z2hint) == m && all(is.finite(z2hint))) as.double(z2hint) else numeric(m)
  z2 <- .gl_proj2(st, z2, lam)
  v <- if (is.null(rv)) st$At(r) else rv$v
  done <- function(bound) {
    rel <- if (F > 0) bound / F else if (bound == 0) 0 else Inf
    if (is.nan(rel)) rel <- Inf
    list(relative = rel, bound = bound, objective = F)
  }
  corrected_bound <- function(q, z2c) {
    if (!all(is.finite(q))) return(Inf)
    vq <- st$At(r - q)
    if (gam == 0 && !is.null(st$component_AN)) {
      # AN delta = P_{AN}(r - q) for the same normal equations below.
      q <- q + st$component_AN(r - q)
      vq <- st$At(r - q)
    } else if (gam == 0 && !is.null(st$score_basis)) {
      Q <- st$score_basis
      q <- q + as.numeric(Q %*% crossprod(Q, r - q))
      vq <- st$At(r - q)
    } else if (gam == 0 && !is.null(st$qrAN)) {
      # make A'(r - q) orthogonal to null(D): add A N delta
      rN <- as.numeric(Matrix::crossprod(st$Nmat, vq))
      delta <- if (isTRUE(st$stable_A)) .gl_an_normal_solve(st$qrAN, rN) else
        tryCatch(qr.solve(crossprod(st$AN), rN), error = function(err) NULL)
      if (is.null(delta)) return(Inf)
      q <- q + (if (!is.null(st$ANmul)) st$ANmul(delta) else as.numeric(st$AN %*% delta))
      vq <- vq - (if (!is.null(st$AtANmul)) st$AtANmul(delta) else as.numeric(st$AtAN %*% delta))
    }
    .gl_bound_q(st, lam, beta, r, Db, q, z2c, F, vh = vq)
  }
  Cq <- function(z1c, z2c) {
    e <- v - z1c - .genlasso_Dt(st, z2c)
    if (!isTRUE(st$fcache$built) && !isTRUE(st$identity) && tol > 0) {
      q <- .gl_sparse_correction(st, e)
      if (!is.null(q)) {
        candidate <- corrected_bound(q, z2c)
        if (is.finite(candidate) && candidate <= tol * F) return(candidate)
      }
    }
    fac <- .gl_factor(st)
    if (is.null(fac)) return(Inf)
    corrected_bound(fac$corr(e), z2c)
  }
  z1clip <- function() if (gam > 0) pmin(pmax(v - .genlasso_Dt(st, z2), -gam * lam), gam * lam) else numeric(p)
  bound <- Inf
  if (isTRUE(st$identity)) {
    bound <- Cq(z1clip(), z2)
    if (bound <= tol * F) return(done(bound))
  }
  # (A) scaled residual, projected off range(A N) for gamma = 0
  # A'(r - P r) = v - (A'A N) c with c the coefficients of P r (one product
  # with A per point instead of two).
  qA <- NULL; vA <- v
  if (gam == 0 && !is.null(st$component_AN)) {
    qA <- st$component_AN(r)
    vA <- st$At(r - qA)
  } else if (gam == 0 && !is.null(st$score_basis)) {
    Q <- st$score_basis
    qA <- as.numeric(Q %*% crossprod(Q, r))
    vA <- st$At(r - qA)
  } else if (gam == 0 && !is.null(st$qrAN)) {
    if (isTRUE(st$stable_A)) {
      # The projection itself and one product with A', which stay
      # accurate when A N is badly conditioned (its coefficients do not)
      qA <- if (!is.null(st$projAN)) st$projAN(r) else qr.fitted(st$qrAN, r)
      vA <- st$At(r - qA)
    } else {
      cA <- if (is.null(rv$cA)) qr.coef(st$qrAN, r) else rv$cA
      cA[!is.finite(cA)] <- 0
      qA <- as.numeric(st$AN %*% cA); vA <- v - as.numeric(st$AtAN %*% cA)
    }
  }
  bound <- min(bound, .gl_bound_q(st, lam, beta, r, Db, qA, z2, F, vh = vA))
  if (screen || bound <= tol * F) return(done(bound))
  # (C) Lagrangian correction of the clipped duals
  if (!isTRUE(st$identity)) bound <- min(bound, Cq(z1clip(), z2))
  if (!(bound <= tol * F)) {
    if (gam == 0) {
      if (isTRUE(st$null_ok)) {
        z2c <- .gl_proj2(st, .genlasso_gap_complete(st, vA, z2), lam)
        bound <- min(bound, Cq(numeric(p), z2c))
      }
    } else if (length(z1hint) == p && all(is.finite(z1hint))) {
      bound <- min(bound, Cq(pmin(pmax(z1hint, -gam * lam), gam * lam), z2))
    }
  }
  done(bound)
}

# The package's KKT residual (genlasso_kkt, inst/include/genlasso_certificate.h)
# at beta with duals (z1, z2), for refined points.
.genlasso_kkt_value <- function(st, lam, beta, z1, z2) {
  lam1 <- st$gamma * lam; lam2 <- lam
  if (any(!is.finite(c(beta, z1, z2)))) return(Inf)
  r <- st$b - st$A(beta); grad <- -st$At(r)
  Db <- as.numeric(st$D %*% beta)
  bscale <- max(abs(beta), 0); dscale <- max(abs(Db), 0)
  soft <- function(v, l) sign(v) * pmax(abs(v) - l, 0)
  res <- max(abs(grad + z1 + .genlasso_Dt(st, z2)), 0) / (1 + bscale + st$Atb_scale)
  res <- max(res, max(abs(beta - soft(beta + z1, lam1)), 0) / (1 + bscale),
             max(c(0, abs(z1) - lam1)) / (1 + lam1),
             max(abs(Db - soft(Db + z2, lam2)), 0) / (1 + dscale),
             max(c(0, abs(z2) - lam2)) / (1 + lam2))
  z1c <- pmin(pmax(z1, -lam1), lam1); z2c <- pmin(pmax(z2, -lam2), lam2)
  pen <- lam1 * sum(abs(beta)) + lam2 * sum(abs(Db))
  C <- sum(lam1 * abs(beta) - z1c * beta) + sum(lam2 * abs(Db) - z2c * Db)
  res <- max(res, max(0, C) / (1 + pen + 0.5 * sum(r^2)))
  if (is.finite(res)) res else Inf
}

# When X N is square and nonsingular, the unique solution of X beta = y
# and D beta = 0 minimizes every positive-lambda pure generalized lasso.
# Accept a computed solution only after checking the original problem.
# The zero dual gives the rigorous lower bound 0. Its relative gap is 1
# for any positive objective, even one entirely due to rounding.
.gl_interpolant <- function(st, lambda, beta, tol) {
  if (st$gamma != 0 || st$identity || is.null(st$AN) || is.null(st$qrAN) ||
      ncol(st$AN) != length(st$b) || st$qrAN$rank != length(st$b) ||
      any(lambda <= 0)) return(NULL)
  a <- qr.coef(st$qrAN, st$b)
  if (any(!is.finite(a))) return(NULL)
  b <- as.numeric(st$Nmat %*% a)
  if (any(!is.finite(b))) return(NULL)
  r <- st$b - st$A(b)
  Db <- as.numeric(st$D %*% b)
  # A numerical rank decision alone does not establish interpolation.
  if (any(!is.finite(r)) || any(!is.finite(Db)) ||
      max(abs(r)) > sqrt(.Machine$double.eps) * max(abs(st$b)) ||
      max(abs(Db), 0) > sqrt(.Machine$double.eps) * st$Dcap * max(abs(b)))
    return(NULL)
  rss <- 0.5 * sum(r^2)
  pen <- sum(abs(Db))
  value <- rss + lambda * pen
  if (any(!is.finite(value))) return(NULL)
  z1 <- numeric(st$p); z2 <- numeric(st$m)
  residual <- vapply(lambda, function(l) .genlasso_kkt_value(st, l, b, z1, z2), 0)
  if (any(residual > tol)) return(NULL)
  for (j in seq_along(lambda)) {
    old <- 0.5 * sum((st$b - st$A(beta[, j]))^2) +
      lambda[j] * sum(abs(st$D %*% beta[, j]))
    if (!is.finite(old) || value[j] > old) return(NULL)
  }
  list(beta = matrix(b, st$p, length(lambda)), kkt = residual,
       gap = as.numeric(value > 0), refined = rep(TRUE, length(lambda)),
       interpolated = TRUE)
}

# Gap of every engine point by its own dual, before the active-set polish.
# The polish replaces a point only by one of lower objective, and the gap
# bounds how far the objective can fall, so a point whose KKT residual passes
# and whose relative gap is at rounding level gains nothing visible from it: on
# chains, grids and trend filters the engine's points are typically at 1e-12
# and the polish accepted none of them, at a cost of up to half the fit. The
# residuals and scores of the whole path come from two matrix products.
# Returns the gap (Inf where it was not computed) and the residual sums of
# squares, or NULL when the interpolating solution (.gl_interpolant) may apply.
.genlasso_gap_screen <- function(st, lambda, beta, kkt, z2, tol) {
  beta <- as.matrix(beta); nl <- ncol(beta); x <- st$fcache$x
  if (isTRUE(st$gamma == 0) && !is.null(st$AN) && ncol(st$AN) == length(st$b)) return(NULL)
  gap <- rep(Inf, nl); rss <- rep(NA_real_, nl)
  ok <- which(is.finite(kkt) & kkt <= tol & colSums(!is.finite(beta)) == 0)
  if (!length(ok)) return(list(gap = gap, rss = rss))
  B <- beta[, ok, drop = FALSE]
  z2 <- if (is.matrix(z2) && nrow(z2) == st$m && ncol(z2) == nl) z2 else NULL
  CA <- NULL
  if (isTRUE(st$identity)) {
    R <- st$b - st$A(B); V <- st$At(R)
  } else {
    if (is.matrix(x) && is.double(x)) { rs <- path_residual_score_cpp(x, st$b, B); R <- rs$r; V <- rs$v }
    else { R <- st$b - as.matrix(x %*% B); V <- as.matrix(Matrix::crossprod(x, R)) }
    if (isTRUE(st$gamma == 0) && is.null(st$component_AN) && !is.null(st$qrAN) && is.null(st$score_basis) && !isTRUE(st$stable_A))
      CA <- as.matrix(qr.coef(st$qrAN, R))
  }
  rss[ok] <- colSums(R^2)
  for (k in seq_along(ok)) {
    j <- ok[k]
    gap[j] <- .genlasso_gap_point(st, lambda[j], B[, k], if (!is.null(z2)) z2[, j], tol = 0, screen = TRUE,
      rv = list(r = R[, k], v = V[, k], cA = if (!is.null(CA)) CA[, k]))$relative
  }
  list(gap = gap, rss = rss)
}
# The levels of the relative gap and of the KKT residual at which the polish is
# skipped (SSNAL_GAP_SCREEN=0: never). A gap of 1e-10 alone still allows
# coefficient errors near 1e-5 (the objective is flat to second order), so the
# KKT residual has to be small as well.
.genlasso_screen_level <- function(tol)
  if (identical(Sys.getenv("SSNAL_GAP_SCREEN"), "0")) NULL else pmin(c(gap = 1e-10, kkt = 1e-9), tol)

# Gap of every point of a Gaussian path, and refinement of the points whose
# KKT residual passed but whose gap did not. Each refinement stage produces a
# primal-dual candidate (beta', z'). Its dual first bounds the excess of the
# returned point itself, which is then kept unchanged; only if that bound
# still exceeds tol does beta' replace the returned point, and then only when
# beta' passes the KKT residual and either passes the gap or lowers both the
# objective and the bound (the rule used for the lasso, with the KKT
# condition added so that a point passing it is never replaced by one that
# does not). Every candidate minimizes the same convex objective, so the
# estimator does not change. Later stages start from the current point's
# dual (the replacing point's, after a replacement). Stages, each on the
# points still above tol:
#   1. the exact dual active-set solve (bounded-variable least squares,
#      genlasso_dual_refine_cpp, inst/include/genlasso_dual_bvls.h), when A
#      has full column rank (or is the identity), one least-squares solve of
#      its dual (p^2 q flops for q dual variables) is at most
#      `bvls_max_work`, and with a total budget of `bvls_total_work` flops;
#   2. the engine at tol / 100 and then tol / 1000, warm-started from the
#      point and its duals (genlasso_engine_refine_cpp);
#   3. the active-set polish (genlasso_polish.h), which solves the smooth
#      problem exactly on the face read from the point and forms
#      least-squares duals there.
# Returns beta, kkt, gap and `refined` (points replaced).
.genlasso_gap_certify <- function(x, y, D, gamma, lambda, beta, kkt, z2, tol,
                                  weights = NULL, bvls_max_work = 1e9, bvls_total_work = 5e10,
                                  st = NULL) {
  beta <- as.matrix(beta); nl <- ncol(beta)
  gap <- rep(Inf, nl); refined <- logical(nl)
  if (nl == 0L) return(list(beta = beta, kkt = kkt, gap = numeric(0), refined = refined))
  if (is.null(st)) st <- .genlasso_gap_setup(x, y, D, gamma, weights)
  interpolant <- .gl_interpolant(st, lambda, beta, tol)
  if (!is.null(interpolant)) return(interpolant)
  m <- nrow(st$D); p <- st$p
  z2 <- if (is.matrix(z2) && nrow(z2) == m && ncol(z2) == nl) z2 else matrix(NaN, m, nl)
  z1 <- matrix(NaN, p, nl)   # current z1 hints (refined duals), NaN: none
  pts <- vector("list", nl)
  for (j in seq_len(nl)) {
    pts[[j]] <- .genlasso_gap_point(st, lambda[j], beta[, j], z2[, j], tol = tol)
    gap[j] <- pts[[j]]$relative
  }
  failing <- function() which(is.finite(kkt) & kkt <= tol & !(gap <= tol))
  # Current dual of point j: z2 projected into its boxes, and z1 the refined
  # one or clip(A'r - D'z2) for gamma > 0.
  warm_dual <- function(j) {
    l <- lambda[j]; zz <- z2[, j]
    zz <- if (all(is.finite(zz))) .gl_proj2(st, zz, l) else numeric(m)
    z1j <- if (gamma > 0) {
      if (all(is.finite(z1[, j]))) pmin(pmax(z1[, j], -gamma * l), gamma * l) else {
        v <- st$At(st$b - st$A(beta[, j]))
        pmin(pmax(v - .genlasso_Dt(st, zz), -gamma * l), gamma * l) }
    } else numeric(p)
    c(z1j, zz)
  }
  consider <- function(j, bn, z1n, z2n, kn) {
    if (!all(is.finite(c(bn, z1n, z2n)))) return(invisible())
    l <- lambda[j]
    gd <- .genlasso_gap_point(st, l, beta[, j], z2n, z1n, tol = tol)
    if (gd$relative < gap[j]) { gap[j] <<- gd$relative; pts[[j]] <<- gd; z2[, j] <<- z2n; z1[, j] <<- z1n }
    if (gap[j] <= tol) return(invisible())
    gn <- .genlasso_gap_point(st, l, bn, z2n, z1n, tol = tol)
    if (!is.finite(kn)) kn <- .genlasso_kkt_value(st, l, bn, z1n, z2n)
    cert <- kn <= tol && gn$relative <= tol
    if (cert || (kn <= tol && gn$objective < pts[[j]]$objective && gn$bound < pts[[j]]$bound)) {
      beta[, j] <<- bn; kkt[j] <<- kn; gap[j] <<- gn$relative; refined[j] <<- TRUE; pts[[j]] <<- gn
      z2[, j] <<- z2n; z1[, j] <<- z1n
    }
    invisible()
  }
  # 1. exact dual active-set solve
  q <- if (gamma > 0) p + m else m
  idx <- failing()
  if (length(idx) && isTRUE(st$refine) && as.double(p)^2 * q <= bvls_max_work) {
    fac <- .gl_factor(st)
    if (!is.null(fac) && isTRUE(fac$full_rank)) {
      # Pivoted factor x[, piv] = Q R: the dual of the problem in beta[piv],
      # with D[, piv] and z1[piv]; results mapped back.
      piv <- if (is.null(fac$piv)) seq_len(p) else fac$piv
      R <- if (!is.null(fac$Rfac)) fac$Rfac else diag(fac$rdiag, p)
      U0 <- matrix(vapply(idx, function(j) { w <- warm_dual(j)
        if (gamma > 0) c(w[seq_len(p)][piv], w[p + seq_len(m)]) else w[p + seq_len(m)] }, numeric(q)),
        ncol = length(idx))
      ref <- tryCatch(genlasso_dual_refine_cpp(R, as.double(fac$c), .as_dgC_matrix(st$D[, piv, drop = FALSE]),
                                               as.double(lambda[idx]), gamma, U0, max_flops = bvls_total_work),
                      error = function(e) NULL)
      if (!is.null(ref)) for (k in seq_along(idx)) {
        u <- ref$dual[, k]; bk <- numeric(p); bk[piv] <- ref$beta[, k]
        z1k <- numeric(p); if (gamma > 0) z1k[piv] <- u[seq_len(p)]
        consider(idx[k], bk, z1k, if (gamma > 0) u[p + seq_len(m)] else u, NA_real_)
      }
    }
  }
  # 2. engine at tol / 100, then tol / 1000, warm. A tighter target is not
  # always better: on the all-pairs sharing fixture the engine at tol / 1000
  # ended two points on best iterates with KKT residuals above tol, while at
  # tol / 100 both converged and certified.
  for (shrink in c(1e-2, 1e-3)) {
    idx <- failing()
    if (!length(idx)) break
    Z0 <- matrix(vapply(idx, warm_dual, numeric(p + m)), ncol = length(idx))
    eng <- tryCatch(genlasso_engine_refine_cpp(
      if (is.null(x) || methods::is(x, "sparseMatrix")) matrix(0, 1, 1) else x, as.double(y), st$D,
      as.double(lambda[idx]), gamma, beta[, idx, drop = FALSE], Z0,
      tol = tol * shrink, is_identity = is.null(x),
      Xsparse = if (!is.null(x) && methods::is(x, "sparseMatrix")) methods::as(x, "CsparseMatrix"),
      obs_weights = if (is.null(x)) weights), error = function(e) NULL)
    if (!is.null(eng)) for (k in seq_along(idx))
      consider(idx[k], eng$beta[, k], eng$dual_z1[, k], eng$dual_z2[, k], eng$kkt[k])
  }
  # 3. active-set polish (accepts any certified face solution; the gap decides)
  idx <- failing()
  if (length(idx)) {
    pol <- tryCatch(.genlasso_polish(beta[, idx, drop = FALSE], rep(0, length(idx)), rep(Inf, length(idx)),
                                     lambda[idx], x, y, st$D, gamma, tol, weights = weights, accept_any = TRUE),
                    error = function(e) NULL)
    if (!is.null(pol)) for (k in seq_along(idx)) if (isTRUE(pol$polished[k]))
      consider(idx[k], pol$beta[, k], pol$dual_z1[, k], pol$dual_z2[, k], pol$kkt[k])
  }
  list(beta = beta, kkt = kkt, gap = gap, refined = refined)
}

# GLM generalized lasso,
#   F(beta, a0) = sum_i phi_i(eta_i) + lam (gamma ||beta||_1 + ||D beta||_1),
#   eta = a0 1 + A beta + offset, phi_i = 1/2 w_i dev_i (raw scale),
# with the Fenchel dual of glm_lasso_certificate.h. phi_i is convex with
# inf phi_i = 0, so phi_i*(0) = 0 and phi_i(t) >= xi t - phi_i*(xi). For xi
# with 1'xi = 0 (free intercept) and -A'xi = z1 + D'z2 inside the boxes,
# Hoelder gives, for every (beta', a0'),
#   F(beta', a0') >= xi'eta' - sum phi_i*(xi_i) - xi'eta' = -sum_i phi_i*(xi_i).
# Take xi = s u, u_i = phi_i'(t_i) at the refit point (a0_r, beta_r): the
# loss minimized over the intercept and, for gamma = 0, over beta + N delta
# (N a basis of null(D); the penalty does not change along it), so that
# 1'u = 0 and (A N)'u = 0 to rounding (checked against the forward-error
# scale of the computed scores, glm_gap_refit_cpp; otherwise the gap is Inf).
# The remaining intercept score is charged as s |a0_r 1'u|; the exact
# remainder is s (a0_r - a0*) 1'u, so this term, like the gamma = 0 rho, is a
# backward error at rounding level, not a rigorous bound. Then v = -A'u lies in row(D), z2 completes the
# hint so that D'z2 = v (gamma = 0, row-space solver) or z1 = v - D'z2
# (gamma > 0), and s = min(1, box / max|z|) as for the Gaussian (A).
# Fenchel-Young at equality, phi_i*(u_i) = u_i t_i - phi_i(t_i), gives
#   F(beta_r, a0_r) - F* <= FY(s) + sum_j (gamma lam |beta_r,j| - s z1_j beta_r,j)
#        + sum_i (lam |(D beta)_i| - s z2_i (D beta)_i) + s |rho'beta_r|,
# FY(s) = sum_i [phi_i(t_i) + phi_i*(s u_i) - s u_i t_i] >= 0 (exact for the
# canonical links, a per-observation supremum otherwise; glm_gap_fenchel_young_cpp),
# rho = v - z1 - D'z2 the rounding residual. Adding the refit gain
# F(beta, a0) - F(beta_r, a0_r) bounds the excess of the returned point.
# Returns NULL when the loss is not convex in eta (Gaussian log and inverse,
# Gamma identity links) and NA for the closed-domain links (binomial log,
# Poisson identity and square root), which keep the KKT certificate alone.
# `polish`: NULL, or a function of point indices that returns the active-set
# polish of these points (.genlasso_polish). It is called for the points
# whose KKT residual or whose gap by their own dual is above the levels of
# .genlasso_screen_level, as for the Gaussian family (.genlasso_gap_screen),
# and for all points of the links without a gap. `polished` marks the points it
# replaced, and `start` holds the points and duals before the refinement below.
.genlasso_glm_gap <- function(x, y, D, gamma, lambda, beta, a0, z2, spec, weights, offset,
                              denoise = FALSE, tol = 1e-6, kkt = NULL, grp = NULL, polish = NULL) {
  # For grouped contrasts the row-space completion is unchanged. Project
  # and scale whole blocks, and exclude refinements for scalar boxes.
  if (!is.null(grp)) stopifnot(gamma == 0, all(grp$w > 0))
  beta <- as.matrix(beta); nl <- ncol(beta)
  code <- spec$code
  polished <- logical(nl)
  run_polish <- function(idx) {
    if (is.null(polish) || !length(idx)) return(invisible())
    pol <- polish(idx)
    beta[, idx] <<- pol$beta; a0[idx] <<- pol$a0; kkt[idx] <<- pol$kkt; polished[idx] <<- pol$polished
    z2n <- .genlasso_gap_hints(if (is.matrix(z2)) z2[, idx, drop = FALSE], pol, nrow(D))
    if (!is.matrix(z2)) z2 <<- matrix(NaN, nrow(D), nl)
    z2[, idx] <<- z2n
    invisible()
  }
  keep_all <- function(g) {
    run_polish(seq_len(nl))
    list(gap = g, beta = beta, a0 = a0, kkt = kkt, refined = logical(nl), polished = polished,
         start = list(beta = beta, z2 = z2))
  }
  if (!.family_eta_convex(spec)) return(keep_all(NULL))
  if (code %in% c(6L, 8L, 9L)) return(keep_all(rep(NA_real_, nl)))
  D <- .as_dgC_matrix(D, allow_empty_rows = TRUE); p <- ncol(D); m <- nrow(D); n <- length(y)
  y <- as.double(y); weights <- as.double(weights); offset <- as.double(offset)
  Af <- if (is.null(x)) function(b) b else function(b) as.numeric(x %*% b)
  Atf <- if (is.null(x)) function(u) u else function(u) as.numeric(Matrix::crossprod(x, u))
  Dt <- function(z) as.numeric(Matrix::crossprod(D, z))
  Mc <- if (denoise) matrix(0, n, 0) else matrix(1, n, 1)
  Nd <- matrix(0, p, 0); Nb <- NULL
  if (gamma == 0) {
    Nb <- .sparse_null_basis(D)
    if (is.null(Nb)) return(keep_all(rep(Inf, nl)))
    Nd <- as.matrix(Nb)
    if (ncol(Nd)) Mc <- cbind(Mc, if (is.null(x)) Nd else as.matrix(x %*% Nd))
  }
  # The row-space solver is built on first use (.gl_solver), as for the
  # Gaussian family.
  acs <- if (is.null(x)) NULL else .gl_abs_col_stats(x, weights * y)
  stG <- list(grp = grp, D = D, m = m, Dcap = if (m > 0) max(Matrix::colSums(abs(D))) else 0,
              qrN = if (ncol(Nd)) qr(Nd), kD = if (m > 0) max(diff(D@p)) else 0,
              nA = if (is.null(x)) 1 else n,
              Acol1 = if (is.null(x)) 1 else max(acs$colsum, 0),
              absAtb = if (is.null(x)) max(abs(weights * y), 0) else max(acs$aty, 0),
              cache = new.env(parent = emptyenv()))
  stG$cache$N <- Nb
  # Directions of the refit: the intercept (not for denoising, whose gauge
  # holds it fixed) and A N; dependent columns are dropped.
  icol <- !denoise
  qMc <- score_basis <- NULL
  if (ncol(Mc)) {
    # The projection uses the default QR tolerance. A full rank result
    # there also keeps every column at the tighter 1e-10 rank check.
    qMc <- qr(Mc)
    # With an explicit identity design and differences annihilating
    # constants, the intercept belongs to the free space by construction.
    # The null basis can represent it only up to rounding.
    redundant_intercept <- !denoise && qMc$rank < ncol(Mc) &&
      n == p && !is.null(x) && all(Matrix::rowSums(D) == 0) &&
      all(Matrix::diag(x) == 1) && Matrix::nnzero(x) == n
    if (!redundant_intercept) score_basis <- .gl_score_basis(Mc, qMc)
    if (is.null(score_basis) && qMc$rank < ncol(Mc)) {
      qm <- qr(Mc, tol = 1e-10)
      keep <- sort(qm$pivot[seq_len(qm$rank)])
      if (length(keep) < ncol(Mc)) {
        Mc <- Mc[, keep, drop = FALSE]
        qMc <- if (ncol(Mc)) qr(Mc)
      }
      icol <- icol && 1L %in% keep
      Nd <- Nd[, keep[keep > (!denoise)] - (!denoise), drop = FALSE]
    }
  }
  # An orthonormal basis avoids squaring the condition number in
  # the refit's weighted normal equations.
  if (!is.null(score_basis)) Mc <- score_basis
  # Design of the Lagrangian dual point (B): the intercept and A, dense, when
  # one Fisher iteration (forming M'WM, n (p + 1)^2 flops) costs at most 1e8,
  # with at most 50 iterations. Denoising needs no design:
  # its Lagrangian minimizer is separable (glm_gap_diag_refit_cpp).
  MB <- if (!denoise && as.double(n) * (p + 1)^2 <= 1e8) cbind(rep(1, n), as.matrix(x)) else NULL
  B_ok <- denoise || !is.null(MB)
  # Fisher weights for the model dual (refinement); needs n > p (or denoising)
  # and the work bound of the Gaussian refinement (p^2 q <= 1e9).
  Rq <- NULL
  if (is.null(grp) && B_ok && as.double(p)^2 * (if (gamma > 0) p + m else m) <= 1e9 && (denoise || n > p)) {
    fam <- spec$family
    Rq <- list(weights = function(eta) {
      e <- eta + offset; mu <- fam$linkinv(e); me <- fam$mu.eta(e); V <- fam$variance(mu)
      w <- weights * me^2 / V
      if (all(is.finite(w)) && all(w >= 0)) list(w = w, mu = mu, me = me) else NULL })
  }
  z2 <- if (is.matrix(z2) && nrow(z2) == m && ncol(z2) == nl) z2 else matrix(NaN, m, nl)
  # Total work budget of the model-dual solves over the path.
  budget <- new.env(parent = emptyenv()); budget$left <- 5e10
  # The bound at one point (b, a0j) with hint duals zh: list(relative, bound, objective).
  # screen = TRUE: the bound by the refit alone, without (B).
  point_gap <- function(b, a0j, l, zh, screen = FALSE) {
    bad <- list(relative = Inf, bound = Inf, objective = Inf)
    if (!all(is.finite(b)) || !is.finite(a0j)) return(bad)
    eta0 <- a0j + Af(b)
    Db <- as.numeric(D %*% b)
    pen <- l * gamma * sum(abs(b)) + .gl_pen2(stG, Db, l)
    rf <- glm_gap_refit_cpp(Mc, eta0, y, weights, offset, code, spec$theta, spec$var_power)
    if (!isTRUE(rf$valid) || !is.finite(rf$loss0)) return(bad)
    F <- rf$loss0 + pen; bad$objective <- F
    if (!isTRUE(rf$score_ok)) return(bad)
    if (!is.null(score_basis) && !.gl_score_ok(score_basis, rf$u)) return(bad)
    gain <- max(0, rf$loss0 - rf$loss)
    br <- b; a0r <- a0j
    if (!is.null(score_basis)) {
      # Use the original coefficients. The identity for (B) below adds
      # the term -s u'(eta0 - eta_refit), avoiding an unstable recovery
      # of the coefficients of the refit in the original coordinates.
      gain <- gain + abs(sum(rf$u * (eta0 - rf$eta)))
    } else if (ncol(Mc)) {
      delta <- qr.coef(qMc, rf$eta - eta0); delta[!is.finite(delta)] <- 0
      if (icol) a0r <- a0j + delta[1]
      if (ncol(Nd)) br <- b + as.numeric(Nd %*% delta[(icol + 1L):length(delta)])
    }
    v <- -Atf(rf$u)
    zh <- if (length(zh) == m && all(is.finite(zh))) .gl_proj2(stG, zh, l) else numeric(m)
    if (gamma > 0) {
      z1 <- v - Dt(zh); za <- zh
      mz <- max(abs(z1), 0); s <- if (mz > gamma * l) gamma * l / mz else 1
    } else {
      za <- .genlasso_gap_complete(stG, v, zh, rf$uscale)
      z1 <- numeric(p)
      mz <- .gl_ratio2(stG, za, 1); s <- if (mz > l) l / mz else 1
    }
    rho <- v - z1 - Dt(za)
    lin <- sum(pmax(0, gamma * l * abs(br) - s * z1 * br)) + .gl_lin2(stG, za, Db, l, s)
    fy <- glm_gap_fenchel_young_cpp(rf$eta, y, weights, offset, code, spec$theta, spec$var_power, s)
    # The rounding residuals: rho as in .gl_bound_q (rigorous for gamma > 0,
    # a backward error for gamma = 0) and the intercept score, s a0_r 1'u,
    # which the refit leaves at rounding level (restored).
    charge <- if (gamma > 0) 2 * s * max(abs(rho), 0) * (rf$loss0 + pen) / (gamma * l) else s * sum(abs(rho) * abs(br))
    bound <- if (gamma == 0 && !.gl_rho_ok(stG, rho, v, za, rf$uscale)) Inf else
      gain + fy + lin + charge + s * abs(a0r * sum(rf$u))
    # (B) Lagrangian dual point, as for the Gaussian: with z clipped into the
    # boxes and t = z1 + D'z2, (a~, beta~) minimizes L(a + A b) + t'b (Fisher
    # scoring from the returned point), xi = s u, u = phi'(eta~), and
    #   F(beta, a0) - D(xi) = sum_j (gamma lam |beta_j| - s z1_j beta_j)
    #       + sum_i (lam |(D beta)_i| - s z2_i (D beta)_i) + FY(s)
    #       + [L(eta) - L(eta~) - s u'(eta - eta~)] + s a0 1'u - s rho'beta,
    # eta without the offset (which phi_i absorbs; for denoising, whose gauge
    # holds a0 fixed, a0 joins the offset). The bracket is the Bregman
    # divergence of L (plus (1 - s) u'(eta - eta~)), second order in the dual
    # error; the last two terms are rounding and are added in absolute value.
    offB <- if (denoise) offset + a0j else offset
    etaB <- if (denoise) Af(b) else eta0
    Bbound <- function(z1c, z2c) {
      tt <- z1c + Dt(z2c)
      rb <- if (denoise)
        glm_gap_diag_refit_cpp(etaB, y, weights, offB, code, spec$theta, spec$var_power, tt, 100L)
      else glm_gap_refit_cpp(MB, etaB, y, weights, offB, code, spec$theta, spec$var_power,
                             lin = c(0, tt), max_iter = 50L)
      if (!isTRUE(rb$valid)) return(Inf)
      # Only feasibility matters, not how well eta~ minimizes: the identity
      # below holds at any eta~ whose scores along the intercept and A N vanish
      # (the rest of A'u + t is absorbed by z). On badly conditioned designs
      # the full Fisher scoring stalls above rounding, so the small refit over
      # those directions (on which t'N delta = 0) finishes it.
      # Mc is never empty here: it holds the intercept (regression) or a basis
      # of null(D), which contains the constants (denoising requires rows of D
      # summing to zero).
      if (!ncol(Mc)) return(Inf)
      rs <- glm_gap_refit_cpp(Mc, rb$eta, y, weights, offB, code, spec$theta, spec$var_power)
      if (!isTRUE(rs$valid) || !isTRUE(rs$score_ok)) return(Inf)
      if (!is.null(score_basis) && !.gl_score_ok(score_basis, rs$u)) return(Inf)
      rb$eta <- rs$eta; rb$u <- rs$u; rb$loss <- rs$loss; rb$uscale <- rs$uscale
      u <- rb$u; v2 <- -Atf(u)
      if (gamma > 0) { z2b <- z2c; z1b <- v2 - Dt(z2c); mz <- max(abs(z1b), 0)
        sb <- if (mz > gamma * l) gamma * l / mz else 1
      } else { z2b <- .genlasso_gap_complete(stG, v2, z2c, rb$uscale); z1b <- numeric(p)
        mz <- .gl_ratio2(stG, z2b, 1); sb <- if (mz > l) l / mz else 1 }
      rhob <- v2 - z1b - Dt(z2b)
      if (gamma == 0 && !.gl_rho_ok(stG, rhob, v2, z2b, rb$uscale)) return(Inf)
      Cb <- sum(pmax(0, gamma * l * abs(b) - sb * z1b * b)) + .gl_lin2(stG, z2b, Db, l, sb)
      fyb <- glm_gap_fenchel_young_cpp(rb$eta, y, weights, offB, code, spec$theta, spec$var_power, sb)
      breg <- rb$loss0 - rb$loss - sb * sum(u * (etaB - rb$eta))
      rnd <- sb * (if (denoise) 0 else abs(a0j * sum(u))) +
        (if (gamma > 0) 2 * sb * max(abs(rhob), 0) * F / (gamma * l) else sb * sum(abs(rhob) * abs(b)))
      bB <- max(0, Cb + fyb + breg + rnd)
      if (is.finite(bB)) bB else Inf
    }
    if (!screen && !(bound / F <= tol) && B_ok) {
      z2c <- .gl_proj2(stG, za, l)
      z1c <- if (gamma > 0) pmin(pmax(z1, -gamma * l), gamma * l) else numeric(p)
      bound <- min(bound, Bbound(z1c, z2c))
      # Better duals: the exact dual of the Fisher quadratic model of the loss
      # at the returned point (a weighted Gaussian generalized lasso, intercept
      # profiled by weighted centering), by the bounded least-squares solve
      # used for the Gaussian family. At the solution the model's minimizer is
      # the solution itself, so its dual is the problem's dual; near it the
      # error is of the order of the primal error.
      if (!(bound / F <= tol) && !is.null(Rq) && budget$left > 0) {
        wq <- Rq$weights(eta0); if (!is.null(wq)) {
          md <- .genlasso_glm_model_dual(wq, eta0, y = y, x = x, denoise = denoise, D = D,
                                         gamma = gamma, l = l, u0 = c(if (gamma > 0) z1c, z2c),
                                         max_flops = budget$left)
          if (!is.null(md)) {
            budget$left <- budget$left - md$flops_used
            bound <- min(bound, Bbound(md$z1, md$z2))
          }
        }
      }
    }
    rel <- if (F > 0) bound / F else if (bound == 0) 0 else Inf
    if (is.nan(rel)) rel <- Inf
    list(relative = rel, bound = bound, objective = F)
  }
  pts <- vector("list", nl)
  gap <- rep(Inf, nl)
  level <- if (!is.null(polish) && length(kkt) == nl) .genlasso_screen_level(tol)
  if (!is.null(level)) for (j in which(is.finite(kkt) & kkt <= level[["kkt"]])) {
    pts[[j]] <- point_gap(beta[, j], a0[j], lambda[j], z2[, j], screen = TRUE)
    gap[j] <- pts[[j]]$relative
  }
  run_polish(if (is.null(level)) seq_len(nl) else which(!(gap <= level[["gap"]])))
  start <- list(beta = beta, z2 = z2)
  for (j in which(polished | !(gap <= tol))) {
    pts[[j]] <- point_gap(beta[, j], a0[j], lambda[j], z2[, j])
    gap[j] <- pts[[j]]$relative
  }
  a0 <- as.double(a0); refined <- logical(nl)
  # Refinement: points whose KKT residual passed but whose gap did not are
  # re-solved by the same engine at tol / 100, then tol / 1000, warm-started from the point
  # (glm_genlasso_refine_cpp). As for the Gaussian family, the new dual first
  # bounds the returned point, which is kept if that certifies it; otherwise
  # the new point replaces it when it passes the KKT residual and either its
  # gap or both its objective and its bound improve.
  for (shrink in c(1e-2, 1e-3)) {
  idx <- if (is.null(grp) && length(kkt) == nl) which(is.finite(kkt) & kkt <= tol & !(gap <= tol)) else integer(0)
  if (length(idx)) {
    Z0 <- vapply(idx, function(j) { zz <- z2[, j]; l <- lambda[j]
      c(numeric(p), if (all(is.finite(zz))) pmin(pmax(zz, -l), l) else numeric(m)) }, numeric(p + m))
    ref <- tryCatch(glm_genlasso_refine_cpp(
      if (!is.null(x) && !methods::is(x, "sparseMatrix")) as.matrix(x),
      if (!is.null(x) && methods::is(x, "sparseMatrix")) methods::as(x, "CsparseMatrix"),
      y, weights, offset, code, spec$theta, spec$var_power, D, as.double(lambda[idx]), gamma,
      beta[, idx, drop = FALSE], a0[idx], matrix(Z0, ncol = length(idx)), tol * shrink),
      error = function(e) NULL)
    if (!is.null(ref)) for (k in seq_along(idx)) {
      j <- idx[k]; l <- lambda[j]; zn <- ref$dual_z2[, k]
      if (!all(is.finite(zn))) next
      gd <- point_gap(beta[, j], a0[j], l, zn)
      if (gd$relative < gap[j]) { gap[j] <- gd$relative; pts[[j]] <- gd; z2[, j] <- zn }
      if (gap[j] <= tol) next
      gn <- point_gap(ref$beta[, k], ref$a0[k], l, zn); kn <- ref$kkt[k]
      if (is.finite(kn) && kn <= tol && (gn$relative <= tol ||
          (gn$objective < pts[[j]]$objective && gn$bound < pts[[j]]$bound))) {
        beta[, j] <- ref$beta[, k]; a0[j] <- ref$a0[k]; kkt[j] <- kn
        gap[j] <- gn$relative; pts[[j]] <- gn; refined[j] <- TRUE; z2[, j] <- zn
      }
    }
  }
  }
  list(gap = gap, beta = beta, a0 = a0, kkt = kkt, refined = refined, polished = polished, start = start,
       bound = vapply(pts, `[[`, numeric(1), "bound"))
}

# Group fused lasso, 1/2 ||b - A beta||^2 + lam sum_g w_g ||(D beta)_g||_2:
# the Gaussian bounds (A) and (C) above with the boxes of z2 replaced by the
# balls ||z2_g||_2 <= lam w_g (.gl_proj2, .gl_ratio2, .gl_lin2). Points whose
# KKT residual passed but whose gap did not are re-solved by the same engine
# at tol / 100, then tol / 1000 (ssnal_groupfused_path_cpp over those lambdas, warm from one
# to the next); as for the generalized lasso, its dual first bounds the
# returned point, which is kept if that certifies it, and otherwise its point
# replaces the returned one when it passes the KKT residual and either its gap
# or both its objective and its bound improve. `eng` holds the engine
# arguments of the fit.
.groupfused_gap_certify <- function(x, y, D, dgid, gw, lambda, beta, kkt, z2, tol,
                                    weights = NULL, eng = NULL, exact_zero = FALSE,
                                    head_zero = integer(0), head = NULL) {
  beta <- as.matrix(beta); nl <- ncol(beta)
  refined <- head_used <- logical(nl)
  if (nl == 0L) return(list(beta = beta, kkt = kkt, gap = numeric(0), refined = refined,
                            head_used = head_used, resolved = logical(0),
                            parts = matrix(NA_real_, 0, 3), zeroed = integer(0),
                            zero_rejected = logical(0)))
  # Blocks with weight zero carry no penalty, so their rows impose no dual
  # condition: the dual problem is that of the positively weighted rows, and
  # the directions those rows leave free are unpenalized like null(D). The gap
  # is therefore formed with D restricted to those rows (the objective is
  # unchanged); a zero radius on a kept row would force the dual scale to 0.
  gw <- as.double(gw); dgid <- as.integer(dgid)
  Dfull <- .as_dgC_matrix(D, allow_empty_rows = TRUE); m_full <- nrow(Dfull)
  keep_row <- gw[dgid + 1L] > 0
  # The compiled check either certifies the whole path or leaves every
  # point for the general completion, refinement and zero-set checks below.
  if (exact_zero && is.matrix(x) && is.double(x) &&
      is.null(weights) && all(keep_row) && length(kkt) == nl &&
      all(is.finite(kkt) & kkt <= tol) && is.matrix(z2) && is.double(z2) &&
      is.double(beta) && is.double(y) && length(Dfull@x) == m_full &&
      (!length(head_zero) || identical(head_zero, 1L))) {
    quick <- .selection_certify_cpp(x, y, Dfull, dgid, gw, as.double(lambda),
                                    beta, z2, tol, length(head_zero) > 0L)
    if (length(quick)) {
      changed <- quick$zeroed > 0L
      if (any(changed)) kkt[changed] <- apply(quick$parts[changed, , drop = FALSE], 1L, max)
      quick$kkt <- kkt
      quick$refined <- quick$head_used <- quick$resolved <- logical(nl)
      return(quick)
    }
  }
  if (all(keep_row)) {
    st <- .genlasso_gap_setup(x, y, D, 0, weights, grp = list(id = dgid + 1L, w = gw))
  } else {
    kept <- which(gw > 0)
    st <- .genlasso_gap_setup(x, y, Dfull[keep_row, , drop = FALSE], 0, weights,
                              grp = list(id = match(dgid[keep_row] + 1L, kept), w = gw[kept]))
  }
  m <- nrow(st$D)
  z2_in <- z2
  z2 <- if (is.matrix(z2) && nrow(z2) == m_full && ncol(z2) >= nl) z2[keep_row, , drop = FALSE] else matrix(NaN, m, nl)
  pts <- lapply(seq_len(nl), function(j) .genlasso_gap_point(st, lambda[j], beta[, j], z2[, j], tol = tol))
  gap <- vapply(pts, `[[`, numeric(1), "relative")
  parts <- matrix(NA_real_, nl, 3)   # KKT components of replaced points
  # The dual (all rows of D) behind the KKT residual of each returned point
  # (the engine's, or the refinement's when the refinement replaces beta), for
  # the exact zeroing below.
  zcert <- if (is.matrix(z2_in) && nrow(z2_in) == m_full && ncol(z2_in) >= nl)
    z2_in[, seq_len(nl), drop = FALSE] else matrix(NaN, m_full, nl)
  # At an automatic path head a tiny violation of D beta = 0 can carry
  # a substantial penalty. Before re-solving, test the constrained fit
  # and dual from lambda_max_groupfused against the original problem.
  if (!is.null(head) && 1L %in% head_zero &&
      !isTRUE(kkt[1] <= tol && gap[1] <= tol) &&
      all(is.finite(c(head$beta, head$dual)))) {
    hp <- .groupfused_kkt_parts(st, Dfull, dgid + 1L, gw, lambda[1], head$beta, head$dual)
    if (all(is.finite(hp)) && max(hp) <= tol) {
      hg <- .genlasso_gap_point(st, lambda[1], head$beta, head$dual[keep_row], tol = tol)
      if (is.finite(hg$relative) && hg$relative <= tol) {
        beta[, 1] <- head$beta
        zcert[, 1] <- head$dual
        parts[1, ] <- hp
        kkt[1] <- max(hp)
        pts[[1]] <- hg
        gap[1] <- hg$relative
        head_used[1] <- refined[1] <- TRUE
      }
    }
  }
  # Points whose KKT residual did not pass are re-solved once with the
  # active-set correction of the z-form step: a block inside its ball
  # but close to its sphere can make the default line search jam, and the
  # correction treats such blocks as active. Only these points pay for it. The
  # re-solve starts from the first such point (primal and dual) and runs warm
  # through the others. A new point replaces the returned one only when it
  # passes the KKT residual at tol and either passes the duality gap or
  # lowers both the objective and the bound, the rule of the refinement below
  # (`resolved`; the point is then also `polished`).
  # The z-form uses the active-set correction. On a wide dense design
  # with independent contrast rows, try the coefficient-space solver
  # before repeating the same y-form with a tighter tolerance. In this
  # case replace a fit only when the original KKT and gap checks pass.
  # Its work is not added to fit$diagnostics or fit$npasses.
  # (Undocumented A/B switch: SSNAL_GF_ACTIVE_CORRECTION starting with 0 skips it.)
  resolved <- logical(nl)
  bad <- which(!(is.finite(kkt) & kkt <= tol))
  rescue <- !is.null(eng) && !startsWith(Sys.getenv("SSNAL_GF_ACTIVE_CORRECTION"), "0")
  wide_retry <- rescue && !isTRUE(eng$is_identity) && is.null(eng$Xsparse) &&
    is.matrix(eng$A) && nrow(eng$A) < ncol(eng$A) && ncol(eng$A) <= 3000L &&
    !isTRUE(eng$rank_deficient) && !nzchar(Sys.getenv("SSNAL_GF_BETA"))
  # A point can meet the KKT tolerance and still miss the gap. For such
  # points start the first tighter solve from the returned primal and dual
  # with the same active-set correction. Keep the cold retries below.
  for (gap_only in c(FALSE, TRUE)) {
    if (gap_only) bad <- which(is.finite(kkt) & kkt <= tol & gap > tol)
    if (!length(bad) || !rescue) next
    if (!wide_retry && !.groupfused_zform_route(eng, ncol(Dfull))) break
    target <- if (wide_retry) tol * 1e-3 else if (gap_only) tol * 1e-2 else tol
    r <- tryCatch(ssnal_groupfused_path_cpp(eng$A, as.double(y), Dfull, dgid, gw,
      as.double(lambda[bad]), sigma0 = 1, tol = target, max_outer = 500L, max_inner = 500L,
      is_identity = eng$is_identity, Xsparse = eng$Xsparse, return_dual = TRUE,
      rank_deficient = eng$rank_deficient, obs_weights = weights,
      active_correction = TRUE, beta0 = if (!wide_retry) as.double(beta[, bad[1]]),
      dual0 = if (!wide_retry && all(is.finite(zcert[, bad[1]]))) as.double(zcert[, bad[1]])),
      error = function(e) NULL)
    if (!is.null(r)) for (k in seq_along(bad)) {
      j <- bad[k]; zn <- r$dual[, k]; bn <- r$beta[, k]; kn <- r$kkt[k]
      if (!all(is.finite(c(zn, bn))) || !(is.finite(kn) && kn <= tol)) next
      gn <- .genlasso_gap_point(st, lambda[j], bn, zn[keep_row], tol = tol)
      if (wide_retry && !isTRUE(gn$relative <= tol)) next
      if (!(gn$relative <= tol ||
            (gn$objective < pts[[j]]$objective && gn$bound < pts[[j]]$bound))) next
      beta[, j] <- bn; kkt[j] <- kn; resolved[j] <- TRUE
      parts[j, ] <- c(r$kkt_stationarity[k], r$kkt_complementarity[k], r$kkt_feasibility[k])
      zcert[, j] <- zn; z2[, j] <- zn[keep_row]
      pts[[j]] <- gn; gap[j] <- gn$relative
    }
  }
  # The first two attempts start cold and can stop at the same point. The last
  # one starts from the solution at the previous lambda and may use the
  # active-set solver of the path.
  for (attempt in 1:3) {
  shrink <- c(1e-2, 1e-3, 1e-2)[attempt]
  idx <- which(is.finite(kkt) & kkt <= tol & !(gap <= tol))
  grid <- if (attempt == 3L) sort(unique(c(idx, idx[idx > 1L] - 1L))) else idx
  if (length(idx) && !is.null(eng) && (attempt < 3L || length(grid) > length(idx))) {
    r <- tryCatch(ssnal_groupfused_path_cpp(eng$A, as.double(y), Dfull, dgid, gw,
      as.double(lambda[grid]), sigma0 = 1, tol = tol * shrink, max_outer = 500L, max_inner = 500L,
      is_identity = eng$is_identity, Xsparse = eng$Xsparse, return_dual = TRUE,
      rank_deficient = eng$rank_deficient, obs_weights = weights, allow_nested = attempt == 3L), error = function(e) NULL)
    if (!is.null(r)) for (k in match(idx, grid)) {
      j <- grid[k]; l <- lambda[j]; zn <- r$dual[keep_row, k]; bn <- r$beta[, k]
      if (!all(is.finite(c(zn, bn)))) next
      gd <- .genlasso_gap_point(st, l, beta[, j], zn, tol = tol)
      # The refinement dual tightens the gap of the kept point only; it belongs
      # to the refined beta, so it does not replace the dual in zcert, whose
      # role is the KKT check of the kept beta (the zeroing recheck uses the
      # gap through pts[[j]]).
      if (gd$relative < gap[j]) { gap[j] <- gd$relative; pts[[j]] <- gd }
      if (gap[j] <= tol) next
      gn <- .genlasso_gap_point(st, l, bn, zn, tol = tol)
      kn <- r$kkt[k]
      if (is.finite(kn) && kn <= tol && (gn$relative <= tol ||
          (gn$objective < pts[[j]]$objective && gn$bound < pts[[j]]$bound))) {
        beta[, j] <- bn; kkt[j] <- kn; gap[j] <- gn$relative; refined[j] <- TRUE; pts[[j]] <- gn
        parts[j, ] <- c(r$kkt_stationarity[k], r$kkt_complementarity[k], r$kkt_feasibility[k])
        zcert[, j] <- r$dual[, k]
      }
    }
  }
  }
  zeroed <- integer(nl); zero_rejected <- logical(nl); zero_tier <- integer(nl)
  if (exact_zero) {
    gid1 <- dgid + 1L
    selected <- .selection_columns(Dfull)
    for (j in which(is.finite(kkt) & kkt <= tol & gap <= tol)) {
      ez <- .groupfused_zero_point(st, Dfull, gid1, gw, lambda[j], beta[, j], zcert[, j],
                                   keep_row, pts[[j]], tol, all_inactive = j %in% head_zero,
                                   selected = selected)
      if (is.null(ez)) next
      if (!ez$kept) { zero_rejected[j] <- TRUE; next }
      beta[, j] <- ez$beta; kkt[j] <- max(ez$parts); gap[j] <- ez$gap
      parts[j, ] <- ez$parts; zeroed[j] <- ez$zeroed; zero_tier[j] <- ez$tier
    }
  }
  list(beta = beta, kkt = kkt, gap = gap, refined = refined, parts = parts,
       zeroed = zeroed, zero_rejected = zero_rejected, zero_tier = zero_tier,
       resolved = resolved, head_used = head_used)
}

# TRUE when ssnal_groupfused_path_cpp() solves with the z-form, the only route
# on which the active-set correction acts: denoising unless the coefficient-
# space ALM takes it (rank-deficient D), a sparse design (mode 2 or its tall
# dense fallback), and a dense tall design. Mirrors the dispatch of
# ssnal_groupfused_path() (ssnal_engine_groupfused.h).
.groupfused_zform_route <- function(eng, p) {
  b <- Sys.getenv("SSNAL_GF_BETA")
  beta_forced <- startsWith(b, "1"); beta_off <- startsWith(b, "0")
  beta_route <- function(shape) shape && (beta_forced || (!beta_off && isTRUE(eng$rank_deficient)))
  if (isTRUE(eng$is_identity)) return(!beta_route(TRUE))
  if (!is.null(eng$Xsparse)) {
    xs <- eng$Xsparse; n <- nrow(xs)
    if (n >= p) return(TRUE)
    fill <- Matrix::nnzero(Matrix::crossprod(xs))
    return(fill <= 0.25 * p * p)
  }
  nrow(eng$A) >= ncol(eng$A)
}

# Exact zeros of the group fused lasso. The KKT certificate of the
# engines (gf_certificate, ssnal_engine_groupfused.h) requires
# (D beta)_g = prox_{lam w_g ||.||}((D beta)_g + z_g) and charges a block that
# this proximal map sends to zero exactly ||(D beta)_g|| / (1 + ||(D beta)_g||)
# as complementarity error. Candidate sets of positively weighted blocks are
# tried in turn, largest first, each with the same recertification:
#   1. at the head of an automatic path (`all_inactive`), every block;
#   2. every block with ||(D beta)_g|| <= tol (1 + ||(D beta)_g||), a norm
#      within the resolution of the KKT residual at `tol`, together with the
#      blocks of set 3;
#   3. the blocks that the proximal map sends to zero,
#      ||(D beta)_g + z_g|| <= lam w_g;
#   4. when set 2 failed, the kept set (or none) plus a prefix, in
#      increasing order of norm, of the remaining blocks of set 2 that
#      recertifies, found by bisection (a recertifying prefix, not
#      necessarily the longest, since recertification need not be monotone
#      in the prefix length).
# At the head the solution is zero on every penalized block when lambda is at
# least the exact lambda_max. lambda_max_groupfused() returns lambda_max for a
# full-row-rank D and, on the rank-deficient route (every overlapping selection
# D), a lower bound of the ratio iteration times 1.005, checked by a completed
# dual to be at least lambda_max (.groupfused_head_certify(); uncertified only
# when no row-space solver is available). The
# solver's dual, which is not unique when D has more rows than rank, can lie on
# the boundary of a zero block. Neither set 1 nor set 2 is relied on
# for correctness: the rows of a candidate set are set to zero through the
# coefficients they determine (.groupfused_zero_beta), and the new point is kept
# only if, with the same dual, its KKT residual and its duality gap are at most
# tol and its objective is at most the old objective plus the old certified
# bound (the absolute gap). The gap of the new point is first bounded with the
# dual point of the old one (one objective evaluation), and a new dual point is
# formed only when that bound does not certify. The gap bounds F(beta) - F*
# without reference to the scale of the data. A point that fails every set is
# returned unzeroed.
# Returns NULL when no block qualifies, else list(kept, beta, parts, gap,
# zeroed, tier).
.groupfused_zero_point <- function(st, D, gid1, gw, lam, beta, z, keep_row, pt, tol,
                                   all_inactive = FALSE, selected = NULL) {
  if (length(z) != nrow(D) || !all(is.finite(z))) return(NULL)
  Db <- as.numeric(D %*% beta)
  nb <- sqrt(as.numeric(rowsum(Db^2, gid1, reorder = TRUE)))
  vn <- sqrt(as.numeric(rowsum((Db + z)^2, gid1, reorder = TRUE)))
  rad <- lam * gw
  prox_set <- rad > 0 & vn <= rad
  small_set <- prox_set | (rad > 0 & nb <= tol * (1 + nb))
  head_set <- if (all_inactive) rad > 0 else small_set
  try_set <- function(inactive) {
    todo <- inactive & nb > 0
    if (!any(todo)) return(NULL)
    if (is.null(selected)) {
      bz <- .groupfused_zero_beta(D, which(inactive[gid1]), beta)
    } else {
      bz <- beta
      bz[selected[inactive[gid1]]] <- 0
    }
    nbz <- sqrt(as.numeric(rowsum(as.numeric(D %*% bz)^2, gid1, reorder = TRUE)))
    zeroed <- sum(todo & nbz == 0)
    # Only rows of other forms qualified (for example second differences):
    # nothing was set to zero.
    if (zeroed == 0L) return(NULL)
    parts <- .groupfused_kkt_parts(st, D, gid1, gw, lam, bz, z)
    if (!(all(is.finite(parts)) && max(parts) <= tol))
      return(list(kept = FALSE, beta = bz, parts = parts, gap = Inf, zeroed = zeroed))
    # The dual point that bounded the old point bounds the new one: by weak
    # duality F* >= G(theta) = F(beta) - bound, so F(beta') - F* <=
    # F(beta') - F(beta) + bound. Only if that does not certify is a new dual
    # point formed (.genlasso_gap_point).
    r <- st$b - st$A(bz)
    Fz <- 0.5 * sum(r^2) + .gl_pen2(st, as.numeric(st$D %*% bz), lam)
    bz_bound <- Fz - pt$objective + pt$bound
    rel <- if (Fz > 0) max(bz_bound, 0) / Fz else if (bz_bound <= 0) 0 else Inf
    if (!(is.finite(rel) && rel <= tol)) {
      g <- .genlasso_gap_point(st, lam, bz, z[keep_row], tol = tol)
      rel <- g$relative; Fz <- g$objective
    }
    kept <- is.finite(rel) && rel <= tol && Fz <= pt$objective + pt$bound
    list(kept = kept, beta = bz, parts = parts, gap = rel, zeroed = zeroed)
  }
  # Candidate sets, largest first; a set equal to the previous one is skipped.
  sets <- list(head_set, small_set, prox_set)
  out <- NULL; prev <- NULL
  for (k in seq_along(sets)) {
    if (!is.null(prev) && identical(sets[[k]], prev)) next
    prev <- sets[[k]]
    o <- try_set(sets[[k]])
    if (is.null(o)) next
    o$tier <- k; out <- o
    if (o$kept) break
  }
  # Set 2 is all or nothing: a block of norm below about tol that is a small
  # active block, not a zero, makes it fail, and then the other small blocks
  # stay unzeroed too. The small blocks outside the kept set are therefore
  # added in increasing order of norm, and bisection finds a prefix that
  # recertifies (not necessarily the longest one, since recertification need
  # not be monotone in the prefix length; each try is one recertification).
  kept_set <- if (!is.null(out) && out$kept) sets[[out$tier]] else logical(length(nb))
  cand <- which(small_set & !kept_set & nb > 0)
  if (length(cand) && !(isTRUE(out$kept) && out$tier <= 2L)) {
    cand <- cand[order(nb[cand])]
    lo <- 0L; hi <- length(cand)
    while (hi - lo > 1L) {
      mid <- (lo + hi) %/% 2L
      trial <- kept_set; trial[cand[seq_len(mid)]] <- TRUE
      o <- try_set(trial)
      if (!is.null(o) && o$kept) { lo <- mid; o$tier <- 4L; out <- o } else hi <- mid
    }
  }
  out
}

# Coefficients after setting the rows `rows` of D beta to zero. A coefficient is
# set to zero only when the zeroed rows imply it: a row whose other entries
# multiply coefficients already known to be zero (for the selection D of
# overlap_group_matrix(), every row; repeated to a fixed point, which also
# covers chains of differences ending in such a row). Rows that remain with two
# entries of equal magnitude and opposite sign (differences, as in fusion
# operators) join their coefficients, and each connected set is set to its mean,
# the Euclidean projection onto equal values, so that those rows are exactly
# zero. Other rows are left as they are (their entries stay at the solver's
# accuracy). The connected sets come from .gf_components (vectorized).
.groupfused_zero_beta <- function(D, rows, beta) {
  p <- ncol(D)
  Dz <- methods::as(D[rows, , drop = FALSE], "TsparseMatrix")
  nzv <- Dz@x != 0
  ri <- Dz@i[nzv] + 1L; ci <- Dz@j[nzv] + 1L; xv <- Dz@x[nzv]
  known <- logical(p)
  repeat {
    live <- !known[ci]
    cnt <- tabulate(ri[live], nbins = length(rows))
    single <- live & cnt[ri] == 1L
    new <- unique(ci[single])
    new <- new[!known[new]]
    if (!length(new)) break
    known[new] <- TRUE
  }
  out <- beta
  out[known] <- 0
  live <- !known[ci]
  cnt <- tabulate(ri[live], nbins = length(rows))
  two <- live & cnt[ri] == 2L
  if (any(two)) {
    o <- order(ri[two]); c2 <- ci[two][o]; x2 <- xv[two][o]
    a <- seq(1L, length(c2), by = 2L); b <- a + 1L
    diff_row <- x2[a] == -x2[b]
    if (any(diff_row)) {
      u <- c2[a[diff_row]]; v <- c2[b[diff_row]]
      root <- .gf_components(p, u, v)
      members <- unique(c(u, v))
      comp <- root[members]
      idx <- match(comp, sort(unique(comp)))
      means <- as.numeric(rowsum(out[members], idx)) / tabulate(idx)
      out[members] <- means[idx]
    }
  }
  out
}

# Connected components of the graph on 1..p with edges (u, v): returns, for
# each vertex, the smallest vertex of its component. Vectorized hooking and
# pointer jumping: every round hooks each root to
# the smallest root adjacent to its tree and then compresses every path to its
# root, so the number of rounds grows with the logarithm of the component size
# for typical graphs (at most the component diameter), each round linear in the
# number of edges.
.gf_components <- function(p, u, v) {
  lab <- seq_len(p)
  repeat {
    lu <- lab[u]; lv <- lab[v]
    hi <- pmax(lu, lv); lo <- pmin(lu, lv)
    k <- hi != lo
    if (!any(k)) break
    hi <- hi[k]; lo <- lo[k]
    o <- order(hi, lo); f <- !duplicated(hi[o])
    h <- hi[o][f]; l <- lo[o][f]
    lab[h] <- pmin(lab[h], l)
    repeat { nl <- lab[lab]; if (identical(nl, lab)) break; lab <- nl }
  }
  lab
}

# The package's group fused KKT residual (gf_certificate in
# ssnal_engine_groupfused.h): stationarity, complementarity and feasibility,
# on all rows of D (a zero-weight block has radius 0).
.groupfused_kkt_parts <- function(st, D, gid1, gw, lam, beta, z) {
  r <- st$b - st$A(beta)
  station <- -st$At(r) + as.numeric(Matrix::crossprod(D, z))
  stat <- max(abs(station), 0) / (1 + max(abs(beta), 0) + st$Atb_scale)
  Db <- as.numeric(D %*% beta)
  bsum <- function(v) as.numeric(rowsum(v, gid1, reorder = TRUE))
  zn <- sqrt(bsum(z^2)); un <- sqrt(bsum(Db^2)); vn <- sqrt(bsum((Db + z)^2))
  rad <- lam * gw
  shrink <- ifelse(vn > rad, 1 - rad / vn, 0)
  normal <- sqrt(bsum((Db - shrink[gid1] * (Db + z))^2))
  c(stat, max(normal / (1 + un), 0), max(pmax(0, zn - rad) / (1 + rad), 0))
}

# Exact dual of the Fisher quadratic model of a GLM generalized-lasso loss at
# eta (without offset): 1/2 sum_i w_i (zeta_i - a - (A b)_i)^2 + penalty,
# zeta = eta + (y - mu) / mu.eta, with the intercept profiled by weighted
# centering (denoising holds it fixed). Returns list(z1, z2) or NULL.
.genlasso_glm_model_dual <- function(wq, eta, y, x, denoise, D, gamma, l, u0, max_flops = 5e10) {
  w <- wq$w; n <- length(w); p <- ncol(D); m <- nrow(D)
  if (any(w <= 0)) return(NULL)
  zeta <- eta + (y - wq$mu) / wq$me
  if (!all(is.finite(zeta))) return(NULL)
  sw <- sqrt(w)
  if (denoise) {
    # A diagonal: R = diag(sqrt(w)), c = sqrt(w) zeta; no factorization.
    R <- diag(sw, n); cc <- sw * zeta
  } else {
    X <- if (is.null(x)) diag(n) else as.matrix(x)
    xb <- colSums(w * X) / sum(w); zb <- sum(w * zeta) / sum(w)
    At <- sw * sweep(X, 2, xb); bt <- sw * (zeta - zb)
    q <- qr(At, tol = 0); R <- qr.R(q); d <- abs(diag(R))
    if (!identical(q$pivot, seq_len(p)) || !all(is.finite(R)) ||
        min(d) <= 1e3 * .Machine$double.eps * p * max(d)) return(NULL)
    cc <- qr.qty(q, bt)[seq_len(p)]
  }
  ref <- tryCatch(genlasso_dual_refine_cpp(R, as.double(cc), D, l, gamma, matrix(u0, ncol = 1),
                                           max_flops = max_flops), error = function(e) NULL)
  if (is.null(ref)) return(NULL)
  u <- ref$dual[, 1]
  out <- if (gamma > 0) list(z1 = u[seq_len(p)], z2 = u[p + seq_len(m)]) else list(z1 = numeric(p), z2 = u)
  out$flops_used <- ref$flops_used
  out
}
