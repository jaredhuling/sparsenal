# Local-gap certificate for the nonconvex generalized penalties:
# generalized MCP ("genmcp", Gaussian and GLM), generalized TWIN ("gentwin.a",
# "gentwin.b") and their group fused forms ("groupfusedmcp",
# "groupfusedtwin.a", "groupfusedtwin.b"), on the raw scale of each engine:
#   F(beta) = L(beta) + sum_g P_g(||(D beta)_g||),
# L = 1/2 ||b - A beta||^2 (A = x, I, or diag(sqrt(w)) for weighted denoising)
# or 1/2 weighted deviance with a free intercept (GLM generalized MCP), and
# groups g of rows of D (singletons for genmcp and gentwin):
#   MCP:  P_g(t) = lam w_g t - c t^2 / (2 gamma) for t <= gamma lam w_g / c,
#         gamma lam^2 w_g^2 / (2 c) beyond (c the mean curvature of the loss
#         per coefficient, genmcp_lla.h; w_g = d.weights or group.weights);
#   TWIN: P_g(t) = lam w_g rho(t), rho the twin.a or twin.b shape.
#
# The convex majorant at the returned point bh, u0 = D bh, t0_g = ||u0_g||
# (the one each engine's stages minimize):
#   MCP: P_g is concave in t, so its tangent line lies above it:
#     P_g(t) <= P_g(t0) + r_g (t - t0), r_g = max(0, lam w_g - c t0 / gamma)
#     (the local linear approximation, Zou and Li 2008).
#   TWIN, t0 <= tau: the tangent line, r_g = lam w_g rho'(t0) >= 0 (rho'(0+) =
#     2 / tau), lies above rho everywhere (groupfused_twin.h).
#   TWIN, t0 > tau: the sharp quadratic
#     P_g(t0) + d_g'(u - u0_g) + k_g / 2 ||u - u0_g||^2, d_g = lam w_g rho'(t0) n0,
#     n0 = u0_g / t0, k_g = lam w_g kappa(t0), kappa = twin_kappa_majorant
#     (a closed form, valid for every t0), is above
#     P_g(||u||) because rho'(t0) <= 0 makes the radial direction the worst.
# So Q(beta) = L(beta) + sum_{g in N} r_g ||(D beta)_g|| + sum_{g in K} q_g((D beta)_g)
# + const (N the tangent groups, K the quadratic ones) is convex, Q >= F and
# Q(bh) = F(bh). A group with r_g = 0 (MCP past its knot, TWIN at its peak)
# is unpenalized in Q.
#
# local_gap = (Q(bh) - lower bound on min Q) / F(bh), a duality gap of Q at bh.
# A certified point (kkt and local_gap at most tol) minimizes Q to within the
# fraction tol of its objective. This does not bound how far F itself can
# fall (F lies below Q away from bh), and bh need not be a local minimum of F.
#
# The bound per route.
# (1) Denoising (A = I or diag(sqrt(w)), every penalty here). For any z with
#   ||z_g|| <= r_g on N (z_g = 0 when r_g = 0) and z_g free on K, Fenchel-Young
#   for each group term h_g gives h_g(u) >= z_g'u - h_g*(z_g), so for every beta
#   Q(beta) - const >= L(beta) + z'D beta - sum_g h_g*(z_g)
#                   >= min_beta {L(beta) + (D'z)'beta} - sum_g h_g*(z_g) =: G(z),
#   with min_beta {1/2 sum_i w_i (y_i - beta_i)^2 + v'beta} = v'y - 1/2 sum v_i^2 / w_i.
#   h_g = r_g ||.|| has h_g* = 0 on its ball; the quadratic has
#   h_g*(z) = z'u0_g + ||z - d_g||^2 / (2 k_g). With r = y - bh and v = D'z,
#   Q(bh) - G(z) = 1/2 sum_i (w_i r_i - v_i)^2 / w_i
#                  + sum_{g in N} (r_g ||u0_g|| - z_g'u0_g) + sum_{g in K} ||z_g - d_g||^2 / (2 k_g),
#   every term nonnegative. No decomposition of a residual is needed (v is
#   D'z by definition), so the bound holds for any such z, up to the rounding
#   of its evaluation. It is construction (C) of R/genlasso-gap.R for a diagonal
#   design, with the decomposition chosen as v = D'z. z is the engine's dual
#   (analysis coordinates, sign convention w r = D'z at a stationary point),
#   projected into the balls.
# (2) Regression, Gaussian (genmcp and groupfusedmcp with x). Q - const is a
#   weighted generalized lasso (gamma = 0) with operator D_w = diag(r_S / lam)
#   D_S (genmcp; S the rows with r_i > 0) or a group fused lasso on the rows
#   of the groups with r_g > 0 and group weights r_g / lam (groupfusedmcp), so the
#   bounds of R/genlasso-gap.R apply unchanged (.genlasso_gap_point: constructions
#   (A)
#   and (C), the null(D_S) handling and its rounding checks). The engine's
#   analysis dual xi gives the hint z2 = xi lam / r (genmcp) or xi (groups).
# (3) GLM generalized MCP: Q - const is a GLM weighted generalized lasso, and
#   .genlasso_glm_gap (Fenchel-Young with the refit over the
#   intercept and null(D_S)) bounds it.
#
# Refinement (points with kkt <= tol and local_gap > tol). Each stage solves
# the majorant at the current point (exact dual by bounded least squares
# where the sizes allow; the convex engine at tol / 100 and tol / 1000, warm
# started; the generalized-lasso active-set polish). The new dual first bounds
# the current point, which is then kept unchanged; the dual replaces the
# current one only if the point's own stationarity residual at it passes tol,
# and the kkt returned is that residual, so a certified point is certified by
# one (beta, dual) pair (before, the kkt stayed at the engine's dual). Otherwise the stage's
# minimizer of Q, one exact majorize-minimize step from the current point, is
# a candidate. It replaces the current point only when it passes the route's
# own stationarity residual, keeps every row or group of D beta on the piece
# of the penalty it occupies at the returned point (.ncg_pattern: past the MCP
# knot or TWIN peak first; otherwise fused, within sqrt(tol) max(1, max|beta|)
# of zero, or between, signed for single rows; so a row past the knot with a
# small difference is free in the majorant and may separate), does not raise
# the objective, and either passes the local gap or lowers both the objective
# and the local gap. The refinement runs after the engine's path, so a refined
# point does not warm start the next lambda. The
# stages are then repeated from the new point (further majorize-minimize steps
# in the same basin), at most `max_rounds` times. Replaced points are marked in
# `polished`, and the estimator moves only within the basin of the returned
# point.

.ncg_gnorm <- function(u, gid, G, single) {
  if (single) return(abs(u))
  out <- numeric(G)
  a <- rowsum(u^2, gid, reorder = TRUE)
  out[as.integer(rownames(a))] <- sqrt(a[, 1])
  out
}
.ncg_twin_rho <- function(t, tau, v) if (v == 0L)
  ifelse(t <= 0, 0, ifelse(t <= 4 * tau / 3, 1 - ((t - tau) / tau)^2, (32 * tau / 27) / t)) else
  ifelse(t <= 0, 0, ifelse(t < 1.5 * tau, 1 - ((t - tau) / tau)^2, ifelse(t <= 2 * tau, ((t - 2 * tau) / tau)^2 + 0.5, 0.5)))
.ncg_twin_rhop <- function(t, tau, v) if (v == 0L)
  ifelse(t <= 4 * tau / 3, -2 * (t - tau) / tau^2, -(32 * tau / 27) / t^2) else
  ifelse(t < 1.5 * tau, -2 * (t - tau) / tau^2, ifelse(t <= 2 * tau, 2 * (t - 2 * tau) / tau^2, 0))

# Penalty description. kind: "mcp" or "twin"; gid: 1-based group of each row
# of D; gw: group (or row) weights; c, gamma (MCP); tau, variant (TWIN).
.ncg_par <- function(kind, D, gid, gw, gamma = NULL, c = 1, tau = NULL, variant = NULL) {
  D <- .as_dgC_matrix(D)
  gid <- as.integer(gid); G <- length(gw)
  list(kind = kind, D = D, gid = gid, G = G, gw = as.double(gw), single = G == nrow(D) && identical(gid, seq_len(G)),
       gamma = gamma, c = c, tau = tau, variant = variant)
}
.ncg_penalty <- function(par, t, lam) {
  if (par$kind == "mcp") {
    mu <- lam * par$gw; g <- par$gamma; cc <- par$c
    return(sum(ifelse(t <= g * mu / cc, mu * t - cc * t^2 / (2 * g), g * mu^2 / (2 * cc))))
  }
  lam * sum(par$gw * .ncg_twin_rho(t, par$tau, par$variant))
}
# The majorant at a point with analysis coefficients u (= D beta).
.ncg_majorant <- function(par, u, lam) {
  t0 <- .ncg_gnorm(u, par$gid, par$G, par$single)
  G <- par$G; quad <- logical(G); r <- numeric(G); dsl <- numeric(G); kq <- numeric(G)
  if (par$kind == "mcp") {
    r <- pmax(0, lam * par$gw - par$c * t0 / par$gamma)
  } else {
    nn <- t0 <= par$tau
    r[nn] <- lam * par$gw[nn] * .ncg_twin_rhop(t0[nn], par$tau, par$variant)
    # A group with zero penalty contributes the constant zero even
    # above the peak. Its dual must be zero. Giving it a quadratic
    # majorant would divide by its zero curvature in the gap.
    quad <- !nn & (lam * par$gw > 0)
    if (any(quad)) {
      kq[quad] <- lam * par$gw[quad] * twin_kappa_majorant_cpp(t0[quad], par$variant, par$tau)
      dsl[quad] <- lam * par$gw[quad] * .ncg_twin_rhop(t0[quad], par$tau, par$variant)
    }
  }
  list(u0 = u, t0 = t0, r = r, quad = quad, dsl = dsl, kq = kq)
}
# Fused pattern of a point, the pieces of the penalty its groups lie on:
# 2 at or past the MCP knot (beyond the TWIN peak), where the penalty is flat
# (MCP) or the majorant quadratic (TWIN); otherwise 0 fused (t at most 1e-6
# max(1, max|beta|), the engines' fusion threshold) and 1 between (signed
# for single rows).
.ncg_pattern <- function(par, u, beta, lam, fuse_rel = 1e-6) {
  t <- .ncg_gnorm(u, par$gid, par$G, par$single)
  fuse <- fuse_rel * max(1, max(abs(beta), 0))
  past <- if (par$kind == "mcp") t >= par$gamma * lam * par$gw / par$c else t > par$tau
  pat <- ifelse(past, 2L, ifelse(t <= fuse, 0L, 1L))
  if (par$single) pat <- ifelse(pat == 1L, as.integer(sign(u)), pat)
  pat
}
# z projected into the balls of the tangent groups (zero radius: z_g = 0);
# quadratic groups are free.
.ncg_proj <- function(par, M, z) {
  if (par$single) {
    out <- ifelse(M$quad, z, pmin(pmax(z, -M$r), M$r))
    return(out)
  }
  nz <- .ncg_gnorm(z, par$gid, par$G, FALSE)
  sc <- ifelse(M$quad, 1, ifelse(nz > M$r, ifelse(nz > 0, M$r / nz, 0), 1))
  z * sc[par$gid]
}

# (1) Denoising bound at bh with hint z: list(bound, z).
.ncg_dn_bound <- function(par, M, y, wo, beta, z) {
  D <- par$D
  z <- if (length(z) == nrow(D) && all(is.finite(z))) as.double(z) else numeric(nrow(D))
  z <- .ncg_proj(par, M, z)
  v <- as.numeric(Matrix::crossprod(D, z))
  r <- y - beta
  t1 <- 0.5 * sum((wo * r - v)^2 / wo)
  ip <- if (par$single) z * M$u0 else as.numeric(rowsum(z * M$u0, par$gid, reorder = TRUE)[, 1])
  nN <- !M$quad
  comp <- sum(pmax(0, M$r[nN] * M$t0[nN] - ip[nN]))
  qt <- 0
  if (any(M$quad)) {
    rq <- which(M$quad[par$gid])                 # rows of the quadratic groups
    gq <- par$gid[rq]
    e2 <- (z[rq] - M$dsl[gq] * M$u0[rq] / M$t0[gq])^2
    qt <- sum(as.numeric(rowsum(e2 / (2 * M$kq[gq]), gq)[, 1]))
  }
  b <- t1 + comp + qt
  list(bound = if (is.finite(b)) b else Inf, z = z)
}

# (2) Regression (Gaussian): the 18L setup for the operator of the majorant,
# cached by the set of penalized rows (its null space and row-space solver).
.ncg_reg_ctx <- function(base, par) {
  env <- new.env(parent = emptyenv()); env$keys <- list(); env$vals <- list()
  list(base = base, par = par, env = env)
}
.ncg_reg_pattern <- function(ctx, S) {
  env <- ctx$env
  for (k in seq_along(env$keys)) if (identical(env$keys[[k]], S)) return(env$vals[[k]])
  par <- ctx$par
  rows <- which(par$gid %in% S)
  DS <- .as_dgC_matrix(par$D[rows, , drop = FALSE], allow_empty_rows = TRUE)
  N <- .sparse_null_basis(DS)
  sv <- new.env(parent = emptyenv())
  val <- list(rows = rows, DS = DS, N = N, sv = sv, nullprod = .gl_null_products(ctx$base, N))
  env$keys <- c(list(S), env$keys)[seq_len(min(4L, length(env$keys) + 1L))]
  env$vals <- c(list(val), env$vals)[seq_len(min(4L, length(env$vals) + 1L))]
  val
}
.ncg_reg_st <- function(ctx, M, lam) {
  par <- ctx$par
  S <- which(!M$quad & M$r > 0)
  pt <- .ncg_reg_pattern(ctx, S)
  # row-space solver of D_S, built on first use and shared by the points with
  # this pattern; for genmcp, D_w = diag(s) D_S, so c = c_S / s.
  getsv <- function() {
    if (!isTRUE(pt$sv$built)) { pt$sv$built <- TRUE
      pt$sv$s <- if (!is.null(pt$N)) .genlasso_row_space_solver(pt$DS, N = pt$N) }
    pt$sv$s
  }
  if (par$single) {
    sc <- M$r[S] / lam
    Dw <- .as_dgC_matrix(Matrix::Diagonal(x = sc, n = length(sc)) %*% pt$DS, allow_empty_rows = TRUE)
    solver <- list(solve = function(rr) { s <- getsv(); if (is.null(s)) return(NULL)
      cu <- s$solve(rr); if (is.null(cu)) NULL else cu / sc })
    st <- .gl_operator_setup(ctx$base, Dw, 0, solver = solver, nullprod = pt$nullprod)
    st$null_ok <- !is.null(pt$N)
    st$hint <- function(xi) xi[pt$rows] / sc
    st$expand <- function(z2) { xi <- numeric(nrow(par$D)); xi[pt$rows] <- z2 * sc; xi }
  } else {
    gidS <- match(par$gid[pt$rows], S)
    solver <- list(solve = function(rr) { s <- getsv(); if (is.null(s)) NULL else s$solve(rr) })
    st <- .gl_operator_setup(ctx$base, pt$DS, 0, grp = list(id = gidS, w = M$r[S] / lam),
                             solver = solver, nullprod = pt$nullprod)
    st$null_ok <- !is.null(pt$N)
    st$hint <- function(xi) xi[pt$rows]
    st$expand <- function(z2) { xi <- numeric(nrow(par$D)); xi[pt$rows] <- z2; xi }
    st$gidS <- gidS
  }
  st$rows <- pt$rows; st$S <- S
  # construction (A) from the projection itself rather than its coefficients:
  # null(D_S) can be large and A N badly conditioned (Tecator spectra)
  st$stable_A <- TRUE
  st
}

# Face least squares (Gaussian regression, single rows): with F the fused
# rows, S1 the rows strictly between zero and the knot (sign s fixed) and the
# rest free, the majorant on the face {D_F beta = 0} is
#   1/2 ||y - x beta||^2 + (D_S1'(r s))'beta + const,
# minimized over beta = N a (N a basis of null(D_F)) by a pivoted QR of x N.
# Returns beta and its analysis dual (xi_F from D_F'xi_F = x'(y - x beta) -
# D_S1'(r s), xi_S1 = r s, 0 elsewhere), or NULL.
.ncg_face_ls <- function(par, x, y, b, lam, M) {
  D <- par$D; p <- ncol(D)
  pat <- .ncg_pattern(par, M$u0, b, lam)
  Fr <- which(pat == 0L); S1 <- which(abs(pat) == 1L)
  lin <- if (length(S1)) as.numeric(Matrix::crossprod(D[S1, , drop = FALSE], M$r[S1] * pat[S1])) else numeric(p)
  DF <- .as_dgC_matrix(D[Fr, , drop = FALSE], allow_empty_rows = TRUE)
  N <- if (length(Fr)) .sparse_null_basis(DF) else Matrix::Diagonal(p)
  if (is.null(N) || ncol(N) == 0) return(NULL)
  N <- as.matrix(N)
  XN <- as.matrix(x %*% N)
  q <- tryCatch(qr(XN, LAPACK = TRUE), error = function(e) NULL)
  if (is.null(q)) return(NULL)
  R <- qr.R(q); piv <- q$pivot; dR <- abs(diag(R)); k <- sum(dR > 1e-13 * max(dR, 0))
  if (k == 0) return(NULL)
  Qb <- qr.qty(q, y)[seq_len(k)]
  Rk <- R[seq_len(k), seq_len(k), drop = FALSE]
  g <- as.numeric(crossprod(N, lin))[piv[seq_len(k)]]
  a <- numeric(ncol(N))
  ak <- tryCatch(backsolve(Rk, Qb - backsolve(Rk, g, transpose = TRUE)), error = function(e) NULL)
  if (is.null(ak) || any(!is.finite(ak))) return(NULL)
  a[piv[seq_len(k)]] <- ak
  bn <- as.numeric(N %*% a)
  xi <- numeric(nrow(D)); xi[S1] <- M$r[S1] * pat[S1]
  if (length(Fr)) {
    gr <- as.numeric(Matrix::crossprod(x, y - as.numeric(x %*% bn))) - lin
    sv <- .genlasso_row_space_solver(DF, N = N)
    zF <- if (!is.null(sv)) sv$solve(gr)
    if (is.null(zF) || any(!is.finite(zF))) return(NULL)
    xi[Fr] <- zF
  }
  list(beta = bn, xi = xi)
}

# Face solve for groups (Gaussian regression, group fused MCP): with F the
# fused groups, S1 the groups strictly between zero and the knot and the rest
# free, the majorant on the face {D_F beta = 0}, beta = N a, is
#   f(a) = 1/2 ||y - x N a||^2 + sum_{g in S1} r_g ||D_g N a|| + const,
# smooth there. Newton's method with backtracking: the Newton point solves
# (K'K) a = K'(y, 0) - c with K = [x N; B], B the rows sqrt(r_g / t_g)
# (I - n_g n_g') D_g N (the Hessian of the norms) and c = sum_g r_g N'D_g'n_g
# (B a_current = 0), from a pivoted QR of K. Returns beta and its analysis
# dual (xi_g = r_g n_g on S1, xi_F from the row-space solve of D_F, 0
# elsewhere), or NULL.
.ncg_face_group <- function(par, x, y, b, lam, M, max_iter = 50L) {
  D <- par$D; p <- ncol(D)
  pat <- .ncg_pattern(par, M$u0, b, lam)
  Fg <- which(pat == 0L); S1 <- which(pat == 1L)
  Fr <- which(par$gid %in% Fg)
  DF <- .as_dgC_matrix(D[Fr, , drop = FALSE], allow_empty_rows = TRUE)
  N <- .sparse_null_basis(DF)
  if (is.null(N) || ncol(N) == 0) return(NULL)
  # For selection rows the free coordinates themselves parameterize the
  # face. Their initial values require neither a dense identity nor QR.
  if (!length(Fr)) {
    XN <- as.matrix(x)
    a <- as.numeric(b)
  } else if (inherits(N, "dgCMatrix") && all(diff(N@p) == 1L) &&
             all(N@x == 1) && !anyDuplicated(N@i)) {
    free <- N@i + 1L
    XN <- as.matrix(x[, free, drop = FALSE])
    a <- as.numeric(b[free])
  } else {
    N <- as.matrix(N)
    XN <- as.matrix(x %*% N)
    a <- tryCatch(as.numeric(qr.coef(qr(N), b)), error = function(e) NULL)
    if (is.null(a)) return(NULL)
    a[!is.finite(a)] <- 0
  }
  # Group once in original row order. Form the active product once and
  # split it into the blocks needed by the Newton iterations.
  rows1 <- unname(split(seq_along(par$gid), factor(par$gid, levels = seq_len(par$G)))[S1])
  rows <- unlist(rows1, use.names = FALSE)
  ends <- cumsum(lengths(rows1))
  starts <- ends - lengths(rows1) + 1L
  DN1 <- if (length(rows)) {
    DN <- as.matrix(D[rows, , drop = FALSE] %*% N)
    blocks <- lapply(seq_along(S1), function(k) DN[starts[k]:ends[k], , drop = FALSE])
    DN <- NULL
    blocks
  }
  fval <- function(a) {
    v <- 0.5 * sum((y - as.numeric(XN %*% a))^2)
    for (k in seq_along(S1)) v <- v + M$r[S1[k]] * sqrt(sum((DN1[[k]] %*% a)^2))
    v
  }
  fa <- fval(a)
  rhs <- c(y, numeric(length(rows)))
  B <- matrix(0, length(rows), ncol(N))
  for (it in seq_len(max_iter)) {
    cvec <- numeric(ncol(N))
    for (k in seq_along(S1)) {
      uk <- as.numeric(DN1[[k]] %*% a); tk <- sqrt(sum(uk^2))
      if (!(tk > 0)) return(NULL)          # a group reached its kink: not this face
      nk <- uk / tk; rk <- M$r[S1[k]]
      cvec <- cvec + rk * as.numeric(crossprod(DN1[[k]], nk))
      B[starts[k]:ends[k], ] <- sqrt(rk / tk) * (DN1[[k]] - nk %*% crossprod(nk, DN1[[k]]))
    }
    K <- rbind(XN, B)
    q <- tryCatch(qr(K, LAPACK = TRUE), error = function(e) NULL)
    if (is.null(q)) return(NULL)
    R <- qr.R(q); piv <- q$pivot; dR <- abs(diag(R)); kr <- sum(dR > 1e-13 * max(dR, 0))
    Rk <- R[seq_len(kr), seq_len(kr), drop = FALSE]
    an <- numeric(ncol(N))
    w <- tryCatch(backsolve(Rk, qr.qty(q, rhs)[seq_len(kr)] - backsolve(Rk, cvec[piv[seq_len(kr)]], transpose = TRUE)),
                  error = function(e) NULL)
    if (is.null(w) || any(!is.finite(w))) return(NULL)
    an[piv[seq_len(kr)]] <- w
    st <- 1; ok <- FALSE
    for (h in 1:30) {
      at <- a + st * (an - a); ft <- fval(at)
      if (is.finite(ft) && ft <= fa) { ok <- TRUE; break }
      st <- st / 2
    }
    if (!ok) break
    dec <- fa - ft; a <- at; fa <- ft
    if (dec <= 1e-15 * abs(fa)) break
  }
  bn <- as.numeric(N %*% a)
  xi <- numeric(nrow(D)); lin <- numeric(p)
  for (k in seq_along(S1)) {
    uk <- as.numeric(DN1[[k]] %*% a); tk <- sqrt(sum(uk^2))
    if (!(tk > 0)) return(NULL)
    xi[rows1[[k]]] <- M$r[S1[k]] * uk / tk
  }
  if (length(S1)) lin <- as.numeric(Matrix::crossprod(D, xi))
  if (length(Fr)) {
    gr <- as.numeric(Matrix::crossprod(x, y - as.numeric(x %*% bn))) - lin
    sv <- .genlasso_row_space_solver(DF, N = N)
    zF <- if (!is.null(sv)) sv$solve(gr)
    if (is.null(zF) || any(!is.finite(zF))) return(NULL)
    xi[Fr] <- zF
  }
  list(beta = bn, xi = xi)
}

# Convex part of the majorant at bh (without the constant).
.ncg_Qc <- function(M, loss) loss + sum(M$r[!M$quad] * M$t0[!M$quad])

# Own stationarity residuals of the routes, for refined points.
.ncg_kkt_mcp_single <- function(par, beta, grad, xi, lam, igrad = 0, rw = NULL)
  genmcp_certificate_cpp(as.double(beta), as.double(grad), par$D, as.double(xi), lam, par$gamma,
                         par$c, igrad, rw)
.ncg_kkt_mcp_group <- function(par, beta, grad, z, lam, u = NULL, igrad = 0) {
  # groupfused_mcp.h, certificate()
  D <- par$D; if (is.null(u)) u <- as.numeric(D %*% beta)
  g <- par$gamma; cc <- par$c
  tau <- min(1, 0.5 * g / cc)
  mu <- lam * par$gw
  zn <- .ncg_gnorm(z, par$gid, par$G, FALSE); vv <- u + tau * z
  vn <- .ncg_gnorm(vv, par$gid, par$G, FALSE)
  feas <- max(pmax(0, zn - mu) / (1 + mu), 0)
  rn <- ifelse(vn <= tau * mu, 0, ifelse(vn <= g * mu / cc, (vn - tau * mu) / (1 - tau * cc / g), vn))
  sc <- ifelse(vn > 0, rn / vn, 0)
  d <- (u - sc[par$gid] * vv) / tau
  st <- grad + as.numeric(Matrix::crossprod(D, z))
  den <- 1 + sqrt(sum(beta^2)) + sqrt(sum(grad^2))
  r <- max(feas, max(sqrt(sum(st^2) + igrad^2), sqrt(sum(d^2))) / den)
  if (is.finite(r)) r else Inf
}
.ncg_kkt_twin <- function(par, y, beta, z, lam) {
  # groupfused_twin.h, certificate()
  D <- par$D; u <- as.numeric(D %*% beta)
  stat <- sqrt(sum((beta - y + as.numeric(Matrix::crossprod(D, z)))^2))
  tc <- min(1, par$tau^2 / (4 * lam * max(par$gw)))
  q <- u + tc * z; nq <- .ncg_gnorm(q, par$gid, par$G, par$single)
  rr <- numeric(par$G)
  for (wv in unique(par$gw)) {
    k <- which(par$gw == wv & nq > 0)
    if (length(k)) rr[k] <- abs(.twin_prox_check(nq[k], par$variant, par$tau, tc * lam * wv)$prox)
  }
  sc <- ifelse(nq > 0, rr / nq, 0)
  d <- (u - sc[par$gid] * q) / tc
  r <- max(stat, sqrt(sum(d^2))) / (1 + sqrt(sum(beta^2)) + sqrt(sum((beta - y)^2)))
  if (is.finite(r)) r else Inf
}

# A failed C++ context or evaluation falls back to the R evaluation; with
# options(sparsenal.debug = TRUE) the first failure of each kind in a session
# is reported.
.ncg_cpp_debug_seen <- new.env(parent = emptyenv())
.ncg_cpp_debug <- function(what, e) {
  if (!isTRUE(getOption("sparsenal.debug")) || isTRUE(.ncg_cpp_debug_seen[[what]])) return(invisible())
  .ncg_cpp_debug_seen[[what]] <- TRUE
  message("sparsenal: C++ local gap ", what, " failed (R evaluation used): ", conditionMessage(e))
}

# Certificate and refinement of a path. `route`: "denoise", "gauss" or "glm".
# x: design on the engine's scale (NULL for denoising); y: response on the
# engine's scale; wo: denoising weights (NULL: 1); xi: m x nl analysis duals
# (engine sign convention: the loss gradient plus D'xi vanishes at a
# stationary point). For "glm": a0, spec, weights, offset. Returns beta, a0,
# kkt, local_gap, refined, moved (refined points whose fused pattern or
# coefficients changed beyond the returned point's own accuracy are reported
# by the caller) and the duals.
.ncg_certify <- function(route, par, x, y, lambda, beta, kkt, xi, tol, wo = NULL, a0 = NULL,
                         spec = NULL, weights = NULL, offset = NULL, rw = NULL,
                         max_rounds = 20L, bvls_max_work = 1e9, bvls_total_work = 5e10) {
  beta <- as.matrix(beta); nl <- ncol(beta); p <- nrow(beta); D <- par$D; m <- nrow(D)
  out0 <- list(beta = beta, a0 = a0, kkt = kkt, local_gap = numeric(0), refined = logical(0))
  if (nl == 0L) return(out0)
  if (is.null(a0)) a0 <- rep(0, nl)
  y <- as.double(y)
  xi <- if (is.matrix(xi) && nrow(xi) == m && ncol(xi) >= nl) xi[, seq_len(nl), drop = FALSE] else matrix(0, m, nl)
  xi[!is.finite(xi)] <- 0
  if (route == "denoise" && is.null(wo)) wo <- rep(1, p)
  # Overlapping groups of coefficients: the bound without the factorizations of
  # a general D. TWIN has no other evaluation with a design.
  if (route == "gauss" && !par$single && is.matrix(x) && is.double(x) &&
      !is.null(sel <- .selection_columns(D))) {
    entry <- .selection_entries(D)
    Ms <- lapply(seq_len(nl), function(j) .ncg_majorant(par, entry * beta[sel, j], lambda[j]))
    pen <- vapply(seq_len(nl), function(j) .ncg_penalty(par, Ms[[j]]$t0, lambda[j]), numeric(1))
    field <- function(f) matrix(vapply(Ms, f, numeric(par$G)), par$G, nl)
    lossj <- 0.5 * colSums((y - x %*% beta)^2)
    ov <- overlap_gap_cpp(x, y, sel, entry, par$gid, field(function(M) ifelse(M$quad, M$dsl, M$r)),
                          field(function(M) M$kq), beta, xi, tol * (lossj + pen))
    ov_gap <- ov$bound / (ov$loss + pen)
    if (par$kind == "twin" || all(ov_gap <= tol))
      return(list(beta = beta, a0 = a0, kkt = kkt, local_gap = ov_gap, refined = logical(nl),
                  moved = logical(nl), xi = xi, gap_evals = c(cpp = nl, r = 0L)))
  }
  # GLM: links whose loss is not convex report no local_gap; closed-domain links NA.
  if (route == "glm") {
    if (!.family_eta_convex(spec)) return(c(out0[1:3], list(local_gap = NULL, refined = logical(nl))))
    if (spec$code %in% c(6L, 8L, 9L)) return(c(out0[1:3], list(local_gap = rep(NA_real_, nl), refined = logical(nl))))
    fam <- spec$family
    nulldev <- .compute_nulldev(y, fam, weights, offset)
  }
  # Gaussian regression with n > p: the refinements' candidate solves and the
  # face solves work on the reduced design (xr, yr) = (R P', Q'y) of a pivoted
  # QR x P = Q R, the same problem up to the constant 1/2 (||y||^2 - ||Q'y||^2),
  # which minimizers ignore; the bound itself stays on x (its rounding checks
  # are scaled by the full residual), with the null-space products formed
  # through the QR (p x k instead of n x k; a block design with n = 3121,
  # p = 322 took 6 times the fit time with n x k products). Losses,
  # objectives and the routes' residuals stay on x.
  xr <- x; yr <- y; qx <- NULL
  if (route == "gauss" && nrow(x) > p && as.double(nrow(x)) * p <= 2e7 &&
      isTRUE(getOption("sparsenal.ncg_reduce", TRUE))) {
    qx <- tryCatch(qr(as.matrix(x), LAPACK = TRUE), error = function(e) NULL)
    Rf <- NULL
    if (!is.null(qx)) {
      Rq <- qr.R(qx); dq <- abs(diag(Rq))
      if (all(is.finite(Rq))) {
        # x = Q_1 (R P') holds at any rank, so the products use it always; the
        # reduced design serves the candidate solves only at full rank
        Rf <- matrix(0, p, p); Rf[, qx$pivot] <- Rq
        if (min(dq) > 1e3 * .Machine$double.eps * p * max(dq)) {
          xr <- Rf; yr <- qr.qty(qx, y)[seq_len(p)]
        }
      } else qx <- NULL
    }
  }
  base <- if (route == "gauss") .gl_design_setup(x, y, p) else NULL
  if (!is.null(qx)) {
    base$fcache$qx <- qx; base$fcache$Rfull <- Rf
    if (as.double(nrow(x)) * p <= 5e6) base$fcache$Q1 <- qr.Q(qx)
  }
  ctx <- if (route == "gauss") .ncg_reg_ctx(base, par) else NULL
  Af <- if (is.null(x)) function(b) b else function(b) as.numeric(x %*% b)
  Atf <- if (is.null(x)) function(u) u else function(u) as.numeric(Matrix::crossprod(x, u))
  loss_of <- function(b, a) {
    if (route == "denoise") return(0.5 * sum(wo * (y - b)^2))
    if (route == "gauss") return(0.5 * sum((y - Af(b))^2))
    eta <- a + Af(b) + offset; mu <- fam$linkinv(eta)
    0.5 * sum(fam$dev.resids(y, mu, weights))
  }
  grad_of <- function(b, a) {
    if (route == "denoise") return(list(g = wo * (b - y), ig = 0))
    if (route == "gauss") return(list(g = Atf(Af(b) - y), ig = 0))
    eta <- a + Af(b) + offset; mu <- fam$linkinv(eta)
    sc <- weights * (mu - y) * fam$mu.eta(eta) / fam$variance(mu)
    list(g = Atf(sc), ig = sum(sc))
  }
  own_kkt <- function(b, a, z, lam) {
    if (par$kind == "twin") return(.ncg_kkt_twin(par, y, b, z, lam))
    gr <- grad_of(b, a)
    if (!par$single) return(.ncg_kkt_mcp_group(par, b, gr$g, z, lam))
    tryCatch(.ncg_kkt_mcp_single(par, b, gr$g, z, lam, gr$ig, rw), error = function(e) Inf)
  }
  # Local gap at (b, a) with analysis hint z: list(rel, bound, F, xi, M, loss).
  # For MCP penalties with a dense design (or denoising), the C++ evaluation
  # of inst/include/ncg_local_gap.h computes the same bounds in the same order
  # and returns the points it does not decide (constructions (C) and (B),
  # null bases other than graph components) to the R evaluation below, which
  # is also the reference of the tests. SPARSENAL_NO_CPP_LOCAL_GAP=1 keeps the
  # R evaluation for every point.
  ncg_cpp <- NULL
  n_eval <- new.env(parent = emptyenv()); n_eval$cpp <- 0L; n_eval$r <- 0L
  if (par$kind == "mcp" && !identical(Sys.getenv("SPARSENAL_NO_CPP_LOCAL_GAP"), "1") &&
      (route == "denoise" || (is.matrix(x) && is.double(x))) && (route != "glm" || par$single))
    ncg_cpp <- tryCatch(ncg_gap_ctx_cpp(
      match(route, c("denoise", "gauss", "glm")) - 1L, if (route != "denoise") x, y, D,
      as.integer(par$gid), par$gw, par$single, as.double(par$gamma), as.double(par$c), wo = wo,
      code = if (route == "glm") as.integer(spec$code) else 0L,
      theta = if (route == "glm") as.double(spec$theta %||% 0) else 0,
      var_power = if (route == "glm") as.double(spec$var_power %||% 0) else 0,
      pw = if (route == "glm") as.double(weights), off = if (route == "glm") as.double(offset),
      B_ok = route == "glm" && as.double(nrow(x)) * (p + 1)^2 <= 1e8), error = function(e) {
        .ncg_cpp_debug("context", e); NULL })
  point_gap <- function(b, a, lam, z, tl = tol) {
    g <- point_gap_dual(b, a, lam, z, tl)
    # Regression, MCP: loss >= 0 and r_g ||.|| >= 0, so Q - const >= 0 and
    # Q(b) - const itself bounds the distance to min Q (the dual point 0).
    if (route == "gauss" && !is.null(g$M) && is.finite(g$F) && g$F > 0 &&
        !any(g$M$quad) && isTRUE((Qc <- .ncg_Qc(g$M, g$loss)) < g$bound)) {
      g$bound <- Qc; g$rel <- Qc / g$F
    }
    g
  }
  point_gap_dual <- function(b, a, lam, z, tl = tol) {
    if (!is.null(ncg_cpp)) {
      g <- tryCatch(ncg_gap_points_cpp(ncg_cpp, matrix(as.double(b), ncol = 1), as.double(a), as.double(lam),
                                       matrix(as.double(z), ncol = 1), tl), error = function(e) {
                       .ncg_cpp_debug("evaluation", e); NULL })
      if (!is.null(g) && g$status[1] == 0L) {
        n_eval$cpp <- n_eval$cpp + 1L
        return(list(rel = g$rel[1], bound = g$bound[1], F = g$F[1],
                    xi = if (route == "denoise") g$xi[, 1] else z,
                    M = .ncg_majorant(par, as.numeric(D %*% b), lam), loss = g$loss[1]))
      }
    }
    n_eval$r <- n_eval$r + 1L
    point_gap_r(b, a, lam, z, tl)
  }
  point_gap_r <- function(b, a, lam, z, tl = tol) {
    bad <- list(rel = Inf, bound = Inf, F = Inf, xi = z)
    if (!all(is.finite(b)) || !is.finite(a)) return(bad)
    u <- as.numeric(D %*% b)
    M <- .ncg_majorant(par, u, lam)
    loss <- loss_of(b, a)
    F <- loss + .ncg_penalty(par, M$t0, lam)
    if (!is.finite(F)) return(bad)
    bad$F <- F
    done <- function(bound, xin) {
      rel <- if (F > 0) bound / F else if (bound == 0) 0 else Inf
      if (!is.finite(rel)) rel <- Inf
      list(rel = rel, bound = bound, F = F, xi = xin, M = M, loss = loss)
    }
    if (route == "denoise") {
      bd <- .ncg_dn_bound(par, M, y, wo, b, z)
      return(done(bd$bound, bd$z))
    }
    Qc <- .ncg_Qc(M, loss)
    if (route == "gauss") {
      st <- .ncg_reg_st(ctx, M, lam)
      g <- .genlasso_gap_point(st, lam, b, st$hint(z), tol = tl * F / max(Qc, .Machine$double.xmin))
      return(done(g$bound, z))
    }
    # glm (single rows only)
    S <- which(M$r > 0); sc <- M$r[S] / lam
    Dw <- .as_dgC_matrix(Matrix::Diagonal(x = sc, n = length(sc)) %*% D[S, , drop = FALSE], allow_empty_rows = TRUE)
    gg <- tryCatch(.genlasso_glm_gap(x, y, Dw, 0, lam, matrix(b, ncol = 1), a, matrix(z[S] / sc, ncol = 1),
                                     spec, weights, offset, denoise = FALSE,
                                     tol = tl * F / max(Qc, .Machine$double.xmin), kkt = NULL),
                   error = function(e) NULL)
    if (is.null(gg) || is.null(gg$bound)) return(done(Inf, z))
    done(gg$bound[1], z)
  }
  pts <- vector("list", nl); gap <- numeric(nl)
  for (j in seq_len(nl)) {
    pts[[j]] <- point_gap(beta[, j], a0[j], lambda[j], xi[, j])
    gap[j] <- pts[[j]]$rel
  }
  refined <- logical(nl); moved <- logical(nl)
  failing <- which(is.finite(kkt) & kkt <= tol & !(gap <= tol))
  if (!length(failing)) return(list(beta = beta, a0 = a0, kkt = kkt, local_gap = gap, refined = refined,
                                    moved = moved, xi = xi, gap_evals = c(cpp = n_eval$cpp, r = n_eval$r)))
  budget <- new.env(parent = emptyenv()); budget$left <- bvls_total_work
  # Candidate minimizers of the majorant at the current point, each a
  # list(beta, a0, xi) (xi the majorant's dual in analysis coordinates),
  # handed to `sink` as soon as it is formed; `sink` stops the stage (by the
  # condition "ncg_done") once the point is certified, so the later, more
  # expensive candidates are formed only when the earlier ones did not
  # certify.
  stage_cands <- function(b, a, lam, z, P, sink) {
    M <- P$M
    add <- function(bn, an, zn) if (all(is.finite(c(bn, an, zn))))
      sink(list(beta = as.numeric(bn), a0 = an, xi = as.numeric(zn)))
    if (route == "denoise") {
      bvls_dn <- function() {
        # exact dual by bounded least squares: rows of D in boxes |z_i| <= r_i,
        # quadratic rows unbounded with the rows (z_i - (d_i - k_i u0_i)) / sqrt(k_i)
        q <- m
        if (as.double(p + sum(M$quad)) * q^2 <= bvls_max_work && budget$left > 0) {
          Dt <- as.matrix(Matrix::t(D))
          Mm <- Dt / sqrt(wo)
          cc <- sqrt(wo) * y
          kq <- which(M$quad)
          if (length(kq)) {
            E <- matrix(0, length(kq), q); E[cbind(seq_along(kq), kq)] <- 1 / sqrt(M$kq[kq])
            Mm <- rbind(Mm, E)
            cc <- c(cc, (M$dsl[kq] * sign(M$u0[kq]) - M$kq[kq] * M$u0[kq]) / sqrt(M$kq[kq]))
          }
          lo <- ifelse(M$quad, -Inf, -M$r); hi <- ifelse(M$quad, Inf, M$r)
          r1 <- tryCatch(ncg_bvls_cpp(Mm, cc, lo, hi, pmin(pmax(z, lo), hi), max_flops = budget$left),
                         error = function(e) NULL)
          if (!is.null(r1)) {
            budget$left <- budget$left - r1$flops_used
            # r1$converged is not needed: any z inside the boxes gives a valid
            # bound (an unconverged solve only loosens it), and the candidate
            # is checked again by its own residual and local gap
            zn <- as.numeric(r1$u)
            add(y - as.numeric(Matrix::crossprod(D, zn)) / wo, 0, zn)
          }
        }
      }
      if (par$kind == "twin") {
        # the TWIN stage itself at the point, solved to tol / 100 and tol / 1000
        s0 <- z; s0[M$quad[par$gid]] <- 0
        for (shrink in c(1e-2, 1e-3)) {
          e <- tryCatch(groupfused_twin_stage_cpp(y, D, par$gid - 1L, par$gw, lam, par$variant, par$tau,
                                                  as.double(b), as.double(s0), tol * shrink),
                        error = function(e) NULL)
          if (!is.null(e)) add(e$beta, 0, e$dual)
        }
      }
      if (par$kind == "mcp" && par$single) {
        S <- which(M$r > 0); sc <- M$r[S] / lam
        Dw <- .as_dgC_matrix(Matrix::Diagonal(x = sc, n = length(sc)) %*% D[S, , drop = FALSE], allow_empty_rows = TRUE)
        for (shrink in c(1e-2, 1e-3)) {
          e <- tryCatch(genlasso_engine_refine_cpp(matrix(0, 1, 1), y, Dw, lam, 0, matrix(b, ncol = 1),
                          matrix(c(numeric(p), pmin(pmax(z[S] / sc, -lam), lam)), ncol = 1), tol = tol * shrink,
                          is_identity = TRUE, obs_weights = wo), error = function(e) NULL)
          if (!is.null(e)) { zz <- numeric(m); zz[S] <- e$dual_z2[, 1] * sc; add(e$beta[, 1], 0, zz) }
        }
      }
      if (par$kind == "mcp" && !par$single) {
        S <- which(M$r > 0); rows <- which(par$gid %in% S)
        if (length(S)) for (shrink in c(1e-2, 1e-3)) {
          DS <- .as_dgC_matrix(D[rows, , drop = FALSE], allow_empty_rows = TRUE); gS <- match(par$gid[rows], S) - 1L
          e <- tryCatch(ssnal_groupfused_path_cpp(matrix(0, 1, 1), y, DS, gS, M$r[S] / lam, lam,
                          sigma0 = 1, tol = tol * shrink, max_outer = 500L, max_inner = 500L,
                          is_identity = TRUE, return_dual = TRUE,
                          rank_deficient = .groupfused_rank_deficient(DS), obs_weights = wo),
                        error = function(e) NULL)
          if (!is.null(e)) { zz <- numeric(m); zz[rows] <- e$dual[, 1]; add(e$beta[, 1], 0, zz) }
        }
      }
      # the exact dual last: it is the most expensive stage at p near 1000
      # (0.9 s of a 0.86 s path on a trend filter), and the engine stages
      # certify most points first
      if (par$single) bvls_dn()
      return(invisible())
    }
    if (route == "gauss") {
      st <- .ncg_reg_st(ctx, M, lam)
      S <- st$S
      if (par$single) {
        # 0. the face of the point: the loss with the fused rows held fused and
        # the rows between zero and the knot at their signs, where the majorant
        # is smooth (least squares from a pivoted QR of x N_F, which stays
        # accurate on badly conditioned designs where the engines stall)
        fc <- .ncg_face_ls(par, xr, yr, b, lam, M)
        if (!is.null(fc)) add(fc$beta, 0, fc$xi)
        Dw <- st$D; z2 <- pmin(pmax(st$hint(z), -lam), lam); z2[!is.finite(z2)] <- 0; q <- nrow(Dw)
        # 1. exact dual (full column rank x)
        if (isTRUE(base$refine) && as.double(p)^2 * q <= bvls_max_work && budget$left > 0) {
          fac <- .gl_factor(st)
          if (!is.null(fac) && isTRUE(fac$full_rank)) {
            piv <- if (is.null(fac$piv)) seq_len(p) else fac$piv
            R <- if (!is.null(fac$Rfac)) fac$Rfac else diag(fac$rdiag, p)
            ref <- tryCatch(genlasso_dual_refine_cpp(R, as.double(fac$c), .as_dgC_matrix(Dw[, piv, drop = FALSE]),
                                                     lam, 0, matrix(z2, ncol = 1), max_flops = budget$left),
                            error = function(e) NULL)
            if (!is.null(ref)) {
              budget$left <- budget$left - ref$flops_used
              bk <- numeric(p); bk[piv] <- ref$beta[, 1]
              add(bk, 0, st$expand(ref$dual[, 1]))
            }
          }
        }
        # 2. engine at tol / 100 and tol / 1000
        for (shrink in c(1e-2, 1e-3)) {
          e <- tryCatch(genlasso_engine_refine_cpp(
            if (methods::is(xr, "sparseMatrix")) matrix(0, 1, 1) else xr, yr, Dw, lam, 0, matrix(b, ncol = 1),
            matrix(c(numeric(p), z2), ncol = 1), tol = tol * shrink, is_identity = FALSE,
            Xsparse = if (methods::is(xr, "sparseMatrix")) methods::as(xr, "CsparseMatrix")),
            error = function(e) NULL)
          if (!is.null(e)) add(e$beta[, 1], 0, st$expand(e$dual_z2[, 1]))
        }
        # 3. active-set polish
        pol <- tryCatch(.genlasso_polish(matrix(b, ncol = 1), 0, Inf, lam, xr, yr, Dw, 0, tol, accept_any = TRUE),
                        error = function(e) NULL)
        if (!is.null(pol) && isTRUE(pol$polished[1]) && is.matrix(pol$dual_z2))
          add(pol$beta[, 1], 0, st$expand(pol$dual_z2[, 1]))
      } else if (length(S)) {
        fc <- .ncg_face_group(par, xr, yr, b, lam, M)
        if (!is.null(fc)) add(fc$beta, 0, fc$xi)
        for (shrink in c(1e-2, 1e-3)) {
          e <- tryCatch(ssnal_groupfused_path_cpp(as.matrix(xr), yr, st$D, st$gidS - 1L, M$r[S] / lam, lam,
                          sigma0 = 1, tol = tol * shrink, max_outer = 500L, max_inner = 500L,
                          is_identity = FALSE, return_dual = TRUE,
                          rank_deficient = .groupfused_rank_deficient(st$D)), error = function(e) NULL)
          if (!is.null(e)) add(e$beta[, 1], 0, st$expand(e$dual[, 1]))
        }
      }
      if (!length(S)) {
        # every group is past its knot: the majorant is least squares
        bl <- tryCatch(as.numeric(qr.coef(qr(as.matrix(xr), LAPACK = TRUE), yr)), error = function(e) NULL)
        if (!is.null(bl) && all(is.finite(bl))) add(bl, 0, numeric(m))
      }
      return(invisible())
    }
    # glm
    S <- which(M$r > 0); sc <- M$r[S] / lam
    Dw <- .as_dgC_matrix(Matrix::Diagonal(x = sc, n = length(sc)) %*% D[S, , drop = FALSE], allow_empty_rows = TRUE)
    z2 <- pmin(pmax(z[S] / sc, -lam), lam); z2[!is.finite(z2)] <- 0
    for (shrink in c(1e-2, 1e-3)) {
      e <- tryCatch(glm_genlasso_refine_cpp(
        if (!methods::is(x, "sparseMatrix")) as.matrix(x),
        if (methods::is(x, "sparseMatrix")) methods::as(x, "CsparseMatrix"),
        y, weights, offset, spec$code, spec$theta, spec$var_power, Dw, lam, 0,
        matrix(b, ncol = 1), a, matrix(c(numeric(p), z2), ncol = 1), tol * shrink),
        error = function(e) NULL)
      if (!is.null(e)) { zz <- numeric(m); zz[S] <- e$dual_z2[, 1] * sc; add(e$beta[, 1], e$a0[1], zz) }
    }
    invisible()
  }
  sat <- function(b, a) route == "glm" && is.finite(nulldev) && 2 * loss_of(b, a) < 1e-3 * nulldev
  swap_log <- list()   # duals that lowered the gap at an unchanged beta
  for (j in failing) {
    lam <- lambda[j]
    # The pattern a refined point must keep. Rows within sqrt(tol) max(1,
    # max|beta|) of zero count as fused here: a returned point whose fused rows
    # carry differences of that size (1.8e-6 at a path head on a 40 x 40 grid)
    # is the same point of the same basin once they close.
    fz <- getOption("sparsenal.ncg_fuse", sqrt(tol))
    pat0 <- .ncg_pattern(par, as.numeric(D %*% beta[, j]), beta[, j], lam, fz)
    sat0 <- sat(beta[, j], a0[j])
    cur <- list(beta = beta[, j], a0 = a0[j], kkt = kkt[j], P = pts[[j]], xi = xi[, j])
    for (round in seq_len(max_rounds)) {
      moved_now <- FALSE
      done <- function() stop(structure(class = c("ncg_done", "condition"), list(message = "", call = NULL)))
      consider <- function(cd) {
        # the candidate's dual first bounds the current point. It replaces
        # the current dual only together with its own stationarity residual:
        # the point is then certified by one (beta, dual) pair, and the kkt
        # returned is the one at the dual returned. A dual that lowers the
        # gap but fails the residual is not taken.
        gd <- point_gap(cur$beta, cur$a0, lam, cd$xi)
        if (gd$rel < cur$P$rel) {
          kd <- own_kkt(cur$beta, cur$a0, gd$xi, lam)
          ok <- is.finite(kd) && kd <= tol
          swap_log[[length(swap_log) + 1L]] <<- c(j = j, kkt_cur = cur$kkt, gap_cur = cur$P$rel,
                                                  kkt_new = kd, gap_new = gd$rel, taken = ok)
          if (ok) { cur$P <<- gd; cur$xi <<- gd$xi; cur$kkt <<- kd }
        }
        if (cur$P$rel <= tol) done()
        # otherwise the candidate (one exact MM step) may replace it
        pn <- .ncg_pattern(par, as.numeric(D %*% cd$beta), cd$beta, lam, fz)
        if (!identical(pn, pat0)) return(invisible())
        if (!sat0 && sat(cd$beta, cd$a0)) return(invisible())
        gn <- point_gap(cd$beta, cd$a0, lam, cd$xi)
        kn <- own_kkt(cd$beta, cd$a0, gn$xi, lam)
        # an exact majorize-minimize step cannot raise F (F <= Q and Q(cand) <=
        # Q(current) = F(current)); a candidate that raises it beyond rounding is
        # an inaccurate solve and is not taken
        if (!(gn$F <= cur$P$F + 1e-12 * abs(cur$P$F))) return(invisible())
        if (is.finite(kn) && kn <= tol && (gn$rel <= tol || (gn$F < cur$P$F && gn$rel < cur$P$rel))) {
          cur <<- list(beta = cd$beta, a0 = cd$a0, kkt = kn, P = gn, xi = gn$xi)
          moved_now <<- TRUE
          if (gn$rel <= tol) done()
        }
        invisible()
      }
      tryCatch(stage_cands(cur$beta, cur$a0, lam, cur$xi, cur$P, consider), ncg_done = function(e) NULL)
      if (route == "denoise" && par$kind == "twin" && !moved_now &&
          cur$P$rel > tol && round < max_rounds) {
        # Projecting the multiplier onto the balls at a new point
        # can increase its stationarity residual. Continue the same
        # majorization from temporary iterates. Only consider() can
        # replace the returned pair, under the original tests.
        b <- cur$beta
        z <- cur$xi
        for (step in seq_len(max_rounds - round)) {
          u <- as.numeric(D %*% b)
          z[.ncg_majorant(par, u, lam)$quad[par$gid]] <- 0
          trial <- tryCatch(groupfused_twin_stage_cpp(y, D, par$gid - 1L, par$gw, lam,
                            par$variant, par$tau, as.double(b), as.double(z), tol * 1e-5),
                            error = function(e) NULL)
          if (is.null(trial) || !all(is.finite(c(trial$beta, trial$dual)))) break
          b <- as.numeric(trial$beta)
          z <- as.numeric(trial$dual)
          if (!identical(.ncg_pattern(par, as.numeric(D %*% b), b, lam, fz), pat0)) break
          tryCatch(consider(list(beta = b, a0 = 0, xi = z)), ncg_done = function(e) NULL)
          if (cur$P$rel <= tol) break
        }
        break
      }
      if (cur$P$rel <= tol || !moved_now) break
    }
    gap[j] <- cur$P$rel; xi[, j] <- cur$xi; kkt[j] <- cur$kkt
    if (!identical(cur$beta, beta[, j]) || !identical(cur$a0, a0[j])) {
      beta[, j] <- cur$beta; a0[j] <- cur$a0; kkt[j] <- cur$kkt; refined[j] <- TRUE
    }
  }
  list(beta = beta, a0 = a0, kkt = kkt, local_gap = gap, refined = refined, xi = xi,
       gap_evals = c(cpp = n_eval$cpp, r = n_eval$r),
       dual_swaps = if (length(swap_log)) do.call(rbind, swap_log))
}
