# Units of the difference operator and the lasso form of the generalized lasso.

# Scale that brings the largest entry of D to 1 when it is far from 1. Fits
# with ordinary operators (entries between 0.01 and 100) are left unchanged.
.genlasso_operator_scale <- function(D) {
  top <- if (length(D@x)) max(abs(D@x)) else 0
  if (!is.finite(top) || top == 0 || (top >= 1e-2 && top <= 1e2)) 1 else top
}

# For D (m x p) with independent rows, beta = D^+ theta + N alpha with
# N a basis of null(D), so ||D beta||_1 = ||theta||_1 and
#   min_beta 1/2 ||y - X beta||^2 + lambda ||D beta||_1
# is the lasso of (I - P) y on (I - P) X D^+, where P projects on the columns
# of X N (Tibshirani and Taylor, 2011, Section 3). With D' = Q1 R and Q2 = N,
# D^+ = Q1 R^{-T}. Returns NULL unless D has independent, well-conditioned
# rows and enough nonzeros for the sparse solvers to lose their advantage.
.genlasso_lasso_form <- function(x, y, D, min_density = 0.1, min_rcond = 1e-6) {
  if (identical(Sys.getenv("SSNAL_NO_LASSO_FORM"), "1")) return(NULL)
  m <- nrow(D); p <- ncol(D)
  if (m > p || m < 2L || length(D@x) < max(min_density * p, 8) * m) return(NULL)
  q <- qr(t(as.matrix(D)), LAPACK = TRUE)
  R <- qr.R(q)
  if (rcond(R, triangular = TRUE) < min_rcond) return(NULL)
  Q <- qr.Q(q, complete = m < p)
  Q1 <- Q[, seq_len(m), drop = FALSE]
  # D[pivot, ] = R' Q1', so D^+ = Q1 R^{-T} with columns in pivoted order.
  Dp <- matrix(0, p, m)
  Dp[, q$pivot] <- t(backsolve(R, t(Q1)))
  A <- A0 <- x %*% Dp
  N <- XN <- NULL; b <- y
  if (m < p) {
    N <- Q[, (m + 1L):p, drop = FALSE]
    XN <- qr(x %*% N)
    if (XN$rank < ncol(N)) return(NULL)
    A <- qr.resid(XN, A); b <- qr.resid(XN, y)
  }
  list(A = A, A0 = A0, b = b, Dp = Dp, N = N, XN = XN)
}

# The path of the lasso form in the original variables, with the fields of
# ssnal_genlasso_path_cpp that the generalized lasso branch reads. The dual of
# D beta is z2 = (D^+)' X'(y - X beta).
.genlasso_lasso_path <- function(form, x, y, D, lambda, tol, solver_code, control,
                                 dfmax, pmax, fdev, devmax, nulldev) {
  n <- nrow(x); m <- nrow(D); p <- ncol(D)
  run <- if (m > 2 * n) ssnal_sieve_path_cpp else ssnal_solve_path_cpp
  # The factor 1/n matches the scale of the lasso engine's default controls.
  res <- .solver_call(run, control, form$A / sqrt(n), form$b / sqrt(n), lambda / n, sigma_init = 1,
                      solver_code = solver_code, tol = 1e-4 * tol,
                      sigma_max = if (m > n) 1e3 else 1e6,
                      dfmax = dfmax, pmax = pmax, fdev = fdev, devmax = devmax, nulldev = nulldev)
  nl <- if (is.null(res$nfit)) length(lambda) else res$nfit
  res <- .trim_path(res, lambda, nl)$res
  theta <- as.matrix(res$beta)
  beta <- form$Dp %*% theta
  if (!is.null(form$N)) beta <- beta + form$N %*% qr.coef(form$XN, y - x %*% beta)
  r <- y - x %*% beta
  z2 <- crossprod(form$Dp, crossprod(x, r))
  res$beta <- beta
  res$deviance <- colSums(r^2)
  res$dual_z2 <- z2
  res$kkt <- vapply(seq_len(ncol(beta)), function(j)
    .genlasso_reference_certificate(x, y, D, beta[, j], c(numeric(p), z2[, j]), 0, lambda[j]), 0)
  res$face <- vapply(seq_len(ncol(beta)), function(j)
    .genlasso_face_signature(ifelse(theta[, j] != 0, sign(theta[, j]), 0), 0L, 0, 1), "")
  res$gap <- NULL
  res$nfit <- ncol(beta)
  res
}

# The same change of variables for a GLM: with beta = D^+ theta + N alpha, the
# fit is a lasso in theta with alpha and the intercept unpenalized, so no
# projection is needed. Returns NULL when a point is far from optimal in the
# original variables; the caller then uses the generalized lasso engine.
.genlasso_glm_lasso_path <- function(x, y, D, lambda, spec, family, weights, offset, tol) {
  form <- .genlasso_lasso_form(x, y, D)
  if (is.null(form)) return(NULL)
  m <- nrow(D); p <- ncol(D); sw <- sum(weights)
  # The lasso objective is the generalized lasso objective divided by the sum
  # of the weights, and its penalty factors are normalized to sum to p.
  fit <- tryCatch(suppressWarnings(.sparsenal_fit(
    cbind(form$A0, if (m < p) x %*% form$N), y, family = family, penalty = "lasso",
    lambda = lambda * m / (p * sw), standardize = FALSE,
    penalty.factor = if (m < p) rep(1:0, c(m, p - m)),
    weights = weights, offset = offset, tol = 0.01 * tol, fdev = 0, devmax = 2)),
    error = function(e) NULL)
  if (is.null(fit) || length(fit$lambda) != length(lambda)) return(NULL)
  theta <- as.matrix(fit$beta)
  beta <- form$Dp %*% theta[seq_len(m), , drop = FALSE]
  if (m < p) beta <- beta + form$N %*% theta[-seq_len(m), , drop = FALSE]
  dimnames(beta) <- NULL
  a0 <- as.numeric(fit$a0)
  fam <- spec$family
  score <- function(eta) {
    mu <- fam$linkinv(eta)
    weights * (mu - y) * fam$mu.eta(eta) / fam$variance(mu)
  }
  top <- 1 + max(abs(crossprod(x, score(offset + a0[1L]))))
  nl <- length(lambda); z2 <- matrix(0, m, nl); kkt <- numeric(nl)
  for (j in seq_len(nl)) {
    b <- beta[, j]; u <- as.numeric(D %*% b); lam <- lambda[j]
    s <- score(offset + a0[j] + as.numeric(x %*% b))
    g <- as.numeric(crossprod(x, s))
    z <- z2[, j] <- -as.numeric(crossprod(form$Dp, g))
    kkt[j] <- max(abs(sum(s)) / top,
                  abs(g + as.numeric(Matrix::crossprod(D, z))) / (top + max(abs(b))),
                  abs(u - sign(u + z) * pmax(abs(u + z) - lam, 0)) / (1 + max(abs(u))),
                  (abs(z) - lam) / (1 + lam))
  }
  if (!all(is.finite(kkt)) || max(kkt) > 100 * tol) return(NULL)
  list(beta = beta, a0 = a0, kkt = kkt, iter = as.integer(fit$npasses), dual_z2 = z2,
       diagnostics = fit$diagnostics[, intersect(names(fit$diagnostics), .lasso_form_counters), drop = FALSE])
}
.lasso_form_counters <- c("point", "algorithms", "ssnal_outer", "newton_inner", "glm_outer", "cd_sweeps")
