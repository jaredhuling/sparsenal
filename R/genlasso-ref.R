# Dense dual-ALM semismooth-Newton reference for the generalized lasso:
#   min_x 1/2||Ax-b||^2 + lam1||x||_1 + lam2||Dx||_1
# Validated against genlasso/fusedlasso/CVXR (see docs/.../ref_genlasso_ssnal_validated.R).
# Not exported; correctness baseline and the spec the C++ engine must match.
.ssnal_genlasso_ref <- function(A, b, D, lam1, lam2,
                                sigma0 = 1, max_outer = 200L, max_inner = 100L,
                                tol = 1e-10) {
  p <- ncol(A); m <- nrow(D)
  C   <- rbind(diag(p), D)                 # (p+m) x p
  lam <- c(rep(lam1, p), rep(lam2, m))     # box half-widths
  Atb <- crossprod(A, b)
  x <- rep(0, p); z <- rep(0, p + m); sigma <- sigma0
  kkt <- Inf
  inner <- 0L
  for (k in seq_len(max_outer)) {
    H0    <- crossprod(A) + diag(1/sigma, p)
    H0inv <- solve(H0)
    d0    <- Atb + (1/sigma) * x
    for (it in seq_len(max_inner)) {
      inner <- inner + 1L
      xz   <- H0inv %*% (d0 - crossprod(C, z))
      grad <- as.numeric(C %*% xz)
      at_hi <- z >=  lam - 1e-12
      at_lo <- z <= -lam + 1e-12
      active <- (at_hi & grad > 0) | (at_lo & grad < 0)
      free   <- !active
      pg <- grad; pg[active] <- 0
      if (sqrt(sum(pg^2)) < tol) break
      Cf  <- C[free, , drop = FALSE]
      Hf  <- Cf %*% H0inv %*% t(Cf)
      eps <- 1e-9 * max(1, max(diag(Hf)))         # Levenberg: free set can exceed p
      dzf <- solve(Hf + diag(eps, nrow(Hf)), grad[free])
      step <- 1
      g_old <- -0.5 * sum((d0 - crossprod(C, z)) * (H0inv %*% (d0 - crossprod(C, z))))
      repeat {
        znew <- z; znew[free] <- z[free] + step * dzf
        znew <- pmin(pmax(znew, -lam), lam)
        g_new <- -0.5 * sum((d0 - crossprod(C, znew)) *
                            (H0inv %*% (d0 - crossprod(C, znew))))
        if (g_new >= g_old - 1e-14 || step < 1e-10) break
        step <- step / 2
      }
      z <- znew
    }
    xnew <- as.numeric(H0inv %*% (d0 - crossprod(C, z)))
    kkt  <- max(abs(as.numeric(crossprod(A, A %*% xnew - b)) +
                    as.numeric(crossprod(C, z))))
    dx   <- max(abs(xnew - x)); x <- xnew
    if (kkt < 1e-8 && dx < 1e-9) break
    sigma <- min(sigma * 2, 1e8)
  }
  list(beta = x, z = z, kkt = kkt, outer = k, inner = inner)
}

.genlasso_reference_certificate <- function(A,b,D,beta,z,lam1,lam2) {
  if (any(!is.finite(c(beta,z)))) return(Inf)
  p <- length(beta); z1 <- z[seq_len(p)]; z2 <- z[-seq_len(p)]
  u <- as.numeric(D%*%beta)
  grad <- as.numeric(crossprod(A,A%*%beta-b))
  soft <- function(v,lambda) sign(v)*pmax(abs(v)-lambda,0)
  scale <- max(abs(beta)); dscale <- max(c(0,abs(u)))
  # Complementarity in objective units (genlasso_gap_term in ssnal_engine_genlasso.h).
  z1c <- pmin(pmax(z1,-lam1),lam1); z2c <- pmin(pmax(z2,-lam2),lam2)
  pen <- lam1*sum(abs(beta))+lam2*sum(abs(u))
  gap <- max(0,pen-sum(z1c*beta)-sum(z2c*u))/(1+pen+0.5*sum((A%*%beta-b)^2))
  max(gap,max(abs(grad+z1+as.numeric(crossprod(D,z2))))/(1+scale+max(abs(crossprod(A,b)))),
      max(abs(beta-soft(beta+z1,lam1)))/(1+scale),
      max(c(0,abs(u-soft(u+z2,lam2))))/(1+dscale),
      max(c(0,abs(z1)-lam1))/(1+lam1),max(c(0,abs(z2)-lam2))/(1+lam2))
}
