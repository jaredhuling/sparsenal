#' Direct Newton solve via the Woodbury identity (reduced Cholesky)
#'
#' Solves `(I + sigma * AJ AJ^T) d = rhs` using
#' `(I + sigma AJ AJ^T)^{-1} g = g - AJ ((1/sigma) I + AJ^T AJ)^{-1} (AJ^T g)`.
#' @keywords internal
newton_solve_direct <- function(AJ, sigma, rhs) {
  k <- ncol(AJ)
  if (k == 0) return(rhs)
  AJtg <- crossprod(AJ, rhs)                 # k-vector
  M <- crossprod(AJ)                         # k x k = AJ^T AJ
  diag(M) <- diag(M) + 1 / sigma
  w <- solve(M, AJtg)                        # chol via solve(); SPD
  as.numeric(rhs - AJ %*% w)
}

#' Matrix-free conjugate-gradient Newton solve
#'
#' Applies V = I + sigma AJ AJ^T via mat-vecs without forming it.
#' @keywords internal
newton_solve_cg <- function(AJ, sigma, rhs, tol = 1e-10, maxit = 1000) {
  applyV <- function(v) v + sigma * (AJ %*% crossprod(AJ, v))
  x <- numeric(length(rhs))
  r <- rhs - applyV(x); p <- r; rs <- sum(r^2)
  if (sqrt(rs) < tol) return(x)
  for (i in seq_len(maxit)) {
    Ap <- applyV(p)
    alpha <- rs / sum(p * Ap)
    x <- x + alpha * p
    r <- r - alpha * Ap
    rs_new <- sum(r^2)
    if (sqrt(rs_new) < tol) break
    p <- r + (rs_new / rs) * p
    rs <- rs_new
  }
  as.numeric(x)
}

#' Adaptive Newton solve: direct for small active sets, CG otherwise
#' @keywords internal
newton_solve_auto <- function(AJ, sigma, rhs, switch_dim = 1000) {
  if (ncol(AJ) <= switch_dim) newton_solve_direct(AJ, sigma, rhs)
  else newton_solve_cg(AJ, sigma, rhs)
}

#' Dispatch a solver by name
#' @keywords internal
get_solver <- function(solver = c("auto", "direct", "cg")) {
  switch(match.arg(solver),
         auto = newton_solve_auto, direct = newton_solve_direct, cg = newton_solve_cg)
}
