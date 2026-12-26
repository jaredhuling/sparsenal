#' Pure-R SSNAL solver for a single lambda (reference implementation)
#'
#' Solves `min_x 1/2 ||A x - b||^2 + lambda * pen(x)` by an augmented Lagrangian
#' method on the dual, with each subproblem minimized by a semismooth Newton method
#' (Armijo-globalized). Written for clarity; the C++ engine mirrors it for speed.
#'
#' @param A,b standardized design/response (A = X_std/sqrt(n), b = y_c/sqrt(n)).
#' @param lambda penalty parameter.
#' @param pen a penalty policy from e.g. [lasso_penalty()].
#' @param x_init,y_init warm starts for primal/dual (optional).
#' @param sigma initial ALM parameter.
#' @param solver one of "auto","direct","cg".
#' @param tol,max_outer,max_inner,sigma_scale,sigma_max controls.
#' @return list with `x` (primal), `y` (dual), `iter`, `kkt`, `converged`, `sigma`.
#' @keywords internal
ssnal_solve_one <- function(A, b, lambda, pen,
                            x_init = NULL, y_init = NULL, sigma = 1,
                            solver = c("auto", "direct", "cg"),
                            tol = 1e-6, max_outer = 200, max_inner = 50,
                            sigma_scale = 1.5, sigma_max = 1e6) {
  solve_step <- get_solver(solver)
  m <- nrow(A); p <- ncol(A)
  x <- if (is.null(x_init)) numeric(p) else x_init
  y <- if (is.null(y_init)) numeric(m) else y_init

  converged <- FALSE; outer_iter <- 0; inner_iter <- 0L
  for (k in seq_len(max_outer)) {
    outer_iter <- k
    # ---- inner: semismooth Newton on psi(.; x, sigma) ----
    for (j in seq_len(max_inner)) {
      inner_iter <- inner_iter + 1L
      Aty  <- crossprod(A, y)                          # p-vector (1 matvec)
      arg  <- x - sigma * Aty
      xtil <- pen$prox(arg, sigma * lambda)
      grad <- y + b - A %*% xtil                       # m-vector (1 matvec)
      if (sqrt(sum(grad^2)) < tol) break
      act  <- pen$active(arg, sigma * lambda)
      AJ   <- A[, act, drop = FALSE]
      d    <- solve_step(AJ, sigma, -grad)
      # Cheap Armijo line search: precompute Aty, Atd so each trial alpha is
      # an O(p) update (no matvec). psi(y+a d) needs only Aty + a*Atd and the
      # scalar y/b inner products, which expand in alpha.
      Atd <- crossprod(A, d)                           # p-vector (1 matvec)
      yy <- sum(y^2); by <- sum(b * y)
      yd <- sum(y * d); dd <- sum(d^2); bd <- sum(b * d)
      psi_alpha <- function(alpha) {
        argi <- arg - (sigma * alpha) * Atd            # x - sigma*(Aty + a*Atd)
        xt   <- pen$prox(argi, sigma * lambda)
        0.5 * (yy + 2 * alpha * yd + alpha^2 * dd) + (by + alpha * bd) -
          (1 / sigma) * sum(x * (x - xt)) + (1 / (2 * sigma)) * sum((x - xt)^2)
      }
      f0 <- psi_alpha(0); gd <- sum(grad * d)
      alpha <- 1; accepted <- FALSE
      for (ls in 1:30) {
        if (psi_alpha(alpha) <= f0 + 1e-4 * alpha * gd) {
          accepted <- TRUE; break
        }
        alpha <- alpha * 0.5
      }
      y <- y + alpha * d
      if (!accepted) break
    }
    # ---- multiplier (primal) update ----
    x <- pen$prox(x - sigma * crossprod(A, y), sigma * lambda)
    x <- as.numeric(x)
    R <- pen$kkt_residual(x, A, b, lambda)
    if (R < tol) { converged <- TRUE; break }
    sigma <- min(sigma * sigma_scale, sigma_max)
  }
  list(x = x, y = as.numeric(y), iter = outer_iter, inner = inner_iter,
       kkt = pen$kkt_residual(x, A, b, lambda),
       converged = converged, sigma = sigma)
}
