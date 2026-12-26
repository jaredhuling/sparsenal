#' Lasso penalty policy
#'
#' Returns the modular operators the SSNAL engine needs for the L1 penalty:
#' the proximal map (soft-thresholding), the active set (support of the
#' generalized Jacobian), the penalty value, and the KKT residual.
#'
#' @return a list of functions: `prox(v, t)`, `active(v, t)`, `value(x, lambda)`,
#'   `kkt_residual(x, A, b, lambda)`.
#' @keywords internal
lasso_penalty <- function() {
  soft <- function(v, t) sign(v) * pmax(abs(v) - t, 0)
  list(
    prox   = function(v, t) soft(v, t),
    active = function(v, t) abs(v) > t,
    value  = function(x, lambda) lambda * sum(abs(x)),
    kkt_residual = function(x, A, b, lambda) {
      grad <- crossprod(A, A %*% x - b)            # A^T (Ax - b)
      resid_map <- x - soft(x - grad, lambda)
      sqrt(sum(resid_map^2)) / (1 + sqrt(sum(x^2)) + sqrt(sum((A %*% x - b)^2)))
    }
  )
}
