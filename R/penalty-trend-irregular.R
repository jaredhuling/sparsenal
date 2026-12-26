#' Trend-filtering operator at irregularly spaced coordinates
#'
#' Builds a sparse trend-filtering penalty using the supplied coordinate gaps.
#' The order `k` counts differences, as in [trendfilter_matrix()]: `k = 1`
#' penalizes changes in value; `k = 2` penalizes changes in slope.
#'
#' @param x finite numeric vector of strictly increasing coordinates, one per
#'   coefficient. At least two coordinates are required. Coordinates are not
#'   sorted or rescaled; their order must match the columns of the design matrix.
#'   Convert dates or times explicitly to numeric values in the desired units.
#' @param k finite integer-valued scalar difference order, at least 1 and
#'   smaller than `length(x)` (default 1L).
#' @return A sparse `(length(x) - k)` by `length(x)` matrix. Each row has
#'   `k + 1` consecutive nonzero entries. No coordinate metadata is attached.
#' @details
#' Write `F_m = fusion_matrix_1d(m)`. Starting with `D_1 = F_p`, the recursion is
#' \deqn{D_{q+1} = F_{p-q} \operatorname{diag}\left(
#' q / (x_{i+q} - x_i)\right) D_q, \qquad i=1,\ldots,p-q.}
#' In particular, row `i` of `D_2 %*% beta` is
#' `(beta[i+2] - beta[i+1]) / (x[i+2] - x[i+1]) -
#' (beta[i+1] - beta[i]) / (x[i+1] - x[i])`.
#' It is a slope change, in coefficient units per coordinate unit, rather than
#' a second derivative. For `k = 1`, gaps do not enter the operator: total
#' variation penalizes value changes, not slopes.
#'
#' This is the standard irregular-input trend-filtering recursion. Its order
#' `k` corresponds to polynomial order `k - 1` in the `genlasso` package.
#' It annihilates polynomials of degree less than `k` evaluated at `x` in exact
#' arithmetic. Higher-order contrasts are differences of scaled divided
#' differences; they do not define a continuous interpolation rule.
#'
#' On a unit grid this equals [trendfilter_matrix()]. On a regular grid with
#' gap `h`, it equals `trendfilter_matrix(length(x), k) / h^(k-1)`.
#' Consequently, replacing coordinates by `a + b*x`, `b > 0`, divides the
#' operator by `b^(k-1)`. For a generalized-lasso penalty, multiplying `lambda`
#' by `b^(k-1)` preserves the objective. This rescaling alone does not preserve
#' a nonconvex penalty's shape; its shape parameters need separate treatment.
#'
#' Construction uses sparse banded matrices. Very close coordinates, extreme
#' coordinate scales or high orders may be numerically ill-conditioned. An
#' unrepresentable spacing or operator entry is rejected; finite entries alone
#' do not guarantee accurate differences. Choose sensible units and inspect
#' numerical fit diagnostics. The normalized contrasts in [structure_summary()]
#' divide out row scales; use its original `contrast` column for slope changes
#' when `k = 2`.
#' @seealso [fusion_matrix_1d()], [trendfilter_matrix()], [structure_summary()]
#' @references
#' Tibshirani, R. J. (2014). Adaptive piecewise polynomial estimation via
#' trend filtering. *The Annals of Statistics*, 42(1), 285--323.
#' \doi{10.1214/13-AOS1189}. See the supplement for arbitrary input points.
#' @examples
#' days <- c(0, 1, 4, 5, 9)
#' D <- trendfilter_matrix_irregular(days, k = 2)
#' beta <- 2 + 3 * days
#' as.numeric(D %*% beta)  # zero: a constant slope of 3 units per day
#' beta <- beta + 2 * pmax(days - 4, 0)
#' diff(beta) / diff(days) # slopes: 3, 3, 5, 5
#' as.numeric(D %*% beta)  # slope changes: 0, 2, 0
#' @export
trendfilter_matrix_irregular <- function(x, k = 1L) {
  if (!is.numeric(x) || is.complex(x) || !is.null(dim(x)) ||
      length(x) < 2L || length(x) > .Machine$integer.max ||
      any(!is.finite(x)))
    stop("x must be a finite numeric vector of at least two strictly increasing coordinates",
         call. = FALSE)
  # Cast integer inputs before subtraction to avoid integer overflow. Do not
  # sort: that would silently change the meaning of design-matrix columns.
  x <- as.double(x)
  gaps <- diff(x)
  if (any(gaps <= 0)) stop("x must be strictly increasing, without repeated coordinates",
                           call. = FALSE)
  if (any(!is.finite(gaps)))
    stop("x has unrepresentable spacings; rescale coordinates", call. = FALSE)
  p <- length(x)
  k <- .difference_integer(k, "k", 1)
  if (k >= p) stop("k must be smaller than length(x)", call. = FALSE)
  D <- fusion_matrix_1d(p)
  if (k == 1L) return(D)
  for (q in seq_len(k - 1L)) {
    i <- seq_len(p - q)
    span <- x[i + q] - x[i]
    scale <- q / span
    if (any(!is.finite(span)) || any(!is.finite(scale)) || any(scale <= 0))
      stop("x has unrepresentable spacings or inverse spacings; rescale coordinates",
           call. = FALSE)
    D <- fusion_matrix_1d(p - q) %*% (Matrix::Diagonal(x = scale) %*% D)
    # All expected entries alternate in sign and are nonzero in exact
    # arithmetic. Missing/zero entries therefore reveal numerical underflow.
    expected <- as.double(p - q - 1L) * (q + 2)
    if (length(D@x) != expected || any(!is.finite(D@x)) || any(D@x == 0))
      stop("trend-filtering entries overflowed or underflowed; rescale coordinates or reduce k",
           call. = FALSE)
  }
  D
}
