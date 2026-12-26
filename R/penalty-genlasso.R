#' First-difference (1D fused-lasso) operator
#'
#' Builds the (p-1) x p sparse first-difference matrix D such that
#' `D %*% beta` gives the consecutive differences
#' `beta[2]-beta[1]`, `beta[3]-beta[2]`, etc.
#'
#' @param p finite integer-valued scalar, number of coefficients (must be >= 2)
#' @return a sparse (p-1) x p `Matrix::sparseMatrix` object
#' @examples
#' D <- fusion_matrix_1d(4)     # 3 x 4 first-difference operator
#' D
#' as.numeric(D %*% c(1, 1, 5, 5))   # consecutive differences: 0, 4, 0
#' @export
fusion_matrix_1d <- function(p) {
  p <- .difference_integer(p, "p", 2)
  Matrix::sparseMatrix(
    i = rep(seq_len(p - 1), 2),
    j = c(seq_len(p - 1), 2:p),
    x = c(rep(-1, p - 1), rep(1, p - 1)),
    dims = c(p - 1, p))
}

#' k-th order trend-filtering difference operator
#'
#' Builds the (p-k) x p sparse matrix representing k-fold iterated
#' first-differences. k=1 returns the same matrix as `fusion_matrix_1d()`.
#' k=2 is the second-difference (trend-filtering) operator.
#' The coefficients are assumed to be ordered on an equally spaced grid;
#' no spacing normalization is applied.
#'
#' @param p finite integer-valued scalar, number of coefficients (must be >= k+1)
#' @param k finite integer-valued scalar order (default 1L; k=1 is the fusion matrix)
#' @return a sparse (p-k) x p `Matrix::sparseMatrix` object
#' @examples
#' trendfilter_matrix(5, k = 1)     # same as fusion_matrix_1d(5)
#' trendfilter_matrix(5, k = 2)     # 3 x 5 second-difference (trend) operator
#' @export
trendfilter_matrix <- function(p, k = 1L) {
  p <- .difference_integer(p, "p", 2)
  k <- .difference_integer(k, "k", 1)
  if (k >= p) stop("k must be smaller than p", call. = FALSE)
  D <- fusion_matrix_1d(p)
  if (k == 1L) return(D)
  for (j in seq_len(k - 1L)) D <- fusion_matrix_1d(nrow(D)) %*% D
  D
}

#' Graph incidence difference operator
#'
#' Builds the ne x p sparse matrix where each row corresponds to one edge
#' (i, j) and has -w in column i and +w in column j. With the default unit
#' weights this is the signed incidence matrix of the directed graph
#' defined by `edges`.
#'
#' @param edges two-column numeric matrix (or numeric data frame) of 1-based
#'   integer vertex index pairs (ne x 2), with at least one edge.
#' @param p finite integer-valued scalar, total number of vertices/coefficients
#'   (at least 1). Vertices not listed in `edges` are retained as zero columns.
#' @param weights finite nonnegative numeric vector with one entry per edge,
#'   or a scalar applied to all edges. `NULL` gives unit weights. Weights
#'   multiply differences directly; they are not squared or normalized.
#' @return a sparse nrow(edges) x p `Matrix::sparseMatrix` object;
#'   row r is `weights[r] * (e_j - e_i)` for edge (i, j).
#' @details
#' The graph part of a generalized-lasso penalty is
#' `lambda * sum(weights * abs(beta[edges[, 2]] - beta[edges[, 1]]))`.
#' Reversing an edge changes the sign of its difference but not this penalty.
#' Repeated edges remain separate rows and their penalties add. A self-loop
#' or zero-weight edge gives a zero row, which is retained in the dimensions.
#' The constructor does not identify connected components or remove isolated
#' vertices. It stores at most two nonzero entries per edge, without building
#' a dense matrix.
#'
#' For a nonconvex penalty on `D beta`, such as generalized MCP, these weights
#' scale the argument of the penalty. This also changes where its shape
#' transitions occur; it is not equivalent to multiplying the penalty value
#' by an edge weight.
#' @examples
#' # triangle graph on 3 vertices: one row per edge
#' edges <- rbind(c(1, 2), c(2, 3), c(1, 3))
#' D <- graph_diff_matrix(edges, p = 3)
#' D
#' Dw <- graph_diff_matrix(edges, p = 3, weights = c(2, 0.5, 1))
#' as.numeric(Dw %*% c(1, 1, 5))  # weighted differences: 0, 2, 4
#' # use as a graph-fused-lasso penalty: sparsenal(x, y, penalty = "genlasso", D = D)
#' @export
graph_diff_matrix <- function(edges, p, weights = NULL) {
  p <- .difference_integer(p, "p", 1)
  edges <- as.matrix(edges)
  if (!is.numeric(edges) || is.complex(edges) || length(dim(edges)) != 2L ||
      ncol(edges) != 2L || nrow(edges) < 1L || any(!is.finite(edges)) ||
      any(edges < 1) || any(edges > p) || any(edges != floor(edges)))
    stop("edges must have two numeric columns and at least one row, with finite integer vertex indices between 1 and p",
         call. = FALSE)
  ne <- nrow(edges)
  if (is.null(weights)) weights <- rep(1, ne)
  if (!is.numeric(weights) || is.complex(weights) || !is.null(dim(weights)) ||
      !(length(weights) %in% c(1L, ne)) || any(!is.finite(weights)) ||
      any(weights < 0))
    stop("weights must be a finite nonnegative numeric vector of length 1 or nrow(edges)",
         call. = FALSE)
  if (length(weights) == 1L) weights <- rep(weights, ne)
  Matrix::drop0(Matrix::sparseMatrix(
    i = rep(seq_len(ne), 2),
    j = c(edges[, 1], edges[, 2]),
    x = c(-weights, weights),
    dims = c(ne, p)))
}

# Validate before Matrix or sequence construction can truncate numeric input.
.difference_integer <- function(x, name, minimum) {
  if (!is.numeric(x) || is.complex(x) || length(x) != 1L ||
      !is.null(dim(x)) || !is.finite(x) || x < minimum ||
      x > .Machine$integer.max || x != floor(x))
    stop(sprintf("%s must be a finite integer-valued scalar between %s and %s",
                 name, minimum, .Machine$integer.max), call. = FALSE)
  as.integer(x)
}
