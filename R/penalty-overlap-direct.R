#' Selection matrix for the direct overlapping group lasso
#'
#' Builds the operator `D` and the row blocks `d.groups` for which the group
#' fused lasso penalty of [sparsenal()], `lambda sum_g w_g ||(D beta)_g||_2`,
#' equals the direct overlapping group lasso penalty
#' `lambda sum_g w_g ||beta_{G_g}||_2` of Jenatton, Audibert and Bach (2011)
#' and Zhao, Rocha and Yu (2009). Block `g` of `D` consists of the rows of the
#' identity matrix indexed by `G_g`, so that `(D beta)_g = beta_{G_g}`.
#'
#' The direct penalty sets whole groups of coefficients to zero, so, apart from
#' coincidental zeros, the zero pattern of a fit is a union of groups. This
#' gives hierarchical selection: if every group that contains predictor `j`
#' also contains predictor `k`, then `beta_k` can be nonzero only when `beta_j`
#' is nonzero. With the nested groups `{j, ..., p}`, for example, the support
#' is a set of leading predictors `{1, ..., s}`. The latent overlapping group
#' lasso of Obozinski, Jacob and Vert (2011) (`penalty = "group"` with `groups`
#' given as a list) has the opposite structure: apart from coincidental zeros,
#' its support is a union of groups.
#'
#' The fit is `sparsenal(x, y, penalty = "groupfused", D = og$D,
#' d.groups = og$d.groups)`, which minimizes
#' `1/2 ||y - X beta||^2 + lambda sum_g w_g ||beta_{G_g}||_2` on the raw scale
#' of `x` and `y` without an intercept. Logistic and Poisson fits, with an
#' intercept, are available through `family`. The penalties `"groupfusedmcp"`
#' (for the same families) and `"groupfusedtwin.a"` and `"groupfusedtwin.b"`
#' (Gaussian only) give the MCP and TWIN forms, which shrink groups with large
#' norms less.
#' To compare with the latent form, which uses the loss
#' `(1/2n) ||y - beta_0 - X beta||^2` on standardized columns, center `y`,
#' center the columns of `x` and divide each by its root mean square (the
#' standard deviation with divisor `n`). The losses then differ by the factor
#' `n`, so a direct fit at `n * lambda` and a latent fit at `lambda` differ only
#' in the penalty, and the two fits coincide when the groups do not overlap.
#' The direct coefficients are then on the standardized scale; dividing each by
#' the root mean square of its centered column returns it to the original scale.
#'
#' Weights: `group.weights` in [sparsenal()] gives `w_g` for `groups[[g]]`, in
#' the order of the list. The default, `sqrt(length(groups[[g]]))`, is the
#' default of the latent form. A weight of zero removes the penalty term of
#' that group; its coefficients remain penalized through any other group that
#' contains them. A predictor that belongs to no group appears in no row of
#' `D` and is not penalized. A group listed twice contributes two penalty
#' terms, so its effective weight is the sum of the two weights; a warning is
#' given.
#'
#' Weights within a group, `lambda sum_g w_g ||a_g * beta_{G_g}||_2` with
#' `a_g * beta_{G_g}` the elementwise product, are obtained by multiplying the
#' rows of `D` by the entries of `a_g`, for example
#' `D = Matrix::Diagonal(x = a) %*% og$D`. Jenatton, Audibert and Bach (2011)
#' use such weights to reduce the penalty on coefficients that belong to
#' several groups.
#'
#' Zeros: once a point is certified, groups whose norm is within the
#' resolution of the certificate are set exactly to zero, together with their
#' coefficients, and the zeroed point is kept only if it is still certified
#' (see `penalty = "groupfused"` in [sparsenal()]); `fit$zeroed` counts these
#' groups at each `lambda`. The zero pattern of a certified point can then be
#' read as `fit$beta != 0`. A group whose exact norm is below about `tol` can
#' be returned as zero. At points that are not certified, or that are marked
#' in `fit$zero_rejected`, zero groups keep small nonzero values (at most of
#' the order of `tol`, and usually much smaller), and a threshold such as
#' `abs(fit$beta) > 1e-6` is needed there. The field
#' `fit$df` counts the nonzero coefficients, so a coefficient that belongs to
#' several groups is counted once.
#'
#' @param groups a list of integer vectors; element `g` lists the columns of
#'   `x` (1-based) in group `g`. Groups may overlap and need not cover every
#'   column. Groups of column names can be converted with
#'   `lapply(groups, match, colnames(x))`.
#' @param p the number of columns of `x`.
#' @return a list with `D`, a sparse `sum(lengths(groups))` by `p` matrix
#'   (`dgCMatrix`) whose rows select the coefficients of each group in turn,
#'   and `d.groups`, the integer group index `g` of each row of `D`.
#' @references Jenatton, R., Audibert, J.-Y. and Bach, F. (2011). Structured
#'   variable selection with sparsity-inducing norms. *Journal of Machine
#'   Learning Research*, 12, 2777-2824.
#'
#'   Obozinski, G., Jacob, L. and Vert, J.-P. (2011). Group lasso with
#'   overlaps: the latent group lasso approach. arXiv:1110.0413.
#'
#'   Zhao, P., Rocha, G. and Yu, B. (2009). The composite absolute penalties
#'   family for grouped and hierarchical variable selection. *The Annals of
#'   Statistics*, 37(6A), 3468-3497.
#' @seealso [sparsenal()], whose `groups` argument with `penalty = "group"` or
#'   `"groupmcp"` fits this penalty on standardized predictors, with an
#'   intercept, when `overlap = "direct"`, and the latent overlapping group
#'   penalty otherwise.
#' @examples
#' set.seed(20261111)
#' n <- 100; p <- 8
#' x <- matrix(rnorm(n * p), n, p)
#' y <- drop(x %*% c(2, 1.5, 1, 0, 0, 0, 0, 0)) + rnorm(n)
#' # nested groups {j, ..., p}: the support is a set of leading predictors
#' groups <- lapply(seq_len(p), function(j) j:p)
#' og <- overlap_group_matrix(groups, p)
#' fit <- sparsenal(x, y, penalty = "groupfused", D = og$D,
#'                  d.groups = og$d.groups, nlambda = 20)
#' # nonzero coefficients at three points of the path
#' lapply(c(3, 6, ncol(fit$beta)), function(k) which(fit$beta[, k] != 0))
#' @export
overlap_group_matrix <- function(groups, p) {
  if (!is.list(groups) || is.data.frame(groups))
    stop("'groups' must be a list of integer index vectors", call. = FALSE)
  if (!is.numeric(p) || length(p) != 1L || is.na(p) || !is.finite(p) || p < 1 || p != round(p))
    stop("'p' must be a single positive integer", call. = FALSE)
  if (length(groups) < 1L)
    stop("'groups' must contain at least one group", call. = FALSE)
  members <- lapply(groups, function(g) {
    if (length(g) == 0L) stop("every group must be non-empty", call. = FALSE)
    if (is.character(g))
      stop("every group index must be an integer in 1:p; convert column names with lapply(groups, match, colnames(x))",
           call. = FALSE)
    if (!is.numeric(g) || anyNA(g) || any(g != round(g)) || any(g < 1) || any(g > p))
      stop("every group index must be an integer in 1:p", call. = FALSE)
    if (anyDuplicated(g)) stop("a group must not list the same column twice", call. = FALSE)
    as.integer(g)
  })
  keys <- vapply(members, function(g) paste(sort(g), collapse = ","), "")
  if (anyDuplicated(keys))
    warning("groups ", paste(which(duplicated(keys)), collapse = ", "),
            " list the same columns as an earlier group; each copy adds its own penalty term",
            call. = FALSE)
  sizes <- lengths(members)
  cols <- unlist(members, use.names = FALSE)
  D <- Matrix::sparseMatrix(i = seq_along(cols), j = cols, x = 1,
                            dims = c(length(cols), as.integer(p)))
  list(D = methods::as(D, "CsparseMatrix"),
       d.groups = rep.int(seq_along(members), sizes))
}
