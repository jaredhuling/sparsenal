#' Build the latent/replication reduction for overlapping group lasso
#'
#' Overlapping group lasso is solved by the latent-variable (replication)
#' reduction of Jacob, Obozinski & Vert (2009): each variable gets a latent copy
#' for every group it belongs to. Stacking those copies group-by-group yields a
#' latent coefficient `gamma` of length `P = sum_g |g|` whose groups are now
#' DISJOINT, so the ordinary (non-overlapping) sparse-group-lasso machinery
#' applies. The original coefficient is recovered by the scatter map
#' `beta = S gamma`, i.e. `beta_j = sum of the latent copies that map to j`.
#'
#' @param groups list of integer index vectors; group `g` contains the columns
#'   of `x` (1-based) that belong to it. Groups may overlap.
#' @param p number of columns of `x` (= `ncol(x)`).
#' @param group.weights optional per-group weights `w_g` (length `length(groups)`).
#'   Default `sqrt(|g|)`, the standard group-lasso scaling.
#' @return a list with
#'   \describe{
#'     \item{P}{number of latent columns `sum_g |g|`.}
#'     \item{colmap}{length-`P` 0-based map from each latent column to its
#'       original column index (in group, then within-group order).}
#'     \item{gid}{length-`P` 0-based disjoint latent group ids.}
#'     \item{w}{length-`#groups` group weights.}
#'     \item{overlap}{`TRUE` iff some variable appears in more than one group.}
#'     \item{scatter}{function `gamma -> beta` implementing `beta = S gamma`.}
#'     \item{members}{the validated list of 1-based group index vectors.}
#'     \item{G}{number of groups.}
#'   }
#' @keywords internal
build_overlap_map <- function(groups, p, group.weights = NULL) {
  if (!is.list(groups))
    stop("overlapping groups must be supplied as a list of index vectors")
  G <- length(groups)
  if (G < 1L) stop("'groups' must contain at least one group")
  members <- lapply(groups, function(g) {
    g <- as.integer(g)
    if (any(is.na(g)) || any(g < 1L) || any(g > p))
      stop("every group index must be an integer in 1:ncol(x)")
    if (anyDuplicated(g)) stop("a group must not list the same variable twice")
    g
  })
  sizes <- vapply(members, length, integer(1))
  if (any(sizes == 0L)) stop("every group must be non-empty")
  colmap <- unlist(members) - 1L
  gid <- rep.int(seq_len(G) - 1L, sizes)
  used <- sort(unique(unlist(members)))
  if (length(used) < p)
    warning(sprintf("%d variable(s) appear in no group and are dropped from the fit",
                    p - length(used)))
  counts <- tabulate(unlist(members), nbins = p)
  overlap <- any(counts > 1L)
  if (is.null(group.weights)) {
    w <- sqrt(unname(sizes))
  } else {
    if (length(group.weights) != G)
      stop("group.weights must have length equal to the number of groups")
    w <- as.numeric(group.weights)
    if (anyNA(w) || any(!is.finite(w)) || any(w < 0))
      stop("group.weights must be finite and nonnegative")
  }
  scatter <- function(gamma) {
    beta <- numeric(p)
    for (k in seq_along(gamma)) beta[colmap[k] + 1L] <- beta[colmap[k] + 1L] + gamma[k]
    beta
  }
  list(P = length(colmap), colmap = as.integer(colmap), gid = as.integer(gid),
       w = w, overlap = overlap, scatter = scatter, members = members, G = G)
}

# Sums of the latent copies of each coefficient, one column per lambda.
.latent_sum <- function(gamma, colmap, p) {
  S <- Matrix::sparseMatrix(i = colmap + 1L, j = seq_along(colmap), x = 1, dims = c(p, length(colmap)))
  unname(as.matrix(S %*% as.matrix(gamma)))
}

#' Single-block sparse-group-lasso path-head threshold
#'
#' Per-group threshold used by the SGL `lambda_max` rule, factored out so the
#' overlapping latent groups and the non-overlapping groups share EXACTLY the
#' same arithmetic. Given one group's standardized score vector `s` (= the
#' group's slice of the head gradient / `A^T b`), its weight `w_g`, and the
#' L1/group mixing `alpha`, returns the smallest `lambda` for which that group's
#' SGL optimality inequality `||soft(s, alpha*lambda)||_2 <= (1-alpha)*lambda*w_g`
#' is tight. `lambda_max = max_g sgl_block_lambda_max(s_g, w_g, alpha)`.
#'
#' Closed forms (identical to [`.lambda_max_sgl_from_grad`]):
#'   `alpha >= 1` (lasso):       `max_i |s_i|`.
#'   For the group lasso the threshold is `||s||_2 / w_g` for positive weights.
#'   A group of weight zero requires a zero score at every penalty.
#'   `0 < alpha < 1` (mixed):    bisection on
#'     `f(lambda) = ||soft(s, alpha*lambda)||_2 - (1-alpha)*lambda*w_g`.
#'
#' @param s one group's standardized score vector.
#' @param w_g the group's weight.
#' @param alpha mixing in `[0, 1]`.
#' @keywords internal
sgl_block_lambda_max <- function(s, w_g, alpha) {
  if (alpha >= 1) {
    return(max(abs(s)))
  }
  if (alpha <= 0) {
    if (w_g == 0) return(if (any(s != 0)) Inf else 0)
    return(sqrt(sum(s^2)) / w_g)
  }
  .sgl_update_max(s, w_g, alpha, 0)
}

# Only the maximum threshold enters the path. Once the upper endpoint
# falls below the best threshold, every remaining midpoint does too.
.sgl_update_max <- function(s, w_g, alpha, best) {
  a <- abs(s)
  fval <- function(lam) {
    sl <- pmax.int(a - alpha * lam, 0)
    sqrt(sum(sl^2)) - (1 - alpha) * lam * w_g
  }
  hi <- max(a) / alpha
  if (fval(hi) > 0) hi <- hi * 2  # safety (shouldn't trigger; soft->0 forces f<0)
  lo <- 0  # valid bracket: f(0)=||s||_2>=0 (=0 iff s==0 -> threshold collapses to 0); w_g=0 drives lo->hi=max|s|/alpha
  for (it in seq_len(100)) {
    if (hi <= best) return(best)
    mid <- 0.5 * (lo + hi)
    if (fval(mid) > 0) lo <- mid else hi <- mid
    if (hi - lo < 1e-12 * (1 + hi)) break
  }
  max(best, hi)   # the upper end: zero is optimal there
}

#' Starting value of lambda for the Gaussian latent group lasso
#'
#' Fit each unpenalized predictor once on the weighted and centered
#' design. Expand the residual scores to the latent groups and apply
#' the block thresholds in [lambda_max_sgl()].
#'
#' @param x design matrix (n x p), no intercept.
#' @param y response of length n.
#' @param m output of [build_overlap_map()].
#' @param alpha L1/group mixing in `[0, 1]`.
#' @param standardize scale centered columns to population sd (default TRUE).
#' @param rw optional Gaussian observation weights rescaled to sum to n.
#' @keywords internal
overlap_lambda_max <- function(x, y, m, alpha, standardize = TRUE, rw = NULL) {
  n <- nrow(x)
  std <- .gaussian_standardize(x, y, standardize, rw)
  Xs <- std$Xs; yc <- std$yc
  free <- .sgl_free_columns(ncol(x), m$gid, m$w, alpha, m$colmap)
  if (!is.null(free)) yc <- qr.resid(qr(Xs[, free, drop = FALSE]), yc)
  # One product for every column: crossprod(A, b), A = Xs/sqrt(n), b = yc/sqrt(n).
  s_all <- as.numeric(crossprod(Xs, yc)) / n
  .lambda_max_sgl_from_grad(s_all[m$colmap + 1L], m$gid, m$w, alpha)
}
