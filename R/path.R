#' Smallest lambda yielding the conditional lasso head solution
#' @param A standardized design divided by sqrt(n).
#' @param b standardized response divided by sqrt(n).
#' @param pf optional length-p penalty.factor vector (glmnet convention); when
#'   supplied, zero-factor variables are first fit without a penalty, then the
#'   residual gradient is divided by `pf` over finite, positive entries.
#'   Infinite-factor variables are excluded from the maximum.
#' @keywords internal
lambda_max <- function(A, b, pf = NULL) {
  if (is.null(pf)) return(max(abs(crossprod(A, b))))
  unpenalized <- pf == 0
  if (any(unpenalized)) {
    # The path head is not the all-zero model when pf_j = 0. Profile the
    # unpenalized coordinates out first; qr.resid also handles dependent
    # zero-factor columns without forming normal equations.
    q0 <- qr(as.matrix(A[, unpenalized, drop = FALSE]))
    b <- qr.resid(q0, b)
  }
  g <- abs(crossprod(A, b))
  keep <- pf > 0 & is.finite(pf)
  max(g[keep] / pf[keep])
}

#' Build a log-spaced decreasing lambda path
#' @param lambda_max largest lambda.
#' @param lambda_min_ratio ratio of smallest to largest lambda.
#' @param nlambda number of lambda values.
#' @keywords internal
make_lambda_path <- function(lambda_max, lambda_min_ratio, nlambda) {
  exp(seq(log(lambda_max), log(lambda_max * lambda_min_ratio), length.out = nlambda))
}

#' Largest lambda2 of interest for the Gaussian generalized lasso
#'
#' Here `A`,`b` are the RAW `x`,`y` (the genlasso branch solves the raw problem).
#' This is the EXACT path-head threshold: the smallest lambda at which the head
#' solution beta* in null(D) is optimal. For `gamma = 0` and full-row-rank `D`,
#' `lambda_max = ||(DD^T)^{-1} D g||_inf`; for `gamma > 0`, the lasso and
#' generalized-lasso subgradients are combined through their joint dual
#' certificate. Here `g` is the LS residual gradient at the constrained head
#' fit. The result includes a small numerical cushion. Computed with SPARSE D
#' (sparse null basis + sparse banded Cholesky solve of DD^T) -- NO dense SVD or
#' dense `ginv`, so it is sub-second even for the large-wide 800x2000 config
#' (replacing the old ~15s dense `MASS::ginv` that was computed and discarded,
#' leaving an UNDER-estimate `max|A^T b|` that clipped the path head).
#'
#' Delegates to the shared engine [.genlasso_head_lambda_max()] with the Gaussian
#' family (identity link): mu = eta, mu_eta = var = 1, so g = X^T (X beta* - y)
#' is exactly the LS residual gradient at the head.
#'
#' @param A raw design matrix (n x p), no intercept.
#' @param b raw response of length n.
#' @param D difference matrix (matrix or Matrix), m x p.
#' @param gamma the lasso weight ratio lambda1/lambda2 (0 for pure genlasso).
#' @param weights optional observation weights (weighted denoising).
#' @param keep_dual logical: attach attribute `"head_dual"`, the dual
#'   `[z1; z2]` (with `z1 + D'z2 = g`) behind the value when one was formed,
#'   used by `sparsenal()` to certify the head point of the path.
#' @keywords internal
lambda_max_genlasso <- function(A, b, D, gamma = 0, weights = NULL, keep_dual = FALSE) {
  n <- length(b)
  # DENOISING (A = NULL signals A = I; X = I => X^T y = y). Build the dense
  # identity once only when needed; .genlasso_head_lambda_max uses crossprod(x, .)
  # which collapses to the identity. p = ncol(D).
  if (is.null(A)) {
    p <- ncol(D)
    A <- methods::as(Matrix::Diagonal(p), "CsparseMatrix")   # sparse I (no dense p^2)
    b <- as.numeric(b)
  }
  # RAW Gaussian genlasso has NO separate intercept (a0 = 0); the head base
  # point is the LS fit over span{X null(D)} only. Passing intercept = FALSE
  # is load-bearing -- a spurious intercept column under-estimates lambda_max
  # for general (non-fused) D.
  .genlasso_head_lambda_max(A, b, D, stats::gaussian(),
                            weights = weights %||% rep(1.0, n), offset = rep(0.0, n),
                            gamma = gamma, intercept = FALSE, keep_dual = keep_dual)
}

#' Log-spaced decreasing lambda2 path for the generalized lasso
#' @keywords internal
make_lambda_path_genlasso <- function(lmax, nlambda, lambda_min_ratio) {
  exp(seq(log(lmax), log(lmax * lambda_min_ratio), length.out = nlambda))
}

#' Minimum block-gauge certificate for rank-deficient group fusion
#'
#' `lambda_max = min { max_g ||z_g|| / w_g : D'z = -g }`. The capacity ratio
#' `max_j |g_j| / sum_i |D_ij| w_(g(i))` is a lower bound (each coordinate's
#' flow must pass through its own rows); the C++ routine
#' `groupfused_lambda_max_ratio()` raises it toward `lambda_max` by the ratio
#' iteration `lambda <- g'beta / TV(beta)` on denoising solves. Every ratio is
#' a lower bound on `lambda_max`, but the C++ iteration stops at the first
#' solve whose ratio does not exceed its `lambda`, which an unconverged solve
#' can cause well below `lambda_max` (a stalled warm-started solve,
#' KKT 3.5e-3, ended it 1.7 percent low on a Barabasi-Albert graph with two
#' signals and p = 1e4). With `certify = TRUE` first try direct bounds for
#' selections or singleton graph edges. If these fail, check the denoising
#' result with `.groupfused_head_certify()`.
#' @keywords internal
#' @noRd
.groupfused_rankdef_lambda_max <- function(g, D, dgroups, w, solver_tol = 1e-8,
                                           certify = FALSE) {
  Ds <- .as_dgC_matrix(D)
  g <- as.double(g)
  row_capacity <- w[dgroups + 1L]
  capacity <- as.numeric(Matrix::t(abs(Ds)) %*% row_capacity)
  ratio <- numeric(length(g))
  nz <- capacity > 0
  ratio[nz] <- abs(g[nz]) / capacity[nz]
  ratio[!nz & abs(g) > 1e-10 * (1 + max(abs(g)))] <- Inf
  lower <- max(ratio)
  if (!is.finite(lower))
    stop("rank-deficient group-fused head gradient is outside the penalized row space",
         call. = FALSE)
  if (!(lower > 0)) return(0)
  if (certify) {
    nested <- .nested_selection_head(g, Ds, dgroups + 1L, w, lower)
    if (!is.null(nested)) return(nested)
    crossing <- .crossing_selection_head(g, Ds, dgroups + 1L, w)
    if (!is.null(crossing)) return(crossing)
    graph <- .groupfused_graph_head(g, Ds, dgroups + 1L, w)
    if (!is.null(graph)) return(graph)
  }
  # Denoising solves with b = g: beta = 0 is optimal iff D'z = g has a
  # ball-feasible solution, the same certificate with the sign of z flipped.
  best <- groupfused_lambda_max_ratio_cpp(g, Ds, as.integer(dgroups), as.double(w),
                                          lower, solver_tol)
  if (!certify) return(best)
  .groupfused_head_certify(g, Ds, as.integer(dgroups), as.double(w), best, solver_tol)
}

# Certified path head on the rank-deficient route. `best` is a lower bound on
# lambda_max; the caller returns 1.005 times the value returned here. Each
# round solves the denoising problem with b = g at lam = 1.0025 best, inside
# that cushion, through the path engine (coefficient-space ALM with the
# z-form re-solve of a stalled point), with caps of 1000 outer and 100 inner
# iterations:
#   - a ratio R = g'beta / TV(beta) > lam is a lower bound on lambda_max above
#     lam, so best <- R and the round repeats (the ratio step, which reaches
#     lambda_max in one or two rounds near the head);
#   - otherwise the solve's dual z (beta = g - D'z), scaled into the balls
#     ||z_g|| <= lam w_g, is completed to D'u = g (.head_dual_complete(), with
#     the row-space solver of the generalized lasso head), and
#     ub = max_g ||u_g|| / w_g is an upper bound on lambda_max, since beta = 0
#     is optimal at every lambda >= ub. If ub <= 1.005 best, best is returned
#     unchanged, so the cushion keeps its meaning and the returned head is
#     proved at or above lambda_max.
# A round with neither outcome is repeated at a 100 times tighter solver
# tolerance (to 1e-12), at most twice in a row; a ratio round restores the
# original tolerance. When no round certifies, the
# return value is max(best, ub / 1.005) with ub the smallest upper bound
# formed, so the head is still at least lambda_max; without any upper bound
# (no row-space solver: a general D with nontrivial null space and
# p + dim null(D) > 3000, or a factor over the fill gate) it is best, as
# before.
.groupfused_head_certify <- function(g, Ds, dgroups, w, best, solver_tol = 1e-8,
                                     max_rounds = 30L) {
  gid1 <- dgroups + 1L
  ng <- length(w)
  tv <- function(b) {
    Db <- as.numeric(Ds %*% b)
    sum(w * sqrt(as.numeric(rowsum(Db^2, gid1, reorder = TRUE))))
  }
  gnorm <- function(v) sqrt(as.numeric(rowsum(v^2, gid1, reorder = TRUE)))
  cscale <- sum(abs(g))
  solver <- NULL; built <- FALSE
  ub_min <- Inf
  tol <- solver_tol; misses <- 0L
  for (round in seq_len(max_rounds)) {
    lam <- best * (1 + 2.5e-3)
    s <- tryCatch(
      ssnal_groupfused_path_cpp(matrix(0, 1, 1), g, Ds, dgroups, w, lam, 1, tol,
                                1000L, 100L, is_identity = TRUE, return_dual = TRUE,
                                rank_deficient = TRUE),
      error = function(e) NULL)
    if (is.null(s)) break
    b <- as.numeric(s$beta[, 1])
    Tv <- if (all(is.finite(b))) tv(b) else NA_real_
    if (is.finite(Tv) && Tv > 1e-14 * (1 + cscale)) {
      R <- sum(g * b) / Tv
      if (is.finite(R) && R > lam * (1 + 1e-10)) {
        best <- R; misses <- 0L; tol <- solver_tol
        next
      }
    }
    z <- as.numeric(s$dual[, 1])
    if (length(z) == nrow(Ds) && all(is.finite(z))) {
      if (!built) { solver <- .genlasso_row_space_solver(Ds); built <- TRUE }
      if (is.null(solver)) break
      nz <- gnorm(z)
      scale <- ifelse(nz > lam * w, lam * w / nz, 1)
      u <- .head_dual_complete(g, Ds, z * scale[gid1], solver)
      if (!is.null(u)) {
        ub <- max(gnorm(u) / w)
        if (is.finite(ub)) {
          ub_min <- min(ub_min, ub)
          if (ub <= best * (1 + 5e-3)) return(best)
        }
      }
    }
    misses <- misses + 1L
    if (misses > 2L) break
    tol <- max(tol / 100, 1e-12)
  }
  if (is.finite(ub_min)) max(best, ub_min / (1 + 5e-3)) else best
}

#' Largest lambda of interest for the Gaussian group fused lasso
#'
#' Solves `min_beta 1/2||A beta - b||^2 + lambda sum_g w_g ||(D beta)_g||_2` on
#' the RAW scale (no 1/n, no intercept). The path head is the smallest `lambda`
#' for which the fully-fused fit `beta* = argmin_{D beta = 0} 1/2||A beta - b||^2`
#' is optimal. At `beta*` the KKT stationarity is `A^T(A beta* - b) + D^T z2 = 0`
#' with the block-ball certificate `||z2_g|| <= lambda*w_g`. When D has full
#' row rank, solve `D D^T u = D g` for `g = A^T(A beta* - b)`. The threshold
#' is `max_g ||u_g||_2 / w_g`. For dependent rows we minimize this maximum
#' over feasible dual vectors. Nested unit selections admit a recursion from
#' the smallest groups to their parents. For crossing unit selections we
#' bound the threshold using a score direction and a dual decomposition.
#' For graph differences in singleton blocks we check the maximum cut ratio
#' against a feasible flow. If these calculations do not apply or fail
#' their checks we use denoising solves and dual completion. The returned
#' threshold includes a 0.5% cushion.
#'
#' @param A raw design matrix (n x p), no intercept.
#' @param b raw response of length n.
#' @param D difference matrix (matrix or Matrix), m x p.
#' @param dgroups length-m 0-based block ids partitioning the rows of D.
#' @param w length-#blocks group weights.
#' @param with_rank return the threshold, rank-deficiency flag and, when
#'   available, the constrained solution and dual for checking the first fit.
#' @param weights optional observation weights for denoising.
#' @keywords internal
lambda_max_groupfused <- function(A, b, D, dgroups, w, with_rank = FALSE,
                                  weights = NULL) {
  Ds <- .as_dgC_matrix(D)
  # Blocks with weight zero are unpenalized: their rows impose no condition at
  # the head, so the head is computed from the positively weighted rows alone
  # (the base point is the least squares fit over their null space). The rank
  # flag returned for the engine still describes the full D.
  w <- as.numeric(w)
  row_w <- w[as.integer(dgroups) + 1L]
  if (any(row_w == 0)) {
    keep <- row_w > 0
    if (!any(keep))
      stop("group.weights must have at least one positive entry", call. = FALSE)
    kept <- sort(unique(as.integer(dgroups)[keep]))
    sub <- lambda_max_groupfused(A, b, Ds[keep, , drop = FALSE],
                                 match(as.integer(dgroups)[keep], kept) - 1L,
                                 w[kept + 1L], with_rank = with_rank, weights = weights)
    if (!with_rank) return(sub)
    if (!is.null(sub$head)) {
      z <- numeric(nrow(Ds))
      z[keep] <- sub$head$dual
      sub$head$dual <- z
    }
    sub$rank_deficient <- .groupfused_rank_deficient(Ds)
    return(sub)
  }
  N <- .sparse_null_basis(Ds)
  # A = NULL signals the DENOISING design A = I (X = I => X^T y = y). All the
  # A-products below collapse to the identity, so no dense diag(p) is built.
  # `weights` (denoising only): the loss 1/2 sum_i w_i (beta_i - b_i)^2, whose
  # gradient at beta* is W (beta* - b), beta* the weighted LS fit on null(D).
  is_id <- is.null(A)
  wv <- if (is_id && !is.null(weights)) as.numeric(weights) else rep(1, length(b))
  project <- if (is_id && !is.null(N) && all(wv > 0))
    .component_projection(N, sqrt(wv))
  if (is.null(N) || ncol(N) == 0) {
    # With full column rank, null(D) = {0} and g = -A^T b.
    g <- if (is_id) -wv * as.numeric(b) else -as.numeric(crossprod(A, b))
  } else if (!is.null(project)) {
    bstar <- project(sqrt(wv) * b) / sqrt(wv)
    g <- wv * (bstar - b)
  } else {
    XN <- if (is_id) as.matrix(N) * sqrt(wv) else as.matrix(A %*% N)
    # Set aliased coordinates to zero to obtain a least squares solution.
    coef <- as.numeric(qr.coef(qr(XN), if (is_id) sqrt(wv) * b else b))
    coef[is.na(coef)] <- 0
    bstar <- as.numeric(N %*% coef)
    g <- if (is_id) wv * (bstar - b)
         else as.numeric(crossprod(A, A %*% bstar - b))  # LS residual gradient
  }
  # Test rank before forming DD'. Repeating column j in k selection rows
  # creates k^2 entries in a product the rank-deficient solver never uses.
  rank_deficient <- nrow(Ds) > ncol(Ds) ||
    (!is.null(N) && nrow(Ds) > ncol(Ds) - ncol(N))
  u <- if (rank_deficient) NULL else {
    Dg <- as.numeric(Ds %*% g)
    DDt <- Ds %*% Matrix::t(Ds)
    tryCatch(suppressWarnings(as.numeric(Matrix::solve(DDt, Dg))),
             error = function(e) NULL)
  }
  head <- NULL
  if (is.null(u) || any(!is.finite(u))) {
    lmax <- .groupfused_rankdef_lambda_max(g, Ds, dgroups, w, certify = TRUE)
  } else {
    # Per-block group-norm score: lambda_g = ||u_g||_2 / w_g.
    lmax <- .lambda_max_sgl_from_grad(u, dgroups, w, alpha = 0)
    # D'u = g, whereas the KKT dual satisfies D'z = -g. A failed
    # null-space calculation cannot identify the constrained solution.
    if (with_rank && !is.null(N))
      head <- list(beta = if (ncol(N)) bstar else numeric(ncol(Ds)), dual = -u)
  }
  # (1 + 5e-3): a small cushion above the exact head so lambda_max reliably
  # yields the fully-fused (all-blocks-zero) solution despite finite tolerance.
  lmax <- lmax * (1 + 5e-3)
  if (!with_rank) return(lmax)
  list(lambda_max = lmax, rank_deficient = rank_deficient, head = head)
}

# TRUE when rank(D) < nrow(D), as for the difference matrix of a graph with
# cycles. When the null basis cannot be computed, D counts as full row rank
# unless it has more rows than columns.
.groupfused_rank_deficient <- function(Ds) {
  if (nrow(Ds) > ncol(Ds)) return(TRUE)
  N <- .sparse_null_basis(Ds)
  !is.null(N) && nrow(Ds) > ncol(Ds) - ncol(N)
}

# For a latent group penalty a predictor may occur in several
# groups. A single unpenalized copy suffices to include the physical
# column in the conditional fit. A positive lasso component continues
# to penalize each coefficient, including those in a zero weight group.
.sgl_free_columns <- function(p, groups, w, alpha, colmap = NULL) {
  if (alpha > 0 || all(w > 0)) return(NULL)
  if (!any(w > 0))
    stop("An automatic path requires at least one positive group weight. Supply lambda for an unpenalized fit.",
         call. = FALSE)
  free <- w[groups + 1L] == 0
  if (is.null(colmap)) return(free)
  out <- logical(p)
  out[colmap[free] + 1L] <- TRUE
  out
}

# An exponential grid with a zero endpoint is undefined. A supplied
# grid can still be used if all penalized scores vanish.
.sgl_path_start <- function(value) {
  if (!isTRUE(is.finite(value) && value > 0))
    stop("No positive starting value of lambda was found for the groups. Supply lambda explicitly.",
         call. = FALSE)
  value
}

#' Starting value of lambda for the Gaussian sparse group lasso
#'
#' With a pure group penalty, fit the groups of weight zero by least
#' squares. Let `r` be the residual from this fit, or `b` when every group
#' is penalized. At the start of the path each penalized group satisfies
#' `||soft((A^T r)_g, alpha*lambda)||_2 <= (1-alpha)*lambda*w_g`.
#' For the group lasso the threshold is the largest ratio of a group
#' score norm to its positive weight. When `alpha > 0`, the lasso term
#' penalizes every coordinate and the starting residual is `b`.
#'
#' @param A standardized design divided by sqrt(n) (Gaussian convention).
#' @param b standardized response divided by sqrt(n).
#' @param groups length-p 0-based group ids (contiguous, partition 1..p).
#' @param w length-#groups group weights.
#' @param alpha mixing in `[0, 1]`: lam1 = alpha*lambda, lam2 = (1-alpha)*lambda.
#' @keywords internal
lambda_max_sgl <- function(A, b, groups, w, alpha) {
  free <- .sgl_free_columns(ncol(A), groups, w, alpha)
  if (!is.null(free)) b <- qr.resid(qr(A[, free, drop = FALSE]), b)
  Atb <- as.numeric(crossprod(A, b))
  .lambda_max_sgl_from_grad(Atb, groups, w, alpha)
}

#' SGL path-head rule applied to a precomputed correlation/gradient vector
#'
#' Shared core of [lambda_max_sgl()]: given `Atb` (= `A^T b` for the Gaussian
#' SGL, or the standardized GLM head gradient `g` for the GLM SGL), returns the
#' smallest `lambda` for which the penalized groups can remain zero.
#' For the group lasso the gradient must condition on all unpenalized
#' groups. Only the positive weights enter the maximum.
#' @param Atb length-p correlation/gradient vector.
#' @param groups length-p 0-based group ids.
#' @param w length-#groups group weights.
#' @param alpha mixing in `[0, 1]`.
#' @keywords internal
.lambda_max_sgl_from_grad <- function(Atb, groups, w, alpha) {
  # Include the threshold despite rounding in the block scores.
  up <- 1 + 1e-12
  if (alpha >= 1) return(max(abs(Atb)) * up)
  # Partition once, preserving the original summation order within groups.
  blocks <- split(Atb, factor(groups, levels = seq_along(w) - 1L))
  if (alpha <= 0) {
    use <- w > 0
    if (!any(use)) return(0)
    norm <- sqrt(vapply(blocks[use], function(s) sum(s^2), 0))
    return(max(norm / w[use]) * up)
  }
  best <- 0
  for (i in seq_along(w))
    best <- .sgl_update_max(blocks[[i]], w[i], alpha, best)
  best * up
}
