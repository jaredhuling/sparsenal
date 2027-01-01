# Models with terms (R/terms.R): the penalty is one on D b with groups of rows,
# fitted by penalty = "groupfused" or "groupfusedmcp" with centered columns.
# The loss is a mean, as for the lasso, so lambda is multiplied by n there.
.terms_penalty <- function(penalty) {
  p <- penalty[1L]
  if (!p %in% c("lasso", "mcp", "groupfused", "groupfusedmcp"))
    stop(sprintf("terms require penalty = 'lasso' or 'mcp', not '%s'", p), call. = FALSE)
  if (p %in% c("lasso", "groupfused")) "groupfused" else "groupfusedmcp"
}

.terms_other <- function(other) {
  if (is.null(other)) return("penalized")
  match.arg(other[1L], c("penalized", "unpenalized"))
}

# A Gaussian model whose only term is fuse(f) for a factor f
# is a smoothing problem for the level means. With W_l the total weight
# and m_l the weighted mean of y at level l, and theta_l the fitted value there,
#   sum_i w_i (y_i - theta_l(i))^2 = constant + sum_l W_l (m_l - theta_l)^2,
# and the penalty depends on differences of theta only. The exact solvers for
# graphs and differences of orders one through four then apply.
# .terms_levels() returns the level of each row (1 for the reference level), W
# and the penalty matrix with the column of the reference level, or NULL when the
# model has another form. SSNAL_TERMS_SMOOTH=0 is the off switch.
.terms_levels <- function(op, x, w, mcp, glm, idx = NULL) {
  if (identical(Sys.getenv("SSNAL_TERMS_SMOOTH"), "0") || length(op$terms) != 1L || !is.null(op$dir)) return(NULL)
  term <- op$terms[[1L]]
  if (term$type != "fuse" || is.list(term$columns) || isFALSE(term$reference) || !term$order %in% 1:4) return(NULL)
  if (!identical(op$from, seq_len(ncol(x))) || !identical(as.integer(op$id), seq_len(nrow(op$D))) || any(op$w <= 0)) return(NULL)
  # Require a single factor with no additional unpenalized columns.
  if (length(op$rest)) return(NULL)
  # For higher differences the level solver reads columns in sequence
  # order. Repeated quadratic solves at unequal spacing are expensive in
  # a GLM. Keep the general basis for these fits and for MCP trends.
  if (term$order > 2L) {
    if (mcp || !identical(.term_columns(term$columns, colnames(x), ncol(x)), seq_len(ncol(x)))) return(NULL)
    if (glm && !is.null(term$positions)) {
      spacing <- diff(term$positions)
      if (any(abs(spacing - spacing[1L]) > 1e-12 * spacing[1L])) return(NULL)
    }
  }
  first <- -as.numeric(Matrix::rowSums(op$D))
  first[abs(first) <= 1e-12 * as.numeric(Matrix::rowSums(abs(op$D)))] <- 0        # rounding error
  D <- .as_dgC_matrix(Matrix::drop0(cbind(Matrix::Matrix(first, sparse = TRUE), op$D)), allow_empty_rows = TRUE)
  if (!is.null(idx)) {
    if ((glm || mcp || term$order > 2L) && any(idx$W <= 0)) return(NULL)
    return(list(level = idx$level, W = idx$W, D = D))
  }
  on <- which(x != 0)
  row <- (on - 1L) %% nrow(x) + 1L
  if (any(x[on] != 1) || anyDuplicated(row)) return(NULL)
  level <- rep(1L, nrow(x)); level[row] <- (on - 1L) %/% nrow(x) + 2L
  W <- as.numeric(rowsum(w %||% rep(1, nrow(x)), factor(level, seq_len(ncol(D)))))
  total <- numeric(ncol(D)); total[sort(unique(level))] <- W
  if ((glm || mcp || term$order > 2L) && any(total <= 0)) return(NULL)
  list(level = level, W = total, D = D)
}

# The path of such a model, in the coefficients and with the lambda of the inner
# fit: the loss is sum_l W_l (m_l - theta_l)^2 / 2, the slope of the penalty of row
# r of D is lambda w_r and, for the MCP, its concavity is sum(W) / gamma. With k
# levels the fits below have the mean curvature sum(W) / k per coefficient, so
# the rows of D are multiplied by sqrt(k).
#
# A level without observations, as in a cross-validation fold, has W_l = 0. It
# has the weight 1e-8 mean(W) here and a mean interpolated between its
# neighbors. The size of the perturbation serves as an initial screen.
# The original regression must also pass both checks. Use the general fit
# for MCP since the convex gap does not apply to its local majorant.
.terms_smooth_path <- function(op, y, w, mcp, gamma, lambda, nlambda, ratio, tol) {
  v <- op$levels; W <- v$W; k <- length(W); seen <- W > 0
  if (sum(seen) < 3L) return(NULL)
  m <- numeric(k)
  # A level can be present in the data with total weight zero. Keep the
  # level indices when some rows are absent and others have zero weight.
  keep <- seen[v$level]
  m[seen] <- as.numeric(rowsum(((w %||% 1) * y)[keep], v$level[keep])) / W[seen]
  if (!all(seen)) {
    # Only a single sequence admits this interpolation.
    at <- .terms_places(v$D)
    if (is.null(at)) return(NULL)
    m[!seen] <- stats::approx(at[seen], m[seen], at[!seen], rule = 2)$y
    W[!seen] <- 1e-8 * mean(W)
  }
  if (diff(range(m)) <= 0) return(NULL)
  # The residuals of the fit must sum to zero; y is centered up to rounding.
  fit <- tryCatch(suppressWarnings(.sparsenal_fit(NULL, m, penalty = if (mcp) "genmcp" else "genlasso", D = sqrt(k) * v$D,
      d.weights = op$w / sqrt(k), weights = W, gamma = if (mcp) gamma else 0, lambda = lambda, nlambda = nlambda,
      lambda.min.ratio = ratio, tol = tol, fdev = 0, devmax = 2)), error = function(e) NULL)
  if (is.null(fit)) return(NULL)
  theta <- unname(as.matrix(fit$beta)) + rep(fit$a0 %||% 0, each = k)
  beta <- op$k * sweep(theta[-1L, , drop = FALSE], 2L, theta[1L, ])
  kkt <- fit$kkt; gap <- fit$gap %||% fit$local_gap
  if (!all(seen)) {
    r <- (theta - m)[!seen, , drop = FALSE]
    kkt <- kkt + W[!seen][1L] * sqrt(colSums(r^2)) / (1 + max(abs(W * m)))
    gap <- gap + W[!seen][1L] * sum(!seen) * diff(range(m))^2 / (1 + sum(W * m^2) / 2)
    if (length(gap) != length(kkt) || !all(is.finite(kkt) & kkt <= tol & is.finite(gap) & gap <= tol))
      return(NULL)
    if (length(op$empty)) beta <- .terms_extend(beta, op)$beta
    # The interpolation gives a candidate. Verify it with the same weighted
    # design, response and penalty as the regression on the original rows.
    sw <- sqrt(w %||% 1)
    D <- .as_dgC_matrix(op$inner$D / op$k)
    st <- .genlasso_gap_setup(sw * op$X, sw * y, D, 0, grp = list(id = op$id, w = op$w))
    for (j in seq_along(gap)) {
      b <- beta[, j]; l <- fit$lambda[j]
      z <- .genlasso_gap_complete(st, st$At(st$b - st$A(b)), numeric(nrow(D)))
      if (any(!is.finite(z))) return(NULL)
      z <- .gl_proj2(st, z, l)
      kkt[j] <- max(kkt[j], .groupfused_kkt_parts(st, D, op$id, op$w, l, b, z))
      gap[j] <- max(gap[j], .genlasso_gap_point(st, l, b, z, tol = tol)$relative)
    }
  }
  if (!all(fit$certified) || length(gap) != length(kkt) ||
      !all(is.finite(kkt) & kkt <= tol & is.finite(gap) & gap <= tol)) return(NULL)
  list(beta = beta, lambda = fit$lambda, kkt = kkt, gap = gap, certified = rep(TRUE, length(kkt)), steps = fit$npasses,
       diagnostics = data.frame(point = seq_along(kkt), algorithms = fit$diagnostics$solver_route))
}

# For a single factor the logit loss depends on the weighted level means
# when the offset is constant within a level. For the Poisson log link
# replace exp(offset) by its weighted average within the level. The
# difference in the two log likelihoods is constant in the parameters.
.terms_glm_path <- function(op, y, w, offset, spec, lambda, nlambda, ratio, tol) {
  v <- op$levels; W <- v$W; k <- length(W)
  if (any(w <= 0)) return(NULL)
  w <- w %||% rep(1, length(y))
  offset <- offset %||% numeric(length(y))
  level <- v$level
  average <- function(a) as.numeric(rowsum(w * a, level)) / W
  m <- average(y)
  off <- offset[match(seq_len(k), level)]
  if (any(off[level] != offset)) {
    if (spec$code == 3L) return(NULL)
    # Shift within each level to keep the exponential finite.
    shift <- as.numeric(tapply(offset, level, max))
    off <- shift + log(average(exp(offset - shift[level])))
    if (any(!is.finite(off))) return(NULL)
  }
  # Use the formula model for the path head and separation checks.
  lambda <- .validate_path_controls(lambda, nlambda, ratio, tol, NULL, 0, 2)
  D <- op$inner$D / op$k
  # With higher differences the normal equations for the path head
  # square the condition number of D. Recover the full level score of
  # the constrained fit and solve D' z = score by the trend recurrence.
  trend <- is.null(lambda) && op$terms[[1L]]$order > 2L
  head <- .groupfused_glm_head(op$X, y, D, op$id, op$w, w, offset, spec$family$family,
                               if (trend) numeric() else lambda, nlambda, ratio)
  if (trend) {
    mu <- spec$family$linkinv(as.numeric(head$a + op$X %*% head$b) + offset)
    score <- as.numeric(rowsum(w * (y - mu), level))
    z <- trend_order_head_cpp(v$D, score)
    if (is.null(z) || any(!is.finite(z))) return(NULL)
    # Use the same margin above the threshold as lambda_max_groupfused().
    head$lambda <- make_lambda_path_genlasso(1.005 * max(abs(z) / op$w), nlambda, ratio)
  }
  lambda <- sort(as.numeric(head$lambda), decreasing = TRUE)
  if (!length(lambda) || any(!is.finite(lambda) | lambda <= 0)) return(NULL)
  A <- .as_dgC_matrix(Matrix::Diagonal(x = op$w) %*% v$D)
  # Keep lambda in the units of the original summed loss. Dividing A by
  # its largest entry and multiplying lambda by it can make the inner
  # stopping test too permissive for higher order differences.
  if (any(abs(Matrix::rowSums(A)) > 1e-12 * pmax(1, Matrix::rowSums(abs(A))))) return(NULL)
  # Group means can be fractions. The original responses have already
  # passed validation. Only the inner working regressions use these means.
  fit <- glm_genlasso_denoise_path_cpp(m, W, off, spec$code, spec$theta, spec$var_power,
                                        A, lambda, 1, tol / 100, 200L, 200L, 100L)
  if (any(!is.finite(fit$dual_z2)) || !all(is.finite(fit$kkt) & fit$kkt <= tol)) return(NULL)
  # Restore the centered design and the original dual units before checking.
  beta <- op$k * sweep(fit$beta[-1L, , drop = FALSE], 2L, fit$beta[1L, ])
  a0 <- fit$a0 + fit$beta[1L, ] + as.numeric(crossprod(op$center / op$k, beta))
  dual <- op$w * fit$dual_z2
  # Check the same score, intercept, dual constraints and gap as the
  # original grouped fit on the individual observations.
  grp <- list(id = op$id, w = op$w)
  kkt <- vapply(seq_along(lambda), function(j) {
    b <- beta[, j]; z <- dual[, j]; radius <- lambda[j] * op$w
    e <- w * (spec$family$linkinv(as.numeric(op$X %*% b) + a0[j] + offset) - y)
    r <- as.numeric(crossprod(op$X, e)) + as.numeric(Matrix::crossprod(D, z))
    v <- z + as.numeric(D %*% b)
    max(abs(sum(e)), abs(r) / head$scale, abs(z) - radius, abs(z - pmin(radius, pmax(-radius, v))))
  }, numeric(1))
  if (!all(is.finite(kkt) & kkt <= tol)) return(NULL)
  g <- .genlasso_glm_gap(op$X, y, D, 0, lambda, beta, a0, dual, spec, w, offset,
                         tol = tol, kkt = kkt, grp = grp)
  if (length(g$gap) != length(lambda) || !all(is.finite(g$gap) & g$gap <= tol)) return(NULL)
  list(beta = beta, a0 = a0, lambda = lambda, kkt = kkt, gap = g$gap, steps = fit$iter,
       certified = rep(TRUE, length(kkt)), diagnostics = fit$diagnostics)
}

# Positions of the columns of D along its sequences, for interpolation, or NULL
# when the levels form more than one sequence.
.terms_places <- function(D) {
  k <- ncol(D)
  E <- methods::as(D, "TsparseMatrix"); by <- split(data.frame(j = E@j + 1L, x = E@x), E@i)
  pairs <- do.call(rbind, lapply(by, function(r) { r <- r[r$x != 0, ]
    if (nrow(r) == 2L) return(r$j)
    c1 <- which(sign(r$x) != sign(sum(sign(r$x)))); cbind(r$j[c1], r$j[-c1]) }))
  pairs <- unique(cbind(pmin(pairs[, 1L], pairs[, 2L]), pmax(pairs[, 1L], pairs[, 2L])))
  if (nrow(pairs) != k - 1L) return(NULL)
  next_to <- split(c(pairs[, 2L], pairs[, 1L]), factor(c(pairs), seq_len(k)))
  if (any(lengths(next_to) > 2L)) return(NULL)
  at <- integer(k); j <- which(lengths(next_to) == 1L)[1L]; from <- 0L
  for (i in seq_len(k)) {
    if (is.na(j)) return(NULL)
    at[j] <- i; to <- setdiff(next_to[[j]], from); from <- j; j <- to[1L]
  }
  at
}

# The penalty and the design for the rows at hand. w sums to n.
.terms_setup <- function(terms, other, x, w, standardize, mcp, smooth = FALSE, glm = FALSE, moments = NULL) {
  if (!is.logical(standardize) || length(standardize) != 1L || is.na(standardize))
    stop("standardize must be TRUE or FALSE", call. = FALSE)
  # A reduced Gaussian design is already centered and weighted. Keep the
  # original sample size for the penalty units and the free directions.
  n <- moments$n %||% nrow(x)
  s <- moments %||% standardize_inputs(x, numeric(n), TRUE, w)
  X <- if (is.null(moments)) unname(.sweep_cols(x, as.numeric(s$center), "-")) else unname(x)
  compact <- is.null(moments) && !identical(Sys.getenv("SSNAL_TERMS_COMPACT"), "0")
  op <- .resolve_terms(terms, colnames(x), ncol(x), if (standardize) as.numeric(s$scale) else rep(1, ncol(x)), X, w,
                       standardize, other, mcp, raw = if (compact) x, n = n)
  if (!identical(op$from, seq_len(ncol(x)))) X <- X[, op$from, drop = FALSE]
  # If the indicators span the design, their distinct rows also suffice
  # for the column norms, the normalization and the rank check.
  idx <- if (length(op$indicators) == 1L && identical(op$indicators[[1L]]$cols, seq_len(ncol(X))))
    op$indicators[[1L]]
  size2 <- if (is.null(idx)) colSums((w %||% 1) * X^2) else
    colSums(idx$W * X[idx$first, , drop = FALSE]^2)
  op$size <- sqrt(size2)
  if (is.null(moments) && (any(size2 == 0) ||
      (is.null(idx) && any(vapply(op$terms, function(t) isTRUE(t$type == "fuse") &&
        t$order == 1L && !isFALSE(t$reference) && !identical(t$neighbors, "adjacent"), TRUE)))))
    op$empty <- .terms_empty_runs(op, x, w)
  op$mcp <- mcp
  if (length(op$empty)) op <- .terms_tie_noise(op)
  if (!any(op$size > 0)) stop("all columns of x are constant", call. = FALSE)
  if (smooth) op$levels <- .terms_levels(op, x, w, mcp, glm, idx)
  D <- if (is.null(op$levels) && length(op$empty)) .terms_contract(op) else op$D
  op$inner <- if (is.null(op$levels)) .terms_basis(X, D, op$id, op$w, w, mcp, op$indicators, n) else
    list(X = NULL, D = .as_dgC_matrix(op$D, allow_empty_rows = TRUE), w = op$w, T = NULL)
  op$indicators <- NULL
  X <- op$inner$X %||% X
  D <- op$inner$D
  # The operator acts on the expanded slopes in a latent model.
  # A free direction and its check must use those same columns. Keep
  # the original number of columns for the collapse in .terms_result.
  if (identical(other, "unpenalized") && length(op$rest) && is.null(moments) &&
      is.null(op$levels) && is.null(op$inner$T) && is.null(op$dir) &&
      nrow(x) * as.double(length(op$from)) <= 2e6 && length(op$from) <= 2048L) {
    original <- if (identical(op$from, seq_len(ncol(x)))) x else x[, op$from, drop = FALSE]
    op$mapping <- .free_design(original, "groupfused", D, 0, NULL, NULL, NULL,
                               op$inner$w, 0, TRUE, w, NULL, op$id)
    if (!is.null(op$mapping)) {
      op$mapping$original <- original
      s <- standardize_inputs(op$mapping$x, numeric(n), FALSE, w)
      X <- unname(s$Xs)
      idx <- NULL
    }
  }
  # With a mean squared column norm of 1 (per observation), the concavity of
  # the inner fits is 1 / gamma in the units of the rows of D.
  if (!is.null(op$inner$X)) idx <- NULL
  norm2 <- if (is.null(idx)) sum((w %||% 1) * X^2) else sum(size2)
  op$k <- sqrt(norm2 / (n * ncol(X)))
  X <- X / op$k
  # Combinations of coefficients that the penalty leaves free must be
  # determined by the data.
  N <- .sparse_null_basis(D[op$w[op$id] > 0, , drop = FALSE])
  if (!is.null(N) && ncol(N) > 0L) {
    # A combination of the columns is zero when its norm is at rounding level
    # relative to the columns in it.
    rank <- if (ncol(N) >= nrow(X)) -1L else {
      Z <- if (is.null(idx)) sqrt(w %||% 1) * X else sqrt(idx$W) * X[idx$first, , drop = FALSE]
      size <- sqrt(as.numeric(Matrix::crossprod(N^2, colSums(Z^2))))
      Z <- as.matrix(Z %*% N)
      nonzero <- sqrt(colSums(Z^2)) > 1e-9 * size
      if (any(nonzero)) qr(Z[, nonzero, drop = FALSE], tol = 1e-9)$rank else 0L
    }
    if (rank < ncol(N)) {
      free <- if (other == "unpenalized") op$rest
      stop(sprintf(paste0("the terms leave %d combination(s) of coefficients unpenalized, and the data do not determine them%s. ",
                          "Code factors with a reference level, remove collinear columns, or penalize more columns%s"),
                   ncol(N), if (rank < 0L) sprintf(" (n = %d)", nrow(X)) else "",
                   if (length(free)) sprintf(" (%d are in no term; see `other`).", length(free)) else "."), call. = FALSE)
    }
  }
  op$X <- X; op$center <- as.numeric(s$center)
  op
}

# Rows of D that are neither a coefficient nor a difference of two, such as
# those of a trend, are the coefficients of a new basis when they are linearly
# independent. Every row is then of one of these two kinds, which the fast
# solvers require, and the model stays well conditioned when a level has no
# observations. With theta = D b for the rows of such a term, b = B theta + N a,
# where N spans the null space of D and the columns X B are orthogonal to X N.
# Returns X and D for the new coefficients, the weights, and the matrix `T`
# with b = T (theta, a); X and T are NULL when nothing changes.
.terms_basis <- function(X, D, id, w, obs, mcp, indicators = list(), n = nrow(X)) {
  D <- .as_dgC_matrix(D, allow_empty_rows = TRUE)
  same <- list(X = NULL, D = D, w = w, T = NULL)
  if (nzchar(Sys.getenv("SSNAL_NO_TERMS_BASIS"))) return(same)
  R <- methods::as(D, "RsparseMatrix"); m <- nrow(D); p <- ncol(D)
  count <- diff(R@p); total <- as.numeric(Matrix::rowSums(D)); most <- as.numeric(Matrix::rowSums(abs(D)))
  simple <- count <= 1L | (count == 2L & abs(total) <= 1e-12 * most)
  if (all(simple)) return(same)
  # Terms that share neither columns nor groups of rows are separate components.
  jump <- !identical(Sys.getenv("SSNAL_TERMS_COMPACT"), "0")
  part <- seq_len(p)
  smallest <- function(v, by, size, none) { out <- rep(none, size); o <- order(v, decreasing = TRUE); out[by[o]] <- v[o]; out }
  row_of <- rep(seq_len(m), count)
  repeat {
    of_row <- smallest(part[R@j + 1L], id[row_of], max(id), 0L)[id]
    new <- pmin(part, smallest(of_row[D@i + 1L], rep(seq_len(p), diff(D@p)), p, p))
    if (identical(new, part)) break
    # Each label points to a column in the same component. Follow a
    # second link so that a long sequence needs fewer passes.
    part <- if (jump) new[new] else new
  }
  full_root <- sqrt(obs %||% rep(1, nrow(X)))
  X_new <- X; w_new <- w; pieces <- list()
  for (k in unique(of_row[!simple])) {
    rows <- which(of_row == k); cols <- which(part == k); q <- length(rows)
    if (q > length(cols) || length(cols) > 5000L || any(w[id[rows]] <= 0)) next
    A <- D[rows, cols, drop = FALSE]
    f <- .right_inverse(A)
    if (is.null(f)) next
    B <- f$B(); N <- f$N
    if (!all(is.finite(B)) || max(abs(A %*% B - diag(q))) > 1e-6) next
    # A trend may be only one part of a mixed model. Transform its
    # distinct rows and expand them before the joint fit. Other terms
    # retain every row and all correlations with the trend.
    idx <- NULL
    for (block in indicators) if (identical(block$cols, cols)) { idx <- block; break }
    Z <- if (is.null(idx)) X[, cols, drop = FALSE] else X[idx$first, cols, drop = FALSE]
    root <- if (is.null(idx)) full_root else sqrt(idx$W)
    XB <- f$times(Z)
    if (length(cols) > q) {
      XN <- Z %*% N
      f <- qr(root * XN, tol = 1e-9)
      if (f$rank < ncol(N)) next
      shift <- qr.coef(f, root * XB)
      B <- B - N %*% shift
      XB <- XB - XN %*% shift
      R <- backsolve(qr.R(f), diag(ncol(N)))[order(f$pivot), , drop = FALSE] * sqrt(n)
      B <- cbind(B, N %*% R)
      XB <- cbind(XB, XN %*% R)
    }
    # A combination without observations is zero up to rounding.
    squares <- function(Y) if (is.null(idx)) colSums(Y^2) else colSums(idx$count * Y^2)
    size <- sqrt(squares(Z) %*% B^2)
    XB[, sqrt(squares(XB)) <= 1e-11 * size] <- 0
    # The lasso does not change when a row and its weight are scaled together.
    scale <- if (mcp) rep(1, q) else w[id[rows]]
    B[, seq_len(q)] <- sweep(B[, seq_len(q), drop = FALSE], 2L, scale, "/")
    XB[, seq_len(q)] <- sweep(XB[, seq_len(q), drop = FALSE], 2L, scale, "/")
    X_new[, cols] <- if (is.null(idx)) XB else XB[idx$level, , drop = FALSE]
    if (!mcp) w_new[id[rows]] <- 1
    pieces[[length(pieces) + 1L]] <- list(rows = rows, cols = cols, B = B)
  }
  if (!length(pieces)) return(same)
  entries <- function(M, keep) { M <- methods::as(M, "TsparseMatrix"); keep <- keep(M); data.frame(i = M@i[keep] + 1L, j = M@j[keep] + 1L, x = M@x[keep]) }
  rows <- unlist(lapply(pieces, `[[`, "rows")); cols <- unlist(lapply(pieces, `[[`, "cols"))
  d <- rbind(entries(D, function(M) !(M@i + 1L) %in% rows),
             do.call(rbind, lapply(pieces, function(b) data.frame(i = b$rows, j = b$cols[seq_along(b$rows)], x = 1))))
  t <- rbind(entries(Matrix::Diagonal(p, x = rep(1, p)), function(M) !(M@i + 1L) %in% cols),
             do.call(rbind, lapply(pieces, function(b) data.frame(i = rep(b$cols, length(b$cols)), j = rep(b$cols, each = length(b$cols)), x = as.numeric(b$B)))))
  list(X = X_new, D = Matrix::sparseMatrix(i = d$i, j = d$j, x = d$x, dims = dim(D)), w = w_new,
       T = Matrix::sparseMatrix(i = t$i, j = t$j, x = t$x, dims = c(p, p)))
}

# A right inverse B of a sparse matrix A with linearly independent rows, A B = I,
# and an orthonormal basis N of the null space of A. Rows that select ncol(N)
# coefficients complete A to a square matrix S, and B is the first part of the
# inverse of S. The rows of a trend have a few neighboring entries, so the
# factors of S are sparse, and X B costs about as much as reading X a few times.
# NULL when the rows are linearly dependent.
.right_inverse <- function(A) {
  q <- nrow(A); k <- ncol(A)
  if (q > k) return(NULL)
  N <- .sparse_null_basis(A)
  d <- if (is.null(N)) 0L else ncol(N)
  if (q + d != k) return(NULL)
  N <- if (d) qr.Q(qr(as.matrix(N))) else matrix(0, k, 0L)
  S <- A
  if (d) {
    at <- qr(t(N), LAPACK = TRUE)$pivot[seq_len(d)]
    S <- rbind(S, Matrix::sparseMatrix(i = seq_len(d), j = at, x = 1, dims = c(d, k)))
  }
  S <- methods::as(methods::as(S, "generalMatrix"), "CsparseMatrix")
  first <- seq_len(q); tS <- Matrix::t(S)
  if (inherits(try(Matrix::lu(S), silent = TRUE), "try-error")) return(NULL)
  list(N = N, B = function() as.matrix(Matrix::solve(S, diag(1, k, q))),
       times = function(X) t(as.matrix(Matrix::solve(tS, t(X))))[, first, drop = FALSE])
}

# Coefficients of x from those of its repeated columns.
.terms_result <- function(fit, unit, op, x_names, cox = FALSE) {
  beta <- as.matrix(fit$beta)
  if (!is.null(op$inner$T)) beta <- as.matrix(op$inner$T %*% beta)
  if (!is.null(fit$group.weights)) fit$group.weights <- op$w
  # Preserve the coefficients used for the loss and certificate. A small
  # contribution relative to another term may still exceed its own penalty.
  beta <- beta / op$k
  if (length(op$empty)) {
    extension <- .terms_extend(beta, op)
    beta <- extension$beta
    fit$empty_levels <- extension$runs
  }
  if (anyDuplicated(op$from)) fit$latent <- beta                 # one row for each column of the repeated design
  if (!identical(op$from, seq_along(op$center)))
    beta <- as.matrix(Matrix::sparseMatrix(i = op$from, j = seq_along(op$from), x = 1,
                                           dims = c(length(op$center), length(op$from))) %*% beta)
  fit <- .direct_overlap_result(fit, unit, list(scale = 1, center = numeric(ncol(op$X))), NULL)
  dimnames(beta) <- if (is.null(x_names) && !cox) NULL else list(x_names, NULL)
  fit$beta <- beta
  fit$df <- as.integer(colSums(abs(beta) > 1e-8))
  if (!is.null(fit$a0)) fit$a0 <- fit$a0 - as.numeric(crossprod(beta, op$center))
  if (length(op$empty) && !is.null(op$mapping) && !is.null(fit$a0))
    fit$a0 <- fit$a0 + extension$shift
  fit$terms <- op$terms
  if (!cox) fit$diagnostics$empty_runs <- .terms_empty_count(fit)
  fit$term_penalty <- op[c("D", "id", "w", "from", "blocks", "rest", "copies", "scale")]
  fit
}

.terms_warning <- function(fit) {
  bad <- sum(!fit$certified)
  if (bad)
    warning(sprintf("terms: %d of %d lambda values did not pass the certificate at tol %.2e (max KKT %.2e); inspect fit$certified, fit$kkt and fit$%s.",
                    bad, length(fit$certified), fit$tol, max(fit$kkt), if (is.null(fit$gap)) "local_gap" else "gap"),
            call. = FALSE)
}

# The weights of the blocks. The blocks with a direction are marked by an
# attribute, which the group fused fits read.
.terms_weights <- function(op) if (is.null(op$dir)) op$inner$w else structure(op$inner$w, direction = op$dir)

# `args`: the evaluated arguments of sparsenal().
.sparsenal_terms <- function(args, call) {
  penalty <- .terms_penalty(args[["penalty"]] %||% "lasso")
  mcp <- penalty == "groupfusedmcp"
  bad <- names(args)[names(args) %in% c("D", "d.groups", "d.weights", "groups", "group.weights", "penalty.factor",
                                        "overlap", "warm_beta", "lambda0", "theta", "strata") & !vapply(args, is.null, NA)]
  if (length(bad)) stop(sprintf("terms do not support the argument(s) %s", paste(bad, collapse = ", ")), call. = FALSE)
  if (!identical(tolower((args[["engine"]] %||% "cpp")[1L]), "cpp")) stop("terms require engine = 'cpp'", call. = FALSE)
  x <- args[["x"]]
  if (inherits(x, "sparsenal_fold_rows")) x <- .cv_fold_rows_x(x)
  if (is.null(x)) stop("terms require a design matrix x", call. = FALSE)
  if (methods::is(x, "sparseMatrix")) stop("terms require a dense x; convert with as.matrix(x)", call. = FALSE)
  indexed <- inherits(x, "sparsenal_indexed_formula")
  if (!indexed) x <- .validate_x(x)
  family <- args[["family"]] %||% "gaussian"
  if (is.character(family) && family[1L] %in% c("negbin", "mgaussian"))
    stop("terms are available for the Gaussian, binomial (logit), Poisson (log) and Cox models", call. = FALSE)
  spec <- glm_family_spec(family)
  if (!spec$fallback && !spec$code %in% c(0L, 3L, 7L))
    stop(sprintf("terms are available for the Gaussian, binomial (logit), Poisson (log) and Cox models; got %s with the %s link",
                 spec$family$family, spec$family$link), call. = FALSE)
  gaussian <- spec$code == 0L
  y <- .validate_y(args[["y"]], .family_name(family))
  n <- if (indexed) x$n else nrow(x)
  if (length(y) != n)
    stop(sprintf("length(y) = %d does not match the number of rows of x = %d", length(y), n), call. = FALSE)
  obs <- .validate_observation_args(args[["weights"]], args[["offset"]], n)
  w <- obs$weights
  if (!is.null(w)) w <- w * n / sum(w)
  standardize <- args[["standardize"]] %||% TRUE
  other <- .terms_other(args[["other"]])
  smooth <- gaussian || (!mcp && !spec$fallback && spec$code %in% c(3L, 7L) &&
    !length(args[["control"]]) && !any(.solver_control_names %in% names(args)))
  moments <- if (indexed) .terms_moments(x, y - (obs$offset %||% 0), w)
  if (indexed) x <- moments$X %||% .terms_expand(x)
  op <- .terms_setup(args[["terms"]], other, x, if (is.null(moments)) w, standardize, mcp,
                     smooth = smooth && is.null(moments), glm = !gaussian, moments = moments)
  gamma <- args[["gamma"]] %||% 3
  curvature <- 1
  if (mcp) {
    if (!is.numeric(gamma) || length(gamma) != 1L || !is.finite(gamma) || gamma <= if (gaussian) 1 else 0)
      stop(sprintf("terms with penalty = 'mcp' require a single gamma > %d", if (gaussian) 1L else 0L), call. = FALSE)
    if (!gaussian && match.arg(args[["gamma_scale"]][1L], c("curvature", "none")) == "curvature")
      curvature <- .glm_null_curvature(y, family, w, obs$offset)
  }
  ybar <- 0
  if (gaussian) {
    y <- y - (obs$offset %||% 0)
    ybar <- if (is.null(w)) mean(y) else sum(w * y) / n
  }
  if (!is.null(op$levels)) {
    lam <- if (!is.null(args[["lambda"]])) n * args[["lambda"]]
    nl <- args[["nlambda"]] %||% 100
    ratio <- args[["lambda_min_ratio"]] %||% args[["lambda.min.ratio"]] %||% if (n < ncol(x)) 1e-2 else 1e-4
    tol <- args[["tol"]] %||% 1e-6
    path <- if (gaussian) .terms_smooth_path(op, y - ybar, w, mcp, gamma, lam, nl, ratio, tol) else
      tryCatch(suppressWarnings(.terms_glm_path(op, y, w, obs$offset, spec, lam, nl, ratio, tol)),
               error = function(e) NULL)
    if (is.null(path)) op <- .terms_setup(args[["terms"]], other, x, w, standardize, mcp)
    attr(op$inner$w, "path") <- path
  }
  inner <- args[!names(args) %in% c("x", "y", "penalty", "terms", "other", "standardize", "gamma", "gamma_scale", "weights",
                                    "offset", "lambda", "D", "d.groups", "d.weights", "groups", "group.weights", "alpha",
                                    "overlap", "penalty.factor", "warm_beta", "lambda0", "lambda1", "theta", "tau", "sieve",
                                    "glm_method", "sgl_inner")]
  inner <- c(list(x = op$X, y = moments$y %||% (y - ybar), penalty = penalty, D = op$inner$D / op$k, d.groups = op$id,
                  group.weights = .terms_weights(op)), inner,
             if (mcp) list(gamma = gamma / curvature),
             if (!is.null(args[["lambda"]])) list(lambda = n * args[["lambda"]]), if (is.null(moments) && !is.null(w)) list(weights = w),
             if (!gaussian && !is.null(obs$offset)) list(offset = obs$offset))
  fit <- withCallingHandlers(do.call(.sparsenal_fit, inner, quote = TRUE), warning = function(e)
    if (grepl("did not reach", conditionMessage(e), fixed = TRUE)) invokeRestart("muffleWarning"))
  if (!is.null(moments)) {
    # Retry on the original rows if any point fails either certificate.
    if (!all(fit$certified)) {
      args$x <- .terms_expand(args$x)
      return(.sparsenal_terms(args, call))
    }
    fit$fit_spec$dimensions["n"] <- n
    fit$fit_spec$resolved$observation_weights <- w %||% rep(1, n)
    fit$fit_spec$moment_rows <- nrow(x)
  }
  if (!is.null(op$mapping)) {
    fit <- .free_outer(fit, op$mapping, op$mapping$original, args[["y"]], op$inner$D,
      op$k, op$center, w, obs$offset, gamma / curvature, ybar)
    op$k <- 1
    op$center <- numeric(ncol(x))
  }
  fit <- .terms_result(fit, 1 / n, op, colnames(x))
  if (gaussian && is.null(op$mapping)) fit$a0 <- ybar + fit$a0
  fit$standardize <- standardize; fit$other <- other; fit$call <- call
  if (mcp) { fit$gamma <- gamma; if (!gaussian) fit$gamma_effective <- gamma / curvature }
  fs <- fit$fit_spec
  user <- list(terms = args[["terms"]], other = other, standardize = standardize, weights = obs$weights, offset = obs$offset,
               gamma = gamma, gamma_scale = args[["gamma_scale"]][1L] %||% "curvature", lambda = fit$lambda,
               intercept = TRUE, D = NULL, d.groups = NULL, group.weights = NULL)
  fs[names(user)] <- user
  # For Gaussian terms the solver sees y - offset. The public specification
  # describes the original response, including when we fitted moment rows.
  if (gaussian) fs$resolved$offset <- obs$offset %||% numeric(n)
  fs$gamma_effective <- fit$gamma_effective
  fs$capability[c("alo", "split", "polyhedral")] <- FALSE
  fs$objective_contract["normalization"] <- "mean"
  fit$fit_spec <- fs
  .terms_warning(fit)
  fit
}

# Cox models: x, already validated, on the rows used.
.cox_terms <- function(x, inp, terms, other, penalty, lambda, nlambda, ratio, gamma, standardize, tol, dfmax, pmax,
                       fdev, devmax, max_irls, call) {
  penalty <- .terms_penalty(penalty)
  mcp <- penalty == "groupfusedmcp"
  other <- .terms_other(other)
  total <- sum(inp$weights)
  op <- .terms_setup(terms, other, x, inp$weights * inp$n / total, standardize, mcp)
  fit <- withCallingHandlers(.cox_structured(op$X, inp, penalty, if (!is.null(lambda)) total * lambda, nlambda, ratio, gamma,
    op$inner$D / op$k, NULL, op$id, .terms_weights(op), tol, dfmax, pmax, fdev, devmax, max_irls, NULL, call), warning = function(e)
      if (grepl("did not pass the certificate", conditionMessage(e), fixed = TRUE)) invokeRestart("muffleWarning"))
  if (!is.null(op$mapping)) {
    fit <- .free_outer(fit, op$mapping, op$mapping$original, NULL, op$inner$D,
      op$k, op$center, inp$weights, inp$offset, gamma, inp = inp)
    op$k <- 1
    op$center <- numeric(ncol(x))
  }
  fit <- .terms_result(fit, 1 / total, op, colnames(x), cox = TRUE)
  fit$standardize <- standardize; fit$other <- other
  fit$gamma <- if (mcp) gamma
  .terms_warning(fit)
  fit
}

# Cross-validation folds repeat neither the warnings nor the message about
# columns in no term.
.terms_quiet <- function(expr)
  withCallingHandlers(suppressWarnings(expr), sparsenal_terms_message = function(m) invokeRestart("muffleMessage"))

.terms_label <- function(x)
  sprintf("%s of %d term(s): %s", if (identical(x$penalty, "groupfusedmcp")) sprintf("MCP (gamma = %s)", format(x$gamma)) else
    "lasso", length(x$terms), paste(vapply(x$terms, `[[`, "", "type"), collapse = ", "))
