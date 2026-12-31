# Gaussian fits with several terms. Keep a level index per observation
# for an indicator block, and also the predictor for a varying slope.
.formula_index <- function(values, titles, built, variables, n, columns, slopes) {
  p <- length(titles)
  # Avoid a dense factorization for wide designs. Require enough indicator
  # columns to cover the cost of factoring the joint Gram matrix.
  if (n < 4 * p || p > 2000L) return(NULL)
  blocks <- list()
  nslopes <- 0L
  for (b in built) {
    term <- b$term
    if (!identical(term$direction, "none") && !is.null(term$direction)) return(NULL)
    # Latent groups can duplicate columns. The expanded width can exceed
    # the reduced row count and change the default lambda range.
    if (term$type == "group" && identical(term$overlap, "latent") &&
        anyDuplicated(unlist(term$columns, use.names = FALSE))) return(NULL)
    i <- b$info
    if (slopes && !is.null(i$by)) {
      # One block per predictor. fuse() lists the columns by level,
      # group() by predictor. Each row has one possible nonzero per block.
      v <- variables[[i$by]]
      g <- match(v$levels, i$levels)[v$code]
      if (anyNA(g) || any(tabulate(g, length(i$levels)) == 0L)) return(NULL)
      J <- do.call(rbind, i$columns)
      if (term$type == "group") J <- t(J)
      # The number of tables of weighted products grows quadratically.
      nslopes <- nslopes + ncol(J)
      if (nslopes > 16L) return(NULL)
      for (k in seq_len(ncol(J))) {
        j <- as.integer(J[, k])
        # A name collision can reuse a column from another term.
        if (!all(vapply(j, function(at) {
          z <- columns[[at]]
          length(z) == 2L && identical(z[[2L]]$variable, i$by) &&
            identical(z[[1L]], columns[[j[1L]]][[1L]])
        }, NA))) return(NULL)
        f <- columns[[j[1L]]][[1L]]
        value <- .formula_factor(variables[[f$variable]], f)
        if (any(!is.finite(value))) return(NULL)
        blocks[[length(blocks) + 1L]] <- list(cols = j, level = g, value = value)
      }
      next
    }
    if (term$type != "fuse") next
    if (is.null(i$variable) || is.null(i$reference)) return(NULL)
    v <- variables[[i$variable]]
    lev <- c(i$reference, setdiff(i$levels, i$reference))
    g <- match(v$levels, lev)[v$code]
    if (anyNA(g) || any(tabulate(g, length(lev)) == 0L)) return(NULL)
    blocks[[length(blocks) + 1L]] <- list(cols = as.integer(i$columns), level = g)
  }
  cols <- unlist(lapply(blocks, "[[", "cols"), use.names = FALSE)
  if (length(cols) < 20L || length(cols) < p / 2 || anyDuplicated(cols) ||
      (length(blocks) == 1L && length(cols) == p && !slopes)) return(NULL)
  plain <- setdiff(seq_len(p), cols)
  U <- matrix(unlist(values[plain], use.names = FALSE) %||% numeric(), n, length(plain))
  if (any(!is.finite(U))) return(NULL)
  structure(list(blocks = blocks, plain = plain, U = U, titles = titles, n = n),
            class = "sparsenal_indexed_formula")
}

.terms_expand <- function(x) {
  X <- matrix(0, x$n, length(x$titles), dimnames = list(NULL, x$titles))
  X[, x$plain] <- x$U
  for (b in x$blocks) {
    if (is.null(b$value)) {
      i <- which(b$level > 1L)
      X[cbind(i, b$cols[b$level[i] - 1L])] <- 1
    } else X[cbind(seq_len(x$n), b$cols[b$level])] <- b$value
  }
  X
}

# The last column of the joint Gram matrix is the centered response.
# Its diagonal entry retains the within level variation, including the
# part of the residual sum of squares that is constant along the path.
.terms_moments <- function(x, response, w) {
  n <- x$n; p <- length(x$titles)
  wt <- w %||% rep(1, n)
  total <- sum(wt)
  if (!is.finite(total) || total <= 0 || any(!is.finite(response))) return(NULL)
  z <- cbind(x$U, response)
  small <- c(x$plain, p + 1L)
  s <- standardize_inputs(z, numeric(n), FALSE, w)
  V <- unname(s$Xs)
  center <- numeric(p + 1L)
  center[small] <- s$center
  G <- matrix(0, p + 1L, p + 1L)
  G[small, small] <- .robust_weighted_gram_cpp(V, seq_len(n), wt)
  blocks <- x$blocks
  V <- wt * V
  for (i in seq_along(blocks)) {
    b <- blocks[[i]]; j <- b$cols
    W <- as.numeric(rowsum(wt, b$level))
    if (length(W) != length(j) + is.null(b$value) || any(W < total * 1e-10)) return(NULL)
    # Indicators omit the reference level. Slopes retain all levels
    # and contribute the predictor value rather than one on their support.
    keep <- if (is.null(b$value)) -1L else seq_along(j)
    B <- if (is.null(b$value)) W else as.numeric(rowsum(wt * b$value, b$level))
    Q <- if (is.null(b$value)) W else as.numeric(rowsum(wt * b$value^2, b$level))
    if (any(!is.finite(B)) || any(!is.finite(Q))) return(NULL)
    mu <- B[keep] / total
    center[j] <- mu
    G[j, j] <- diag(Q[keep], length(j)) - tcrossprod(B[keep], mu)
    sums <- rowsum(if (is.null(b$value)) V else b$value * V, b$level)
    G[j, small] <- sums[keep, , drop = FALSE] - tcrossprod(mu, colSums(V))
    G[small, j] <- t(G[j, small, drop = FALSE])
    # Two slopes indexed by the same factor have a diagonal raw cross product.
    # For different strata we need the weighted products in each cell.
    for (h in seq_len(i - 1L)) {
      a <- blocks[[h]]; k <- a$cols
      keep_a <- if (is.null(a$value)) -1L else seq_along(k)
      products <- wt
      if (!is.null(a$value)) products <- products * a$value
      if (!is.null(b$value)) products <- products * b$value
      if (identical(a$level, b$level)) {
        cells <- diag(as.numeric(rowsum(products, b$level)), length(W))
      } else {
        cells <- Matrix::sparseMatrix(i = b$level, j = a$level, x = products,
                                      dims = c(length(W), length(k) + is.null(a$value)))
      }
      G[j, k] <- as.matrix(cells[keep, keep_a, drop = FALSE]) - tcrossprod(B[keep], center[k])
      G[k, j] <- t(G[j, k, drop = FALSE])
    }
  }
  # Scale before testing for dependence. With nearly dependent columns
  # or a nearly exact fit, use the original data instead of a Gram factor.
  size <- sqrt(diag(G))
  if (any(!is.finite(size)) || any(size <= 0)) return(NULL)
  # A large offset relative to the centered response can magnify rounding
  # differences between the two ways of computing the weighted mean.
  if (abs(center[p + 1L]) * sqrt(total) > 1e6 * size[p + 1L]) return(NULL)
  R <- .robust_chol_upper_cpp(G / tcrossprod(size))
  if (is.null(R) || min(diag(R)) < 1e-4 || rcond(R, triangular = TRUE) < 1e-5) return(NULL)
  R <- .sweep_cols(R, size, "*")
  # Reflect a zero row into the direction of the intercept so the reduced
  # response has mean zero. This preserves the null deviance for path stops.
  R <- rbind(R, 0)
  u <- rep(1 / sqrt(nrow(R)), nrow(R))
  u[nrow(R)] <- u[nrow(R)] - 1
  R <- R - tcrossprod(u, as.numeric(crossprod(u, R)) / (1 - 1 / sqrt(nrow(R))))
  at <- seq_len(p)
  X <- R[, at, drop = FALSE]
  colnames(X) <- x$titles
  list(X = X, y = R[, p + 1L], center = center[at], scale = size[at] / sqrt(total), n = n)
}
