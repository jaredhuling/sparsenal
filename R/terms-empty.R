# A training fold can omit a run of levels. The affected columns of x
# are zero on its positive-weight rows. For a chain of indicators there
# is also an implicit column for the reference level.
.terms_empty_runs <- function(op, x, w) {
  at <- which(op$size == 0)
  empty <- logical(length(op$from))
  positive <- if (is.null(w)) TRUE else w > 0
  empty[at] <- vapply(op$from[at], function(j) all(x[positive, j] == 0), TRUE)
  degree <- diff(op$D@p)
  scale <- abs(op$D@x[match(match(seq_along(op$w), op$id), op$D@i + 1L)])
  same <- function(v) all(abs(v - v[1L]) <= 32 * .Machine$double.eps * v[1L])
  runs <- list()
  has_empty <- any(empty)
  for (t in seq_along(op$terms)) {
    term <- op$terms[[t]]
    if (term$type != "fuse" || term$order != 1L ||
        !identical(term$direction %||% "none", "none")) next
    ref <- !isFALSE(term$reference)
    if (!has_empty && (!ref || identical(term$neighbors, "adjacent"))) next
    # For one reference and k - 1 columns a chain has k - 1 edges.
    # Skip dense graphs before constructing their difference matrices.
    if (!has_empty && length(op$blocks[[t]]) != length(term$columns)) next
    b <- .term_blocks(term, colnames(x), ncol(x), op$scale)
    cols <- matrix(match(b$all, op$from), nrow(b$all))
    if (ref) cols <- cbind(0L, cols)
    k <- ncol(cols)
    if (k < 3L || nrow(b$M) != k - 1L) next
    if (!any(empty[cols]) && (!ref || sum(b$edges == 1L) < 2L)) next
    E <- b$edges
    pos <- if (identical(term$neighbors, "adjacent")) seq_len(k) else
      .terms_places(graph_diff_matrix(E, k))
    if (is.null(pos)) next
    if (!is.null(term$level_order) &&
        term$level_order[which.max(pos)] < term$level_order[which.min(pos)]) pos <- k + 1L - pos
    # When the omitted indicator is zero, all other indicators can be
    # shifted together only if no other penalty acts on them.
    ref_empty <- FALSE
    if (ref && pos[1L] > 1L && pos[1L] < k &&
        all(degree[cols] == tabulate(as.integer(E), k)[-1L]) && !anyNA(op$blocks[[t]])) {
      X <- x[positive, b$cols, drop = FALSE]
      ref_empty <- all(X == 0 | X == 1) && all(rowSums(X) == 1)
    }
    cols <- cols[, order(pos), drop = FALSE]
    edges <- order(pmin(pos[E[, 1L]], pos[E[, 2L]]))
    for (h in if (b$joint) list(seq_len(nrow(cols))) else as.list(seq_len(nrow(cols)))) {
      z <- cols[h, , drop = FALSE]
      zero <- colSums(matrix(c(ref_empty, empty)[1L + z], length(h))) == length(h)
      ends <- which(!zero)
      order_g <- edges + if (b$joint) 0L else (h - 1L) * (k - 1L)
      blocks <- op$blocks[[t]][order_g]
      for (i in which(diff(ends) > 1L)) {
        lo <- ends[i]; hi <- ends[i + 1L]
        mid <- z[, (lo + 1L):(hi - 1L), drop = FALSE]
        # Each empty column must occur only in its two incident edges.
        # For MCP both the scale in D and the block weight must agree.
        g <- blocks[lo:(hi - 1L)]
        if (anyNA(g) || any(degree[mid] != 2L)) next
        # For a zero indicator the two nested indicator sums agree on
        # the training rows. A different reference can give slightly
        # different rounded norms. Never merge unequal user weights.
        if (!is.null(term$weights) &&
            any(term$weights[order_g[lo:(hi - 1L)]] != term$weights[order_g[lo]])) next
        if (!same(op$w[g]) || !same(scale[g])) next
        runs[[length(runs) + 1L]] <- list(term = t, cols = z[, lo:hi, drop = FALSE],
          groups = g, scale = scale[g[1L]], shift = if (any(mid == 0L)) as.integer(cols[cols != 0L]))
      }
    }
  }
  if (length(runs)) runs
}

# All edges across an empty run compare the same cumulative predictors
# on the training rows. Use the same rounded value of their default
# noise level. With user weights, the check above requires exact ties.
.terms_tie_noise <- function(op) {
  g <- unlist(lapply(op$empty, `[[`, "groups"), use.names = FALSE)
  first <- unlist(lapply(op$empty, function(r) rep(r$groups[1L], length(r$groups))))
  op$w[g] <- op$w[first]
  if (op$mcp) {
    scale <- numeric(length(op$w))
    scale[g] <- unlist(lapply(op$empty, function(r) rep(r$scale, length(r$groups))))
    a <- scale[op$id[op$D@i + 1L]]
    on <- a > 0
    op$D@x[on] <- sign(op$D@x[on]) * a[on]
  }
  op
}

# For fixed endpoints a, b the penalty is bounded below by the cost of
# one jump of size ||b-a||, by the triangle inequality and subadditivity
# of a nondecreasing concave function through zero. Fit this difference
# directly. The other rows pin independent empty columns to zero. Keeping
# the dimensions preserves the normalization of gamma.
.terms_contract <- function(op) {
  M <- methods::as(op$D, "TsparseMatrix")
  rows <- split(seq_along(op$id), op$id)
  i <- j <- x <- NULL
  for (r in op$empty) {
    z <- r$cols
    a <- z[, 1L]; b <- z[, ncol(z)]
    mid <- as.integer(z[, -c(1L, ncol(z)), drop = FALSE])
    # If the reference is inside the run, a is the free common shift.
    mid[mid == 0L] <- a[1L]
    h <- as.integer(unlist(rows[as.character(r$groups)], use.names = FALSE))
    last <- h[length(mid) + seq_len(nrow(z))]
    i <- c(i, h, last)
    j <- c(j, mid, a, b)
    x <- c(x, rep(r$scale, length(h)), rep(-r$scale, nrow(z)))
  }
  keep <- !(M@i + 1L) %in% i
  use <- j != 0L
  Matrix::sparseMatrix(i = c(M@i[keep] + 1L, i[use]), j = c(M@j[keep] + 1L, j[use]),
    x = c(M@x[keep], x[use]), dims = dim(op$D))
}

# Equal increments attain the bound for the lasso. For MCP, put the
# single jump on the last edge. A subgradient of the endpoint difference
# is also feasible on each restored edge, with the appropriate sign.
# Its contributions cancel at every intervening level.
.terms_extend <- function(beta, op) {
  runs <- op$empty
  shift <- numeric(ncol(beta))
  for (i in seq_along(runs)) {
    r <- runs[[i]]
    z <- r$cols
    last <- ncol(z)
    value <- function(j) if (z[1L, j] == 0L) matrix(0, nrow(z), ncol(beta)) else
      beta[z[, j], , drop = FALSE]
    a <- value(1L); b <- value(last)
    use <- which(colSums(a != b) > 0L)
    for (j in 2:(last - 1L)) {
      u <- if (op$mcp) 0 else (j - 1) / (last - 1)
      v <- a
      if (u > 0 && length(use)) v[, use] <- (1 - u) * a[, use] + u * b[, use]
      if (z[1L, j] == 0L) delta <- v[1L, ] else beta[z[, j], ] <- v
    }
    if (length(r$shift)) {
      beta[r$shift, ] <- sweep(beta[r$shift, , drop = FALSE], 2L, delta, "-")
      shift <- shift + delta
    }
    runs[[i]] <- list(term = r$term, columns = matrix(c(0L, op$from)[1L + z], nrow(z)),
      rule = if (op$mcp) "previous" else "linear", applied = use)
  }
  list(beta = beta, shift = shift, runs = runs)
}

.terms_empty_count <- function(fit)
  tabulate(as.integer(unlist(lapply(fit$empty_levels, `[[`, "applied"))), length(fit$lambda))
