# Return the column indexed by each row of D, or NULL if any row has
# zero or multiple nonzeros. Direct overlap permits repeated columns
# and arbitrary nonzero multipliers. The robust dual shortcuts require
# distinct columns with multiplier +1.
.selection_columns <- function(D, distinct_unit = FALSE) {
  m <- nrow(D)
  if (distinct_unit && m > ncol(D)) return(NULL)
  D <- .as_dgC_matrix(D, allow_empty_rows = TRUE)
  if (length(D@x) < m) return(NULL)
  if (any(D@x == 0)) D <- Matrix::drop0(D)
  if (length(D@x) != m || anyDuplicated(D@i)) return(NULL)
  counts <- diff(D@p)
  if (distinct_unit && (any(counts > 1L) || any(D@x != 1))) return(NULL)
  cols <- integer(m)
  cols[D@i + 1L] <- rep.int(seq_len(ncol(D)), counts)
  cols
}

# The entries of the rows of such a D, in row order.
.selection_entries <- function(D) {
  D <- Matrix::drop0(.as_dgC_matrix(D, allow_empty_rows = TRUE))
  entry <- numeric(nrow(D))
  entry[D@i + 1L] <- D@x
  entry
}

# For N with disjoint indicator columns, the projection onto the span
# of diag(scale) N only requires one sum and one division per component.
# Rows outside every component (e.g., constrained coefficients) stay zero.
# NULL keeps the existing QR calculation for any other basis.
.component_projection <- function(N, scale) {
  if (!inherits(N, "dgCMatrix") || !ncol(N) || any(N@x != 1) ||
      anyDuplicated(N@i) || any(diff(N@p) == 0L)) return(NULL)
  idx <- N@i + 1L
  group <- rep.int(seq_len(ncol(N)), diff(N@p))
  s <- scale[idx]
  denom <- as.numeric(rowsum(s^2, group, reorder = FALSE))
  if (any(!is.finite(denom)) || any(denom <= 0)) return(NULL)
  function(v) {
    a <- as.numeric(rowsum(s * v[idx], group, reorder = FALSE)) / denom
    out <- numeric(length(v))
    out[idx] <- s * a[group]
    out
  }
}

# A laminar family consists of sets that are disjoint or nested. Visit
# larger sets first. All members of a new set must have the same smallest
# container among the sets visited so far. Equal sets form a chain.
.selection_forest <- function(cols, gid, p, ng) {
  rows <- split(seq_along(cols), factor(gid, levels = seq_len(ng)))
  sizes <- lengths(rows)
  if (any(sizes == 0L)) return(NULL)
  order_up <- order(sizes)
  parent <- integer(ng)
  owner <- integer(p)
  for (i in rev(order_up)) {
    j <- cols[rows[[i]]]
    if (anyDuplicated(j) || any(owner[j] != owner[j[1L]])) return(NULL)
    parent[i] <- owner[j[1L]]
    owner[j] <- i
  }
  list(rows = rows, up = order_up, parent = parent, owner = owner)
}

# Solve D'z = g with ||z_i|| <= lambda w_i for nested unit selections.
# Within each subtree, the children leave residuals on disjoint supports.
# The parent's ball can remove at most lambda w_i of the combined norm,
# attained by projecting along the residual. Thus the minimum residual
# norm is max(0, sqrt(own sum of squares + sum of squared child residuals)
# - lambda w_i). A zero residual at every root characterizes feasibility.
# Only the final dual construction needs to visit every membership again.
.nested_selection_head <- function(g, D, gid, w, lower) {
  if (any(abs(D@x) != 1) || any(w <= 0)) return(NULL)
  cols <- .selection_columns(D)
  if (is.null(cols)) return(NULL)
  tree <- .selection_forest(cols, gid, length(g), length(w))
  if (is.null(tree)) return(NULL)
  # Scale before squaring. The gauge is homogeneous in g.
  scale <- max(abs(g))
  if (!is.finite(scale) || scale == 0) return(NULL)
  g <- g / scale
  own <- numeric(length(w))
  used <- tree$owner != 0L
  ss <- rowsum(g[used]^2, tree$owner[used], reorder = FALSE)
  own[as.integer(rownames(ss))] <- ss[, 1L]
  parent <- tree$parent
  feasible <- function(lam) {
    acc <- own
    for (i in tree$up) {
      left <- sqrt(acc[i]) - lam * w[i]
      if (left <= 0) next
      j <- parent[i]
      if (j == 0L) return(FALSE)
      acc[j] <- acc[j] + left^2
    }
    TRUE
  }
  lo <- lower / scale
  hi <- sqrt(sum(own)) / min(w[parent == 0L])
  if (!is.finite(hi) || hi < lo || hi <= 0) return(NULL)
  for (it in seq_len(80L)) {
    if (hi - lo <= 1e-12 * hi) break
    mid <- lo + (hi - lo) / 2
    if (feasible(mid)) hi <- mid else lo <- mid
  }
  if (hi - lo > 1e-10 * hi) return(NULL)

  # Reconstruct a witness in the original row order. Check both the
  # individual ball radii and the original equality before accepting.
  z <- numeric(nrow(D))
  r <- g
  for (i in tree$up) {
    ix <- tree$rows[[i]]
    j <- cols[ix]
    size <- sqrt(sum(r[j]^2))
    if (size == 0) next
    z[ix] <- r[j] * min(1, hi * w[i] / size)
    r[j] <- r[j] - z[ix]
  }
  z[D@i + 1L] <- z[D@i + 1L] * D@x
  err <- max(abs(g - as.numeric(Matrix::crossprod(D, z))))
  ub <- max(sqrt(as.numeric(rowsum(z^2, gid))) / w)
  if (!is.finite(ub) || ub > hi * (1 + 1e-10) ||
      !is.finite(err) || err > 1e-10 * max(abs(g))) return(NULL)
  value <- max(hi, ub) * scale
  if (is.finite(value)) value else NULL
}

# Every reweighting supplies a lower bound and a candidate decomposition.
# Check the latter in the original signed coordinates before using it.
.crossing_selection_head <- function(g, D, gid, w) {
  if (any(abs(D@x) != 1)) return(NULL)
  cols <- .selection_columns(D)
  if (is.null(cols)) return(NULL)
  a <- .selection_gauge_cpp(g, cols, gid, w)
  if (!length(a) || !is.finite(a$lower) || a$lower <= 0 ||
      !is.finite(a$upper) || !all(is.finite(a$z))) return(NULL)
  z <- a$z
  z[D@i + 1L] <- z[D@i + 1L] * D@x
  scale <- max(abs(g))
  err <- max(abs(g - as.numeric(Matrix::crossprod(D, z))))
  if (!is.finite(err) || err > 1e-10 * scale) return(NULL)
  norms <- sqrt(rowsum((z / scale)^2, gid)[, 1L])
  upper <- max(a$upper, scale * max(norms / w))
  if (!is.finite(upper) || upper < a$lower * (1 - 1e-12) ||
      upper > a$lower * (1 + 1.01e-8)) return(NULL)
  upper
}

# Singleton blocks on differences give one flow capacity per edge.
# Keep the signs and row ordering to check the returned flow against D.
.groupfused_graph_head <- function(g, D, gid, w) {
  m <- nrow(D)
  if (!m || length(w) != m || anyDuplicated(gid)) return(NULL)
  D <- Matrix::drop0(D)
  if (length(D@x) != 2 * m) return(NULL)
  ord <- order(D@i, method = "radix")
  a <- ord[seq.int(1L, 2 * m, 2L)]
  b <- ord[seq.int(2L, 2 * m, 2L)]
  if (any(D@i[a] != seq_len(m) - 1L) || any(D@i[b] != D@i[a]) ||
      any(D@x[a] != -D@x[b])) return(NULL)
  col <- rep.int(seq_len(ncol(D)) - 1L, diff(D@p))
  from <- col[a]
  to <- col[b]
  rw <- w[gid]
  cap <- D@x[a] * rw
  scale <- max(abs(g))
  unit <- max(abs(cap))
  if (!is.finite(scale) || scale <= 0 || !is.finite(unit) ||
      unit <= 0 || any(abs(cap) < 1e-10 * unit)) return(NULL)
  cap <- cap / unit
  h <- g / scale
  lower <- graph_head_lambda_max_cpp(from, to, abs(cap), h)
  if (!is.finite(lower) || lower <= 0) return(NULL)
  flow <- graph_flow_duals_cpp(from, to, cap, h, lower * (1 + 1e-10))
  if (!flow$feasible) return(NULL)
  z <- rw * (flow$z / unit)
  if (any(!is.finite(z))) return(NULL)
  error <- abs(h - as.numeric(Matrix::crossprod(D, z)))
  local <- as.numeric(Matrix::crossprod(abs(D), abs(z)))
  upper <- max(lower / unit, abs(z) / rw)
  if (any(!is.finite(error + local)) ||
      any(error > 1e-10 * pmax(abs(h), local) + 1e-13) ||
      !is.finite(upper * scale) || upper * scale <= 0 || upper * unit > lower * (1 + 1e-8)) return(NULL)
  upper * scale
}
