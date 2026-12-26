#' Interpret coefficient differences and connected regions
#'
#' Summarize one fitted coefficient vector against a sparse analysis operator.
#' Graph incidence operators yield edge differences and connected regions;
#' general operators yield linear contrasts without imposing graph semantics.
#'
#' @param object a `sparsenal` fit, a `cv.sparsenal` fit, or a finite numeric
#'   coefficient vector. The intercept is excluded.
#' @param s one lambda value (nearest fitted value is used and reported).
#'   Required for a fit with several lambda values. For a CV fit, `NULL`
#'   selects `"lambda.1se"`; `"lambda.min"` is also supported.
#' @param D optional analysis operator, with one column per coefficient.
#'   Defaults to the operator stored in the fit. An explicitly supplied
#'   operator is labelled as supplied, not verified as the fitted penalty.
#' @param edges optional two-column edge matrix, as in [graph_diff_matrix()].
#'   If both an operator and edges are available, their rows must agree
#'   exactly, including orientation and weights. Explicit edges preserve the
#'   endpoints of zero-weight edges and self-loops, which a zero operator row
#'   alone cannot identify.
#' @param weights optional edge weights, used only with `edges`.
#' @param tol nonnegative absolute tolerance in coefficient units.
#' @param relative_tol nonnegative relative tolerance, multiplied by the
#'   largest absolute coefficient involved in each contrast.
#' @param labels optional character labels, one per coefficient. Positions,
#'   not names, determine the correspondence with operator columns.
#' @return A `sparsenal_structure` list with `vertices`, `contrasts`, and,
#'   for graph operators, `edges` and `components` data frames. `selection`
#'   records requested and resolved lambda, numerical certificate and residual;
#'   `tolerance` records the descriptive threshold. `terms` records sparse
#'   operator entries. No model is refitted.
#' @details
#' An edge is within tolerance when
#' `abs(beta[to] - beta[from]) <= tol + relative_tol * max(abs(beta[from]), abs(beta[to]))`.
#' Positive edge weights do not change this classification. Zero-weight rows
#' and self-loops do not connect vertices. Duplicate edges remain separate.
#' Component numbers are local to the selected coefficient vector, ordered by
#' their smallest vertex index; they are not persistent path identifiers.
#' A boundary joins different components. An above-tolerance edge can also
#' lie inside one component when a different path connects its endpoints.
#'
#' Connectivity is transitive, so a chain of small differences can have a large
#' total range. Each component reports its minimum, maximum, range, and whether
#' its range exceeds its own coefficient-scale tolerance. These are descriptive
#' regions, not exact equality constraints, degrees of freedom, or inference.
#' Coefficients of a GLM remain on the coefficient/link scale, not the response
#' probability or mean scale. An available numerical certificate is reported
#' separately; it does not certify this tolerance-based grouping or establish
#' a global optimum for a nonconvex fit.
#'
#' For a general operator, contrasts are divided by the largest absolute entry
#' in their row before comparison with the tolerance. Both original and
#' normalized contrasts are returned. This makes the classification invariant
#' to nonzero row rescaling. Zero rows are inactive and have no graph geometry.
#' Second differences describe changes in slope; they do not identify equal
#' coefficient regions. Mixed/general operators therefore have no components.
#'
#' Graph recognition requires exactly two nonzeros with equal and opposite
#' values in every nonzero row. A zero operator alone is treated as a general
#' operator. Computation uses sparse entries and union-find; no dense p-by-p
#' adjacency or basis matrix is constructed. Output storage is proportional to
#' the numbers of vertices, rows, and nonzero operator entries.
#' @examples
#' b <- c(north = 1, center = 1, south = 3, island = 8)
#' z <- structure_summary(b, edges = rbind(c(1, 2), c(2, 3)), tol = 1e-6)
#' z$components
#' z$edges
#' # Small steps need not make the entire connected region nearly constant:
#' structure_summary(c(0, 0.06, 0.12), D = fusion_matrix_1d(3),
#'                   tol = 0.1)$components
#' # A linear trend has zero second differences, but is not a constant region:
#' structure_summary(1:5, D = trendfilter_matrix(5, 2))$contrasts
#' @export
structure_summary <- function(object, s = NULL, D = NULL, edges = NULL,
                              weights = NULL, tol = 1e-6, relative_tol = 0,
                              labels = NULL) {
  .structure_scalar(tol, "tol")
  .structure_scalar(relative_tol, "relative_tol")
  selected <- .structure_select(object, s)
  beta <- selected$beta
  p <- length(beta)
  if (is.null(labels)) labels <- selected$labels
  if (is.null(labels)) labels <- paste0("V", seq_len(p))
  if (!is.character(labels) || length(labels) != p || anyNA(labels))
    stop("labels must be a non-missing character vector with one label per coefficient", call. = FALSE)
  source <- if (!is.null(D)) "supplied operator" else "stored fit operator"
  if (is.null(D)) D <- selected$D
  if (is.null(edges) && !is.null(weights))
    stop("weights requires edges", call. = FALSE)
  edge_matrix <- edge_weights <- NULL
  if (!is.null(edges)) {
    edge_D <- graph_diff_matrix(edges, p, weights)
    edge_matrix <- as.matrix(edges)
    edge_weights <- if (is.null(weights)) rep(1, nrow(edge_matrix)) else
      rep_len(weights, nrow(edge_matrix))
    if (is.null(D)) {
      D <- edge_D
      source <- "supplied edges"
    } else {
      D <- .structure_operator(D, p)
      if (!identical(dim(D), dim(edge_D)) || Matrix::nnzero(D - edge_D) != 0)
        stop("edges and weights must reproduce D exactly, including row order and orientation", call. = FALSE)
    }
  }
  if (is.null(D)) stop("Supply D or edges; this object has no stored analysis operator", call. = FALSE)
  D <- .structure_operator(D, p)
  m <- nrow(D)
  nz <- as.data.frame(Matrix::summary(D))
  nz <- nz[order(nz$i, nz$j), , drop = FALSE]
  rownames(nz) <- NULL
  count <- tabulate(nz$i, nbins = m)
  scale <- local <- numeric(m)
  if (nrow(nz)) {
    rs <- tapply(abs(nz$x), nz$i, max)
    bs <- tapply(abs(beta[nz$j]), nz$i, max)
    scale[as.integer(names(rs))] <- rs
    local[as.integer(names(bs))] <- bs
  }
  normalized_D <- D
  if (length(D@x)) normalized_D@x <- D@x / scale[D@i + 1L]
  value <- as.numeric(D %*% beta)
  normalized <- as.numeric(normalized_D %*% beta)
  threshold <- tol + relative_tol * local
  if (any(!is.finite(c(value, normalized, threshold))))
    stop("Contrast or tolerance overflow; rescale the coefficients or operator", call. = FALSE)
  row_labels <- rownames(D)
  if (is.null(row_labels)) row_labels <- paste0("D", seq_len(m))
  contrasts <- data.frame(row = seq_len(m), label = row_labels,
    contrast = value, row_scale = scale, normalized_contrast = normalized,
    threshold = threshold, active = abs(normalized) > threshold, nonzeros = count,
    stringsAsFactors = FALSE)

  nonzero <- which(count > 0L)
  graph <- length(nonzero) > 0L && all(count[nonzero] == 2L)
  starts <- cumsum(count) - count + 1L
  if (graph) graph <- all(nz$x[starts[nonzero]] == -nz$x[starts[nonzero] + 1L])
  graph <- graph || !is.null(edge_matrix)
  edge_table <- components <- NULL
  membership <- rep(NA_integer_, p)
  if (graph) {
    from <- to <- rep(NA_integer_, m)
    if (!is.null(edge_matrix)) {
      from <- as.integer(edge_matrix[, 1])
      to <- as.integer(edge_matrix[, 2])
    } else if (length(nonzero)) {
      a <- starts[nonzero]
      negative_first <- nz$x[a] < 0
      from[nonzero] <- ifelse(negative_first, nz$j[a], nz$j[a + 1L])
      to[nonzero] <- ifelse(negative_first, nz$j[a + 1L], nz$j[a])
    }
    known <- !is.na(from)
    difference <- rep(NA_real_, m)
    difference[known] <- beta[to[known]] - beta[from[known]]
    edge_threshold <- rep(NA_real_, m)
    edge_threshold[known] <- tol + relative_tol *
      pmax(abs(beta[from[known]]), abs(beta[to[known]]))
    if (any(!is.finite(c(difference[known], edge_threshold[known]))))
      stop("Edge difference or tolerance overflow; rescale the coefficients", call. = FALSE)
    eligible <- known & scale > 0 & from != to
    within <- known & abs(difference) <= edge_threshold
    connect <- eligible & within
    membership <- .structure_union(p, from[connect], to[connect])
    groups <- split(seq_len(p), membership)
    lows <- vapply(groups, function(v) min(beta[v]), numeric(1))
    highs <- vapply(groups, function(v) max(beta[v]), numeric(1))
    ranges <- highs - lows
    region_tol <- tol + relative_tol * pmax(abs(lows), abs(highs))
    if (any(!is.finite(c(ranges, region_tol))))
      stop("Component range or tolerance overflow; rescale the coefficients", call. = FALSE)
    components <- data.frame(component = seq_along(groups),
      first_vertex = vapply(groups, min, integer(1)), size = lengths(groups),
      mean = vapply(groups, function(v) mean(beta[v]), numeric(1)),
      min = lows, max = highs, range = ranges, threshold = region_tol,
      range_exceeds_tolerance = ranges > region_tol, row.names = NULL)
    status <- rep("unidentified zero row", m)
    status[known] <- "zero weight or self-loop"
    above <- eligible & !within
    boundary <- rep(FALSE, m)
    boundary[eligible] <- membership[from[eligible]] != membership[to[eligible]]
    status[above] <- "internal contrast above tolerance"
    status[boundary] <- "boundary"
    status[connect] <- "within tolerance"
    components$internal_above_tolerance <- tabulate(membership[from[above & !boundary]],
                                                    nbins = nrow(components))
    edge_table <- data.frame(row = seq_len(m), from = from, to = to,
      weight = if (is.null(edge_weights)) scale else edge_weights,
      difference = difference, weighted_difference = value,
      threshold = edge_threshold, eligible = eligible,
      within_tolerance = within, connects = connect,
      above_tolerance = above, boundary = boundary, status = status,
      stringsAsFactors = FALSE)
  }
  structure(list(schema_version = 1L, kind = if (graph) "graph" else "contrasts",
    selection = selected$selection, structure_source = source,
    tolerance = list(absolute = tol, relative = relative_tol),
    vertices = data.frame(vertex = seq_len(p), label = labels, coefficient = beta,
                          component = membership, stringsAsFactors = FALSE),
    contrasts = contrasts, edges = edge_table, components = components,
    terms = data.frame(row = nz$i, vertex = nz$j, weight = nz$x)),
    class = "sparsenal_structure")
}

.structure_scalar <- function(x, name) {
  if (!is.numeric(x) || is.complex(x) || length(x) != 1L ||
      !is.null(dim(x)) || !is.finite(x) || x < 0)
    stop(paste0(name, " must be one finite nonnegative number"), call. = FALSE)
}

.structure_select <- function(object, s) {
  requested <- s
  if (inherits(object, "cv.sparsenal")) {
    if (is.null(s)) s <- "lambda.1se"
    if (is.character(s)) {
      if (length(s) != 1L || is.na(s)) stop("Choose one CV selection", call. = FALSE)
      s <- match.arg(s, c("lambda.1se", "lambda.min"))
      requested <- s
      s <- object[[s]]
      if (is.null(s)) stop("The CV object has no selected lambda", call. = FALSE)
    }
    object <- object$sparsenal.fit
  }
  if (inherits(object, "sparsenal")) {
    lambda <- object$lambda
    if (!is.numeric(lambda) || is.complex(lambda) || !length(lambda) ||
        any(!is.finite(lambda)) || any(lambda <= 0) ||
        length(dim(object$beta)) != 2L || ncol(object$beta) != length(lambda))
      stop("The fit must contain finite positive lambdas and a matching coefficient matrix", call. = FALSE)
    if (is.null(s)) {
      if (length(lambda) != 1L)
        stop("Choose one s for a multi-lambda fit; use lapply over lambdas to explore a path", call. = FALSE)
      s <- lambda[1L]
    }
    .structure_scalar(s, "s")
    if (s <= 0) stop("s must be positive", call. = FALSE)
    j <- which.min(abs(lambda - s))
    beta <- as.numeric(object$beta[, j])
    labs <- rownames(object$beta)
    pick <- function(x, missing) if (length(x) >= j) x[j] else missing
    selection <- list(requested = if (is.null(requested)) s else requested,
      lambda = lambda[j], index = j, family = object$family,
      penalty = object$penalty, certified = pick(object$certified, NA),
      residual = pick(object$kkt, NA_real_), residual_type = object$residual_type)
    D <- object$D
    if (is.null(D)) D <- object$fit_spec$D
  } else {
    if (!is.numeric(object) || is.complex(object) || !is.null(dim(object)))
      stop("object must be a sparsenal fit, CV fit, or numeric coefficient vector", call. = FALSE)
    if (!is.null(s)) stop("s applies only to fitted paths", call. = FALSE)
    beta <- as.numeric(object)
    labs <- names(object)
    D <- NULL
    selection <- list(requested = NULL, lambda = NA_real_, index = NA_integer_,
      family = NULL, penalty = NULL, certified = NA, residual = NA_real_, residual_type = NULL)
  }
  if (!length(beta) || any(!is.finite(beta)))
    stop("Coefficients must be nonempty and finite", call. = FALSE)
  list(beta = beta, labels = labs, D = D, selection = selection)
}

.structure_operator <- function(D, p) {
  if (length(dim(D)) != 2L || ncol(D) != p || nrow(D) < 1L)
    stop("D must have at least one row and one column per coefficient", call. = FALSE)
  if (is.complex(D) || (!inherits(D, "Matrix") && !is.numeric(D)))
    stop("D must be a real numeric matrix", call. = FALSE)
  out <- Matrix::Matrix(D, sparse = TRUE)
  if (!methods::is(out, "generalMatrix")) out <- methods::as(out, "generalMatrix")
  out <- methods::as(methods::as(out * 1.0, "CsparseMatrix"), "dgCMatrix")
  if (any(!is.finite(out@x))) stop("D must contain only finite values", call. = FALSE)
  Matrix::drop0(out)
}

.structure_union <- function(p, from, to) {
  parent <- seq_len(p)
  size <- rep.int(1L, p)
  for (j in seq_along(from)) {
    a <- from[j]; b <- to[j]
    while (parent[a] != a) { parent[a] <- parent[parent[a]]; a <- parent[a] }
    while (parent[b] != b) { parent[b] <- parent[parent[b]]; b <- parent[b] }
    if (a == b) next
    if (size[a] < size[b]) { tmp <- a; a <- b; b <- tmp }
    parent[b] <- a
    size[a] <- size[a] + size[b]
  }
  for (j in seq_len(p)) {
    a <- j
    while (parent[a] != a) { parent[a] <- parent[parent[a]]; a <- parent[a] }
    parent[j] <- a
  }
  match(parent, unique(parent))
}

#' @rdname structure_summary
#' @param x a structural summary for printing.
#' @param ... unused.
#' @method print sparsenal_structure
#' @export
print.sparsenal_structure <- function(x, ...) {
  cat("Coefficient structure:", nrow(x$vertices), "vertices,", nrow(x$contrasts), "contrasts\n")
  if (!is.na(x$selection$lambda)) cat("  resolved lambda:", format(x$selection$lambda), "\n")
  cat("  tolerance:", x$tolerance$absolute, "+", x$tolerance$relative, "* local coefficient scale\n")
  if (x$kind == "graph") {
    cat(" ", nrow(x$components), "connected regions;", sum(x$edges$boundary), "boundary edges\n")
    cat(" ", sum(x$components$range_exceeds_tolerance), "regions have total range above tolerance\n")
  } else cat(" ", sum(x$contrasts$active), "contrasts above tolerance; no graph regions inferred\n")
  cat("  Descriptive coefficient structure; no degrees-of-freedom or inferential claim.\n")
  invisible(x)
}
