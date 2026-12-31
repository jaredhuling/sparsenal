# Convex block-norm penalties for the sparse Huber augmentation.

.robust_penalty_spec <- function(x, penalty, D, groups, d.groups, group.weights) {
  grouped <- penalty %in% c("group", "groupfused")
  if (!grouped) {
    if (!is.null(groups) || !is.null(d.groups) || !is.null(group.weights))
      stop("groups, d.groups, and group.weights require a grouped penalty", call. = FALSE)
    return(list(D = .robust_validate_D(x, penalty, D), grouped = FALSE,
      groups = NULL, d.groups = NULL, group.weights = NULL))
  }
  if (penalty == "group") {
    if (!is.null(D) || !is.null(d.groups))
      stop("penalty = 'group' uses D = I and groups; do not supply D or d.groups", call. = FALSE)
    D <- .robust_validate_D(x, "lasso", NULL)
    labels <- groups; label_name <- "groups"
  } else {
    if (!is.null(groups)) stop("groupfused uses d.groups, not groups", call. = FALSE)
    D <- .robust_validate_D(x, "genlasso", D)
    labels <- d.groups; label_name <- "d.groups"
  }
  if (is.null(labels) || !(is.numeric(labels) || is.character(labels) || is.factor(labels)) ||
      is.complex(labels) || !is.null(dim(labels)) || length(labels) != nrow(D) ||
      anyNA(labels) || any(!nzchar(as.character(labels))) ||
      (is.numeric(labels) && any(!is.finite(labels))))
    stop(label_name, " must label each ", if (penalty == "group") "predictor" else "row of D",
      " with a finite, nonmissing group label", call. = FALSE)
  f <- factor(labels); gid <- as.integer(f); ng <- nlevels(f)
  sizes <- tabulate(gid, nbins = ng)
  if (is.null(group.weights)) group.weights <- sqrt(sizes)
  if (!is.numeric(group.weights) || is.complex(group.weights) ||
      !is.null(dim(group.weights)) || length(group.weights) != ng ||
      anyNA(group.weights) || any(!is.finite(group.weights)) || any(group.weights < 0))
    stop("group.weights must have one finite nonnegative weight per group", call. = FALSE)
  if (!is.null(names(group.weights))) {
    if (anyNA(names(group.weights)) || anyDuplicated(names(group.weights)) ||
        !setequal(names(group.weights), levels(f)))
      stop("named group.weights must match the group labels", call. = FALSE)
    group.weights <- group.weights[levels(f)]
  }
  list(D = D, grouped = TRUE, id = gid, labels = levels(f), sizes = sizes,
    groups = if (penalty == "group") labels else NULL,
    d.groups = if (penalty == "groupfused") labels else NULL,
    group.weights = stats::setNames(as.numeric(group.weights), levels(f)))
}

.robust_group_norms <- function(v, id, ng) {
  # rowsum accepts interleaved row groups and allocates O(length(v) + ng).
  if (ng == length(v) && identical(id, seq_len(ng))) return(sqrt(as.numeric(v * v)))
  ans <- numeric(ng)
  totals <- rowsum(v * v, id, reorder = FALSE)
  ans[as.integer(rownames(totals))] <- sqrt(as.numeric(totals))
  ans
}

.robust_group_project <- function(v, id, radius) {
  norm <- .robust_group_norms(v, id, length(radius))
  factor <- rep(1, length(radius))
  nz <- norm > radius
  factor[nz] <- radius[nz] / norm[nz]
  v * factor[id]
}

.robust_group_native <- function(X, y, D, id, weights, lambda, tol,
                                 max_outer, max_inner, diagonal_bound = FALSE,
                                 strict_inner = FALSE, workspace = NULL, start = NULL) {
  if (!is.null(workspace)) return(.robust_workspace_solve(.robust_workspace_native(workspace),
    .as_dgC_matrix(D), as.integer(id - 1L), as.numeric(weights), tol,
    max_outer, max_inner, diagonal_bound, strict_inner,
    primal = start$primal, dual = start$dual))
  ssnal_groupfused_path_cpp(matrix(0, 1, 1), as.numeric(y), .as_dgC_matrix(D),
    as.integer(id - 1L), as.numeric(weights), lambda, sigma0 = 1, tol = tol,
    max_outer = max_outer, max_inner = max_inner, Xsparse = .as_dgC_matrix(X),
    return_dual = TRUE, diagonal_bound = diagonal_bound,
    strict_inner = strict_inner)
}

# Largest coefficient count for a dense projection operator (2000^2 doubles = 32 MB).
.robust_dense_projection_max <- 2000L
# Largest design (n * p entries) copied to dense storage for the implicit projection
# operator (2.5e7 doubles = 200 MB).
.robust_dense_projection_cells <- 2.5e7

# When every row of the (active) penalty matrix selects one coefficient with
# weight 1, each coefficient at most once (lasso and group lasso, D = [0 | I] up
# to column order with unpenalized columns such as the intercept), returns the
# selected column of each row; otherwise NULL. The dual equality X's = D'z then
# requires X_U's = 0 on the unselected columns U and fixes z = X_P's.
.robust_selection_columns <- function(D) {
  if (!nrow(D)) return(NULL)
  .selection_columns(D, distinct_unit = TRUE)
}

# Only the right hand side of the projection changes along a path with
# fixed design rows and positive penalty rows. A change in either matrix
# requires a new operator and factor. Retain one pair for this path.
.robust_projection_factor <- function(H) {
  tryCatch(suppressWarnings(chol(H, pivot = TRUE)), error = function(e) NULL)
}

.robust_projection_system <- function(X, DA) {
  path <- .robust_memo$path
  cached <- path$projection
  if (!is.null(cached) && identical(X, cached$X) && identical(DA, cached$DA))
    return(cached)
  # Use dense products for a mostly nonzero design stored in sparse form.
  XX <- if (methods::is(X, "sparseMatrix") && Matrix::nnzero(X) > 0.25 * prod(dim(X)))
    crossprod(as.matrix(X)) else as.matrix(Matrix::crossprod(X))
  H <- XX + as.matrix(Matrix::crossprod(DA))
  system <- list(X = X, DA = DA, H = H, ch = .robust_projection_factor(H),
    diagonal = as.numeric(Matrix::colSums(.robust_square(X)) + Matrix::colSums(.robust_square(DA))))
  if (!is.null(path)) path$projection <- system
  system
}

# Solves H v = rhs for a dense positive semidefinite H with rhs in range(H), the
# system .robust_cg_projection solves, by a pivoted Cholesky factor
# H[piv, piv] = R'R of numerical rank k: v[piv[1:k]] solves the leading k x k
# block and the rest of v is zero. Because rhs is in range(H), the remaining
# rows then hold as well, and solutions differ only by null(H), which leaves
# the projected point unchanged. Conjugate gradients needs many iterations
# when X'X is singular (p > n), where this costs one O(p^3) factorization; at
# 100 x 300 it was 80 percent of a Huber genmcp fit. Two refinement steps reuse
# the factor; if the residual still misses the CG target, CG runs as before.
.robust_dense_psd_solve <- function(H, rhs, diagonal, tol = 1e-12, max_iter = 1000L,
                                    ch = .robust_projection_factor(H)) {
  target <- tol * (1 + sqrt(sum(rhs^2)))
  if (!is.null(ch)) {
    piv <- attr(ch, "pivot"); k <- attr(ch, "rank")
    R <- ch[seq_len(k), seq_len(k), drop = FALSE]; lead <- piv[seq_len(k)]
    step <- function(b) {
      v <- numeric(length(b))
      v[lead] <- backsolve(R, forwardsolve(t(R), b[lead]))
      v
    }
    sol <- if (k > 0) step(rhs) else numeric(length(rhs))
    for (i in 1:2) {
      res <- rhs - as.numeric(H %*% sol)
      if (!all(is.finite(res)) || sqrt(sum(res^2)) <= target || k == 0) break
      sol <- sol + step(res)
    }
    residual <- sqrt(sum((rhs - as.numeric(H %*% sol))^2))
    if (is.finite(residual) && residual <= target)
      return(list(solution = sol, iterations = 0L, residual = residual,
        converged = TRUE, reason = "dense_pivoted_cholesky"))
  }
  .robust_cg_projection(function(v) as.numeric(H %*% v), rhs, diagonal,
    tol = tol, max_iter = max_iter)
}

.robust_group_dual_point <- function(X, D, y, weights, delta, radius, id,
                                     score, z, max_iter) {
  active <- radius[id] > 0
  # A zero-radius dual block is fixed at zero and must not enter the projection.
  DA <- D[active, , drop = FALSE]; z[!active] <- 0
  sel <- .robust_selection_columns(DA)
  if (!is.null(sel)) {
    # D selects coefficients (lasso, group lasso): s = score projected off the
    # unselected columns X_U (the intercept), and z = X_P's on the selected ones,
    # satisfy X's = D'z exactly, and the box rescaling below makes the pair a dual
    # point whose gap is a valid certificate. X_U'score is zero at the solution,
    # so s stays near score. The general projection would cost about 100 CG
    # iterations of two passes over X (65 percent of a 1000 x 5000 lasso fit).
    s <- score; U <- setdiff(seq_len(ncol(X)), sel)
    if (length(U)) {
      XU <- .robust_columns(X, U)
      b <- qr.coef(qr(XU), score); b[is.na(b)] <- 0   # rank-deficient X_U
      s <- score - as.numeric(XU %*% b)
    }
    # X's on all columns, then the selected ones: the same column sums as
    # X[, sel]'s (checked with identical()) without copying X (115 MB at
    # n = 10000, p = 1000).
    Xs <- .robust_xs(X, s)
    zz <- numeric(length(z)); zz[active] <- Xs[sel]
    cg <- list(converged = TRUE, iterations = 0L, residual = 0, reason = "selection_penalty")
  } else {
  eq <- as.numeric(Matrix::crossprod(X, score) - Matrix::crossprod(DA, z[active]))
  # Up to .robust_dense_projection_max columns the operator X'X + DA'DA is
  # formed once as a dense matrix, which replaces four sparse Matrix products
  # per call (their S4 dispatch and validity checks were most of the audit time
  # in small LLA stages: 50 to 80 percent of a 200 x 100 or 100 x 300 Huber MCP
  # fit). Wider problems keep the products, as X'X can be dense and large.
  # With the dense operator the system is solved directly (.robust_dense_psd_solve).
  cg <- if (ncol(X) <= .robust_dense_projection_max) {
    system <- .robust_projection_system(X, DA)
    .robust_dense_psd_solve(system$H, eq, system$diagonal, max_iter = max_iter, ch = system$ch)
  } else {
    diag <- as.numeric(Matrix::colSums(.robust_square(X)) + Matrix::colSums(.robust_square(DA)))
    # Wider problems keep the operator implicit. A mostly nonzero X stored as a
    # sparse matrix is copied to dense storage once (up to
    # .robust_dense_projection_cells entries), so each CG product is a BLAS call
    # rather than four S4 sparse products; at 1000 x 5000 those were 75 percent of
    # a Huber lasso fit at alpha 0.1.
    XtX <- if (!methods::is(X, "sparseMatrix") || (prod(dim(X)) <= .robust_dense_projection_cells &&
      Matrix::nnzero(X) > 0.25 * prod(dim(X)))) {
      Xd <- as.matrix(X); function(v) as.numeric(crossprod(Xd, Xd %*% v))
    } else function(v) as.numeric(Matrix::crossprod(X, X %*% v))
    .robust_cg_projection(function(v) XtX(v) + as.numeric(Matrix::crossprod(DA, DA %*% v)),
      eq, diag, max_iter = max_iter)
  }
  s <- score - as.numeric(X %*% cg$solution); Xs <- NULL
  zz <- numeric(length(z)); zz[active] <- z[active] + as.numeric(DA %*% cg$solution)
  }
  norm <- .robust_group_norms(zz, id, length(radius))
  scale <- 1 / max(c(1, abs(s) / (weights * delta), norm[radius > 0] / radius[radius > 0]))
  s <- s * scale; zz <- zz * scale
  list(value = sum(y * s) - 0.5 * sum(s^2 / weights), score = s, z = zz,
    equality_residual = max(abs((if (is.null(Xs)) as.numeric(Matrix::crossprod(X, s)) else scale * Xs) -
      as.numeric(Matrix::crossprod(D, zz)))),
    box_residual = max(c(0, abs(s) - weights * delta,
      .robust_group_norms(zz, id, length(radius)) - radius)), scale = scale,
    projection_converged = cg$converged, projection_iterations = cg$iterations,
    projection_residual = cg$residual, projection_reason = cg$reason)
}

# cs (optional): the column scale of X for these weights, when the caller
# holds it (.robust_augmentation_column_scale).
.robust_group_audit <- function(X, y, D, beta, outlier, weights, lambda, delta,
                                group_spec, z, audit_tol, projection_maxit, cs = NULL) {
  t0 <- proc.time()[3]; id <- group_spec$id
  q <- as.numeric(group_spec$group.weights); radius <- lambda * q
  r <- y - .robust_xb(X, beta); keep <- weights > 0
  score <- weights * pmax(-delta, pmin(delta, r))
  u <- as.numeric(D %*% beta); unorm <- .robust_group_norms(u, id, length(q))
  g <- .robust_xs(X, score)
  if (is.null(cs)) cs <- .robust_column_scale(X, weights)
  residual <- abs(g - as.numeric(Matrix::crossprod(D, z)))
  stationarity <- max(residual)
  stationarity_scaled <- max(residual / cs)
  face <- max(.robust_group_norms(z - .robust_group_project(z + u, id, radius), id, length(q)))
  ball <- max(c(0, .robust_group_norms(z, id, length(q)) - radius))
  pen <- sum(radius * unorm)
  complementarity <- max(0, pen - sum(z * u))
  objective <- sum(weights * .robust_huber_loss(r, delta)) + pen
  augmented <- 0.5 * sum(weights * (r - outlier)^2) +
    delta * sum(weights * abs(outlier)) + pen
  identity_gap <- augmented - objective
  outlier_residual <- max(abs(outlier[keep] - .robust_soft_threshold(r[keep], delta)))
  dual <- .robust_group_dual_point(.robust_keep_rows(X, keep), D, y[keep], weights[keep],
    delta, radius, id, score[keep], z, projection_maxit)
  gap <- objective - dual$value
  kkt <- max(stationarity_scaled / (1 + max(abs(g) / cs)),
    face / (1 + max(unorm) + max(radius)), ball / (1 + max(radius)),
    complementarity / (1 + abs(objective)))
  valid <- all(is.finite(c(kkt, gap, identity_gap, outlier_residual))) &&
    kkt <= audit_tol && abs(gap) / (1 + abs(objective)) <= audit_tol &&
    abs(identity_gap) / (1 + abs(objective)) <= audit_tol &&
    outlier_residual / (1 + max(abs(r[keep]))) <= audit_tol &&
    dual$equality_residual <= audit_tol && dual$box_residual <= audit_tol &&
    dual$projection_converged
  list(valid = valid, kkt = kkt, stationarity = stationarity,
    stationarity_scaled = stationarity_scaled, face = face,
    box = ball, ball = ball, complementarity = complementarity, objective = objective,
    augmented_objective = augmented, augmentation_identity_gap = identity_gap,
    outlier_soft_threshold_residual = outlier_residual, dual_value = dual$value,
    numerical_dual_gap = gap, relative_dual_gap = gap / (1 + abs(objective)),
    dual_equality_residual = dual$equality_residual, dual_box_residual = dual$box_residual,
    dual_scale = dual$scale, projection_converged = dual$projection_converged,
    projection_iterations = dual$projection_iterations, projection_residual = dual$projection_residual,
    projection_reason = dual$projection_reason, penalty_dual_convergence = NA_integer_,
    penalty_dual_source = "scaled augmented groupfused dual; checked on original Huber objective",
    penalty_dual = z, score = score, numerical_dual_score = dual$score,
    numerical_penalty_dual = dual$z, audit_seconds = unname(proc.time()[3] - t0),
    audit_storage_contract = "sparse X,D; dense Gram and pivoted Cholesky up to .robust_dense_projection_max coefficients",
    audit_tolerance = audit_tol, projection_maxit = projection_maxit)
}

.robust_group_polish <- function(aug, y, beta0, z0, weights, lambda, delta,
                                 group_spec, max_iter = 50L, max_dense = 4e6) {
  # Newton on the original Huber objective restricted to the face of the
  # incumbent: zero groups stay zero, so beta = beta_s + N v with N a basis of
  # null(D_Z), and the remaining group norms are smooth. The penalty dual is
  # u_g / ||u_g|| on nonzero groups and the incumbent dual plus the minimum-norm
  # stationarity correction on zero groups. The caller audits the result.
  X <- aug$X; D <- aug$DF; p <- ncol(X); id <- group_spec$id
  radius <- lambda * as.numeric(group_spec$group.weights); ng <- length(radius)
  fail <- function(reason, iterations = 0L)
    list(ok = FALSE, reason = reason, iterations = iterations)
  u0 <- as.numeric(D %*% beta0); unorm <- .robust_group_norms(u0, id, ng)
  zero_g <- radius > 0 & unorm <= 1e-7 * (1 + max(unorm))
  free_g <- radius > 0 & !zero_g
  rows_Z <- which(zero_g[id]); rows_N <- which(free_g[id])
  if (p * p > max_dense || length(rows_Z) * p > max_dense) {
    # Too large for the dense SVD of D_Z. When D is an edge incidence matrix
    # (fused and group fused penalties on a graph) the face has a sparse basis.
    comp <- .robust_incidence_components(D, rows_Z)
    if (is.null(comp)) return(fail("dense_limit"))
    return(.robust_group_polish_graph(aug, y, beta0, z0, weights, lambda, delta,
      group_spec, comp, zero_g, free_g, rows_Z, rows_N, max_iter, max_dense))
  }
  if (length(rows_Z)) {
    DZ <- as.matrix(D[rows_Z, , drop = FALSE])
    sv <- svd(DZ, nu = nrow(DZ), nv = p)
    rank <- sum(sv$d > max(sv$d) * max(dim(DZ)) * .Machine$double.eps)
    basis <- sv$v[, seq_len(p - rank) + rank, drop = FALSE]
    Vr <- sv$v[, seq_len(rank), drop = FALSE]
    beta <- beta0 - as.numeric(Vr %*% crossprod(Vr, beta0))
  } else {
    basis <- diag(p); rank <- 0L; beta <- beta0
  }
  if (!ncol(basis)) return(fail("empty_face"))
  DN <- D[rows_N, , drop = FALSE]; idN <- id[rows_N]
  rN <- radius[idN]
  state <- function(beta) {
    r <- y - as.numeric(X %*% beta)
    u <- as.numeric(DN %*% beta); nrm <- .robust_group_norms(u, idN, ng)[idN]
    zN <- rN * u / nrm
    psi <- weights * pmax(-delta, pmin(delta, r))
    grad <- -as.numeric(Matrix::crossprod(X, psi)) +
      as.numeric(Matrix::crossprod(DN, zN))
    list(r = r, u = u, nrm = nrm, zN = zN, psi = psi, grad = grad,
      rgrad = as.numeric(crossprod(basis, grad)),
      f = sum(weights * .robust_huber_loss(r, delta)) +
        sum(radius[free_g] * .robust_group_norms(u, idN, ng)[free_g]))
  }
  s <- state(beta); iterations <- 0L
  if (length(rows_N) && min(s$nrm) <= 0) return(fail("face_change"))
  scale <- 1 + max(abs(Matrix::crossprod(X, s$psi))) + max(radius)
  previous <- Inf
  for (k in seq_len(max_iter)) {
    # Newton on a fixed face converges quadratically; stop at the rounding
    # floor, where the reduced gradient no longer halves.
    gmax <- max(abs(s$rgrad))
    if (gmax <= 4 * .Machine$double.eps * scale ||
        (gmax <= 1e-9 * scale && gmax > 0.5 * previous)) break
    previous <- gmax
    curv <- weights * (abs(s$r) < delta)
    H <- as.matrix(Matrix::crossprod(X, X * curv))
    if (length(rows_N)) {
      cw <- rN / s$nrm
      H <- H + as.matrix(Matrix::crossprod(DN, DN * cw))
      a <- as.matrix(Matrix::crossprod(DN, Matrix::sparseMatrix(i = seq_along(idN),
        j = match(idN, unique(idN)), x = s$u / s$nrm)))
      ga <- rN[match(unique(idN), idN)] / s$nrm[match(unique(idN), idN)]
      H <- H - a %*% (t(a) * ga)
    }
    HR <- crossprod(basis, H %*% basis); HR <- 0.5 * (HR + t(HR))
    mu <- 1e-14 * max(1, abs(diag(HR))); R <- NULL
    for (j in 1:8) {
      R <- tryCatch(chol(HR + diag(mu, nrow(HR))), error = function(e) NULL)
      if (!is.null(R)) break
      mu <- mu * 100
    }
    if (is.null(R)) return(fail("singular_face", k - 1L))
    step <- -as.numeric(basis %*% backsolve(R, forwardsolve(t(R), s$rgrad)))
    slope <- sum(s$grad * step); t <- 1; accepted <- FALSE
    while (t >= 1e-10) {
      cand <- state(beta + t * step)
      if (length(rows_N) && min(cand$nrm) <= 1e-12 * (1 + max(cand$nrm)))
        return(fail("face_change", k - 1L))
      if (cand$f <= s$f + 1e-4 * t * slope ||
          (cand$f <= s$f + 16 * .Machine$double.eps * abs(s$f) &&
           max(abs(cand$rgrad)) < gmax)) { accepted <- TRUE; break }
      t <- t / 2
    }
    if (!accepted) break
    beta <- beta + t * step; s <- cand; iterations <- k
  }
  z <- numeric(nrow(D)); z[rows_N] <- s$zN
  if (length(rows_Z)) {
    target <- as.numeric(Matrix::crossprod(X, s$psi)) -
      as.numeric(Matrix::crossprod(DN, s$zN))
    e <- target - as.numeric(crossprod(DZ, z0[rows_Z]))
    keep_sv <- seq_len(rank)
    z[rows_Z] <- z0[rows_Z] + as.numeric(sv$u[, keep_sv, drop = FALSE] %*%
      (crossprod(sv$v[, keep_sv, drop = FALSE], e) / sv$d[keep_sv]))
  }
  outlier <- numeric(length(y)); keep <- weights > 0
  outlier[keep] <- .robust_soft_threshold(s$r[keep], delta)
  list(ok = TRUE, reason = "converged", iterations = iterations, beta = beta,
    outlier = outlier, z = z, reduced_gradient = max(abs(s$rgrad)),
    zero_groups = sum(zero_g), face_dimension = ncol(basis))
}

# When every row of D is an edge e_i - e_j (one +1 and one -1), returns the
# connected component of each column in the graph whose edges are rows_Z;
# otherwise NULL. Their indicator vectors span null(D_Z).
.robust_incidence_components <- function(D, rows_Z) {
  T <- methods::as(methods::as(methods::as(D, "CsparseMatrix"), "generalMatrix"), "TsparseMatrix")
  nz <- T@x != 0; i <- T@i[nz] + 1L; j <- T@j[nz] + 1L; x <- T@x[nz]
  if (!length(i) || any(tabulate(i, nrow(D)) != 2L) || any(abs(x) != 1) ||
      any(rowsum(x, i)[, 1] != 0)) return(NULL)
  o <- order(i); j <- j[o]
  ends <- matrix(j, ncol = 2L, byrow = TRUE)     # row r joins ends[r, 1] and ends[r, 2]
  parent <- seq_len(ncol(D))
  root <- function(v) { while (parent[v] != v) { parent[v] <<- parent[parent[v]]; v <- parent[v] }; v }
  for (r in rows_Z) {
    a <- root(ends[r, 1L]); b <- root(ends[r, 2L])
    if (a != b) parent[a] <- b
  }
  roots <- vapply(seq_len(ncol(D)), root, integer(1))
  match(roots, unique(roots))
}

# The face polish of .robust_group_polish for an incidence-type D, without the
# dense SVD of D_Z. On the face, beta = N c with N the (sparse) indicator matrix
# of the components of the zero-edge graph, and Newton runs on c, whose length is
# the number of components. The minimum-norm correction of the zero-group duals,
# delta = D_Z w with (D_Z'D_Z) w = e, is a graph-Laplacian system, solved with one
# vertex of each component grounded (e sums to zero over each component when the
# reduced gradient N'grad is zero). On 1000 x 5000 group fused fits whose
# augmented solve stopped short of the audit, the face had 312 and 367
# components and this polish validated them in about 2 s.
.robust_group_polish_graph <- function(aug, y, beta0, z0, weights, lambda, delta,
                                       group_spec, comp, zero_g, free_g, rows_Z,
                                       rows_N, max_iter, max_dense) {
  X <- aug$X; D <- aug$DF; p <- ncol(X); id <- group_spec$id
  radius <- lambda * as.numeric(group_spec$group.weights); ng <- length(radius)
  fail <- function(reason, iterations = 0L)
    list(ok = FALSE, reason = reason, iterations = iterations)
  k <- max(comp)
  if (k * k > max_dense || nrow(X) * k > 4 * max_dense) return(fail("dense_limit"))
  N <- Matrix::sparseMatrix(i = seq_len(p), j = comp, x = 1, dims = c(p, k))
  XN <- as.matrix(X %*% N); DN <- D[rows_N, , drop = FALSE]
  BN <- as.matrix(DN %*% N); idN <- id[rows_N]; rN <- radius[idN]
  gN <- unique(idN); rowsN_by_g <- split(seq_along(idN), factor(idN, levels = gN))
  state <- function(c) {
    r <- y - as.numeric(XN %*% c); u <- as.numeric(BN %*% c)
    gnorm <- .robust_group_norms(u, idN, ng); nrm <- gnorm[idN]
    psi <- weights * pmax(-delta, pmin(delta, r)); zN <- rN * u / nrm
    list(r = r, u = u, nrm = nrm, zN = zN, psi = psi,
      rgrad = -as.numeric(crossprod(XN, psi)) + as.numeric(crossprod(BN, zN)),
      f = sum(weights * .robust_huber_loss(r, delta)) + sum(radius[free_g] * gnorm[free_g]))
  }
  # Start from the incumbent projected on the face: its mean over each component.
  c <- as.numeric(rowsum(beta0, comp)[, 1] / tabulate(comp, k))
  s <- state(c); iterations <- 0L
  if (length(rows_N) && min(s$nrm) <= 0) return(fail("face_change"))
  scale <- 1 + max(abs(Matrix::crossprod(X, s$psi))) + max(radius)
  previous <- Inf
  for (it in seq_len(max_iter)) {
    gmax <- max(abs(s$rgrad))
    if (gmax <= 4 * .Machine$double.eps * scale ||
        (gmax <= 1e-9 * scale && gmax > 0.5 * previous)) break
    previous <- gmax
    curv <- weights * (abs(s$r) < delta)
    H <- crossprod(XN, XN * curv)
    for (rows in rowsN_by_g) {
      Bg <- BN[rows, , drop = FALSE]; ng_ <- s$nrm[rows[1L]]
      v <- crossprod(Bg, s$u[rows])
      H <- H + (rN[rows[1L]] / ng_) * (crossprod(Bg) - tcrossprod(v) / ng_^2)
    }
    H <- 0.5 * (H + t(H))
    mu <- 1e-14 * max(1, abs(diag(H))); R <- NULL
    for (j in 1:8) {
      R <- tryCatch(chol(H + diag(mu, k)), error = function(e) NULL)
      if (!is.null(R)) break
      mu <- mu * 100
    }
    if (is.null(R)) return(fail("singular_face", it - 1L))
    step <- -backsolve(R, forwardsolve(t(R), s$rgrad))
    slope <- sum(s$rgrad * step); t <- 1; accepted <- FALSE
    while (t >= 1e-10) {
      cand <- state(c + t * step)
      if (length(rows_N) && min(cand$nrm) <= 1e-12 * (1 + max(cand$nrm)))
        return(fail("face_change", it - 1L))
      if (cand$f <= s$f + 1e-4 * t * slope ||
          (cand$f <= s$f + 16 * .Machine$double.eps * abs(s$f) &&
           max(abs(cand$rgrad)) < gmax)) { accepted <- TRUE; break }
      t <- t / 2
    }
    if (!accepted) break
    c <- c + t * step; s <- cand; iterations <- it
  }
  beta <- as.numeric(N %*% c)
  z <- numeric(nrow(D)); z[rows_N] <- s$zN
  if (length(rows_Z)) {
    DZ <- D[rows_Z, , drop = FALSE]
    e <- as.numeric(Matrix::crossprod(X, s$psi)) - as.numeric(Matrix::crossprod(DN, s$zN)) -
      as.numeric(Matrix::crossprod(DZ, z0[rows_Z]))
    free <- duplicated(comp)                       # all but one vertex per component
    w <- numeric(p)
    if (any(free)) w[free] <- as.numeric(Matrix::solve(Matrix::crossprod(DZ)[free, free, drop = FALSE],
      e[free]))
    z[rows_Z] <- z0[rows_Z] + as.numeric(DZ %*% w)
  }
  outlier <- numeric(length(y)); keep <- weights > 0
  outlier[keep] <- .robust_soft_threshold(s$r[keep], delta)
  list(ok = TRUE, reason = "converged_graph", iterations = iterations, beta = beta,
    outlier = outlier, z = z, reduced_gradient = max(abs(s$rgrad)),
    zero_groups = sum(zero_g), face_dimension = k)
}

# A solver attempt reports one scalar per column. Preserve data.frame
# handling of names or classed values supplied by the caller.
.robust_attempt <- function(...) {
  x <- list(...)
  if (all(lengths(x) == 1L) &&
      all(vapply(x, function(v) is.atomic(v) && is.null(attributes(v)), logical(1))))
    return(structure(x, class = "data.frame", row.names = .set_row_names(1L)))
  data.frame(...)
}

.robust_group_solve <- function(x, y, D, lambda, delta, weights = rep(1, length(y)),
                                intercept = TRUE, solver_tol = 1e-9, audit_tol = 1e-6,
                                max_outer = 1000L, max_inner = 300L, dual_maxit = 5000L,
                                projection_maxit = 1000L, group_spec, scalar_polish = FALSE,
                                workspace = NULL, start = NULL, audit_stage = TRUE) {
  # audit_stage = FALSE (intermediate nonconvex stages only): a primal route
  # whose subsolver certifies convergence returns without the original-Huber
  # audit, with status "stage_unaudited" and its penalty dual. The caller must
  # audit the point it finally returns. Other routes audit as usual.
  aug <- if (is.null(workspace))
    .robust_build_augmentation(x, y, D, lambda, delta, weights, intercept) else
    .robust_workspace_augmentation(workspace, lambda)
  # Every audit below checks aug$X with these weights.
  column_scale <- function() .robust_augmentation_column_scale(aug, weights)
  ng <- length(group_spec$group.weights)
  if (lambda == 0) {
    id <- seq_len(aug$n); qw <- rep(1, aug$n)
  } else {
    id <- c(group_spec$id, ng + seq_len(aug$n))
    qw <- c(group_spec$group.weights, rep(1, aug$n))
  }
  solver_seconds <- audit_seconds <- 0
  attempts <- list(); remaining <- max_outer; effective_tol <- solver_tol
  use_bound <- TRUE; precision_refinements <- 0L; strict_inner <- FALSE
  native_attempts <- if (scalar_polish) 3L else 4L
  repair_configuration <- list()
  warm_used <- !is.null(start)
  native_warm_used <- FALSE
  finish <- function() {
    audit$final_audit_seconds <- audit$audit_seconds
    audit$audit_seconds <- audit_seconds
    fitted <- .robust_xb(aug$X, beta)
    result <- list(beta = if (intercept) beta[-1L] else beta,
      intercept = if (intercept) beta[1L] else 0, beta_full = beta,
      outlier = outlier, fitted = fitted, residual = y - fitted,
      status = if (isTRUE(audit$valid)) "validated_numerically" else "numerical_failure",
      audit = audit, storage = .robust_augmentation_storage(aug), solver_seconds = solver_seconds,
      gaussian_subsolver_certified = subsolver_ok,
      solver_attempts = if (length(attempts) == 1L) attempts[[1L]] else do.call(rbind, attempts),
      gaussian_subsolver_kkt = fit$kkt[1], gaussian_subsolver_objective = audit$augmented_objective,
      solver_algorithms = "ssnal_groupfused", configuration = list(lambda = lambda, delta = delta,
        intercept = intercept, weights = "as supplied; sum-loss objective", solver_tol = solver_tol,
        audit_tol = audit_tol, max_outer = max_outer, max_inner = max_inner,
        effective_solver_tol = effective_tol, precision_refinements = precision_refinements,
        stabilization_fallback = any(vapply(attempts, function(a)
          a$stabilization %in% c("exact_diagonal", "exact_diagonal_strict"), logical(1))),
        strict_inner_refinement = strict_inner,
        quadratic_reused = !is.null(workspace),
        warm_started = warm_used,
        native_warm_started = native_warm_used,
        projection_maxit = projection_maxit, dual_maxit = dual_maxit,
        dual_maxit_used = FALSE))
    result$configuration <- utils::modifyList(result$configuration, repair_configuration)
    if (isTRUE(repair_configuration$group_polish_accepted))
      result$solver_algorithms <- c(result$solver_algorithms, "group_face_polish")
    result
  }
  group_polish <- function() {
    # Newton on the incumbent's face of the original Huber objective. It uses
    # no SSNAL outer iterations, and its result replaces the incumbent only if
    # it passes the same original-Huber audit without raising the objective.
    repair_configuration$group_polish_attempted <<- TRUE
    t0 <- proc.time()[3]
    pol <- tryCatch(.robust_group_polish(aug, y, beta, z, as.numeric(weights),
      lambda, delta, group_spec), error = function(e) e)
    elapsed <- unname(proc.time()[3] - t0)
    solver_seconds <<- solver_seconds + elapsed
    converged <- !inherits(pol, "error") && isTRUE(pol$ok)
    candidate <- if (converged) tryCatch(.robust_group_audit(aug$X, y, aug$DF,
      pol$beta, pol$outlier, as.numeric(weights), lambda, delta, group_spec,
      pol$z, audit_tol, projection_maxit, cs = column_scale()), error = function(e) e) else NULL
    audited <- !is.null(candidate) && !inherits(candidate, "error")
    if (audited) audit_seconds <<- audit_seconds + candidate$audit_seconds
    incumbent <- audit$objective
    accepted <- audited && isTRUE(candidate$valid) &&
      length(incumbent) == 1L && is.finite(incumbent) &&
      isTRUE(candidate$objective <= incumbent +
        64 * .Machine$double.eps * (1 + abs(incumbent)))
    attempts[[length(attempts) + 1L]] <<- .robust_attempt(attempt = length(attempts) + 1L,
      solver_tol = effective_tol, outer_budget = remaining, outer_iterations = 0L,
      reported_outer_iterations = 0L, stabilization = "group_face_polish",
      solver_seconds = elapsed, audit_seconds = if (audited) candidate$audit_seconds else 0,
      subsolver_certified = converged,
      objective = if (audited) candidate$objective else NA_real_,
      huber_kkt = if (audited) candidate$kkt else NA_real_,
      relative_dual_gap = if (audited) candidate$relative_dual_gap else NA_real_,
      huber_audit_passed = audited && isTRUE(candidate$valid))
    repair_configuration$group_polish_accepted <<- accepted
    repair_configuration$group_polish_result <<- if (inherits(pol, "error"))
      paste("error:", conditionMessage(pol)) else if (!converged) pol$reason else
      if (!audited) paste("audit error:", conditionMessage(candidate)) else
      if (accepted) "accepted" else "audit_failed"
    if (accepted) {
      beta <<- pol$beta; outlier <<- pol$outlier; z <<- pol$z
      candidate$penalty_dual_source <- paste("group face polish of the scaled",
        "augmented groupfused dual; checked on original Huber objective")
      audit <<- candidate
    }
    accepted
  }
  warm_primal <- start$point %||% start$primal
  if (is.null(start$primal)) start <- NULL
  warm_sigma <- if (is.null(start)) NULL else start$sigma
  warm_dual <- if (is.null(start)) NULL else lambda * start$dual[seq_len(min(nrow(D), length(start$dual)))]
  # Order of the two cheap attempts. The warm scalar correction works on the
  # augmented problem of order n + p + 1, the direct Newton solve (below) on
  # order p + 1. When n <= 2p they are of similar size and the correction
  # usually needs no iterations (Tecator CV, n = 114, p = 101: 1 ms against
  # 0.07 to 0.22 s); with n much larger than p the correction grows with n
  # (n = 5000, p = 51: CV 577 s with it first, 7 s with the direct solve
  # first). The audit decides acceptance either way.
  # The correction is a dense active-set solve on that augmented problem, so
  # its cost grows with (n + p)^3, and along a penalty path it fails whenever
  # the face changes, which on a lasso path is nearly every point. Measured
  # (November 2026, lasso with 10% shifted outliers): 1000 x 1000 path points
  # took 6 to 12 s in the failed correction against 0.3 to 2.4 s for a cold
  # separable solve (a 50-point path 497 s against 55 s cold), and the
  # correction lost to the cold separable solve from 150 x 150 (0.01 s against
  # 0.006 s) upward and to the direct solve at 800 x 400 (0.6 to 1.1 s against
  # 0.3 s). It therefore runs first only when the separable route is not
  # available and either the direct route is not available either or the
  # augmented problem is small (n + p + 1 at most 400, the Tecator case above);
  # both primal routes take the previous point as their own start instead.
  direct_ok <- .robust_direct_eligible(aug, lambda)
  analysis_ok <- !.robust_reduced_eligible(aug, D, lambda) &&
    .robust_analysis_eligible(aug, D, lambda, group_spec)
  warm_first <- if (analysis_ok) FALSE else if (direct_ok) aug$n <= 2 * aug$p && aug$n + aug$p <= 400 else
    !.robust_separable_eligible(aug, D, lambda) && !.robust_reduced_eligible(aug, D, lambda)
  if (scalar_polish && !is.null(start) && warm_first) {
    # With scalar analysis penalties, the previous active face defines a small
    # quadratic problem. Solve it first and accept only its original-Huber
    # audit. If the face has changed, retain the established cold native route.
    t0 <- proc.time()[3]
    beta <- start$primal[seq_len(aug$p)]
    outlier <- numeric(length(y))
    outlier[aug$keep] <- start$primal[aug$p + seq_len(aug$n)]
    audit <- list(valid = FALSE, objective = .robust_huber_objective(beta,
      aug$X, y, aug$DF, lambda, delta, weights), augmented_objective = NA_real_,
      audit_seconds = 0, kkt = Inf, relative_dual_gap = NA_real_)
    fit <- list(kkt = NA_real_); subsolver_ok <- FALSE
    solver_seconds <- unname(proc.time()[3] - t0)
    attempts[[1L]] <- .robust_attempt(attempt = 1L, solver_tol = solver_tol,
      outer_budget = remaining, outer_iterations = 0L, reported_outer_iterations = 0L,
      stabilization = "previous_validated_primal", solver_seconds = solver_seconds,
      audit_seconds = 0, subsolver_certified = FALSE, objective = audit$objective,
      huber_kkt = Inf, relative_dual_gap = NA_real_, huber_audit_passed = FALSE)
    repair_configuration$warm_polish_attempted <- TRUE
    repaired <- .robust_scalar_polish(finish(), x, y, D, lambda, delta,
      weights, intercept, solver_tol, audit_tol, max_outer, max_inner,
      dual_maxit, projection_maxit, augmentation = aug)
    if (isTRUE(repaired$configuration$polish_accepted)) {
      repaired$solver_algorithms <- "genlasso_active_set_polish"
      return(repaired)
    }
    solver_seconds <- repaired$solver_seconds
    audit_seconds <- repaired$audit$audit_seconds
    attempts <- split(repaired$solver_attempts, seq_len(nrow(repaired$solver_attempts)))
    names(attempts) <- NULL
    take <- startsWith(names(repaired$configuration), "polish_") |
      names(repaired$configuration) %in% c("dual_maxit_used", "warm_polish_attempted")
    repair_configuration <- repaired$configuration[take]
    repair_configuration$warm_polish_attempted <- TRUE
    start <- NULL
  }
  # Routes on the original objective (direct proximal Newton) or on its
  # separable form (D = I, R/robust-separable.R). A result that passes the
  # original-Huber audit is returned. An audited result that misses the audit
  # is finished by the exact face polishes from that incumbent, under the same
  # audit and objective conditions; on ill-conditioned designs (Tecator
  # spectra, n = 114, p = 100) the direct point can lie within 2e-7 of the
  # optimal objective and still miss the audit (KKT 1.4e-6 to 2.2e-6).
  # Otherwise the established augmented sequence below runs.
  # The route assigns the incumbent in this frame (base::beta is locked).
  if (!exists("beta", inherits = FALSE)) {
    beta <- outlier <- z <- audit <- fit <- NULL; subsolver_ok <- FALSE
  }
  primal_route <- function(run, label, algorithm, source, dual = NULL, refine = NULL) {
    t0 <- proc.time()[3]
    dn <- tryCatch(run(), error = function(e) e)
    elapsed <- unname(proc.time()[3] - t0)
    solver_seconds <<- solver_seconds + elapsed
    converged <- !inherits(dn, "error") && isTRUE(dn$ok)
    # Exact zeros before the audit, so the exact-support step after the solve
    # needs no second audit (R/robust-support.R). clean(threshold) returns the
    # solver's point with penalty rows below threshold (relative) set to zero.
    raw <- dn; zeroed <- 0L
    clean <- function(threshold) {
      out <- raw
      cl <- tryCatch(.robust_face_clean(raw$beta, aug$X, aug$DF, y, aug$keep, delta,
        group_spec, projection_maxit, threshold = threshold), error = function(e) NULL)
      if (!is.null(cl)) { out$beta <- cl$beta; out$outlier <- cl$outlier }
      if (!is.null(dual)) out$z <- dual(out$beta)
      list(dn = out, zeroed = if (is.null(cl)) 0L else cl$zeroed_groups)
    }
    # A finite point whose solver stopped short of solver_tol (the separable
    # engine at its iteration budget: 1000 x 1000 Huber lasso path at
    # solver_tol = 1e-9, subsolver KKT 9e-8 after 39 s) is still audited, and
    # finished by the polishes below when it fails; the audit decides.
    usable <- converged || (!inherits(dn, "error") && length(dn$beta) > 0L &&
      all(is.finite(dn$beta)) && !is.null(dn$outlier))
    if (usable) {
      cc <- clean(1e-7); dn <- cc$dn; zeroed <- cc$zeroed
    }
    if (converged) {
      if (!audit_stage) {
        b <- dn$beta
        return(list(beta = if (intercept) b[-1L] else b, intercept = if (intercept) b[1L] else 0,
          beta_full = b, outlier = dn$outlier, status = "stage_unaudited",
          audit = list(valid = NA, skipped = TRUE, penalty_dual = dn$z),
          gaussian_subsolver_certified = TRUE, gaussian_subsolver_kkt = dn$subsolver_kkt,
          solver_seconds = solver_seconds + elapsed, solver_algorithms = algorithm))
      }
    }
    candidate <- if (usable && (converged || audit_stage)) tryCatch(.robust_group_audit(aug$X, y, aug$DF, dn$beta,
      dn$outlier, as.numeric(weights), lambda, delta, group_spec, dn$z, audit_tol,
      projection_maxit, cs = column_scale()), error = function(e) e) else NULL
    audited <- !is.null(candidate) && !inherits(candidate, "error")
    if (audited) audit_seconds <<- audit_seconds + candidate$audit_seconds
    valid <- audited && isTRUE(candidate$valid)
    # A coefficient that has just entered the model can be smaller than the
    # cleaning threshold (10000 x 1000 Huber lasso path: 1.8e-7 against a
    # threshold of 1.9e-7, while the solver's round-off was below 1.3e-12);
    # zeroing it fails the audit and sent the point to the augmented route
    # (413 s against 1.1 s). A point that fails after cleaning is therefore
    # audited again cleaned at 1e-10 and then uncleaned, under the same audit.
    if (audited && !valid && zeroed > 0) {
      for (threshold in c(1e-10, 0)) {
        cc <- clean(threshold)
        retry <- tryCatch(.robust_group_audit(aug$X, y, aug$DF, cc$dn$beta, cc$dn$outlier,
          as.numeric(weights), lambda, delta, group_spec, cc$dn$z, audit_tol, projection_maxit,
          cs = column_scale()), error = function(e) e)
        if (inherits(retry, "error")) next
        audit_seconds <<- audit_seconds + retry$audit_seconds
        if (isTRUE(retry$valid)) {
          dn <- cc$dn; candidate <- retry; valid <- TRUE
          repair_configuration$clean_threshold <<- threshold
          break
        }
      }
    }
    attempts[[length(attempts) + 1L]] <<- .robust_attempt(attempt = length(attempts) + 1L,
      solver_tol = solver_tol, outer_budget = remaining, outer_iterations = 0L,
      reported_outer_iterations = if (inherits(dn, "error")) 0L else as.integer(dn$steps),
      stabilization = label, solver_seconds = elapsed,
      audit_seconds = if (audited) candidate$audit_seconds else 0,
      subsolver_certified = converged,
      objective = if (audited) candidate$objective else NA_real_,
      huber_kkt = if (audited) candidate$kkt else NA_real_,
      relative_dual_gap = if (audited) candidate$relative_dual_gap else NA_real_,
      huber_audit_passed = valid)
    repair_configuration[[paste0(label, "_attempted")]] <<- TRUE
    # Steps of the direct route taken by the nested lasso engine and by the
    # z-form (R/robust-direct.R).
    if (!inherits(dn, "error") && !is.null(dn$lasso_steps)) {
      repair_configuration$direct_lasso_steps <<- dn$lasso_steps
      repair_configuration$direct_zform_steps <<- dn$zform_steps
      repair_configuration$direct_lasso_fallback <<- isTRUE(dn$lasso_fallback)
    }
    # The separable lasso engine's sigma for a next path point (.robust_cv_start).
    if (!inherits(dn, "error") && !is.null(dn$sigma_next) && dn$sigma_next > 0)
      repair_configuration$separable_sigma_next <<- dn$sigma_next
    repair_configuration[[paste0(label, "_result")]] <<- if (inherits(dn, "error"))
      paste("error:", conditionMessage(dn)) else if (!converged) dn$reason else
      if (!audited) paste("audit error:", conditionMessage(candidate)) else
      if (valid) "accepted" else "audit_failed"
    if (!audited) return(NULL)
    beta <<- dn$beta; outlier <<- dn$outlier; z <<- dn$z; audit <<- candidate
    fit <<- list(kkt = dn$subsolver_kkt); subsolver_ok <<- converged
    if (valid) {
      audit$penalty_dual_source <<- source
      result <- finish()
      result$solver_algorithms <- algorithm
      return(result)
    }
    if (scalar_polish) {
      repaired <- .robust_scalar_polish(finish(), x, y, D, lambda, delta,
        weights, intercept, solver_tol, audit_tol, max_outer, max_inner,
        dual_maxit, projection_maxit, augmentation = aug)
      if (isTRUE(repaired$configuration$polish_accepted)) {
        repaired$solver_algorithms <- c(algorithm, "genlasso_active_set_polish")
        return(repaired)
      }
      solver_seconds <<- repaired$solver_seconds
      audit_seconds <<- repaired$audit$audit_seconds
      att <- split(repaired$solver_attempts, seq_len(nrow(repaired$solver_attempts)))
      names(att) <- NULL; attempts <<- att
      take <- startsWith(names(repaired$configuration), "polish_") |
        names(repaired$configuration) %in% c("dual_maxit_used", "warm_polish_attempted") |
        grepl("_(attempted|result)$", names(repaired$configuration))
      repair_configuration <<- repaired$configuration[take]
    } else if (group_polish()) {
      result <- finish()
      result$solver_algorithms <- c(algorithm, "group_face_polish")
      return(result)
    }
    # Precision refinement, after the polishes and before the augmented
    # fallback. A converged subsolver point can miss the audit when the
    # subsolver's stopping measure (relative KKT of the scaled problem) is
    # looser than the audit's: on a 1000 x 30000 Huber lasso path at
    # solver_tol = 1e-7 one point stopped at audit KKT 1.3e-6, the polish did
    # not repair it, and the augmented fallback took 350 s without passing.
    # refine(raw) solves again at a tighter tolerance from the point just
    # found; the result goes through this route once more (cleaning, audit,
    # polishes) without a further refinement.
    if (!is.null(refine) && converged)
      return(primal_route(refine(raw), paste0(label, "_refined"),
        c(algorithm, "precision_refinement"), source, dual))
    NULL
  }
  # Penalties that are a (group) lasso, possibly after a change of variables:
  # Newton systems of the order of the selected predictors (R/robust-reduced.R).
  if (.robust_reduced_eligible(aug, D, lambda)) {
    done <- primal_route(function() .robust_reduced_solve(aug, y, weights, lambda, delta,
        group_spec, intercept = intercept, tol = solver_tol, start = warm_primal),
      "reduced", "huber_reduced_ssnal",
      "loss gradient in the coordinates of the penalty; checked on original Huber objective",
      dual = function(b) {
        zd <- .robust_reduced_dual(aug, y, b, weights, delta)
        zd[lambda * as.numeric(group_spec$group.weights)[group_spec$id] <= 0] <- 0
        zd
      })
    if (!is.null(done)) return(done)
  } else if (analysis_ok) {
    # D with dependent rows, such as a graph with cycles (R/robust-analysis.R).
    done <- primal_route(function() .robust_analysis_solve(aug, y, weights, lambda, delta,
        group_spec, intercept = intercept, tol = solver_tol, start = warm_primal, dual = warm_dual),
      "analysis", "huber_analysis_newton",
      "multipliers of the penalty rows; checked on original Huber objective")
    if (!is.null(done)) return(done)
  }
  if (direct_ok) {
    # Proximal Newton on the original objective in (intercept, beta) alone
    # (R/robust-direct.R). It follows the warm scalar correction above, which
    # costs about 1 ms when the previous face still holds (Tecator CV: running
    # the direct solve first made the workflows 3 to 5 times slower).
    theta0 <- if (!is.null(warm_primal)) warm_primal[seq_len(aug$p)] else NULL
    done <- primal_route(function() .robust_direct_newton(aug, y, weights, lambda, delta,
        group_spec, intercept = intercept, tol = solver_tol, theta0 = theta0),
      "direct_newton", "huber_direct_newton",
      "direct proximal Newton penalty dual; checked on original Huber objective",
      # With a selection D the penalty dual is the loss gradient on the
      # selected columns at the (cleaned) point, as on the separable route,
      # and zero on rows whose penalty is zero (a zero group weight), where the
      # dual block is fixed at zero and the gradient is the stationarity residual.
      dual = if (is.null(.robust_selection_D(aug$DF))) NULL else function(b) {
        zd <- .robust_separable_dual(aug$X, aug$DF, y, b, weights, delta)
        zd[lambda * as.numeric(group_spec$group.weights)[group_spec$id] <= 0] <- 0
        zd
      })
    if (!is.null(done)) return(done)
  } else if (.robust_separable_eligible(aug, D, lambda)) {
    done <- primal_route(function() .robust_separable_solve(aug, y, weights, lambda, delta,
        group_spec, intercept = intercept, tol = solver_tol, start = warm_primal,
        cache = workspace$cache, sigma = warm_sigma),
      "separable", "huber_separable_ssnal",
      "loss gradient on the identity penalty; checked on original Huber objective",
      dual = function(b) .robust_separable_dual(aug$X, aug$DF, y, b, weights, delta),
      refine = if (startsWith(Sys.getenv("SSNAL_ROBUST_REFINE", ""), "0")) NULL else
        function(pt) function() .robust_separable_solve(aug, y, weights, lambda, delta,
          group_spec, intercept = intercept, tol = max(solver_tol / 100, 1e-10),
          start = c(pt$beta, pt$outlier[aug$keep]), cache = workspace$cache,
          sigma = pt$sigma_next))
    if (!is.null(done)) return(done)
  }
  # Without a CV workspace, a local one gives fit_robust the same Huber-specific
  # route choice (see src/robust_paths.cpp); it is not reported as reuse.
  # Its construction time is charged to the first native attempt.
  native_workspace <- workspace
  forced_beta <- Sys.getenv("SSNAL_GF_BETA", "")
  local_workspace <- is.null(workspace) &&
    !(nzchar(forced_beta) && !startsWith(forced_beta, "0"))
  for (attempt in seq_len(native_attempts)) {
    t0 <- proc.time()[3]
    if (local_workspace && is.null(native_workspace))
      native_workspace <- list(native = .robust_workspace_create(.as_dgC_matrix(aug$A), aug$b))
    native_args <- list(aug$A, aug$b, aug$E, id, qw, 1,
      effective_tol, remaining, max_inner, diagonal_bound = use_bound,
      strict_inner = strict_inner)
    if (!is.null(native_workspace)) native_args$workspace <- native_workspace
    if (attempt == 1L && !is.null(start)) {
      # Starting points are in the original outlier units (see
      # .robust_build_augmentation); the native solve works in scaled ones.
      native_start <- start
      if (length(start$primal) == aug$p + aug$n)
        native_start$primal[aug$p + seq_len(aug$n)] <-
          start$primal[aug$p + seq_len(aug$n)] / .robust_outlier_scale(aug)
      native_args$start <- native_start
      native_warm_used <- TRUE
    }
    fit <- do.call(.robust_group_native, native_args)
    elapsed <- unname(proc.time()[3] - t0)
    solver_seconds <- solver_seconds + elapsed
    theta <- as.numeric(fit$beta[, 1]); beta <- theta[seq_len(aug$p)]
    outlier <- numeric(length(y))
    outlier[aug$keep] <- theta[aug$p + seq_len(aug$n)] * .robust_outlier_scale(aug)
    z <- if (lambda == 0) numeric(nrow(D)) else lambda * as.numeric(fit$dual[seq_len(nrow(D)), 1])
    audit <- .robust_group_audit(aug$X, y, aug$DF, beta, outlier, as.numeric(weights),
      lambda, delta, group_spec, z, audit_tol, projection_maxit, cs = column_scale())
    audit_seconds <- audit_seconds + audit$audit_seconds
    subsolver_ok <- is.finite(fit$kkt[1]) && fit$kkt[1] <= effective_tol
    reported <- as.integer(fit$iter[1])
    # The native for-loop counter can be max_outer + 1 after exhaustion.
    used <- min(remaining, max(0L, reported))
    attempts[[length(attempts) + 1L]] <- .robust_attempt(attempt = length(attempts) + 1L, solver_tol = effective_tol,
      outer_budget = remaining, outer_iterations = used, reported_outer_iterations = reported,
      stabilization = if (use_bound) "upper_bound" else if (strict_inner)
        "exact_diagonal_strict" else "exact_diagonal", solver_seconds = elapsed,
      audit_seconds = audit$audit_seconds, subsolver_certified = subsolver_ok,
      objective = audit$objective, huber_kkt = audit$kkt,
      relative_dual_gap = audit$relative_dual_gap, huber_audit_passed = audit$valid)
    # Precision refinement and exact-diagonal stabilization share the original
    # outer budget. An unresolved grouped z-form may then tighten inner accuracy.
    # The original Huber audit decides acceptance for each attempt.
    remaining <- remaining - used
    if (scalar_polish && attempt == 1L && !isTRUE(audit$valid) &&
        is.finite(remaining) && remaining > 0L) {
      # Try the existing original-objective correction before restarting the
      # augmented solve. An unsuccessful correction preserves the incumbent
      # and the established precision/exact-diagonal fallback sequence.
      repaired <- .robust_scalar_polish(finish(), x, y, D, lambda, delta,
        weights, intercept, solver_tol, audit_tol, max_outer, max_inner,
        dual_maxit, projection_maxit, augmentation = aug)
      if (isTRUE(repaired$configuration$polish_accepted)) return(repaired)
      solver_seconds <- repaired$solver_seconds
      audit_seconds <- repaired$audit$audit_seconds
      attempts <- split(repaired$solver_attempts,
        seq_len(nrow(repaired$solver_attempts)))
      names(attempts) <- NULL
      take <- startsWith(names(repaired$configuration), "polish_") |
        names(repaired$configuration) %in% c("dual_maxit_used", "warm_polish_attempted")
      repair_configuration <- repaired$configuration[take]
    }
    if (!scalar_polish && attempt == 1L && !isTRUE(audit$valid) && group_polish()) break
    if (isTRUE(audit$valid) || !is.finite(remaining) || remaining < 1L || attempt == native_attempts) break
    if (subsolver_ok && precision_refinements == 0L) {
      effective_tol <- effective_tol / 10
      precision_refinements <- 1L
    } else if (use_bound && !(identical(fit$workspace_route, "dense-y") && !native_warm_used)) {
      # The wide dense y-form ignores diagonal_bound and strict_inner, and
      # without a warm start every attempt starts from zero, so an
      # exact-diagonal retry there would repeat the first attempt exactly (100 to
      # 120 s on 1000 x 5000 group fused).
      use_bound <- FALSE
    } else if (!scalar_polish && !strict_inner &&
               isTRUE(grepl("(^|[+])groupfused-z([+]|$)",
                 fit$diagnostics$algorithms[1L])) &&
               !startsWith(Sys.getenv("SSNAL_GF_LOOSE_INNER", ""), "0")) {
      # Preserve the existing exact-diagonal result if it passes. Tightening
      # applies only to z-form and is redundant when the process setting
      # already requests strict inner accuracy.
      strict_inner <- TRUE
    } else break
  }
  # A later native attempt can identify a different face than the first one.
  if (!scalar_polish && !isTRUE(audit$valid) && length(attempts) > 2L) group_polish()
  finish()

}
