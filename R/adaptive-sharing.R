# Internal Gaussian baselines for predictor-specific sharing. Pooled means
# common slopes with population-specific intercepts, when intercept = TRUE.
# Separate means separate slopes and intercepts. Neither uses a penalty limit.
.fit_sharing_baseline <- function(prepared, tol = 1e-8, rank_tol = 1e-10) {
  .model_number(tol, "tol", TRUE)
  .model_number(rank_tol, "rank_tol", TRUE)
  mode <- prepared$spec$sharing
  if (is.null(mode) || !mode %in% c("pooled", "separate"))
    stop("A pooled or separate specification is required", call. = FALSE)
  p <- length(prepared$spec$predictors)
  intercept <- prepared$spec$intercept
  k <- p + as.integer(intercept)
  G <- length(prepared$levels)
  positive <- which(prepared$weights > 0)
  group <- prepared$population_index[positive]
  y <- prepared$y[positive] - prepared$offset[positive]
  w <- prepared$weights[positive]
  # Reconstitute only the original n by p predictor matrix. The expanded
  # n by G(p+1) design remains sparse, including for the separate baseline.
  X <- matrix(0, length(positive), p)
  for (g in seq_len(G)) {
    rows <- which(group == g)
    columns <- (g-1L)*k + as.integer(intercept) + seq_len(p)
    X[rows, ] <- as.matrix(prepared$x[positive[rows], columns, drop = FALSE])
  }
  solve_qr <- function(X, y, w, label) {
    if (nrow(X) < ncol(X)) stop(label, " baseline is rank deficient", call. = FALSE)
    fit <- stats::lm.wfit(X, y, w, tol = rank_tol, singular.ok = TRUE)
    if (fit$rank != ncol(X) || any(!is.finite(fit$coefficients)))
      stop(label, " baseline is rank deficient", call. = FALSE)
    fit$coefficients
  }
  beta <- numeric(G*k)
  if (mode == "pooled") {
    Xw <- X; yw <- y
    mx <- matrix(0, G, p); my <- numeric(G)
    if (intercept) for (g in seq_len(G)) {
      rows <- which(group == g)
      wg <- w[rows] / sum(w[rows])
      mx[g, ] <- colSums(X[rows, , drop = FALSE] * wg)
      my[g] <- sum(y[rows] * wg)
      Xw[rows, ] <- sweep(X[rows, , drop = FALSE], 2L, mx[g, ], "-")
      yw[rows] <- y[rows] - my[g]
    }
    # Demeaning can leave roundoff in a predictor that is constant within
    # populations. Rank must be assessed against its pre-demeaning scale.
    original_norm <- sqrt(colSums(X^2 * w))
    residual_norm <- sqrt(colSums(Xw^2 * w))
    if (length(y) - (if (intercept) G else 0L) < p ||
        any(!is.finite(c(original_norm, residual_norm))) ||
        any(residual_norm <= rank_tol * original_norm))
      stop("Pooled baseline is rank deficient after population adjustment", call. = FALSE)
    common <- solve_qr(Xw, yw, w, "Pooled")
    for (g in seq_len(G)) beta[(g-1L)*k + seq_len(k)] <-
      c(if (intercept) my[g] - sum(mx[g, ] * common), common)
    free_parameters <- p + if (intercept) G else 0L
  } else {
    for (g in seq_len(G)) {
      rows <- which(group == g)
      Z <- if (intercept) cbind(1, X[rows, , drop = FALSE]) else X[rows, , drop = FALSE]
      beta[(g-1L)*k + seq_len(k)] <- solve_qr(Z, y[rows], w[rows],
        paste("Separate population", prepared$levels[g]))
    }
    free_parameters <- G*k
  }
  residual <- y - as.numeric(prepared$x[positive, , drop = FALSE] %*% beta)
  gradient <- as.numeric(crossprod(prepared$x[positive, , drop = FALSE], w * residual))
  rhs <- as.numeric(crossprod(prepared$x[positive, , drop = FALSE], w * y))
  free_gradient <- function(v) {
    if (mode == "separate") return(v)
    b <- matrix(v, nrow = k)
    c(if (intercept) b[1L, ], rowSums(b[as.integer(intercept) + seq_len(p), , drop = FALSE]))
  }
  stationarity <- max(abs(free_gradient(gradient))) / max(1, abs(free_gradient(rhs)))
  objective <- sum(w * residual^2) / 2
  certified <- all(is.finite(c(beta, objective, stationarity))) && stationarity <= tol
  context <- prepared[c("spec", "coefficient_map", "contrasts", "levels", "center", "scale", "training_rows", "storage", "D_raw")]
  context$version <- 1L
  context$native_training_rows <- prepared$training_rows[positive]
  context$prediction_scope <- "observed population levels"
  context$inference_support <- "Inference is not implemented for this internal baseline adapter"
  structure(list(beta = matrix(beta, ncol = 1L, dimnames = list(prepared$coefficient_map$label, "0")),
    a0 = 0, lambda = 0, objective = objective, certified = certified,
    audit = list(method = "weighted QR with full column rank", rank_tolerance = rank_tol,
      relative_stationarity = stationarity, tolerance = tol, free_parameters = free_parameters,
      scope = "Numerical optimality for an unpenalized Gaussian model; no inferential guarantee"),
    fit_spec = list(model_context = context)), class = "sparsenal_sharing_baseline")
}
