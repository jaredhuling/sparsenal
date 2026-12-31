# Full row rank of the unpenalized design means that every vector of
# linear predictors on the positive weight rows is attainable at zero
# penalty. For indicator components normalize N first, so that the
# smallest coefficient norm is also the smallest norm in the basis.
.free_full_rows <- function(x, N, ok, intercept) {
  if (length(ok) > ncol(N) + intercept || !length(ok)) return(NULL)
  S <- as.matrix(N %*% Matrix::Diagonal(x = 1 / sqrt(Matrix::colSums(N))))
  X <- as.matrix(x[ok, , drop = FALSE])
  B <- .compensated_product(X, S, numeric())
  if (intercept) B <- cbind(B, 1)
  if (!all(is.finite(B))) return(NULL)
  q <- qr(t(B), LAPACK = TRUE)
  R <- qr.R(q)
  if (!isTRUE(rcond(R) > sqrt(.Machine$double.eps))) return(NULL)
  # Verify a numerical right inverse on the original design. This
  # guards against a spurious rank due to cancellation in X N.
  inv <- qr.Q(q) %*% backsolve(R, diag(length(ok))[q$pivot, , drop = FALSE],
                             transpose = TRUE)
  b <- S %*% inv[seq_len(ncol(S)), , drop = FALSE]
  a <- if (intercept) inv[nrow(inv), ] else numeric()
  if (!all(is.finite(inv))) return(NULL)
  # Bound roundoff as for a plain dot product, even though the
  # verification uses compensated dot products. Require ||I - B V||_inf
  # strictly below one, which implies surjectivity of B.
  err <- .compensated_product(X, b, a) - diag(length(ok))
  if (!all(is.finite(err)) || max(rowSums(abs(err))) > sqrt(.Machine$double.eps))
    return(NULL)
  magnitude <- abs(X) %*% abs(b)
  if (intercept) magnitude <- .sweep_cols(magnitude, abs(a), "+")
  bound <- 8 * .Machine$double.eps * (ncol(X) + 1) * max(rowSums(magnitude))
  if (!isTRUE(bound < 0.5)) return(NULL)
  list(full = TRUE, b = b, ok = ok)
}

# Given full row rank, set the change in the linear predictor to
# -1 at the zeros and zero elsewhere (or +1 at binary successes).
# Offsets do not enter this recession direction.
.free_check_existence <- function(full, y, code) {
  y <- y[full$ok]
  if (code == 3L && all(y %in% c(0, 1)))
    stop("The unpenalized directions separate the two classes. No finite logistic fit exists.",
         call. = FALSE)
  if (code == 7L && any(y == 0))
    stop(paste("The unpenalized directions can reduce the Poisson means at all zero counts",
               "without changing the other means. No finite Poisson fit exists."), call. = FALSE)
  invisible(NULL)
}

# The true Gaussian minimum is zero, also for MCP since the penalty
# vanishes on ker(D). At a positive computed objective the zero dual
# gives relative gap one (for MCP, the touching convex model at D b = 0).
# Keep a computed interpolant only if it improves the entire path.
.free_interpolant <- function(full, fields, spec, data) {
  if (any(fields$lambda <= 0) || !is.null(fields[["dual"]]) || !is.null(fields[["z"]]) ||
      !all(is.finite(fields$beta)) || !isTRUE(all(fields$a0 == 0))) return(NULL)
  canonical <- stats::gaussian()
  if (!.native_family_callback_matches(spec$family$linkinv, canonical$linkinv) ||
      !.native_family_callback_matches(spec$family$dev.resids, canonical$dev.resids)) return(NULL)
  n <- length(data$y)
  w <- spec$weights %||% rep(1, n)
  y <- data$y[full$ok]
  off <- (spec$offset %||% numeric(n))[full$ok]
  X <- as.matrix(data$x[full$ok, , drop = FALSE])
  solve_free <- function(v) as.numeric(.compensated_product(full$b, matrix(v), numeric()))
  error <- function(b) drop(.compensated_product(X, matrix(b), numeric())) + off - y
  b <- solve_free(y - off)
  r <- error(b)
  b <- b - solve_free(r)
  r <- error(b)
  wr <- w[full$ok] * r
  score <- sqrt(sum(crossprod(X, wr)^2))
  rss <- sum(w[full$ok] * r^2)
  if (isTRUE(rss == 0) && any(r != 0)) return(NULL)
  if (!all(is.finite(c(b, r, score, rss))) || score > spec$tol ||
      max(abs(r)) > sqrt(.Machine$double.eps) * max(abs(c(y, off))) ||
      !isTRUE(all(.free_contrasts(fields$D, b) == 0))) return(NULL)
  # The old squared error alone is a lower bound on its objective.
  old <- .compensated_product(X, as.matrix(fields$beta), numeric()) + off - y
  if (!all(is.finite(old)) || any(colSums(w[full$ok] * old^2) < rss)) return(NULL)
  nlambda <- length(fields$lambda)
  fields$beta <- matrix(b, length(b), nlambda, dimnames = dimnames(fields$beta))
  fields$df <- if (is.null(fields$d.groups)) colSums(abs(fields$beta) > 1e-10) else
    .groupfused_df(fields$D, fields$beta, spec$penalty == "groupfused")
  fields$kkt <- rep(score, nlambda)
  if (!is.null(fields$kkt_stationarity)) {
    fields$kkt_stationarity <- fields$kkt
    fields$kkt_complementarity <- fields$kkt_feasibility <- numeric(nlambda)
  }
  name <- if (is.null(fields$local_gap)) "gap" else "local_gap"
  fields[[name]] <- rep(as.numeric(rss > 0), nlambda)
  fields$converged <- fields[[name]] <= spec$tol
  fields$polished <- rep(TRUE, nlambda)
  fields$deviance <- NULL
  fields
}
