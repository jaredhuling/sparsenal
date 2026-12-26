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

# The penalty and the design for the rows at hand. w sums to n.
.terms_setup <- function(terms, other, x, w, standardize, mcp) {
  if (!is.logical(standardize) || length(standardize) != 1L || is.na(standardize))
    stop("standardize must be TRUE or FALSE", call. = FALSE)
  s <- standardize_inputs(x, numeric(nrow(x)), TRUE, w)
  X <- unname(.sweep_cols(x, as.numeric(s$center), "-"))
  op <- .resolve_terms(terms, colnames(x), ncol(x), if (standardize) as.numeric(s$scale) else rep(1, ncol(x)), X, w,
                       standardize, other, mcp)
  if (!identical(op$from, seq_len(ncol(x)))) X <- X[, op$from, drop = FALSE]
  op$size <- sqrt(colSums((w %||% 1) * X^2))
  if (!any(op$size > 0)) stop("all columns of x are constant", call. = FALSE)
  op$inner <- .terms_basis(X, op$D, op$id, op$w, w, mcp)
  X <- op$inner$X %||% X
  D <- op$inner$D
  # With a mean squared column norm of 1 (per observation), the concavity of
  # the inner fits is 1 / gamma in the units of the rows of D.
  op$k <- sqrt(sum((w %||% 1) * X^2) / (nrow(X) * ncol(X)))
  X <- X / op$k
  # Combinations of coefficients that the penalty leaves free must be
  # determined by the data.
  N <- .sparse_null_basis(D[op$w[op$id] > 0, , drop = FALSE])
  if (!is.null(N) && ncol(N) > 0L) {
    # A combination of the columns is zero when its norm is at rounding level
    # relative to the columns in it.
    r <- if (is.null(w)) 1 else sqrt(w)
    rank <- if (ncol(N) >= nrow(X)) -1L else {
      Z <- as.matrix((r * X) %*% N)
      size <- sqrt(as.numeric(Matrix::crossprod(N^2, colSums((r * X)^2))))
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
.terms_basis <- function(X, D, id, w, obs, mcp) {
  D <- .as_dgC_matrix(D, allow_empty_rows = TRUE)
  same <- list(X = NULL, D = D, w = w, T = NULL)
  if (nzchar(Sys.getenv("SSNAL_NO_TERMS_BASIS"))) return(same)
  R <- methods::as(D, "RsparseMatrix"); m <- nrow(D); p <- ncol(D)
  count <- diff(R@p); total <- as.numeric(Matrix::rowSums(D)); most <- as.numeric(Matrix::rowSums(abs(D)))
  simple <- count <= 1L | (count == 2L & abs(total) <= 1e-12 * most)
  if (all(simple)) return(same)
  # Terms that share neither columns nor groups of rows are separate components.
  part <- seq_len(p)
  smallest <- function(v, by, size, none) { out <- rep(none, size); o <- order(v, decreasing = TRUE); out[by[o]] <- v[o]; out }
  row_of <- rep(seq_len(m), count)
  repeat {
    of_row <- smallest(part[R@j + 1L], id[row_of], max(id), 0L)[id]
    new <- pmin(part, smallest(of_row[D@i + 1L], rep(seq_len(p), diff(D@p)), p, p))
    if (identical(new, part)) break
    part <- new
  }
  root <- sqrt(obs %||% rep(1, nrow(X)))
  X_new <- X; w_new <- w; pieces <- list()
  for (k in unique(of_row[!simple])) {
    rows <- which(of_row == k); cols <- which(part == k); q <- length(rows)
    if (q > length(cols) || length(cols) > 2000L || any(w[id[rows]] <= 0)) next
    A <- as.matrix(D[rows, cols, drop = FALSE])
    f <- qr(t(A), tol = 1e-12)
    if (f$rank < q) next
    Q <- qr.Q(f, complete = TRUE)
    B <- Q[, seq_len(q), drop = FALSE] %*% backsolve(qr.R(f)[seq_len(q), seq_len(q), drop = FALSE], diag(q)[f$pivot, , drop = FALSE], transpose = TRUE)
    if (!all(is.finite(B)) || max(abs(A %*% B - diag(q))) > 1e-6) next
    XB <- X[, cols, drop = FALSE] %*% B
    if (length(cols) > q) {
      N <- Q[, -seq_len(q), drop = FALSE]
      f <- qr(root * (X[, cols, drop = FALSE] %*% N), tol = 1e-9)
      if (f$rank < ncol(N)) next
      B <- B - N %*% qr.coef(f, root * XB)
      N <- N %*% backsolve(qr.R(f), diag(ncol(N)))[order(f$pivot), , drop = FALSE] * sqrt(nrow(X))
      B <- cbind(B, N)
      XB <- X[, cols, drop = FALSE] %*% B
    }
    # A combination without observations is zero up to rounding.
    size <- sqrt(colSums(X[, cols, drop = FALSE]^2) %*% B^2)
    XB[, sqrt(colSums(XB^2)) <= 1e-11 * size] <- 0
    # The lasso does not change when a row and its weight are scaled together.
    scale <- if (mcp) rep(1, q) else w[id[rows]]
    B[, seq_len(q)] <- sweep(B[, seq_len(q), drop = FALSE], 2L, scale, "/")
    XB[, seq_len(q)] <- sweep(XB[, seq_len(q), drop = FALSE], 2L, scale, "/")
    X_new[, cols] <- XB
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

# Coefficients of x from those of its repeated columns.
.terms_result <- function(fit, unit, op, x_names, cox = FALSE) {
  beta <- as.matrix(fit$beta)
  if (!is.null(op$inner$T)) beta <- as.matrix(op$inner$T %*% beta)
  if (!is.null(fit$group.weights)) fit$group.weights <- op$w
  # MCP fits can leave rounding error in place of a zero. A coefficient is set
  # to zero when its contribution is at rounding level relative to the largest.
  # The coefficient of a column of zeros, such as a level without observations,
  # follows from the penalty and is compared on the scale of the other columns.
  effect <- abs(beta) * ifelse(op$size > 0, op$size, max(op$size))
  beta[effect < rep(1e-10 * apply(effect, 2L, max), each = nrow(beta))] <- 0
  beta <- beta / op$k
  if (anyDuplicated(op$from)) fit$latent <- beta                 # one row for each column of the repeated design
  if (!identical(op$from, seq_along(op$center)))
    beta <- as.matrix(Matrix::sparseMatrix(i = op$from, j = seq_along(op$from), x = 1,
                                           dims = c(length(op$center), length(op$from))) %*% beta)
  fit <- .direct_overlap_result(fit, unit, list(scale = 1, center = numeric(ncol(op$X))), NULL)
  dimnames(beta) <- if (is.null(x_names) && !cox) NULL else list(x_names, NULL)
  fit$beta <- beta
  fit$df <- as.integer(colSums(abs(beta) > 1e-8))
  if (!is.null(fit$a0)) fit$a0 <- fit$a0 - as.numeric(crossprod(beta, op$center))
  fit$terms <- op$terms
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
  x <- .validate_x(x)
  family <- args[["family"]] %||% "gaussian"
  if (is.character(family) && family[1L] %in% c("negbin", "mgaussian"))
    stop("terms are available for the Gaussian, binomial (logit), Poisson (log) and Cox models", call. = FALSE)
  spec <- glm_family_spec(family)
  if (!spec$fallback && !spec$code %in% c(0L, 3L, 7L))
    stop(sprintf("terms are available for the Gaussian, binomial (logit), Poisson (log) and Cox models; got %s with the %s link",
                 spec$family$family, spec$family$link), call. = FALSE)
  gaussian <- spec$code == 0L
  y <- .validate_y(args[["y"]], .family_name(family))
  n <- nrow(x)
  if (length(y) != n)
    stop(sprintf("length(y) = %d does not match the number of rows of x = %d", length(y), n), call. = FALSE)
  obs <- .validate_observation_args(args[["weights"]], args[["offset"]], n)
  w <- obs$weights
  if (!is.null(w)) w <- w * n / sum(w)
  standardize <- args[["standardize"]] %||% TRUE
  other <- .terms_other(args[["other"]])
  op <- .terms_setup(args[["terms"]], other, x, w, standardize, mcp)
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
  inner <- args[!names(args) %in% c("x", "y", "penalty", "terms", "other", "standardize", "gamma", "gamma_scale", "weights",
                                    "offset", "lambda", "D", "d.groups", "d.weights", "groups", "group.weights", "alpha",
                                    "overlap", "penalty.factor", "warm_beta", "lambda0", "lambda1", "theta", "tau", "sieve",
                                    "glm_method", "sgl_inner")]
  inner <- c(list(x = op$X, y = y - ybar, penalty = penalty, D = op$inner$D / op$k, d.groups = op$id,
                  group.weights = .terms_weights(op)), inner,
             if (mcp) list(gamma = gamma / curvature),
             if (!is.null(args[["lambda"]])) list(lambda = n * args[["lambda"]]), if (!is.null(w)) list(weights = w),
             if (!gaussian && !is.null(obs$offset)) list(offset = obs$offset))
  fit <- withCallingHandlers(do.call(.sparsenal_fit, inner, quote = TRUE), warning = function(e)
    if (grepl("did not reach", conditionMessage(e), fixed = TRUE)) invokeRestart("muffleWarning"))
  fit <- .terms_result(fit, 1 / n, op, colnames(x))
  if (gaussian) fit$a0 <- ybar + fit$a0
  fit$standardize <- standardize; fit$other <- other; fit$call <- call
  if (mcp) { fit$gamma <- gamma; if (!gaussian) fit$gamma_effective <- gamma / curvature }
  fs <- fit$fit_spec
  user <- list(terms = args[["terms"]], other = other, standardize = standardize, weights = obs$weights, offset = obs$offset,
               gamma = gamma, gamma_scale = args[["gamma_scale"]][1L] %||% "curvature", lambda = fit$lambda,
               intercept = TRUE, D = NULL, d.groups = NULL, group.weights = NULL)
  fs[names(user)] <- user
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
