# multipliers = "estimated": the multiplier of each term from one variance per
# term. The model is a ridge regression whose penalty for term t uses the same
# rows D_t and weights W_t as the term,
#
#   e = U a + sum_t X_t b_t + noise,   b_t ~ N(0, s^2 v_t (D_t'W_t^2 D_t)^+),
#
# where U contains the intercept, the columns without a penalty and the
# combinations of columns that D_t leaves free. The v_t maximize the restricted
# likelihood. With n the sum of the observation weights, the multiplier is
#
#   (c r_t / m_t)^h_t / sqrt(1 + n v_t),   h_t = n v_t / (1 + n v_t),
#
# with r_t = rank(D_t), m_t the mean of the penalty of the term for v_t = 1 and
# s = 1, and c = sqrt(2 / pi), for which c r_t / m_t = 1 for lasso(). For large
# v_t this is proportional to r_t / (m_t sqrt(v_t)), the ratio at which the mean
# of the penalty under an exponential prior equals that of the ridge model. For
# v_t = 0 it is 1, the multiplier of the default weights. For other families than the Gaussian, e and the rows of the design are those of
# the weighted least squares problem at the model with U only.
#
# Returns `terms` with these multipliers, scaled to a geometric mean of 1 and
# times those of the user, and a table as the attribute "estimated".
.estimate_multipliers <- function(x, y, family, weights, offset, strata, terms, other, standardize, ties = NULL) {
  if (inherits(terms, "sparsenal_term")) terms <- list(terms)
  if (!isTRUE(standardize %||% TRUE)) stop("multipliers = \"estimated\" requires standardize = TRUE", call. = FALSE)
  x <- .validate_x(x)
  other <- .terms_other(other)
  used <- unique(unlist(lapply(terms, function(t) unlist(lapply(if (is.list(t$columns)) t$columns else list(t$columns), .term_columns, colnames(x), ncol(x))))))
  rest <- setdiff(seq_len(ncol(x)), used)
  all <- terms
  if (length(rest) && other == "penalized") all <- c(all, list(lasso(rest)))
  given <- vapply(all, `[[`, 0, "multiplier")
  on <- which(given > 0)
  if (length(on) < 2L) {
    message("multipliers = \"estimated\" has no effect with a single penalized term")
    return(terms)
  }
  plain <- lapply(all, function(t) { t$multiplier <- 1; if (!is.null(t$direction)) t$direction <- "none"; t })
  problem <- .multiplier_problem(x, plain, on, weights)
  null <- .null_model(problem$U, y, family, weights, offset, strata, ties)
  v <- .term_variances(null, problem)
  signal <- sum(null$w) * v
  a <- (sqrt(2 / pi) * problem$rank / problem$mean)^(signal / (1 + signal)) / sqrt(1 + signal)
  a <- a / exp(mean(log(a)))
  m <- given
  m[on] <- given[on] * a
  for (t in seq_along(terms)) terms[[t]]$multiplier <- m[t]
  if (length(all) > length(terms)) attr(terms, "rest_multiplier") <- m[length(m)]
  attr(terms, "estimated") <- list(multiplier = m, variance = replace(rep(NA_real_, length(m)), on, v), given = given)
  terms
}

# For the terms `on`: the design Z_t with Z_t Z_t' = X_t (D_t'W_t^2 D_t)^+ X_t',
# r_t and m_t; and U, whose first column is the intercept.
.multiplier_problem <- function(x, terms, on, weights) {
  n <- nrow(x)
  w <- if (is.null(weights)) NULL else weights * n / sum(weights)
  s <- standardize_inputs(x, numeric(n), TRUE, w)
  X <- unname(.sweep_cols(x, as.numeric(s$center), "-"))
  op <- .resolve_terms(terms, colnames(x), ncol(x), as.numeric(s$scale), X, w, TRUE, "unpenalized", FALSE)
  term <- integer(length(op$w)); for (t in seq_along(op$blocks)) term[op$blocks[[t]]] <- t
  free <- rep(TRUE, length(op$from)); U <- list(); Z <- list(); rank <- mean <- numeric(length(on))
  columns <- list()
  for (k in seq_along(on)) {
    g <- which(term == on[k]); r <- which(op$id %in% g)
    D <- op$D[r, , drop = FALSE]; id <- match(op$id[r], g); q <- tabulate(id, length(g))
    cols <- which(diff(D@p) > 0L); D <- D[, cols, drop = FALSE]
    columns[[k]] <- cols; free[cols] <- FALSE
    A <- Matrix::crossprod((op$w[g] / sqrt(q))[id] * D)
    if (Matrix::isDiagonal(A)) {
      value <- Matrix::diag(A); vector <- NULL
      XV <- X[, op$from[cols], drop = FALSE]
      size <- as.numeric(D^2 %*% (1 / value))
    } else {
      if (length(cols) > 5000L) stop(sprintf("multipliers = \"estimated\" is limited to terms with at most 5000 columns that are not lasso() or group() terms, not %d", length(cols)), call. = FALSE)
      e <- eigen(as.matrix(A), symmetric = TRUE)
      keep <- e$values > 1e-9 * e$values[1L]
      XV <- X[, op$from[cols], drop = FALSE] %*% e$vectors
      if (!all(keep)) U <- c(U, list(XV[, !keep, drop = FALSE]))
      XV <- XV[, keep, drop = FALSE]; value <- e$values[keep]
      DV <- as.matrix(D %*% e$vectors[, keep, drop = FALSE])
      size <- as.numeric(DV^2 %*% (1 / value))
    }
    Z[[k]] <- XV * rep(1 / sqrt(value), each = n)
    rank[k] <- length(value)
    # the mean of the norm of q independent normal variables, with the average variance in the block
    norm <- sqrt(2) * exp(lgamma((q + 1) / 2) - lgamma(q / 2)) * sqrt(as.numeric(rowsum(size, id, reorder = TRUE)) / q)
    mean[k] <- sum(op$w[g] * norm)
  }
  shared <- unlist(columns)
  if (anyDuplicated(shared)) {
    at <- which(vapply(columns, function(v) any(v %in% shared[duplicated(shared)]), NA))
    stop(sprintf("multipliers = \"estimated\" requires terms without common columns; the terms %s share columns", paste(on[at], collapse = " and ")), call. = FALSE)
  }
  if (any(free)) U <- c(list(X[, op$from[free], drop = FALSE]), U)
  list(Z = Z, U = do.call(cbind, c(list(rep(1, n)), U)), rank = rank, mean = mean)
}

# The model with the columns U only: residuals e and square roots of weights
# of the least squares problem of the next Newton step, whose solution is zero.
.null_model <- function(U, y, family, weights, offset, strata, ties = NULL) {
  n <- nrow(U)
  w <- weights %||% rep(1, n); o <- offset %||% rep(0, n)
  if (identical(family, "cox")) return(.null_cox(U, y, w, o, strata, .cox_ties(ties)))
  spec <- glm_family_spec(family)
  if (spec$fallback || !spec$code %in% c(0L, 3L, 7L))
    stop("multipliers = \"estimated\" is available for the Gaussian, binomial (logit), Poisson (log) and Cox models", call. = FALSE)
  y <- as.numeric(.validate_y(y, .family_name(family)))
  f <- .null_glm(U, y, w, o, switch(as.character(spec$code), "0" = stats::gaussian(), "3" = stats::binomial(), "7" = stats::poisson()))
  if (spec$code == 0L) f$w <- f$w * n / sum(f$w) else f$known <- TRUE
  f
}

.null_glm <- function(U, y, w, o, family) {
  Q <- qr(U, tol = 1e-9)
  U <- U[, Q$pivot[seq_len(Q$rank)], drop = FALSE]
  f <- suppressWarnings(stats::glm.fit(U, y, weights = w, offset = o, family = family, control = list(epsilon = 1e-10, maxit = 100)))
  slope <- family$mu.eta(f$linear.predictors)
  work <- w * slope^2 / family$variance(f$fitted.values)
  list(e = sqrt(work) * (y - f$fitted.values) / slope, w = work, U = U, eta = f$linear.predictors, rank = Q$rank)
}

# The partial likelihood has the same maximum as the Poisson likelihood of the
# events with the cumulative baseline hazard as exposure. With Efron ties the
# d events of one time have a smaller increment of the hazard than the others at risk.
.null_cox <- function(U, y, w, o, strata, ties = "efron") {
  y <- .cox_response(y, nrow(U))
  time <- y$time; event <- y$status
  group <- if (is.null(strata)) rep(1L, length(time)) else match(strata, unique(strata))
  hazard <- function(eta) {
    out <- numeric(length(time)); risk <- w * exp(eta)
    for (g in unique(group)) {
      i <- which(group == g); i <- i[order(time[i])]
      at_risk <- rev(cumsum(rev(risk[i]))); first <- match(time[i], time[i])
      jump <- w[i] * event[i] / at_risk[first]
      last <- length(i) + 1L - match(time[i], rev(time[i]))
      out[i] <- cumsum(jump)[last]
      if (ties == "breslow") next
      tied <- event[i] == 1 & w[i] > 0
      for (at in unique(time[i][tied][duplicated(time[i][tied])])) {
        k <- which(time[i] == at & tied); d <- length(k)
        share <- 1 - (seq_len(d) - 1) / d
        step <- sum(w[i][k]) / d / (at_risk[first[k[1L]]] - (1 - share) * sum(risk[i][k]))
        breslow <- sum(jump[k])
        out[i][k] <- out[i][k] - breslow + sum(share * step)
        later <- time[i] >= at; later[k] <- FALSE
        out[i][later] <- out[i][later] - breslow + sum(step)
      }
    }
    out
  }
  eta <- o
  for (step in 1:50) {
    H <- hazard(eta); use <- H > 0
    f <- .null_glm(U[use, , drop = FALSE], event[use], w[use], (o + log(pmax(H, 1e-300)))[use], stats::poisson())
    new <- o; new[use] <- f$eta - log(H[use]); new[use] <- new[use] - mean((new - o)[use])
    if (max(abs(new - eta)) < 1e-8) break
    eta <- new
  }
  full <- function(v) replace(numeric(length(use)), which(use), v)
  list(e = full(f$e), w = full(f$w), U = U, rank = f$rank, known = TRUE)
}

# Restricted maximum likelihood for the variances v_t. With P the projection
# that removes sqrt(w) U, e and Z_t are replaced by P e and P Z_t, and the
# likelihood is that of N(0, s^2 (I + sum_t v_t Z_t Z_t')) on the complement of
# the span of sqrt(w) U, whose dimension replaces n. s^2 = 1 when the variance
# is a function of the mean (binomial, Poisson and Cox).
.term_variances <- function(null, problem) {
  root <- sqrt(null$w)
  Q <- qr(root * null$U, tol = 1e-9)
  n <- sum(null$w > 0) - Q$rank
  e <- qr.resid(Q, null$e)
  grp <- rep(seq_along(problem$Z), vapply(problem$Z, ncol, 0L))
  Z <- qr.resid(Q, root * do.call(cbind, problem$Z))
  terms <- seq_along(problem$Z)
  known <- isTRUE(null$known)
  columns <- ncol(Z) < nrow(Z)
  if (columns) { G <- crossprod(Z); c <- as.numeric(crossprod(Z, e)); total <- sum(e^2) } else
    K <- lapply(terms, function(t) tcrossprod(Z[, grp == t, drop = FALSE]))
  if (min(dim(Z)) > 5000L) stop("multipliers = \"estimated\" requires at most 5000 observations or at most 5000 columns", call. = FALSE)
  value <- function(th) {
    v <- exp(th)
    if (columns) {
      d <- sqrt(v[grp]); R <- chol(diag(ncol(Z)) + d * t(d * G))
      h <- backsolve(R, backsolve(R, d * c, transpose = TRUE)); q <- total - sum(d * c * h); m <- if (known) 1 else n / q
      left <- diag(chol2inv(R))
      slope <- vapply(terms, function(t) { i <- grp == t; .5 * (sum(1 - left[i]) - m * sum(h[i]^2)) }, 0)
    } else {
      V <- diag(nrow(Z)); for (t in terms) V <- V + v[t] * K[[t]]
      R <- chol(V); inverse <- chol2inv(R); a <- as.numeric(inverse %*% e); q <- sum(e * a); m <- if (known) 1 else n / q
      slope <- vapply(terms, function(t) .5 * v[t] * (sum(inverse * K[[t]]) - m * sum(a * (K[[t]] %*% a))), 0)
    }
    list(value = (if (known) .5 * q else .5 * n * log(q)) + sum(log(diag(R))), slope = slope)
  }
  last <- NULL
  at <- function(th) { if (is.null(last) || !identical(last$th, th)) last <<- c(list(th = th), value(th)); last }
  unit <- 1 / sum(null$w); best <- NULL
  for (start in c(.1, 1)) {
    o <- stats::optim(rep(log(start * unit), length(terms)), function(th) at(th)$value, function(th) at(th)$slope,
                      method = "L-BFGS-B", lower = log(1e-4 * unit), upper = log(100))
    if (is.null(best) || o$value < best$value) best <- o
  }
  exp(best$par)
}

# The argument `multipliers` of sparsenal() and cv.sparsenal(). The terms with
# their estimates replace the terms of the call.
.multiplier_arguments <- function(args) {
  choice <- args[["multipliers"]] %||% "fixed"
  args <- args[names(args) != "multipliers"]
  if (!is.character(choice) || length(choice) != 1L || !choice %in% c("fixed", "estimated"))
    stop("multipliers must be \"fixed\" or \"estimated\"; the multiplier of a term is given in the term, as in lasso(z, multiplier = 2)", call. = FALSE)
  if (choice == "fixed") return(args)
  if (is.null(args[["terms"]]))
    stop("multipliers = \"estimated\" requires terms, or a formula with at least one term lasso(), group(), fuse() or hierarchy()", call. = FALSE)
  if (methods::is(args[["x"]], "sparseMatrix")) stop("terms require a dense x; convert with as.matrix(x)", call. = FALSE)
  if (!is.null(args[["y"]])) args$terms <- .estimate_multipliers(args[["x"]], args[["y"]], args[["family"]] %||% "gaussian", args[["weights"]],
    args[["offset"]], args[["strata"]], args[["terms"]], args[["other"]], args[["standardize"]],
    args[["ties"]])
  args
}

# The terms with the multipliers of the user.
.given_multipliers <- function(terms) {
  given <- attr(terms, "estimated")$given
  for (t in seq_along(terms)) terms[[t]]$multiplier <- given[t]
  attr(terms, "estimated") <- attr(terms, "rest_multiplier") <- NULL
  terms
}

# One row per term for summary().
.multiplier_table <- function(fit, text, lambda) {
  e <- attr(fit$terms, "estimated")
  if (is.null(e)) return(NULL)
  on <- e$given > 0
  data.frame(term = text[seq_along(on)][on], multiplier = e$multiplier[on], tuning = lambda * e$multiplier[on], variance = e$variance[on])
}
