# Tuning lambda for Gaussian and Poisson denoising (x = NULL), where row-fold CV has no
# meaning: every observation is its own coefficient.
#
# Data thinning (method = "thin"). With y = mu + eps, eps ~ N(0, sigma^2 I),
# draw e_k ~ N(0, sigma^2 / K I) independently, k = 1..K, and set
# y_k = y / K + e_k - mean_j(e_j). The y_k sum to y, each is N(mu / K, sigma^2 / K)
# and, being jointly Gaussian with zero cross-covariance (sigma^2 / K^2 from y / K
# against -sigma^2 / K^2 from the shared mean of the e_j), they are independent
# given mu. Fold k trains on K / (K - 1) (y - y_k) ~ N(mu, sigma^2 K / (K - 1)),
# every vertex and row of D retained, and tests against K y_k ~ N(mu, K sigma^2),
# independent of the training data, so the held-out squared error equals the
# error against mu plus a constant in lambda. The selected lambda is tuned for
# noise sd sigma sqrt(K / (K - 1)); it is mapped to the full-data noise level by
# sqrt((K - 1) / K), which is exact when the best lambda is proportional to the
# noise sd, and rounded to the nearest grid value. With an estimate in place of
# sigma the cross-covariance is (sigma^2 - sigma_hat^2) / K^2: an underestimate
# correlates training and test noise and the selection undersmooths.
#
# Gaussian offsets. With the identity link the model is y = o + mu + eps, so
# y - o = mu + eps is the offset-free problem; cv.sparsenal() tunes y - o, and
# every quantity above (sigma_hat, the thinned parts, the selection) is that of
# y - o. The returned fit is the fit to y - o.
#
# Poisson thinning (family = poisson(log), penalty = "genlasso", gamma = 0).
# Model: y_i ~ Poisson(mu_i) independently, mu_i = exp(o_i + u_i), o the offset
# (default 0) and u = a0 1 + beta the log rate, with D 1 = 0.
#
# (1) The parts. Given y_i, draw (y_i1, ..., y_iK) ~ Multinomial(y_i; 1/K, ..., 1/K).
# For nonnegative integers t_1, ..., t_K with sum t = sum_k t_k,
#   P(y_i1 = t_1, ..., y_iK = t_K) = P(y_i = t) P(parts = t_. | y_i = t)
#     = [exp(-mu_i) mu_i^t / t!] [t! / (t_1! ... t_K!)] K^(-t)
#     = prod_k exp(-mu_i / K) (mu_i / K)^(t_k) / t_k!,
# using exp(-mu_i) = prod_k exp(-mu_i / K) and mu_i^t K^(-t) = prod_k (mu_i / K)^(t_k).
# The joint pmf factorizes, so the y_ik are independent Poisson(mu_i / K) given
# mu, and sum_k y_ik = y_i by construction. Unlike the Gaussian case no noise
# level enters, so the split is exact. This is the Poisson decomposition of
# Leiner, Duan, Wasserman and Ramdas (2025, "Data fission: splitting a single
# data point", JASA 120, 135-146), applied K - 1 times: the multinomial is drawn
# sequentially as y_i1 ~ Bin(y_i, 1/K), y_i2 ~ Bin(y_i - y_i1, 1/(K - 1)), ...,
# with y_iK the remainder, which has the same distribution.
#
# (2) Training. Fold k fits y - y_k, whose coordinates are independent
# Poisson(c mu_i) with c = (K - 1) / K (a sum of K - 1 independent
# Poisson(mu_i / K)), with offset o + log(c). Its mean model is
# exp(o_i + log(c) + u_i) = c mu_i, so u keeps the meaning of the full-data log
# rate and every coordinate and every row of D is retained.
#
# (3) Testing. y_k is independent of y - y_k given mu, with E[y_ik] = mu_i / K.
# A training fit u_hat predicts it by m_i = exp(o_i + u_hat_i) / K, the training
# mean divided by K - 1. The held-out Poisson deviance
#   dev(y_k, m) = 2 sum_i [y_ik log(y_ik / m_i) - (y_ik - m_i)]
# has expectation over y_k, given the training data,
#   2 sum_i [m_i - (mu_i / K) log m_i] + (terms free of m)
#   = (2 / K) sum_i [mu_hat_i - mu_i log mu_hat_i] + (terms free of mu_hat),
# with mu_hat_i = exp(o_i + u_hat_i). Up to the factor 2 / K and a constant this
# is the Poisson Kullback-Leibler risk of mu_hat against mu (minimized at
# mu_hat = mu), so the thinned deviance is an unbiased estimate of that risk, up
# to a constant in lambda, for the fit tuned on y - y_k. cvm is the mean of
# dev(y_k, m) / p over folds (per-coordinate, on the scale of y_k).
#
# (4) The lambda map. sparsenal's Poisson x = NULL objective has no 1/n
# (glm_genlasso_solve.h: (1/2) deviance + lambda ||D u||_1). Up to constants
# free of u, the half deviance is sum_i [exp(o_i + u_i) - y_i (o_i + u_i)]. For
# the training problem with data y~ = y - y_k, offset o + log(c), lambda_tr:
#   sum_i [c exp(o_i + u_i) - y~_i (o_i + log c + u_i)] + lambda_tr ||D u||_1
#   = c { sum_i [exp(o_i + u_i) - (y~_i / c) u_i] + (lambda_tr / c) ||D u||_1 } + const,
# which is c times the full-data-scale objective for data y~ / c with offset o
# and penalty lambda_tr / c (the term (y~_i / c) o_i is free of u). The two have
# the same minimizer, exactly: lambda_tr on the training data equals
# lambda_tr / c on a full-scale problem whose response y~ / c has mean mu but
# variance mu / c, a dispersion phi = 1 / c = K / (K - 1).
# The remaining step is approximate and is the one the Gaussian map makes. Near
# the solution the problem is the IRLS working problem
# (1/2) sum_i w_i (z_i - u_i)^2 + lambda ||D u||_1 with w_i = mu_i, whose
# standardized working noise sqrt(w_i)(z_i - u_i) has variance phi. If the best
# lambda is proportional to that noise sd, the best lambda at phi = 1 is
# sqrt(c) times the best at phi = 1 / c. Hence
#   lambda_full = (lambda_tr / c) sqrt(c) = lambda_tr sqrt(K / (K - 1)),
# rounded to the nearest eligible grid value. The factor 1 / c is exact; the
# sqrt(c) is the proportionality assumption, which holds for the
# universal-threshold scaling lambda ~ sigma sqrt(2 log p) and is otherwise a
# heuristic. Note the direction: the Gaussian map sqrt((K - 1) / K) shrinks
# lambda because there the training response is rescaled to mean mu, so only the
# noise inflation acts; here the counts are left unscaled (so they stay
# integers) and the loss scale c dominates.
#
# SURE (method = "sure", fused lasso only): ||y - beta||^2 + 2 sigma^2 df - p sigma^2,
# with df the number of fused regions. For the generalized lasso with X = I the
# degrees of freedom are E[nullity(D_{-B})], B the boundary set of the dual
# (Tibshirani and Taylor, 2011; 2012, Annals of Statistics 40, equation 4),
# which for a graph incidence D is the expected number of fused groups; the
# fitted differences identify B except on a null set of y.

# Noise sd from the rows of D: sigma_hat = MAD of (D y)_i / ||D_i||, centered
# at zero, which is consistent when D annihilates constants and most rows of D
# carry no jump. Jumps inflate it, the safer direction for both selectors.
.denoise_sigma <- function(y, D) {
  rn <- sqrt(Matrix::rowSums(D^2))
  keep <- rn > 0
  r <- as.numeric(D %*% y)[keep] / rn[keep]
  s <- stats::mad(r, center = 0)
  if (!is.finite(s) || s <= 0)
    stop("sigma could not be estimated from the differences D y (more than half are zero); supply sigma.",
         call. = FALSE)
  s
}

# Endpoints of the rows of an incidence-type D (two nonzeros of equal magnitude
# and opposite sign), or NULL when some row is not of that form.
.incidence_edges <- function(D) {
  Dc <- methods::as(D, "TsparseMatrix")
  i <- Dc@i + 1L; j <- Dc@j + 1L; v <- Dc@x
  keep <- v != 0; i <- i[keep]; j <- j[keep]; v <- v[keep]
  if (!length(i) || any(tabulate(i, nbins = nrow(D)) != 2L)) return(NULL)
  o <- order(i, v); i <- i[o]; j <- j[o]; v <- v[o]
  neg <- seq(1L, length(i), by = 2L); pos <- neg + 1L
  if (any(v[neg] >= 0) || any(v[pos] <= 0) ||
      any(abs(v[neg] + v[pos]) > 1e-12 * pmax(abs(v[neg]), abs(v[pos])))) return(NULL)
  list(from = j[neg], to = j[pos])
}

# K thinned parts of y (see the header): Gaussian with noise sd sigma, or
# Poisson by a multinomial split of each count, drawn as sequential binomials.
.thin_pieces <- function(y, K, sigma = NULL, family = "gaussian") {
  if (length(K) != 1L || !is.finite(K) || K != as.integer(K) || K < 2L)
    stop("nfolds (the number of thinning parts) must be an integer of at least 2", call. = FALSE)
  K <- as.integer(K)
  if (identical(family, "poisson")) {
    rest <- as.numeric(y)
    P <- matrix(0, length(y), K)
    for (k in seq_len(K - 1L)) {
      P[, k] <- stats::rbinom(length(y), rest, 1 / (K - k + 1L))
      rest <- rest - P[, k]
    }
    P[, K] <- rest
    return(P)
  }
  E <- matrix(stats::rnorm(length(y) * K, sd = sigma / sqrt(K)), length(y), K)
  y / K + (E - rowMeans(E))
}

# Shape grid for structured TWIN: tau = c sigma_hat. In a development study
# (chains, grids, k-NN graphs at p near 300) the selected c ranged over this grid,
# tuning tau improved the median error against the best (tau, lambda) from 1.4-2.0
# times to 1.1-1.6 times, and the largest values approach the fused lasso.
.twin_tau_multipliers <- c(0.5, 1, 1.5, 2, 3, 4, 6, 8, 12)

# Default multiplier for a single sparsenal() fit of structured TWIN: c = 6 had
# the best median error relative to the best (tau, lambda) over the same designs
# (1.31 against 1.24 for the full search), and its median error never exceeded
# the thinning-tuned fused lasso's in any design.
.twin_tau_default_multiplier <- 6

.sparsenal_session <- new.env(parent = emptyenv())
.struct_twin_tau_message <- function(tau) {
  if (isTRUE(.sparsenal_session$twin_tau_message)) return(invisible(NULL))
  .sparsenal_session$twin_tau_message <- TRUE
  message(sprintf(paste0("Structured TWIN: tau not supplied, so tau = 6 * sigma_hat = %.3g (in the units of D beta). ",
                         "cv.sparsenal(x = NULL, ...) tunes tau together with lambda. This message is shown once per session."),
                  tau))
}

# Record the x = NULL offset on a tuning result: a Gaussian offset was
# subtracted from y before tuning (gaussian_offset); a Poisson offset entered
# the full and fold fits (poisson_offset). NULL leaves the object unchanged.
.cv_denoise_record_offset <- function(out, gaussian_offset, poisson_offset) {
  if (!is.null(gaussian_offset)) {
    out$workflow_spec$offset <- gaussian_offset
    out$workflow_spec$offset_handling <- "subtracted from y (Gaussian identity); the fit is to y - offset"
  } else if (!is.null(poisson_offset)) {
    out$workflow_spec$offset <- poisson_offset
    out$workflow_spec$offset_handling <- "Poisson log offset; training folds use offset + log((K - 1) / K)"
  }
  out
}

# Joint (tau, lambda) selection for structured TWIN by data thinning: the same
# thinned parts for every tau; tau.min minimizes the smallest eligible thinned
# error, and lambda is then selected and mapped as for a single tau.
.cv_denoise_tau <- function(fit_tau, taus, multipliers, y, D, penalty, nfolds, sigma,
                            parallel, call, capability, requested_method) {
  pieces <- .thin_pieces(y, nfolds, sigma)
  cvs <- lapply(taus, function(tv) .cv_denoise(fit_tau(tv), y, D, penalty, 0, "thin", nfolds, sigma,
                                               parallel, call, capability, requested_method, pieces = pieces))
  best <- vapply(cvs, function(cv) min(cv$cvm, na.rm = TRUE), numeric(1))
  b <- which.min(best)
  out <- cvs[[b]]
  out$tau.min <- taus[b]
  out$tau.grid <- data.frame(tau = taus, multiplier = multipliers, min_cvm = best,
                             lambda.min = vapply(cvs, `[[`, numeric(1), "lambda.min"))
  out$workflow_spec$tau_search <- TRUE
  out
}

.cv_denoise <- function(full, y, D, penalty, gamma, method, nfolds, sigma, parallel, call,
                        capability, requested_method, pieces = NULL, offset = NULL) {
  p <- length(y)
  master <- full$lambda
  nl <- length(master)
  D <- methods::as(methods::as(Matrix::Matrix(D, sparse = TRUE) * 1.0, "CsparseMatrix"), "dgCMatrix")
  poisson <- identical(capability$family, "poisson")
  sigma_source <- "supplied"
  if (poisson) {
    # Poisson thinning is exact and needs no noise level (header, step 1).
    sigma <- NULL; sigma_source <- "not used (Poisson thinning)"
  } else if (is.null(sigma)) {
    sigma <- .denoise_sigma(y, D)
    sigma_source <- "estimated: MAD of (D y)_i / ||D_i||"
  } else if (length(sigma) != 1L || !is.numeric(sigma) || !is.finite(sigma) || sigma <= 0) {
    stop("sigma must be a single positive number", call. = FALSE)
  }
  resolved <- if (poisson) "deviance" else cv_resolve_measure("gaussian", "mse")
  Bfull <- as.matrix(full$beta)

  if (identical(method, "sure")) {
    if (!identical(penalty, "genlasso") || !isTRUE(all.equal(gamma, 0)))
      stop("method = 'sure' is available for the fused lasso (penalty = 'genlasso', gamma = 0) only; ",
           "its degrees of freedom are not the number of fused regions for nonconvex penalties. Use method = 'thin'.",
           call. = FALSE)
    ed <- .incidence_edges(D)
    if (is.null(ed))
      stop("method = 'sure' requires a graph incidence D (each row one +c and one -c entry); use method = 'thin'.",
           call. = FALSE)
    df <- vapply(seq_len(nl), function(j) {
      b <- Bfull[, j]
      fused <- abs(b[ed$to] - b[ed$from]) <= 1e-8 * (1 + max(abs(b)))
      max(.structure_union(p, ed$from[fused], ed$to[fused]))
    }, numeric(1))
    cvm <- (colSums((y - Bfull)^2) + 2 * sigma^2 * df - p * sigma^2) / p
    out <- .cv_build(master, cvm, rep(0, nl), full, resolved, method = "sure", call = call,
                     workflow = list(requested_method = requested_method, actual_method = "sure",
                                     fallback_reason = NULL, capability = capability,
                                     sigma = sigma, sigma_source = sigma_source, df = df))
    out$name <- "SURE estimate of mean squared error"
    return(out)
  }

  if (is.null(pieces)) pieces <- .thin_pieces(y, nfolds, sigma, family = if (poisson) "poisson" else "gaussian")
  K <- ncol(pieces)
  fold_dots <- .fit_spec_selection_args(full)
  fold_dots$weights <- NULL; fold_dots$offset <- NULL
  fold_dots$fdev <- 0; fold_dots$devmax <- 2; fold_dots$dfmax <- -1L
  o <- if (is.null(offset)) rep(0, p) else as.numeric(offset)
  one_fold <- function(k) {
    # Gaussian: train on K / (K - 1) (y - y_k), score K y_k by squared error.
    # Poisson: train on y - y_k with offset o + log((K - 1) / K), score y_k by
    # deviance against exp(o + u_hat) / K (header, steps 2 and 3).
    ytr <- if (poisson) y - pieces[, k] else K / (K - 1) * (y - pieces[, k])
    off_k <- if (poisson) list(offset = o + log((K - 1) / K)) else list()
    fit_k <- do.call(.sparsenal_fit, c(list(x = NULL, y = ytr, penalty = penalty,
                                       family = full$fit_spec$family, lambda = master),
                                  off_k, fold_dots))
    Bk <- as.matrix(fit_k$beta)
    loss <- rep(NA_real_, nl); cert <- rep(FALSE, nl)
    nk <- min(ncol(Bk), nl)
    loss[seq_len(nk)] <- if (poisson) {
      U <- sweep(Bk[, seq_len(nk), drop = FALSE], 2L, fit_k$a0[seq_len(nk)], "+")
      cv_measure(pieces[, k], exp(o + U) / K, "poisson", "deviance")
    } else colMeans((K * pieces[, k] - Bk[, seq_len(nk), drop = FALSE])^2)
    cert[seq_len(nk)] <- fit_k$certified[seq_len(nk)]
    list(loss = loss, certified = cert, diagnostics = fit_k$diagnostics, specification = fit_k$fit_spec)
  }
  use_parallel <- isTRUE(parallel) && requireNamespace("parallel", quietly = TRUE) &&
    .Platform$OS.type != "windows"
  ncores <- if (use_parallel) .cv_fork_count(K) else 1L
  if (ncores < 2L) use_parallel <- FALSE
  folds <- if (use_parallel) {
    fl <- parallel::mclapply(seq_len(K), one_fold, mc.cores = ncores)
    if (any(vapply(fl, inherits, logical(1), what = "try-error"))) { use_parallel <- FALSE; lapply(seq_len(K), one_fold) } else fl
  } else lapply(seq_len(K), one_fold)
  loss <- matrix(vapply(folds, `[[`, numeric(nl), "loss"), nrow = nl)
  fold_certified <- matrix(vapply(folds, `[[`, logical(nl), "certified"), nrow = nl)
  summary <- .cv_weighted_summary(loss, rep(p, K))
  eligible <- full$certified & apply(fold_certified, 1L, all)
  # Gaussian: noise inflation only. Poisson: exact loss rescaling 1 / c times
  # the noise factor sqrt(c), c = (K - 1) / K (header, step 4).
  lambda_map <- if (poisson) sqrt(K / (K - 1)) else sqrt((K - 1) / K)
  out <- .cv_build(master, summary$mean, summary$se, full, resolved, method = "thin", call = call,
                   eligible = eligible, lambda_map = lambda_map,
                   fold_diagnostics = list(certified = fold_certified,
                                           paths = lapply(folds, `[[`, "diagnostics"),
                                           specifications = lapply(folds, `[[`, "specification")),
                   workflow = list(requested_method = requested_method, actual_method = "thin",
                                   fallback_reason = NULL, capability = capability,
                                   sigma = sigma, sigma_source = sigma_source, nfolds = K,
                                   lambda_map = lambda_map, thinned = pieces,
                                   parallel_requested = isTRUE(parallel), parallel_used = use_parallel,
                                   family = if (poisson) "poisson" else "gaussian"))
  out$name <- if (poisson) "Thinned held-out Poisson deviance" else "Thinned held-out mean squared error"
  out
}
