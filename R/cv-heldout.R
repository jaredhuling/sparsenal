# Fixed per-fold costs of exact K-fold cross-validation. None of
# these changes is meant to change a result: each repeats the operations of
# the code it replaces (on this platform, results were identical in every
# case tested), and SSNAL_CV_NATIVE_OVERHEAD=0 restores that code.
#
#   1. Held-out losses (.cv_fold_loss): on a dense x the held-out linear
#      predictors are formed by R's BLAS from the held-out rows of the
#      columns in use, gathered natively (src/cv_heldout.cpp), instead of
#      copying and validating the held-out rows of x in R; the inverse link
#      and the pointwise loss are native, and the weighted mean is R's.
#   2. Training rows (.cv_fold_design): a dense design reaches sparsenal() as
#      the full matrix with the training row index. The coordinate penalties
#      standardize straight from it (dense_standardize_cpp with `rows`), so the
#      training rows are never copied; any other use of the design inside the
#      fit materializes them (x[rows, ]) on first use, so the arithmetic is
#      unchanged.
#   3. Threaded folds (R/cv-threads.R) replay a fold's R code once per round;
#      the training design and its standardization are kept in the fold's
#      thread state, so each fold subsets and standardizes once, and the
#      recorded native arguments are the same objects in every round.

# The off switch: SSNAL_CV_NATIVE_OVERHEAD=0 restores the earlier code.
.cv_overhead_native <- function() !identical(Sys.getenv("SSNAL_CV_NATIVE_OVERHEAD"), "0")

# Penalties whose dense fits read the training rows only through the shared
# standardization (R/utils-standardize.R) and the result constructor.
.cv_fold_rows_penalties <- c("lasso", "mcp", "ssl", "twin.a", "twin.b")

# A level is present in every training set if its positive weight
# observations belong to at least two folds. Include the reference level.
.cv_absent_level <- function(x, foldid, weights) {
  keep <- if (is.null(weights)) rep(TRUE, x$n) else weights > 0
  id <- foldid[keep]
  for (b in x$blocks) {
    level <- b$level[keep]
    k <- length(b$cols) + is.null(b$value)
    first <- id[match(seq_len(k), level)]
    if (any(tabulate(level[id != first[level]], k) == 0L)) return(TRUE)
  }
  FALSE
}

# Training design of fold `train` (logical). The index form is used for a
# dense double x on the native engine of the penalties above; otherwise
# x[train, ], kept in the fold's thread state when the fold runs on threads.
.cv_fold_design <- function(x, train, penalty, engine = "cpp") {
  if (inherits(x, "sparsenal_indexed_formula")) {
    # Retain the full factor coding. An absent training level needs the
    # original rank and penalty rules, including the omitted reference.
    x$n <- sum(train)
    x$U <- x$U[train, , drop = FALSE]
    x$blocks <- lapply(x$blocks, function(b) {
      b$level <- b$level[train]
      if (!is.null(b$value)) b$value <- b$value[train]
      b
    })
    if (x$n < 4 * length(x$titles) ||
        any(vapply(x$blocks, function(b) any(tabulate(b$level, length(b$cols) + is.null(b$value)) == 0L), NA)))
      return(.terms_expand(x))
    return(x)
  }
  native <- .cv_overhead_native()
  st <- if (native) .cvt$current else NULL
  if (!is.null(st) && !is.null(st$fold_x)) return(st$fold_x)
  out <- if (native && is.matrix(x) && is.double(x) && penalty %in% .cv_fold_rows_penalties &&
             identical(tolower(engine[1]), "cpp"))
    structure(list(x = x, rows = which(train), cache = new.env(parent = emptyenv())),
              class = "sparsenal_fold_rows")
    else x[train, , drop = FALSE]
  if (!is.null(st)) st$fold_x <- out
  out
}

# The training rows as a matrix: x[train, , drop = FALSE], formed once.
.cv_fold_rows_x <- function(fr) {
  if (is.null(fr$cache$x)) fr$cache$x <- fr$x[fr$rows, , drop = FALSE]
  fr$cache$x
}

# dimnames of x[rows, , drop = FALSE].
.cv_fold_rows_dimnames <- function(fr) {
  dn <- dimnames(fr$x)
  if (is.null(dn)) return(NULL)
  if (!is.null(dn[[1L]])) dn[1L] <- list(dn[[1L]][fr$rows])
  dn
}

# dense_standardize_cpp on the training rows, as on x[rows, ]. A fold on
# threads keeps the result for its later rounds (same arguments, same object).
.cv_fold_rows_standardize <- function(fr, weights, standardize, row_mult, design_div) {
  key <- list(weights, standardize, row_mult, design_div)
  st <- .cvt$current
  if (!is.null(st) && !is.null(st$fold_std) && identical(st$fold_std$key, key))
    return(st$fold_std$value)
  out <- dense_standardize_cpp(fr$x, weights, standardize, row_mult, design_div, rows = fr$rows)
  dn <- .cv_fold_rows_dimnames(fr)
  if (!is.null(dn)) dimnames(out$X) <- dn
  cn <- colnames(fr$x)
  if (is.null(weights) && !is.null(cn)) {
    names(out$center) <- cn
    if (standardize) names(out$scale) <- cn
  }
  if (!is.null(st)) st$fold_std <- list(key = key, value = out)
  out
}

# Link and measure codes of src/cv_heldout.cpp for a fold fit, or NULL when
# the native loss does not cover them (the R code is used).
.cv_heldout_codes <- function(fit, family, type.measure) {
  fam <- cv_family_name(family)
  link <- if (is.null(fit$link)) {
    if (!identical(fam, "gaussian")) return(NULL)
    0L
  } else {
    ff <- fit$fit_spec$family %||% get(fit$family, envir = asNamespace("stats"))(fit$link)
    ref <- switch(paste(fit$family, fit$link), "binomial logit" = stats::binomial(),
                  "poisson log" = stats::poisson(), NULL)
    if (is.null(ref) || !.native_family_callback_matches(ff$linkinv, ref$linkinv)) return(NULL)
    if (identical(fit$family, "binomial")) 1L else 2L
  }
  measure <- switch(type.measure,
    mse = 0L, mae = 1L,
    deviance = switch(fam, gaussian = 0L, binomial = 2L, poisson = 3L, NULL),
    class = if (identical(fam, "binomial")) 4L else NULL,
    NULL)
  if (is.null(measure)) return(NULL)
  # The loss follows the cv family; the prediction follows the fit.
  if (measure == 2L && link != 1L) return(NULL)
  if (measure == 3L && link != 2L) return(NULL)
  if (measure == 4L && link != 1L) return(NULL)
  c(link = link, measure = measure)
}

# Held-out losses of a fold fit: the vector cv_measure(y[test], predict(fit,
# x[test, ], type = "response", newoffset = offset[test]), family, measure,
# weights[test]) returns, or NULL when that code must run (the switch is off,
# options(matprod) is not "default", the measure or link is not covered, or a
# coefficient is not finite). On a dense x the product is formed natively by
# R's BLAS from the held-out rows of the columns .xbeta uses, with the
# arguments of R's own %*% (src/cv_heldout.cpp); on a sparse x it is .xbeta
# itself. The pointwise loss is native and the weighted mean is cv_measure's.
.cv_fold_loss_native <- function(fit, x, test, y, offset, weights, family, type.measure) {
  if (!.cv_overhead_native() || !identical(getOption("matprod"), "default")) return(NULL)
  if (isTRUE(fit$fit_spec$free_recovery)) return(NULL)  # use compensated predictions
  codes <- .cv_heldout_codes(fit, family, type.measure)
  if (is.null(codes)) return(NULL)
  sparse <- methods::is(x, "sparseMatrix")
  if (!(is.matrix(x) && is.double(x)) && !(sparse && inherits(x, "dgCMatrix"))) return(NULL)
  if (!is.null(fit$fit_spec$capability) && !isTRUE(fit$fit_spec$capability$predict)) return(NULL)
  beta <- fit$beta
  if (!is.matrix(beta) || !is.double(beta) || nrow(beta) != ncol(x) || !is.double(fit$a0) ||
      length(fit$a0) != ncol(beta) || any(!is.finite(beta)) || any(!is.finite(fit$a0))) return(NULL)
  yt <- as.numeric(y[test])
  w <- if (is.null(weights)) rep(1, length(yt)) else as.numeric(weights[test])
  if (anyNA(w) || any(!is.finite(w)) || any(w < 0) || sum(w) <= 0) return(NULL)
  xb <- if (sparse) .xbeta(x[test, , drop = FALSE], beta) else {
    .cv_dense_product(x, which(test), beta)
  }
  if (is.null(xb)) return(NULL)   # R would not use the BLAS (its NaN/Inf screen)
  z <- cv_heldout_pointwise_cpp(xb, fit$a0, if (is.null(offset)) NULL else as.numeric(offset[test]),
                                yt, codes[["link"]], codes[["measure"]])
  .cv_wmean(z, w)
}

# Held-out product for dense double designs and finite coefficient paths.
# Rows are one-based indices. NULL requests the R matrix product.
.cv_dense_product <- function(x, rows, beta) {
  nz <- if (isFALSE(getOption("sparsenal.lean"))) seq_len(nrow(beta)) else
    which(rowSums(beta != 0) > 0)
  cv_heldout_xbeta_cpp(x, rows, nz, beta)
}

# The held-out loss of fold fit `fit` (R/cv.R): native where covered,
# otherwise the prediction and measure code of predict.sparsenal and
# cv_measure.
#
# Held-out points where the fit defines no mean. A fold
# fit keeps its training linear predictors and means inside the domain of the
# link and the mean space of the family, but the held-out rows are not
# constrained: with inverse.gaussian("1/mu^2") a held-out linear predictor can
# be negative (no mean; 1 / sqrt(eta) was NaN with "In sqrt(eta) : NaNs
# produced"), and with Gamma("inverse"), Gamma("identity") or
# poisson("identity") a held-out mean can be negative, which the measure used
# to clamp to 1e-10 silently (a large finite loss). One convention now holds
# for every family and link: at a lambda where some held-out point has a
# non-finite linear predictor, a linear predictor that fails the link's
# valideta, or a mean outside the family's mean space (.cv_heldout_mean_ok),
# the fold's loss is NA (no inverse link or measure is formed for it) and
# attribute "invalid_eta" records the reason per lambda (0 valid, 1
# non-finite eta, 2 eta outside the link domain, 3 invalid mean);
# cv.sparsenal sets cvm and cvsd NA there, leaves those lambdas out of
# lambda.min and lambda.1se, and warns once. The measure runs without its
# 1e-10 clamp (clamp = FALSE): a valid mean below 1e-10 (a log-link eta
# below about -23) now gets its exact deviance and a
# mean that underflows to 0 is invalid. Where every held-out point is valid the
# prediction is that of predict(type = "response").
.cv_heldout_mean_ok <- function(fam, mu) {
  if (!all(is.finite(mu))) return(FALSE)
  # binomial: the closed unit interval, since a mean of exactly 0 or 1 is the
  # floating-point limit of a finite linear predictor (plogis(40) == 1), which
  # the binomial deviance handles (.binomial_deviance)
  if (identical(fam$family, "binomial")) return(all(mu >= 0 & mu <= 1))
  ok <- if (is.function(fam$validmu)) isTRUE(fam$validmu(mu)) else TRUE
  # inverse Gaussian and Tweedie: validmu is always TRUE, the mean space is mu > 0
  if (ok && (identical(fam$family, "inverse.gaussian") || identical(fam$family, "Tweedie") ||
             identical(cv_family_name(fam), "Tweedie"))) ok <- all(mu > 0)
  ok
}
.cv_fold_loss <- function(fit, x, test, y, offset, weights, family, type.measure) {
  loss <- .cv_fold_loss_native(fit, x, test, y, offset, weights, family, type.measure)
  if (!is.null(loss)) return(loss)
  if (inherits(x, "sparsenal_indexed_formula") && isTRUE(fit$fit_spec$free_recovery)) {
    # Use the same compensated products as predict() after a change
    # of basis. Expand only the held out rows, in bounded batches.
    rows <- which(test)
    size <- max(1L, floor(1e6 / length(x$titles)))
    eta <- matrix(0, length(rows), ncol(fit$beta))
    if (length(rows)) for (i in seq(1, length(rows), by = size)) {
      at <- i:min(length(rows), i + size - 1L)
      block <- .cv_fold_design(x, seq_len(x$n) %in% rows[at], fit$penalty)
      if (inherits(block, "sparsenal_indexed_formula")) block <- .terms_expand(block)
      eta[at, ] <- .free_predict(block, fit$beta, fit$a0)
    }
    if (!is.null(offset)) eta <- eta + offset[test]
  } else if (inherits(x, "sparsenal_indexed_formula")) {
    # Look up the coefficient at the held out level. An indicator has
    # a reference with coefficient zero. A slope multiplies the predictor.
    beta <- fit$beta
    eta <- if (length(x$plain)) x$U[test, , drop = FALSE] %*% beta[x$plain, , drop = FALSE] else
      matrix(0, sum(test), ncol(beta))
    for (b in x$blocks) {
      if (is.null(b$value)) {
        eta <- eta + rbind(0, beta[b$cols, , drop = FALSE])[b$level[test], , drop = FALSE]
      } else {
        eta <- eta + b$value[test] * beta[b$cols[b$level[test]], , drop = FALSE]
      }
    }
    eta <- .sweep_cols(eta, fit$a0, "+")
    if (!is.null(offset)) eta <- eta + offset[test]
  } else eta <- predict(fit, x[test, , drop = FALSE], type = "link",
                        newoffset = if (is.null(offset)) NULL else offset[test])
  nl <- ncol(eta)
  reason <- integer(nl)
  fam <- if (is.null(fit$link)) NULL else
    fit$fit_spec$family %||% get(fit$family, envir = asNamespace("stats"))(fit$link)
  w_test <- if (is.null(weights)) NULL else weights[test]
  # Held-out rows with zero prior weight contribute nothing to the loss, so
  # they do not enter the validity checks; where such
  # a row has no valid linear predictor or mean, a placeholder mean (0.5 for
  # the binomial, 1 otherwise; eta 0 without a link) stands in for it, which
  # its zero weight removes from the loss. Other rows are untouched.
  pos <- if (is.null(w_test)) rep(TRUE, nrow(eta)) else w_test > 0
  zero <- which(!pos)
  ph_mu <- if (!is.null(fam) && identical(fam$family, "binomial")) 0.5 else 1
  ph_eta <- if (is.null(fam)) 0 else fam$linkfun(ph_mu)
  eta_row_ok <- function(v) is.finite(v) && (is.null(fam) || !is.function(fam$valideta) || isTRUE(fam$valideta(v)))
  for (j in seq_len(nl)) {
    e <- eta[pos, j]
    if (!all(is.finite(e))) { reason[j] <- 1L; next }
    if (is.null(fam)) next
    if (is.function(fam$valideta) && !isTRUE(fam$valideta(e))) { reason[j] <- 2L; next }
  }
  ok <- reason == 0L
  if (length(zero)) for (j in which(ok)) for (i in zero) if (!eta_row_ok(eta[i, j])) eta[i, j] <- ph_eta
  mu_test <- if (is.null(fam)) eta else matrix(NA_real_, nrow(eta), nl)
  if (!is.null(fam)) {
    if (all(ok)) mu_test <- fam$linkinv(eta)
    else if (any(ok)) mu_test[, ok] <- fam$linkinv(eta[, ok, drop = FALSE])
    for (j in which(ok)) {
      if (!.cv_heldout_mean_ok(fam, mu_test[pos, j])) { reason[j] <- 3L; next }
      if (length(zero)) for (i in zero) if (!.cv_heldout_mean_ok(fam, mu_test[i, j])) mu_test[i, j] <- ph_mu
    }
    ok <- reason == 0L
  }
  out <- rep(NA_real_, nl)
  if (all(ok))
    out <- cv_measure(y[test], mu_test, family, type.measure, weights = w_test, theta = fit$nb_theta,
                      clamp = FALSE)
  else if (any(ok))
    out[ok] <- cv_measure(y[test], mu_test[, ok, drop = FALSE], family, type.measure, weights = w_test,
                          theta = if (is.null(fit$nb_theta)) NULL else fit$nb_theta[ok], clamp = FALSE)
  if (any(!ok)) attr(out, "invalid_eta") <- reason
  out
}
