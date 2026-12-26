# Deviance path-stopping rules for the penalties whose solvers have no path
# stop: the sparse group and group lasso, the group fused lasso,
# the generalized lasso with a non-Gaussian family, MCP, SSL and TWIN. The
# whole path is solved and certified and then cut at the first returned
# point at which a rule fires, so the kept points equal those of the path
# computed with fdev = 0 and devmax = 2. Seeds 18151xx: task 18, letter o
# (the 15th), design xx.

# Deviance ratios of the returned points of f0, computed here: weighted
# residual sum of squares (Gaussian) or the family deviance, against the
# intercept-only fit over the observations with positive weight.
psa_dr <- function(f0, x, y, family = "gaussian", w = NULL) {
  n <- length(y); w <- if (is.null(w)) rep(1, n) else w
  k <- w > 0; w <- w / mean(w[k])
  B <- as.matrix(f0$beta)
  eta <- sweep(if (is.null(x)) B else as.matrix(x %*% B), 2, f0$a0, "+")
  if (identical(family, "gaussian")) {
    dev <- colSums(w[k] * (y[k] - eta[k, , drop = FALSE])^2)
    nd <- sum(w[k] * (y[k] - sum(w[k] * y[k]) / sum(w[k]))^2)
  } else {
    fam <- get(family)()
    dev <- apply(eta[k, , drop = FALSE], 2, function(e) sum(fam$dev.resids(y[k], fam$linkinv(e), w[k])))
    nd <- suppressWarnings(stats::glm(y[k] ~ 1, family = fam, weights = w[k])$deviance)
  }
  1 - dev / nd
}

# Independent replica of the rules on the returned points of the full path
# f0: the first j >= 5 with dr[j] > devmax or a gain below fdev * dr[j] over
# the last trusted point (ladder = TRUE: the absolute change, no devmax).
psa_stop <- function(dr, kkt, fdev, devmax, ladder = FALSE, tol = 1e-6) {
  prev <- 0
  for (j in seq_along(dr)) {
    if (!(is.finite(kkt[j]) && kkt[j] <= tol)) next
    if (j >= 5) {
      if (!ladder && devmax < 1 && dr[j] > devmax) return(j)
      step <- if (ladder) abs(dr[j] - prev) else dr[j] - prev
      if (fdev > 0 && dr[j] > 0 && step < fdev * dr[j]) return(j)
    }
    prev <- dr[j]
  }
  length(dr)
}

# The default (or supplied-rule) fit f equals the beginning of the full path
# f0 and ends where the rules fire on f0's returned points.
psa_check <- function(f, f0, dr, fdev = 1e-5, devmax = 0.999, ladder = FALSE, cut = TRUE,
                      first = TRUE) {
  k <- length(f$lambda)
  if (cut) expect_lt(k, length(f0$lambda)) else expect_identical(k, length(f0$lambda))
  keep <- seq_len(k)
  expect_identical(f$lambda, f0$lambda[keep])
  expect_identical(unname(as.matrix(f$beta)), unname(as.matrix(f0$beta)[, keep, drop = FALSE]))
  expect_identical(f$a0, f0$a0[keep])
  expect_identical(f$kkt, f0$kkt[keep])
  expect_identical(f$certified, f0$certified[keep])
  expect_identical(f$fit_spec$path$returned_length, k)
  if (first) {
    expect_identical(k, psa_stop(dr, f0$kkt, fdev, devmax, ladder))
  } else if (k < length(f0$lambda)) {
    # the stop is justified by the returned points (the generalized lasso
    # also holds fdev while its path is in its first faces)
    jp <- max(which(f0$kkt[seq_len(k - 1L)] <= 1e-6))
    expect_true(dr[k] > devmax || dr[k] - dr[jp] < fdev * dr[k])
  }
}

psa_fit <- function(...) suppressWarnings(do.call(sparsenal, exported_args(list(...))))
psa_full <- function(...) suppressWarnings(do.call(sparsenal, exported_args(list(..., control = list(fdev = 0, devmax = 2)))))
# fit with the default rules and the full path; check with the ratios of f0
psa_pair <- function(x, y, ..., family = "gaussian", weights = NULL, first = TRUE) {
  a <- c(list(x, y, family = family), list(...))
  if (!is.null(weights)) a$weights <- weights
  f0 <- do.call(psa_full, a)
  psa_check(do.call(psa_fit, a), f0, psa_dr(f0, x, y, family, weights), first = first)
}

test_that("sparse group and group lasso paths stop on the returned points", {
  set.seed(1815101)
  n <- 150; p <- 30; g <- rep(1:6, each = 5)
  x <- matrix(rnorm(n * p), n, p); y <- drop(x[, 1:10] %*% rep(1, 10)) + rnorm(n, sd = 0.5)
  psa_pair(x, y, penalty = "group", groups = g)
  psa_pair(x, y, penalty = "sgl", groups = g, alpha = 0.5)
  psa_pair(Matrix::Matrix(x * (abs(x) > 0.3), sparse = TRUE), y, penalty = "group", groups = g)
  # observation weights, some zero
  w <- runif(n, 0.5, 2); w[1:10] <- 0
  psa_pair(x, y, penalty = "group", groups = g, weights = w)
  # binomial, near separation (devmax)
  yb <- rbinom(n, 1, plogis(drop(x[, 1:10] %*% rep(3, 10))))
  psa_pair(x, yb, penalty = "group", groups = g, family = "binomial")
  # an explicit lambda keeps the whole sequence
  f0 <- psa_full(x, y, penalty = "group", groups = g)
  expect_identical(length(psa_fit(x, y, penalty = "group", groups = g, lambda = f0$lambda)$lambda),
                   length(f0$lambda))
})

test_that("group fused lasso paths stop on the returned points", {
  set.seed(1815102)
  p <- 120; mu <- rep(c(0, 1, -1), each = 40)
  y <- c(mu, -mu) + rnorm(2 * p, sd = 0.05)
  psa_pair(NULL, y, penalty = "groupfused", D = kronecker(Matrix::Diagonal(2), fusion_matrix_1d(p)),
           d.groups = rep(seq_len(p - 1), times = 2))
})

test_that("non-Gaussian generalized lasso paths stop on the returned points", {
  set.seed(1815103)
  n <- 200; p <- 30
  x <- matrix(rnorm(n * p), n, p); yb <- rbinom(n, 1, plogis(drop(x %*% rep(c(0, 1, 0), each = 10))))
  psa_pair(x, yb, family = "binomial", penalty = "genlasso", D = fusion_matrix_1d(p))
  # fdev is held in the first faces: with a small multiple of the identity
  # under the differences the fit shrinks a constant over many lambdas, and
  # without the hold this path would end at 57 of 100 points (on a design of
  # the same kind the CV minimum was at 96)
  set.seed(1815107)
  xs <- matrix(rnorm(300 * 50), 300, 50)
  ys <- rbinom(300, 1, plogis(drop(xs %*% rep(c(0, 0.5, 0), c(15, 20, 15)))))
  a <- list(xs, ys, family = "binomial", penalty = "genlasso",
            D = rbind(fusion_matrix_1d(50), 1e-4 * diag(50)))
  f0 <- do.call(psa_full, a); f <- do.call(psa_fit, a)
  psa_check(f, f0, psa_dr(f0, xs, ys, "binomial"), cut = FALSE, first = FALSE)
})

test_that("MCP and TWIN stop on saturation by default and on fdev when it is supplied", {
  set.seed(1815104)
  n <- 40; p <- 80
  x <- matrix(rnorm(n * p), n, p); y <- drop(x[, 1:5] %*% rep(2, 5)) + rnorm(n, sd = 0.1)
  for (pen in c("mcp", "twin.b")) {
    f0 <- psa_full(x, y, penalty = pen); dr <- psa_dr(f0, x, y)
    psa_check(psa_fit(x, y, penalty = pen), f0, dr, fdev = 0)
    psa_check(psa_fit(x, y, penalty = pen, fdev = 1e-5), f0, dr)
  }
  # binomial MCP (saturation); binomial TWIN with a supplied fdev
  yb <- rbinom(n, 1, plogis(drop(x[, 1:5] %*% rep(3, 5))))
  f0 <- psa_full(x, yb, penalty = "mcp", gamma_scale = "none", family = "binomial")
  psa_check(psa_fit(x, yb, penalty = "mcp", gamma_scale = "none", family = "binomial"), f0, psa_dr(f0, x, yb, "binomial"), fdev = 0)
  ft <- psa_fit(x[, 1:20], yb, penalty = "twin.b", family = "binomial", devmax = 2)
  ftf <- psa_fit(x[, 1:20], yb, penalty = "twin.b", family = "binomial", devmax = 2, fdev = 1e-5)
  expect_lt(length(ftf$lambda), length(ft$lambda))
  expect_identical(ftf$lambda, ft$lambda[seq_along(ftf$lambda)])
})

test_that("the SSL ladder applies a supplied fdev to the change between rungs", {
  set.seed(1815105)
  n <- 100; p <- 40
  x <- matrix(rnorm(n * p), n, p); y <- drop(x[, 1:4] %*% rep(1.5, 4)) + rnorm(n)
  f0 <- psa_full(x, y, penalty = "ssl"); dr <- psa_dr(f0, x, y)
  psa_check(psa_fit(x, y, penalty = "ssl"), f0, dr, fdev = 0, ladder = TRUE, cut = FALSE)
  psa_check(psa_fit(x, y, penalty = "ssl", devmax = 0.5), f0, dr, fdev = 0, ladder = TRUE, cut = FALSE)
  psa_check(psa_fit(x, y, penalty = "ssl", fdev = 1e-5), f0, dr, ladder = TRUE)
})

test_that("raw-scale Gaussian fits with zero observation weights keep the deviance rules", {
  # the null deviance was NaN (y / sqrt(w) at w = 0), which turned the rules off
  set.seed(1815106)
  n <- 120; p <- 20
  x <- matrix(rnorm(n * p), n, p); y <- drop(x %*% rep(c(1, 0), each = 10)) + rnorm(n, sd = 0.05)
  w <- rep(1, n); w[1:12] <- 0
  psa_pair(x, y, penalty = "genlasso", D = fusion_matrix_1d(p), weights = w, first = FALSE)
})

test_that("fit_spec records the rules applied and refits forward only supplied ones", {
  skip_on_cran()
  # Inference re-solves the selection path from fit_spec; it must not turn on
  # an fdev that the original fit did not apply (MCP, TWIN, SSL).
  set.seed(1815108)
  n <- 400; p <- 60
  x <- matrix(rnorm(n * p), n, p); y <- drop(x[, 1:3] %*% c(1, -1, 0.6)) + rnorm(n)
  run_infer <- function(cvf) suppressWarnings(suppressMessages(
    infer(cvf, x, y, method = "split", sigma = 1, nfolds = 3, seed = 1815109)))
  for (pen in c("mcp", "twin.b", "ssl")) {
    f <- psa_fit(x, y, penalty = pen)
    expect_identical(f$fit_spec$fdev, 0, info = pen)
    expect_identical(f$fit_spec$devmax, if (pen == "ssl") 2 else 0.999, info = pen)
    a <- sparsenal:::.fit_spec_selection_args(f)
    expect_false(any(c("fdev", "devmax") %in% names(a)), info = pen)
    set.seed(1815110)
    res <- run_infer(suppressWarnings(cv.sparsenal(x, y, penalty = pen, nfolds = 3)))
    ss <- res$selection_spec
    expect_false(isTRUE(ss$path_controls_supplied[["fdev"]]), info = pen)
    expect_identical(ss$path$returned_length, ss$path$requested_length, info = pen)
  }
  # a supplied fdev is recorded and forwarded to the selection path
  f <- psa_fit(x, y, penalty = "mcp", gamma_scale = "none", fdev = 1e-5)
  expect_identical(f$fit_spec$fdev, 1e-5)
  expect_identical(sparsenal:::.fit_spec_selection_args(f)$fdev, 1e-5)
  set.seed(1815110)
  res <- run_infer(suppressWarnings(cv.sparsenal(x, y, penalty = "mcp", gamma_scale = "none", nfolds = 3, control = list(fdev = 1e-5))))
  expect_true(isTRUE(res$selection_spec$path_controls_supplied[["fdev"]]))
  expect_identical(res$selection_spec$fdev, 1e-5)
  # a convex default records the controls it applies, which are not forwarded
  f <- psa_fit(x, y, penalty = "group", groups = rep(1:12, each = 5))
  expect_identical(c(f$fit_spec$fdev, f$fit_spec$devmax), c(1e-5, 0.999))
  expect_null(sparsenal:::.fit_spec_selection_args(f)$fdev)
})
