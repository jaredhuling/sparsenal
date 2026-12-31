# Duality-gap certificate of the convex generalized penalties.
# Seeds 1812x: task 18, letter L (the 12th), design x.

# Spectra-like design: a common baseline and five smooth curves with noise
# 1e-3, so adjacent columns correlate almost perfectly (as in NIR spectra).
gap_spectra_design <- function(seed, n = 60, p = 40, eps = 1e-3) {
  set.seed(seed)
  tt <- seq(0, 1, length.out = p)
  basis <- sapply(1:5, function(k) exp(-((tt - k / 6) / 0.15)^2))
  x <- 3 + rnorm(n) + matrix(rnorm(n * 5), n, 5) %*% t(basis) + eps * matrix(rnorm(n * p), n, p)
  y <- 10 + 5 * rnorm(n) + drop(x %*% rnorm(p, sd = 0.1))
  list(x = x, y = y)
}

gap_gauss_objective <- function(x, y, Dm, b, l, gm)
  0.5 * sum((y - x %*% b)^2) + l * (gm * sum(abs(b)) + sum(abs(Dm %*% b)))

gap_cvxr_gauss <- function(x, y, Dm, l, gm) {
  p <- ncol(Dm); bb <- CVXR::Variable(p)
  pr <- CVXR::Problem(CVXR::Minimize(0.5 * CVXR::sum_squares(y - x %*% bb) +
    l * (gm * sum(abs(bb)) + sum(abs(Dm %*% bb)))))
  vals <- vapply(c("ECOS", "CLARABEL"), function(sv) tryCatch({
    suppressWarnings(CVXR::psolve(pr, solver = sv))
    gap_gauss_objective(x, y, Dm, as.numeric(CVXR::value(bb)), l, gm) }, error = function(e) Inf), numeric(1))
  min(vals)
}

test_that("genlasso: certified points of a collinear path are within tol of the minimum", {
  skip_on_cran()
  skip_if_not_installed("CVXR")
  skip_if_not_installed("ECOSolveR")
  d <- gap_spectra_design(18121); D <- fusion_matrix_1d(40); Dm <- as.matrix(D)
  for (gm in c(0, 1)) {
    f <- suppressWarnings(sparsenal(d$x, d$y, penalty = "genlasso", D = D, gamma = gm,
                                    nlambda = 30, lambda.min.ratio = 1e-8, control = list(fdev = 0)))
    expect_false(is.null(f$gap))
    expect_true(all(is.finite(f$gap)))
    expect_true(all(f$gap[f$certified] <= 1e-6))
    # Every point whose KKT residual passes is certified by the gap here
    # (30 of 30 on both paths).
    expect_true(all(f$kkt <= 1e-6))
    expect_true(all(f$certified))
    expect_equal(sparsenal_diagnostics(f)$relative_gap, f$gap)
    # The small-lambda tail, where the KKT residual alone passed points up to
    # 3.7e-2 (gamma = 1) above the minimum.
    for (i in tail(which(f$certified), 5)) {
      b <- as.matrix(f$beta)[, i]
      Fs <- gap_gauss_objective(d$x, d$y, Dm, b, f$lambda[i], gm)
      Fc <- gap_cvxr_gauss(d$x, d$y, Dm, f$lambda[i], gm)
      expect_lte((Fs - Fc) / Fc, 1e-6)
    }
  }
})

test_that("genlasso: the reported gap bounds the excess objective at every point", {
  skip_on_cran()
  skip_if_not_installed("CVXR")
  skip_if_not_installed("ECOSolveR")
  d <- gap_spectra_design(18122, n = 50, p = 30, eps = 1e-2); D <- trendfilter_matrix(30, 2); Dm <- as.matrix(D)
  f <- suppressWarnings(sparsenal(d$x, d$y, penalty = "genlasso", D = D, gamma = 0.1,
                                  nlambda = 12, lambda.min.ratio = 1e-6, control = list(fdev = 0)))
  for (i in seq_along(f$lambda)) {
    b <- as.matrix(f$beta)[, i]
    Fs <- gap_gauss_objective(d$x, d$y, Dm, b, f$lambda[i], 0.1)
    Fc <- gap_cvxr_gauss(d$x, d$y, Dm, f$lambda[i], 0.1)
    # weak duality: (F - F*) / F <= gap, up to the reference solver's accuracy
    expect_lte((Fs - Fc) / Fs, f$gap[i] + 1e-8)
  }
})

test_that("genlasso: denoising, weighted denoising, sparse x and the reference engine report the gap", {
  set.seed(18123)
  p <- 60; y <- cumsum(rnorm(p, sd = 0.3)) + rnorm(p)
  D <- trendfilter_matrix(p, 2)
  f1 <- suppressWarnings(sparsenal(NULL, y, penalty = "genlasso", D = D, nlambda = 15))
  w <- runif(p, 0.5, 2)
  f2 <- suppressWarnings(sparsenal(NULL, y, penalty = "genlasso", D = D, weights = w, nlambda = 15))
  x <- Matrix::rsparsematrix(80, 30, 0.3); yx <- as.numeric(x %*% rep(c(1, 0, -1), each = 10)) + rnorm(80)
  f3 <- suppressWarnings(sparsenal(x, yx, penalty = "genlasso", D = fusion_matrix_1d(30), gamma = 0.1, nlambda = 15))
  xd <- matrix(rnorm(40 * 12), 40, 12); yd <- drop(xd %*% rep(c(1, -1), each = 6)) + rnorm(40)
  f4 <- suppressWarnings(sparsenal(xd, yd, penalty = "genlasso", D = fusion_matrix_1d(12), nlambda = 8, control = list(engine = "r")))
  for (f in list(f1, f2, f3, f4)) {
    expect_length(f$gap, length(f$lambda))
    expect_true(all(is.finite(f$gap)))
    expect_true(all(f$gap >= 0))
    expect_true(all(f$gap[f$certified] <= 1e-6))
    # every point whose KKT residual passes is certified by the gap
    expect_true(all(f$certified[f$kkt <= 1e-6]))
  }
  # every point of these four paths is certified (15, 15, 15 and 8 points)
  expect_equal(vapply(list(f1, f2, f3, f4), function(f) sum(f$certified), 0), c(15, 15, 15, 8))
  # Weighted denoising: the gap bounds the weighted objective's excess.
  skip_if_not_installed("CVXR")
  skip_if_not_installed("ECOSolveR")
  i <- length(f2$lambda); b <- as.matrix(f2$beta)[, i]; Dm <- as.matrix(D)
  wn <- w * p / sum(w); l <- f2$lambda[i] * p / sum(w)    # the engine's scale (R/fit.R)
  Fs <- 0.5 * sum(wn * (y - b)^2) + l * sum(abs(Dm %*% b))
  bb <- CVXR::Variable(p)
  pr <- CVXR::Problem(CVXR::Minimize(0.5 * CVXR::sum_squares(sqrt(wn) * (y - bb)) + l * sum(abs(Dm %*% bb))))
  suppressWarnings(CVXR::psolve(pr, solver = "ECOS"))
  vb <- as.numeric(CVXR::value(bb)); Fc <- 0.5 * sum(wn * (y - vb)^2) + l * sum(abs(Dm %*% vb))
  expect_lte((Fs - Fc) / Fs, f2$gap[i] + 1e-8)
})

test_that("GLM genlasso reports a valid duality gap", {
  d <- gap_spectra_design(18124, n = 80, p = 20, eps = 1e-2)
  yb <- as.numeric(d$y > stats::median(d$y)); D <- fusion_matrix_1d(20); Dm <- as.matrix(D)
  for (link in c("logit", "probit")) {
    f <- suppressWarnings(sparsenal(d$x, yb, family = binomial(link = link), penalty = "genlasso",
                                    D = D, gamma = 0.01, nlambda = 10))
    expect_length(f$gap, length(f$lambda))
    expect_true(all(f$gap[f$certified] <= 1e-6))
    expect_true(any(f$certified))
  }
  skip_if_not_installed("CVXR")
  skip_if_not_installed("ECOSolveR")
  f <- suppressWarnings(sparsenal(d$x, yb, family = "binomial", penalty = "genlasso", D = D,
                                  gamma = 0.01, nlambda = 10))
  for (i in c(3, 6, 10)) {
    l <- f$lambda[i]; b <- as.matrix(f$beta)[, i]
    Fo <- function(a, b) { eta <- a + drop(d$x %*% b)
      sum(log1p(exp(-abs(eta))) + pmax(eta, 0) - yb * eta) + l * (0.01 * sum(abs(b)) + sum(abs(Dm %*% b))) }
    bb <- CVXR::Variable(20); a <- CVXR::Variable(1); eta <- a + d$x %*% bb
    pr <- CVXR::Problem(CVXR::Minimize(sum(CVXR::logistic(eta) - yb * eta) + l * (0.01 * sum(abs(bb)) + sum(abs(Dm %*% bb)))))
    suppressWarnings(CVXR::psolve(pr, solver = "ECOS"))
    Fc <- Fo(as.numeric(CVXR::value(a)), as.numeric(CVXR::value(bb))); Fs <- Fo(f$a0[i], b)
    expect_lte((Fs - Fc) / Fs, f$gap[i] + 1e-8)
  }
})

test_that("group fused lasso reports a valid duality gap", {
  set.seed(18125)
  p <- 30; x <- matrix(rnorm(80 * p), 80, p); y <- drop(x %*% rep(c(1, -1, 0.5), each = 10)) + rnorm(80)
  D <- fusion_matrix_1d(p); g <- rep(1:10, each = 3)[1:(p - 1)]
  f <- suppressWarnings(sparsenal(x, y, penalty = "groupfused", D = D, d.groups = g, nlambda = 10))
  expect_length(f$gap, length(f$lambda))
  expect_true(all(is.finite(f$gap)))
  expect_true(all(f$gap[f$certified] <= 1e-6))
  expect_true(all(f$certified[f$kkt <= 1e-6]))
  expect_equal(sum(f$certified), 10L)
  skip_if_not_installed("CVXR")
  skip_if_not_installed("ECOSolveR")
  Dm <- as.matrix(D); gl <- split(seq_len(p - 1), g); w <- sqrt(lengths(gl))
  for (i in c(4, 10)) {
    l <- f$lambda[i]; b <- as.matrix(f$beta)[, i]
    Fo <- function(b) 0.5 * sum((y - x %*% b)^2) + l * sum(w * vapply(gl, function(r) sqrt(sum((Dm[r, , drop = FALSE] %*% b)^2)), 0))
    bb <- CVXR::Variable(p)
    pen <- Reduce(`+`, lapply(seq_along(gl), function(k) w[k] * CVXR::p_norm(Dm[gl[[k]], , drop = FALSE] %*% bb, 2)))
    suppressWarnings(CVXR::psolve(CVXR::Problem(CVXR::Minimize(0.5 * CVXR::sum_squares(y - x %*% bb) + l * pen)), solver = "ECOS"))
    Fc <- Fo(as.numeric(CVXR::value(bb)))
    expect_lte((Fo(b) - Fc) / Fo(b), f$gap[i] + 1e-8)
  }
})

test_that("GLM genlasso: data separated along the unpenalized directions are not certified", {
  # The design test-as-glm-genlasso.R used earlier: the intercept and
  # null(D) (90 dimensions) separate the labels, the infimum of the deviance
  # is 0 and not attained, and the KKT residual alone certified every point.
  # Seed 13 is kept, not derived, so that this reproduces that design exactly.
  set.seed(13); n <- 200; p <- 150; x_ <- matrix(rnorm(n * p), n)
  Dg <- methods::as(Matrix::rsparsematrix(60, p, density = 0.06), "dgCMatrix")
  y <- rbinom(n, 1, plogis(as.numeric(x_ %*% rnorm(p)) * 0.2))
  fg <- suppressWarnings(sparsenal(x_, y, penalty = "genlasso", D = Dg, family = binomial(),
                                   gamma = 0, nlambda = 4, control = list(sieve = FALSE)))
  expect_true(all(fg$kkt <= 1e-6))
  expect_true(min(fg$deviance) < 1e-8)
  expect_false(any(fg$certified))
})

test_that("GLM denoising: the refit over the unpenalized directions reaches the score test at n = 4000", {
  skip_on_cran()
  # A binomial fused denoising design. Without the correction the
  # refit's line search compared loss changes below the rounding of the
  # 4000-term sum, stalled at a relative score near 1e-8, and point 2 was
  # reported uncertified (gap Inf) after an 8 s engine refinement.
  set.seed(18701); n <- 4000
  yb <- rbinom(n, 1, plogis(rep(c(-1, 1, -0.5), length.out = n)[order(rep(1:3, length.out = n))]))
  f <- suppressWarnings(sparsenal(NULL, yb, family = binomial(), penalty = "genlasso",
                                  D = fusion_matrix_1d(n), nlambda = 10))
  expect_true(all(f$kkt <= 1e-6))
  expect_true(all(is.finite(f$gap)))
  expect_true(all(f$certified))
})

test_that("row-space solver: stacked operators above p = 3000 and expander graphs get sparse solvers", {
  # B2: a fusion operator stacked over kappa I has
  # null(D) = {0}, so D'D is sparse and needs no border; a cap meant for the
  # dense bordered system had returned no solver above p + k = 3000, and a
  # kappa = 1e-6 denoising fit at p = 3010 stopped with "could not bracket".
  # B3: on a random (expander) graph the Laplacian Cholesky fills in; the
  # symbolic gate sends it to conjugate gradients before any factorization.
  p <- 3010
  D <- rbind(fusion_matrix_1d(p), 1e-6 * Matrix::Diagonal(p))
  sv <- sparsenal:::.genlasso_row_space_solver(D)
  expect_false(is.null(sv))
  set.seed(181231)
  r <- rnorm(p); cc <- sv$solve(r)
  for (it in 1:3) cc <- cc + sv$solve(r - as.numeric(Matrix::crossprod(D, cc)))   # refinement, as the callers do
  expect_lt(max(abs(as.numeric(Matrix::crossprod(D, cc)) - r)) / max(abs(r)), 1e-10)
  set.seed(181232)
  q <- 4000; E <- cbind(sample.int(q, 3 * q, TRUE), sample.int(q, 3 * q, TRUE))
  E <- rbind(E[E[, 1] != E[, 2], ], cbind(1:(q - 1), 2:q))
  Dg <- sparsenal:::.as_dgC_matrix(graph_diff_matrix(E, q))
  Lg <- Matrix::crossprod(Dg)[-1, -1]
  expect_gt(sparsenal:::chol_fill_estimate_cpp(methods::as(Lg, "generalMatrix"), 30 * (length(Dg@x) + q)),
            30 * (length(Dg@x) + q))                                  # the gate rejects the factor
  sg <- sparsenal:::.genlasso_row_space_solver(Dg)
  expect_false(is.null(sg))
  rg <- as.numeric(Matrix::crossprod(Dg, rnorm(nrow(Dg))))
  expect_lt(max(abs(as.numeric(Matrix::crossprod(Dg, sg$solve(rg))) - rg)) / max(abs(rg)), 1e-12)
})

test_that("a small raw score along nearly dependent free directions is insufficient", {
  # Two sums of adjacent columns differ by only 1e-11 times a predictor.
  # The penalty is constant along their contrast. A feasible line search
  # bounds the objective error independently of the dual calculation.
  for (family in c("gaussian", "binomial", "poisson")) {
    set.seed(20261230L + match(family, c("gaussian", "binomial", "poisson")))
    n <- 180L; p <- 24L
    x <- matrix(rnorm(n * p), n)
    x[, 3] <- x[, 1] + x[, 2] - x[, 4] + 1e-11 * x[, 3]
    D <- Matrix::bdiag(replicate(12, fusion_matrix_1d(2), simplify = FALSE))
    y <- switch(family, gaussian = rnorm(n), binomial = rbinom(n, 1, 0.45), poisson = rpois(n, 2))
    off <- rnorm(n, sd = 0.2)
    w <- sample(1:3, n, replace = TRUE)
    f <- suppressWarnings(sparsenal(x, y, D = D, penalty = "genlasso", family = family,
                                   weights = w, offset = off, nlambda = 5))
    v <- c(1, 1, -1, -1, rep(0, p - 4)) * 1e11
    for (j in seq_along(f$lambda)) {
      loss <- function(t) {
        b <- f$beta[, j] + t * v
        eta <- off + as.numeric(x %*% b) + f$a0[j]
        L <- switch(family, gaussian = 0.5 * (y - eta)^2,
                    binomial = log1p(exp(eta)) - y * eta, poisson = exp(eta) - y * eta)
        sum(w * L) + f$lambda[j] * sum(abs(D %*% b))
      }
      gain <- loss(0) - stats::optimize(loss, c(-0.5, 0.5))$objective
      # Allow for cancellation in the original design and the GLM
      # deviance constant in the denominator of the relative gap.
      expect_true(!f$certified[j] || gain <= 1e-5 * (1 + abs(loss(0)) + sum(w * y^2)))
    }
  }
})
