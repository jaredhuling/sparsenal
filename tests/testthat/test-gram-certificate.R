# Certificate from the Gram matrix on the dense Gaussian routes
# (inst/include/lasso_certificate.h, LassoGramData). Where the engine formed
# G = A'A, the certificate reads A'r = G x - A'b and ||r||^2 = x'G x -
# 2 x'A'b + ||b||^2 instead of forming r, and falls back to the residual
# pass when that identity is not accurate (near interpolation, or x large
# against the data). SSNAL_GRAM_CERTIFICATE=0 restores the residual pass, so
# certification must not change between the two.

gc_scaled <- function(x, y) {
  n <- nrow(x)
  s <- sqrt(colMeans(sweep(x, 2, colMeans(x))^2))
  list(A = sweep(sweep(x, 2, colMeans(x)), 2, s, "/") / sqrt(n), b = (y - mean(y)) / sqrt(n))
}

gc_path <- function(d, lambda, gram, pf = NULL, tol = 1e-6) {
  withr::with_envvar(c(SSNAL_GRAM_CERTIFICATE = if (gram) "1" else "0"),
    sparsenal:::ssnal_solve_path_cpp(d$A, d$b, lambda, 1, 0L, tol, pf = pf, dfmax = -1L,
                                     pmax = -1L, fdev = 0, devmax = 2))
}

gc_lambda <- function(d, nl = 40, ratio = 1e-4) {
  lmax <- max(abs(crossprod(d$A, d$b)))
  exp(seq(log(lmax), log(ratio * lmax), length.out = nl))
}

# The same certification. A point that is not polished keeps the engine's
# coefficients, so only its certificate values can differ, by rounding. A
# polished point starts its refinement from the rounding-level different
# gradient, which an ill-conditioned active set (support near n) can amplify
# to a different point within the certified accuracy, so there the polished
# flag and the pass/fail outcome must agree.
gc_same <- function(on, off, tol = 1e-6) {
  expect_identical(on$polished, off$polished)
  expect_identical(on$kkt <= tol & on$gap <= tol, off$kkt <= tol & off$gap <= tol)
  u <- !off$polished
  expect_identical(on$beta[, u], off$beta[, u])
  expect_lt(max(abs(on$deviance[u] - off$deviance[u]) / off$deviance[u]), 1e-10)
  expect_lt(max(abs(on$kkt[u] - off$kkt[u])), 1e-10)
  expect_lt(max(abs(on$gap[u] - off$gap[u])), 1e-10)
}

test_that("the dense lasso path certifies the same points from the Gram matrix", {
  set.seed(20261114)
  n <- 600; p <- 80
  x <- 0.6 * rnorm(n) + matrix(rnorm(n * p), n, p)
  y <- drop(x[, 1:8] %*% rep(c(1, -0.7), 4)) + rnorm(n)
  d <- gc_scaled(x, y); lam <- gc_lambda(d)
  on <- gc_path(d, lam, TRUE); off <- gc_path(d, lam, FALSE)
  # the tall design takes the Gram-space route, so every point is read from G
  expect_length(on$gram_certificate, length(on$kkt))
  expect_length(off$gram_certificate, length(off$kkt))
  expect_true(all(on$gram_certificate))
  expect_false(any(off$gram_certificate))
  gc_same(on, off)
})

test_that("a wide dense lasso path (dual route with a Gram) certifies the same points", {
  set.seed(20261115)
  n <- 120; p <- 300
  x <- matrix(rnorm(n * p), n, p)
  y <- drop(x[, 1:5] %*% c(2, -1, 1, 1.5, -2)) + rnorm(n)
  d <- gc_scaled(x, y); lam <- gc_lambda(d, ratio = 1e-2)
  on <- gc_path(d, lam, TRUE); off <- gc_path(d, lam, FALSE)
  gc_same(on, off)
})

test_that("a near-interpolating fit falls back to the residual pass", {
  # ||r||^2 falls far below the rounding of x'Gx - 2 x'c + ||b||^2 at the small
  # lambdas: those points must be evaluated with the residual itself, and give
  # exactly the certificate of the residual pass.
  set.seed(20261116)
  n <- 400; p <- 40
  x <- matrix(rnorm(n * p), n, p)
  y <- drop(x %*% rnorm(p)) + 1e-7 * rnorm(n)
  d <- gc_scaled(x, y); lam <- gc_lambda(d, ratio = 1e-8)
  on <- gc_path(d, lam, TRUE); off <- gc_path(d, lam, FALSE)
  k <- length(on$kkt)
  expect_true(on$gram_certificate[1])
  expect_false(on$gram_certificate[k])
  fb <- !on$gram_certificate
  expect_identical(on$kkt[fb], off$kkt[fb])
  expect_identical(on$gap[fb], off$gap[fb])
  expect_identical(on$deviance[fb], off$deviance[fb])
  gc_same(on, off)
})

test_that("unpenalized coordinates keep the residual pass", {
  set.seed(20261117)
  n <- 300; p <- 30
  x <- matrix(rnorm(n * p), n, p)
  y <- drop(x[, 1:4] %*% c(1, -1, 0.5, 2)) + rnorm(n)
  d <- gc_scaled(x, y); lam <- gc_lambda(d, nl = 20)
  pf <- c(0, rep(1, p - 1))
  on <- gc_path(d, lam, TRUE, pf = pf); off <- gc_path(d, lam, FALSE, pf = pf)
  expect_false(any(on$gram_certificate))
  expect_identical(on$gap, off$gap)
  expect_identical(on$kkt, off$kkt)
})

test_that("fits and cross-validation are unchanged by the Gram certificate", {
  set.seed(20261118)
  n <- 500; p <- 60
  x <- matrix(rnorm(n * p), n, p)
  y <- drop(x[, 1:6] %*% c(1, -1, 1, -1, 0.5, 0.5)) + rnorm(n)
  fit <- function(gram, ...) withr::with_envvar(c(SSNAL_GRAM_CERTIFICATE = if (gram) "1" else "0"),
                                                sparsenal(x, y, ...))
  for (args in list(list(penalty = "lasso"), list(penalty = "mcp"),
                    list(penalty = "sgl", groups = rep(1:12, each = 5), alpha = 0))) {
    a <- do.call(fit, c(list(TRUE), args)); b <- do.call(fit, c(list(FALSE), args))
    ga <- if (is.null(a$gap)) a$local_gap else a$gap
    gb <- if (is.null(b$gap)) b$local_gap else b$gap
    expect_identical(ga <= 1e-6 & a$kkt <= 1e-6, gb <= 1e-6 & b$kkt <= 1e-6)
    expect_identical(a$polished, b$polished)
    u <- !b$polished
    expect_identical(as.matrix(a$beta)[, u], as.matrix(b$beta)[, u])
    expect_lt(max(abs(ga[u] - gb[u])), 1e-10)
  }
  set.seed(20261119); foldid <- sample(rep(1:5, length.out = n))
  cv <- function(gram, ...) withr::with_envvar(c(SSNAL_GRAM_CERTIFICATE = if (gram) "1" else "0"),
                                               cv.sparsenal(x, y, foldid = foldid, nlambda = 30, ...))
  for (pen in c("lasso", "mcp")) {
    a <- cv(TRUE, penalty = pen); b <- cv(FALSE, penalty = pen)
    expect_lt(max(abs(a$cvm - b$cvm) / b$cvm), 1e-10)
    expect_identical(a$index, b$index)
  }
})
