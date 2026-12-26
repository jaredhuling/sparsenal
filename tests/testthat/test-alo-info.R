test_that("alo leverage: 0<=H_ii<=1 and sum(H_ii) ~ df (gaussian lasso)", {
  set.seed(51); n <- 120; p <- 40
  x <- matrix(rnorm(n * p), n)
  b <- rnorm(p); b[sample(p, p - 6)] <- 0
  y <- as.numeric(x %*% b + 0.3 * rnorm(n))
  fit <- sparsenal(x, y, penalty = "lasso", nlambda = 20)
  info <- sparsenal:::.alo_leverage_cpp(x, y, fit$beta, fit$a0, rep(1, n),
            0L, NULL, 0, TRUE, 1e-8)   # family_code 0 = gaussian
  H <- info$H
  expect_true(all(H >= -1e-8 & H <= 1 + 1e-6))
  cs <- colSums(H)                      # trace of hat per lambda
  dfp <- colSums(abs(fit$beta) > 1e-8) + 1  # active + intercept
  ok <- is.finite(cs) & dfp < n
  # (a) trace identity is EXACT for a projection hat: trace = #active+intercept.
  expect_lt(max(abs(cs[ok] - dfp[ok])), 1e-6)

  # (b) direct hat comparison at a mid-path lambda with a modest active set.
  #     Pick the column whose active-set size is closest to p/3 (and < n).
  asz <- colSums(abs(fit$beta) > 1e-8)
  cand <- which(asz >= 1 & asz < n - 1)
  j <- cand[which.min(abs(asz[cand] - p / 3))]
  Sj <- which(abs(fit$beta[, j]) > 1e-8)
  XS <- cbind(1, x[, Sj, drop = FALSE])
  Hdir <- diag(XS %*% solve(crossprod(XS)) %*% t(XS))
  expect_lt(max(abs(info$H[, j] - Hdir)), 1e-8)
})

test_that("alo leverage runs for binomial lasso and gaussian genlasso", {
  set.seed(52); n <- 120; p <- 40
  x <- matrix(rnorm(n * p), n)
  y <- rbinom(n, 1, plogis(as.numeric(x %*% rnorm(p)) * 0.4))
  fb <- sparsenal(x, y, penalty = "lasso", family = binomial(), nlambda = 15)
  ib <- sparsenal:::.alo_leverage_cpp(x, y, fb$beta, fb$a0, rep(1, n),
            1L, NULL, 0, TRUE, 1e-8)   # family_code 1 = binomial
  expect_true(all(ib$H >= -1e-8 & ib$H <= 1 + 1e-6))

  D <- methods::as(Matrix::bandSparse(p - 1, p, k = c(0, 1),
          diag = list(rep(-1, p - 1), rep(1, p - 1))), "dgCMatrix")
  yg <- as.numeric(x %*% rep(c(0, 1, -1, 2), each = p / 4) + rnorm(n))
  fg <- sparsenal(x, yg, penalty = "genlasso", D = D, nlambda = 15)
  ig <- sparsenal:::.alo_leverage_cpp(x, yg, fg$beta, fg$a0, rep(1, n),
            0L, D, 0, TRUE, 1e-8)      # family_code 0 = gaussian, D dgCMatrix
  expect_true(all(ig$H >= -1e-8 & ig$H <= 1 + 1e-6))
})
