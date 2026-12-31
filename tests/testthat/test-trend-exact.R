# Exact linear trend filtering (inst/include/trend_exact.h): Gaussian denoising
# (x = NULL) with second differences is solved by a working set of knots. The
# checks compare objective values with the general route (SSNAL_TREND_EXACT = 0)
# and verify optimality on the caller's scale without the package's certificate.

tr_fit <- function(y, D, on = TRUE, ...) {
  withr::with_envvar(c(SSNAL_TREND_EXACT = if (on) "1" else "0"),
    sparsenal(NULL, y, penalty = "genlasso", D = D, ...))
}
tr_obj <- function(b, y, D, lam, w) 0.5 * sum(w * (y - b)^2) + lam * sum(abs(as.numeric(D %*% b)))
# Relative duality gap from a dual computed here: z solves D'z = w (y - b), is
# scaled into the box, and bounds the objective from below.
tr_gap <- function(b, y, D, lam, w = rep(1, length(y))) {
  z <- qr.solve(qr(as.matrix(Matrix::t(D))), w * (y - b))
  z <- z * min(1, lam / max(abs(z)))
  v <- as.numeric(Matrix::crossprod(D, z))
  f <- tr_obj(b, y, D, lam, w)
  (f - (sum(v * y) - 0.5 * sum(v^2 / w))) / f
}
tr_signal <- function(n, seed) {
  set.seed(seed)
  abs(seq_len(n) %% (n / 2) - n / 5) / n * 8 + rnorm(n, sd = 0.4)
}
tr_expect <- function(fit, y, D, w = rep(1, length(y))) {
  expect_true(all(grepl("trend-exact", fit$diagnostics$solver_route)))
  expect_true(all(fit$kkt <= 1e-6))
  gaps <- vapply(seq_along(fit$lambda), function(j) tr_gap(fit$beta[, j], y, D, fit$lambda[j], w), 0)
  expect_lt(max(abs(gaps)), 1e-6)
}

test_that("linear trend filtering takes the exact route and matches the general route", {
  y <- tr_signal(200, 20261229L); D <- trendfilter_matrix(200, 2)
  fn <- tr_fit(y, D, nlambda = 20); fo <- tr_fit(y, D, on = FALSE, nlambda = 20)
  expect_false(any(grepl("trend-exact", fo$diagnostics$solver_route)))
  tr_expect(fn, y, D)
  k <- min(length(fn$lambda), length(fo$lambda))
  expect_equal(fn$lambda[seq_len(k)], fo$lambda[seq_len(k)])
  w <- rep(1, 200)
  on <- vapply(seq_len(k), function(j) tr_obj(fn$beta[, j], y, D, fn$lambda[j], w), 0)
  oo <- vapply(seq_len(k), function(j) tr_obj(fo$beta[, j], y, D, fo$lambda[j], w), 0)
  expect_lt(max(abs(on - oo) / oo), 1e-6)
})

test_that("weights, irregular positions, row weights and several series are solved exactly", {
  n <- 150; y <- tr_signal(n, 20261230L)
  set.seed(20261231L); w <- runif(n, 0.2, 3); x <- cumsum(rexp(n) + 0.05); dw <- runif(n - 2, 0.5, 2)
  Di <- trendfilter_matrix_irregular(x, 2)
  tr_expect(tr_fit(y, Di, weights = w, nlambda = 15), y, Di, w)
  tr_expect(tr_fit(y, Di, d.weights = dw, nlambda = 15), y, Matrix::Diagonal(x = dw) %*% Di)
  Ds <- as(as(Matrix::bdiag(trendfilter_matrix(60, 2), trendfilter_matrix(90, 2)), "generalMatrix"), "CsparseMatrix")
  tr_expect(tr_fit(y, Ds, nlambda = 15), y, Ds)
})

test_that("a lasso term on the coefficients bypasses the pure knot solver", {
  y <- tr_signal(80, 20270101L)
  fg <- tr_fit(y, trendfilter_matrix(80, 2), gamma = 0.1, nlambda = 5)
  expect_false(any(grepl("trend-exact", fg$diagnostics$solver_route)))
})

test_that("GLM trends and MCP on slope changes use the exact inner solver", {
  n <- 200; eta <- tr_signal(n, 20270102L); D <- trendfilter_matrix(n, 2)
  set.seed(20270103L); y <- rpois(n, exp(eta / 2))
  # log-likelihood without the constant, so the objectives are of moderate size
  obj <- function(f, j) { e <- f$beta[, j] + f$a0[j]; sum(exp(e) - y * e) + f$lambda[j] * sum(abs(as.numeric(D %*% f$beta[, j]))) }
  fn <- tr_fit(y, D, family = "poisson", nlambda = 15); fo <- tr_fit(y, D, on = FALSE, family = "poisson", nlambda = 15)
  expect_true(all(grepl("trend-exact", fn$diagnostics$solver_route)))
  expect_false(any(grepl("trend-exact", fo$diagnostics$solver_route)))
  expect_true(all(fn$converged))
  for (j in seq_len(min(length(fn$lambda), length(fo$lambda)))) expect_lt(abs(obj(fn, j) - obj(fo, j)) / abs(obj(fo, j)), 1e-6)
  fm <- withr::with_envvar(c(SSNAL_TREND_EXACT = "1"), sparsenal(NULL, eta, penalty = "genmcp", D = D, nlambda = 15))
  expect_true(all(fm$converged))
  expect_true(any(grepl("trend-exact", fm$diagnostics$solver_route)))
})

test_that("the order of the coefficients does not matter", {
  n <- 120; y <- tr_signal(n, 20270104L)
  D <- as(as(Matrix::bdiag(trendfilter_matrix(50, 2), trendfilter_matrix_irregular(cumsum(1 + (1:70) %% 3), 2)), "generalMatrix"), "CsparseMatrix")
  set.seed(20270105L); w <- runif(n, 0.5, 2); o <- sample(n)
  f <- tr_fit(y, D, weights = w, nlambda = 12); g <- tr_fit(y[o], D[, o], weights = w[o], nlambda = 12)
  tr_expect(g, y[o], D[, o], w[o])
  k <- seq_len(min(length(f$lambda), length(g$lambda)))
  expect_equal(unname(as.matrix(g$beta))[, k], unname(as.matrix(f$beta))[o, k], tolerance = 1e-7)
  mu <- exp(tr_signal(n, 20270106L) / 2); set.seed(20270107L); cnt <- rpois(n, mu)
  p1 <- tr_fit(cnt, D, family = "poisson", nlambda = 6); p2 <- tr_fit(cnt[o], D[, o], family = "poisson", nlambda = 6)
  expect_true(all(grepl("trend-exact", p2$diagnostics$solver_route)))
  expect_equal(unname(as.matrix(p2$beta)), unname(as.matrix(p1$beta))[o, ], tolerance = 1e-5)
})

test_that("a cycle and overlapping rows are not taken for a trend", {
  n <- 30; y <- tr_signal(n, 20270108L)
  D <- trendfilter_matrix(n, 2)
  cycle <- rbind(D, Matrix::sparseMatrix(i = c(1, 1, 1), j = c(n - 1, n, 1), x = c(1, -2, 1), dims = c(1, n)))
  skip <- Matrix::sparseMatrix(i = rep(1:(n - 4), 3), j = c(1:(n - 4), 3:(n - 2), 5:n), x = rep(c(1, -2, 1), each = n - 4), dims = c(n - 4, n))
  star <- Matrix::sparseMatrix(i = rep(1:3, 3), j = c(1, 2, 3, 10, 10, 10, 4, 5, 6), x = rep(c(1, -2, 1), each = 3), dims = c(3, n))
  for (M in list(cycle, star)) expect_false(any(grepl("trend-exact", tr_fit(y, M, nlambda = 4)$diagnostics$solver_route)))
  tr_expect(tr_fit(y, skip, nlambda = 8), y, skip)       # two series, odd and even positions
})

test_that("sparse trends satisfy both dual boxes and the weighted objective bound", {
  set.seed(2015)
  n <- 55
  w <- runif(n, 0.6, 1.4)
  y <- round(sin((1:n) / 8) + rnorm(n, sd = 0.3), 1)
  for (k in 2:4) for (irregular in c(FALSE, TRUE)) {
    D <- if (irregular) trendfilter_matrix_irregular(cumsum(runif(n, 0.8, 1.2)), k) else
      trendfilter_matrix(n, k)
    lam <- 0.3
    a <- sparsenal:::fused1d_path_cpp(y, D, lam, 0.2, 1e-6, obs_weights = w, return_dual = TRUE)
    expect_true(a$recognized)
    z <- a$dual_last
    z1 <- z[seq_len(n)]
    z2 <- z[-seq_len(n)]
    expect_lte(max(abs(z1)), 0.2 * lam)
    expect_lte(max(abs(z2)), lam)
    v <- z1 + as.numeric(Matrix::crossprod(D, z2))
    b <- a$beta[, 1]
    F <- function(b) 0.5 * sum(w * (b - y)^2) + lam * (0.2 * sum(abs(b)) + sum(abs(D %*% b)))
    G <- sum(v * y) - 0.5 * sum(v^2 / w)
    expect_lt(abs((F(b) - G) / F(b) - a$gap[1]), 1e-11)
    expect_lt(a$gap[1], 1e-6)
    f <- tr_fit(y, D, weights = w, gamma = 0.2, lambda = lam)
    old <- tr_fit(y, D, on = FALSE, weights = w, gamma = 0.2, lambda = lam)
    expect_true(all(f$certified))
    expect_true(all(f$solver_route == "active-set-newton"))
    expect_lt(abs(F(f$beta[, 1]) - F(old$beta[, 1])) / F(b), 2e-6)
    expect_false(sparsenal:::fused1d_path_cpp(y, D, lam, 0.2, 1e-6, dfmax = 7L)$recognized)
  }
})
