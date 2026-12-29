# Exact 1-D fused lasso route (inst/include/fused1d_exact.h): Gaussian
# denoising (x = NULL) with a chain D is solved by an O(p) dynamic program and
# certified by the generalized-lasso certificate. The checks compare it with
# the SSNAL route (SSNAL_FUSED1D_EXACT = 0) by objective value and with an
# independent optimality check on the caller's scale, and confirm that every
# other route is left to the engine.

f1d_fit <- function(y, D, on = TRUE, ...) {
  withr::with_envvar(c(SSNAL_FUSED1D_EXACT = if (on) "1" else "0"),
    sparsenal(NULL, y, penalty = "genlasso", D = D, ...))
}
f1d_obj <- function(b, y, D, lam, w = rep(1, length(y)), gamma = 0)
  0.5 * sum(w * (y - b)^2) + lam * sum(abs(D %*% b)) + gamma * lam * sum(abs(b))
f1d_signal <- function(n, seed) {
  set.seed(seed)
  cps <- sort(sample(seq(5L, n - 5L), 6))
  rep(rnorm(7, sd = 2), diff(c(0L, cps, n))) + rnorm(n)
}
# Optimality of a natural-order chain fit on the caller's scale,
#   1/2 sum w (y - b)^2 + lam sum_k c_k |b_{k+1} - b_k|:
# with s = cumsum(w (b - y)), z_k = s_k / c_k must satisfy |z_k| <= lam,
# z_k = lam sign(b_{k+1} - b_k) where the fit changes, and s_n = 0.
f1d_user_kkt <- function(b, y, lam, w = rep(1, length(y)), cw = rep(1, length(y) - 1)) {
  n <- length(y); s <- cumsum(w * (b - y)); z <- s[-n] / cw; db <- diff(b)
  ch <- db != 0
  max(abs(s[n]) / (1 + max(abs(w * y))), max(0, abs(z) - lam) / (1 + lam),
      if (any(ch)) max(abs(z[ch] - lam * sign(db[ch]))) / (1 + lam) else 0)
}
f1d_compare <- function(fn, fo, y, D, w = rep(1, length(y)), gamma = 0) {
  expect_equal(fn$lambda, fo$lambda[seq_along(fn$lambda)])
  k <- min(length(fn$lambda), length(fo$lambda))
  on <- vapply(seq_len(k), function(j) f1d_obj(fn$beta[, j], y, D, fn$lambda[j], w, gamma), 0)
  oo <- vapply(seq_len(k), function(j) f1d_obj(fo$beta[, j], y, D, fo$lambda[j], w, gamma), 0)
  expect_lt(max(abs(on - oo) / pmax(1, abs(oo))), 1e-8)
  expect_true(all(fn$kkt <= 1e-6))
  expect_true(all(grepl("fused1d-exact", fn$diagnostics$solver_route)))
}

test_that("chain denoising takes the exact route and matches the SSNAL route", {
  y <- f1d_signal(400, 20261116L)
  D <- fusion_matrix_1d(400)
  fn <- f1d_fit(y, D); fo <- f1d_fit(y, D, on = FALSE)
  expect_false(any(grepl("fused1d-exact", fo$diagnostics$solver_route)))
  f1d_compare(fn, fo, y, D)
  for (j in seq_along(fn$lambda)) expect_lt(f1d_user_kkt(fn$beta[, j], y, fn$lambda[j]), 1e-9)
})

test_that("observation weights and d.weights are solved on the caller's scale", {
  n <- 300; y <- f1d_signal(n, 20261117L); D <- fusion_matrix_1d(n)
  set.seed(20261118L); w <- runif(n, 0.2, 3); cw <- runif(n - 1, 0.5, 2)
  fn <- f1d_fit(y, D, weights = w, d.weights = cw)
  fo <- f1d_fit(y, D, on = FALSE, weights = w, d.weights = cw)
  Dw <- Matrix::Diagonal(x = cw) %*% D
  f1d_compare(fn, fo, y, Dw, w)
  for (j in seq_along(fn$lambda))
    expect_lt(f1d_user_kkt(fn$beta[, j], y, fn$lambda[j], w, cw), 1e-9)
})

test_that("a zero d.weight splits the chain into two independent pieces", {
  n <- 120; y <- f1d_signal(n, 20261119L); D <- fusion_matrix_1d(n)
  cw <- rep(1, n - 1); cw[60] <- 0
  lam <- c(3, 1, 0.3)
  fn <- f1d_fit(y, D, d.weights = cw, lambda = lam)
  f1 <- f1d_fit(y[1:60], fusion_matrix_1d(60), lambda = lam)
  f2 <- f1d_fit(y[61:n], fusion_matrix_1d(n - 60), lambda = lam)
  expect_true(all(grepl("fused1d-exact", fn$diagnostics$solver_route)))
  expect_lt(max(abs(fn$beta - rbind(f1$beta, f2$beta))), 1e-10)
})

test_that("a permuted, sign-flipped chain is recognized and gives the same fit", {
  n <- 200; y <- f1d_signal(n, 20261120L); D <- fusion_matrix_1d(n)
  set.seed(20261121L)
  perm <- sample.int(n)
  Dp <- D[sample.int(n - 1), perm] * sample(c(-1, 1), n - 1, TRUE)
  yp <- y[perm]   # vertex k of Dp is vertex perm[k] of D
  lam <- c(5, 1, 0.2, 0.05)
  fp <- f1d_fit(yp, Dp, lambda = lam); fn <- f1d_fit(y, D, lambda = lam)
  expect_true(all(grepl("fused1d-exact", fp$diagnostics$solver_route)))
  expect_lt(max(abs(as.matrix(fp$beta) - as.matrix(fn$beta)[perm, ])), 1e-10)
})

test_that("gamma > 0 is exact with unit weights and falls back with unequal weights", {
  n <- 250; y <- f1d_signal(n, 20261122L); D <- fusion_matrix_1d(n)
  fn <- f1d_fit(y, D, gamma = 0.1); fo <- f1d_fit(y, D, on = FALSE, gamma = 0.1)
  f1d_compare(fn, fo, y, D, gamma = 0.1)
  set.seed(20261123L); w <- runif(n, 0.5, 2)
  fw <- f1d_fit(y, D, gamma = 0.1, weights = w)
  fwo <- f1d_fit(y, D, on = FALSE, gamma = 0.1, weights = w)
  expect_false(any(grepl("fused1d-exact", fw$diagnostics$solver_route)))
  expect_identical(fw$beta, fwo$beta)
})

test_that("other operators, designs and families keep their routes", {
  n <- 80; y <- f1d_signal(n, 20261124L)
  trend <- f1d_fit(y, trendfilter_matrix(n, 2), nlambda = 5)
  expect_false(any(grepl("fused1d-exact", trend$diagnostics$solver_route)))
  cyc <- graph_diff_matrix(cbind(1:n, c(2:n, 1L)), n)   # a cycle
  fc <- f1d_fit(y, cyc, nlambda = 5)
  expect_false(any(grepl("fused1d-exact", fc$diagnostics$solver_route)))
  set.seed(20261125L); x <- matrix(rnorm(n * 20), n, 20)
  fx <- sparsenal(x, y, penalty = "genlasso", D = fusion_matrix_1d(20), nlambda = 5)
  expect_false(any(grepl("fused1d-exact", fx$diagnostics$solver_route)))
})

test_that("IRLS steps and MCP stages without predictors use the exact chain solver", {
  n <- 80; D <- fusion_matrix_1d(n); y <- f1d_signal(n, 20261124L)
  set.seed(20261125L); yc <- rpois(n, 3)
  obj <- function(f, j) { e <- f$beta[, j] + f$a0[j]; sum(exp(e) - yc * e) + f$lambda[j] * sum(abs(diff(f$beta[, j]))) }
  fp <- f1d_fit(yc, D, family = "poisson", nlambda = 5)
  fo <- f1d_fit(yc, D, on = FALSE, family = "poisson", nlambda = 5)
  expect_true(all(grepl("fused1d-exact", fp$diagnostics$solver_route)))
  expect_false(any(grepl("fused1d-exact", fo$diagnostics$solver_route)))
  expect_true(all(fp$converged))
  expect_equal(fp$lambda, fo$lambda)
  for (j in seq_along(fp$lambda)) expect_lt(abs(obj(fp, j) - obj(fo, j)), 1e-6 * (1 + abs(obj(fo, j))))
  fm <- withr::with_envvar(c(SSNAL_FUSED1D_EXACT = "1"), sparsenal(NULL, y, penalty = "genmcp", D = D, nlambda = 5))
  expect_true(any(grepl("fused1d-exact", fm$diagnostics$solver_route)))
  expect_true(all(fm$converged))
})

test_that("two points, ties and lambda above lambda_max have their closed forms", {
  f2 <- f1d_fit(c(1, 3), fusion_matrix_1d(2), lambda = c(2, 1, 0.5, 0.1))
  # Two points: fused at the mean for lambda >= 1, else y -+ lambda.
  expect_equal(unname(as.matrix(f2$beta)), cbind(c(2, 2), c(2, 2), c(1.5, 2.5), c(1.1, 2.9)),
               tolerance = 1e-12)
  set.seed(20261126L); n <- 40; y <- rnorm(n); w <- runif(n, 0.5, 2)
  fa <- f1d_fit(y, fusion_matrix_1d(n), weights = w, lambda = c(1e3, 100))
  expect_lt(max(abs(fa$beta - sum(w * y) / sum(w))), 1e-10)
  yt <- rep(c(1, 1, 2, 2, 1, 1), 5); Dt <- fusion_matrix_1d(30)
  ft <- f1d_fit(yt, Dt, lambda = c(0.6, 0.3, 0.1, 0.01))
  fto <- f1d_fit(yt, Dt, on = FALSE, lambda = c(0.6, 0.3, 0.1, 0.01))
  f1d_compare(ft, fto, yt, Dt)
})

test_that("constant, single-point and missing responses are refused as on the SSNAL route", {
  D <- fusion_matrix_1d(20)
  msg <- "positive variance"
  expect_error(f1d_fit(rep(3, 20), D, lambda = c(1, 0.1)), msg)
  expect_error(f1d_fit(rep(3, 20), D, on = FALSE, lambda = c(1, 0.1)), msg)
  D1 <- Matrix::sparseMatrix(i = integer(0), j = integer(0), x = numeric(0), dims = c(0, 1))
  expect_error(f1d_fit(5, D1, lambda = 1), msg)
  expect_error(f1d_fit(5, D1, on = FALSE, lambda = 1), msg)
  yna <- rnorm(20); yna[3] <- NA
  expect_error(f1d_fit(yna, D), "finite, non-missing")
  expect_error(f1d_fit(yna, D, on = FALSE), "finite, non-missing")
})

test_that("SSNAL_FUSED1D_EXACT = 0 restores the SSNAL route", {
  y <- f1d_signal(100, 20261127L); D <- fusion_matrix_1d(100)
  fo <- f1d_fit(y, D, on = FALSE, nlambda = 10)
  expect_false(any(grepl("fused1d-exact", fo$diagnostics$solver_route)))
  fn <- f1d_fit(y, D, nlambda = 10)
  expect_true(all(grepl("fused1d-exact", fn$diagnostics$solver_route)))
})

test_that("the exact route's duality gap equals the general gap certificate", {
  n <- 400; y <- f1d_signal(n, 20261128L); D <- fusion_matrix_1d(n)
  set.seed(20261129L)
  w <- runif(n, 0.2, 3); w <- w / mean(w)
  cw <- runif(n - 1, 0.5, 2); cw0 <- cw; cw0[150] <- 0
  perm <- sample.int(n)
  designs <- list(
    plain = list(y = y, D = D, w = NULL, gamma = 0),
    weighted = list(y = y, D = Matrix::Diagonal(x = cw) %*% D, w = w, gamma = 0),
    split = list(y = y, D = (Matrix::Diagonal(x = cw0) %*% D)[cw0 > 0, ], w = w, gamma = 0),
    permuted = list(y = y[perm], D = D[sample.int(n - 1), perm] * sample(c(-1, 1), n - 1, TRUE),
                    w = NULL, gamma = 0),
    sparse_fused = list(y = y, D = D, w = NULL, gamma = 0.1))
  for (nm in names(designs)) {
    d <- designs[[nm]]; Dd <- sparsenal:::.as_dgC_matrix(d$D)
    lam <- exp(seq(log(20), log(0.01), length.out = 12))
    r <- sparsenal:::fused1d_path_cpp(d$y, Dd, lam, d$gamma, 1e-6, fdev = 0, devmax = 2,
                                      obs_weights = d$w, return_dual = TRUE)
    expect_true(r$recognized)
    ref <- sparsenal:::.genlasso_gap_certify(NULL, d$y, Dd, d$gamma, lam, r$beta, r$kkt,
                                             r$dual_z2, 1e-6, weights = d$w)
    expect_false(any(ref$refined))
    expect_lt(max(abs(r$gap - ref$gap)), 1e-12, label = nm)
    expect_true(all(r$gap <= 1e-6) && all(r$kkt <= 1e-6), label = nm)
  }
  # The fit skips the polish exactly at the points certified this way.
  f <- f1d_fit(y, D, weights = w, d.weights = cw)
  expect_equal(f$diagnostics$fused1d_polish_skipped, as.numeric(f$kkt <= 1e-6 & f$gap <= 1e-6))
  expect_true(all(f$diagnostics$fused1d_polish_skipped == 1))
  expect_false(any(f$polished))
})

test_that("a huge lambda returns the weighted mean exactly and is certified", {
  set.seed(20261130L); n <- 50; y <- rnorm(n); w <- runif(n, 0.5, 2)
  D <- fusion_matrix_1d(n)
  f <- f1d_fit(y, D, weights = w, lambda = c(1e14, 1))
  expect_true(all(grepl("fused1d-exact", f$diagnostics$solver_route)))
  expect_lt(max(abs(as.matrix(f$beta)[, 1] - sum(w * y) / sum(w))), 1e-12)
  expect_true(f$kkt[1] <= 1e-6 && f$gap[1] <= 1e-6)
  expect_true(all(f$converged))
  # The same on each piece of a split chain: two pieces, two means.
  cw <- rep(1, n - 1); cw[20] <- 0
  fs <- f1d_fit(y, D, weights = w, d.weights = cw, lambda = 1e14)
  b <- as.matrix(fs$beta)[, 1]
  expect_lt(max(abs(b[1:20] - sum(w[1:20] * y[1:20]) / sum(w[1:20]))), 1e-12)
  expect_lt(max(abs(b[21:n] - sum(w[21:n] * y[21:n]) / sum(w[21:n]))), 1e-12)
  expect_true(fs$kkt[1] <= 1e-6)
})

test_that("gamma > 0 with equal non-unit weights keeps the exact route", {
  n <- 200; y <- f1d_signal(n, 20261131L); D <- fusion_matrix_1d(n)
  w <- rep(0.3, n)
  fn <- f1d_fit(y, D, gamma = 0.2, weights = w)
  fo <- f1d_fit(y, D, on = FALSE, gamma = 0.2, weights = w)
  f1d_compare(fn, fo, y, D, w, gamma = 0.2)
  k <- min(length(fn$lambda), length(fo$lambda))
  on <- vapply(seq_len(k), function(j) f1d_obj(fn$beta[, j], y, D, fn$lambda[j], w, 0.2), 0)
  oo <- vapply(seq_len(k), function(j) f1d_obj(fo$beta[, j], y, D, fo$lambda[j], w, 0.2), 0)
  expect_lt(max(abs(on - oo) / oo), 1e-9)
  expect_true(all(fn$gap <= 1e-6))
})
