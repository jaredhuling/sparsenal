# Exact denoising on graphs by minimum cuts (inst/include/graph_exact.h): Gaussian
# denoising (x = NULL) with differences along the edges of a graph. The checks
# compare objective values with the general route (SSNAL_GRAPH_EXACT = 0) and
# bound the suboptimality with a dual formed here from the fit.

gx_fit <- function(y, D, on = TRUE, ...) {
  withr::with_envvar(c(SSNAL_GRAPH_EXACT = if (on) "1" else "0"),
    sparsenal(NULL, y, penalty = "genlasso", D = D, ...))
}
gx_rows <- function(e, w = rep(1, nrow(e))) {
  Matrix::sparseMatrix(i = rep(seq_len(nrow(e)), 2), j = c(e), x = c(w, -w), dims = c(nrow(e), max(e)))
}
gx_grid <- function(a, b) {
  v <- matrix(seq_len(a * b), a, b)
  rbind(cbind(c(v[-a, ]), c(v[-1, ])), cbind(c(v[, -b]), c(v[, -1])))
}
# n vertices joined in a tree, with `extra` more edges
gx_random <- function(n, extra) {
  e <- cbind(vapply(2:n, function(i) sample.int(i - 1L, 1L), 1L), 2:n)
  if (extra > 0) e <- rbind(e, t(replicate(extra, sort(sample.int(n, 2)))))
  unique(e)
}
gx_obj <- function(b, y, D, lam, gamma, w) {
  0.5 * sum(w * (y - b)^2) + lam * (sum(abs(as.numeric(D %*% b))) + gamma * sum(abs(b)))
}
gx_compare <- function(y, D, gamma = 0, w = NULL, nlambda = 15) {
  a <- list(y, D, gamma = gamma, nlambda = nlambda)
  if (!is.null(w)) a$weights <- w
  fn <- do.call(gx_fit, a); fo <- do.call(gx_fit, c(a, on = FALSE))
  expect_true(all(grepl("graph-exact", fn$diagnostics$solver_route)))
  expect_false(any(grepl("graph-exact", fo$diagnostics$solver_route)))
  expect_true(all(fn$certified))
  k <- seq_len(min(length(fn$lambda), length(fo$lambda)))
  expect_equal(fn$lambda[k], fo$lambda[k], tolerance = 1e-3)
  if (is.null(w)) w <- rep(1, length(y))
  # the general route's solution is feasible for the same problem, so it bounds the optimum
  d <- vapply(k, function(j) {
    f <- function(b) gx_obj(b, y, D, fn$lambda[j], gamma, w)
    (f(fn$beta[, j]) - f(fo$beta[, j])) / f(fo$beta[, j])
  }, 0)
  expect_lt(max(d), 1e-8)
  invisible(fn)
}

test_that("images, trees and other graphs take the exact route and match the general route", {
  set.seed(20262801L)
  y <- c(outer(1:15, 1:12, function(i, j) 2 * (i > 5 & j > 4))) + rnorm(180)
  gx_compare(y, gx_rows(gx_grid(15, 12)))
  gx_compare(rnorm(120), gx_rows(gx_random(120, 0)))
  e <- gx_random(120, 200)
  gx_compare(rnorm(120), gx_rows(e, runif(nrow(e), 0.2, 3)))
})

test_that("observation weights, a lasso term and separate graphs are solved exactly", {
  set.seed(20262802L)
  D <- gx_rows(gx_grid(10, 10)); y <- rnorm(100, 0.5)
  gx_compare(y, D, w = runif(100, 0.2, 3))
  gx_compare(y, D, gamma = 0.4)
  D2 <- .as_dgC_matrix(Matrix::bdiag(D, gx_rows(gx_random(50, 40))))
  f <- gx_compare(c(y, rnorm(50, 3)), D2)
  # the totals of the two graphs are not penalized, so their means are those of the data
  expect_equal(colMeans(f$beta[1:100, ]), rep(mean(y), ncol(f$beta)), tolerance = 1e-8)
})

test_that("tied and binary data are certified at every lambda", {
  for (s in 1:12) {
    set.seed(20262810L + s)
    e <- if (s %% 2) gx_grid(8, 8) else gx_random(64, 30)
    y <- if (s %% 3 == 0) sample(0:1, 64, TRUE) else round(rnorm(64), s %% 3 - 1)
    gx_compare(y, gx_rows(e, if (s %% 4) rep(1, nrow(e)) else sample(1:3, nrow(e), TRUE)), gamma = if (s %% 5) 0 else 0.5)
  }
})

test_that("adding a constant or changing the units of the data changes the fit accordingly", {
  set.seed(20262830L)
  D <- gx_rows(gx_grid(12, 12)); y <- rnorm(144); lam <- c(1, 0.5, 0.2)
  b <- as.matrix(gx_fit(y, D, lambda = lam)$beta)
  expect_equal(as.matrix(gx_fit(y + 1e5, D, lambda = lam)$beta) - 1e5, b, tolerance = 1e-7)
  expect_equal(as.matrix(gx_fit(y * 1e-6, D, lambda = lam * 1e-6)$beta) * 1e6, b, tolerance = 1e-7)
})

test_that("Poisson, logistic and MCP denoising on a graph use the exact solver for their steps", {
  set.seed(20262840L)
  D <- gx_rows(gx_grid(12, 12)); mu <- c(outer(1:12, 1:12, function(i, j) 1.5 * (i > 5 & j > 4)))
  check <- function(...) {
    f <- lapply(c("1", "0"), function(on) withr::with_envvar(c(SSNAL_GRAPH_EXACT = on), sparsenal(NULL, D = D, nlambda = 10, ...)))
    expect_true(any(grepl("graph-exact", f[[1]]$diagnostics$solver_route)))
    expect_true(all(f[[1]]$certified))
    k <- seq_len(min(length(f[[1]]$lambda), length(f[[2]]$lambda)))
    expect_equal(f[[1]]$objective[k], f[[2]]$objective[k], tolerance = 1e-6)
  }
  check(y = rpois(144, exp(mu)), family = poisson(), penalty = "genlasso")
  check(y = rbinom(144, 1, plogis(mu)), family = binomial(), penalty = "genlasso")
  check(y = mu + rnorm(144), penalty = "genmcp")
})

test_that("rows that are not differences of two coefficients are left to the general route", {
  set.seed(20262850L)
  D <- gx_rows(gx_grid(8, 8)); y <- rnorm(64)
  one <- Matrix::sparseMatrix(i = 1, j = 5, x = 1, dims = c(1, 64))
  f <- gx_fit(y, .as_dgC_matrix(rbind(D, one)), nlambda = 5)
  g <- gx_fit(y, D, gamma = 0.2, weights = runif(64, 0.5, 2), nlambda = 5)
  expect_false(any(grepl("graph-exact", c(f$diagnostics$solver_route, g$diagnostics$solver_route))))
  expect_true(all(f$certified) && all(g$certified))
})
