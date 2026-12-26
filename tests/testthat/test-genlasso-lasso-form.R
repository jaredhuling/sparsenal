# D with independent rows and many nonzeros is solved as a lasso in D beta;
# D far from unit scale is solved in rescaled units.

old_route <- function(expr) withr::with_envvar(c(SSNAL_NO_LASSO_FORM = "1"), expr)
random_problem <- function(n, p, m, seed) {
  set.seed(seed)
  x <- matrix(rnorm(n * p), n)
  D <- if (m == p) diag(p) + matrix(rnorm(p * p, sd = 0.3 / sqrt(p)), p) else matrix(rnorm(m * p), m) / sqrt(p)
  list(x = x, D = D, eta = drop(x[, 1:4] %*% rep(0.5, 4)))
}

test_that("the lasso form gives the generalized lasso solution", {
  for (d in list(c(80, 40, 40), c(80, 40, 25), c(50, 80, 60))) {
    z <- random_problem(d[1], d[2], d[3], 20261251 + d[3])
    y <- z$eta + rnorm(d[1])
    expect_false(is.null(sparsenal:::.genlasso_lasso_form(z$x, y, as(z$D, "CsparseMatrix"))))
    f <- sparsenal(z$x, y, penalty = "genlasso", D = z$D, nlambda = 12)
    g <- old_route(sparsenal(z$x, y, penalty = "genlasso", D = z$D, lambda = f$lambda))
    k <- seq_len(min(length(f$lambda), length(g$lambda)))
    expect_true(all(f$certified))
    expect_lt(max(abs(f$diagnostics$objective[k] / g$diagnostics$objective[k] - 1)), 1e-6)
  }
})

test_that("the lasso form covers GLMs, weights and offsets", {
  z <- random_problem(150, 30, 20, 20261252)
  w <- rep(c(1, 2, 0.5), 50); off <- rep(c(0, 0.2), 75)
  ys <- list(binomial = rbinom(150, 1, plogis(z$eta)), poisson = rpois(150, exp(0.5 * z$eta)))
  for (fam in names(ys)) {
    f <- sparsenal(z$x, ys[[fam]], family = fam, penalty = "genlasso", D = z$D, nlambda = 10, weights = w, offset = off)
    g <- old_route(sparsenal(z$x, ys[[fam]], family = fam, penalty = "genlasso", D = z$D, lambda = f$lambda,
                             weights = w, offset = off))
    k <- seq_len(min(length(f$lambda), length(g$lambda)))
    expect_true(all(f$certified))
    expect_lt(max(abs(f$beta[, k] - g$beta[, k])), 1e-3)
    expect_lt(max(abs(f$diagnostics$objective[k] / g$diagnostics$objective[k] - 1)), 1e-6)
  }
})

test_that("sparse, redundant and ill-conditioned operators keep the engine", {
  x <- matrix(rnorm(400), 20); y <- rnorm(20)
  form <- function(D) sparsenal:::.genlasso_lasso_form(x, y, as(D, "CsparseMatrix"))
  expect_null(form(fusion_matrix_1d(20)[, 1:20]))
  expect_null(form(rbind(diag(20), 1)))
  D <- diag(20) + 0.1; D[2, ] <- D[1, ] * (1 + 1e-10)
  expect_null(form(D))
})

test_that("the fit does not depend on the units of D", {
  set.seed(20261253)
  n <- 120; pos <- sort(runif(n))
  y <- 3 * abs(pos - 0.4) + rnorm(n, sd = 0.15)
  D <- trendfilter_matrix_irregular(pos, 2)
  s <- max(abs(D))
  expect_gt(s, 1e3)
  f <- sparsenal(NULL, y, penalty = "genlasso", D = D, nlambda = 15)
  g <- sparsenal(NULL, y, penalty = "genlasso", D = D / s, lambda = f$lambda * s)
  expect_true(all(f$certified))
  expect_equal(as.matrix(f$beta), as.matrix(g$beta), tolerance = 1e-8)
  expect_equal(f$D, as(D, "CsparseMatrix"), ignore_attr = TRUE)
  h <- sparsenal(NULL, y, penalty = "genlasso", D = 1e8 * D, lambda = f$lambda / 1e8, gamma = 0)
  expect_equal(as.matrix(f$beta), as.matrix(h$beta), tolerance = 1e-8)
  # The sparse fused lasso weight gamma is in the units of D as well.
  F1 <- fusion_matrix_1d(n)
  a <- sparsenal(NULL, y, penalty = "genlasso", D = F1, gamma = 0.2, nlambda = 8)
  b <- sparsenal(NULL, y, penalty = "genlasso", D = 1e6 * F1, gamma = 0.2 * 1e6, lambda = a$lambda / 1e6)
  expect_equal(b$gamma, 0.2 * 1e6)
  expect_equal(as.matrix(a$beta), as.matrix(b$beta), tolerance = 1e-6)
})

test_that("a region without neighbors is fitted under the boundary links", {
  D <- cbind(as.matrix(fusion_matrix_1d(12)), 0)
  y <- c(2, 1, 3, 2, 1, 2, 5, 6, 4, 5, 7, 5, 0)
  f <- sparsenal(diag(13), y, family = poisson("identity"), penalty = "genlasso", D = D, nlambda = 8)
  expect_true(all(f$certified))
  expect_lt(max(abs(f$a0 + f$beta[13, ])), 1e-6)
})
