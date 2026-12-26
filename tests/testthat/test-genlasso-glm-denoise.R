# Non-Gaussian generalized-lasso denoising (x = NULL) is solved in the
# intercept-free gauge u = a0 1 + beta. It must reproduce the existing route
# with an explicit identity design: the same objective and the original
# certificate, with the canonical gauge sum(beta) = 0.

glm_denoise_objective <- function(fit, j, fam, y, w, off, D) {
  beta <- as.numeric(as.matrix(fit$beta)[, j])
  eta <- fit$a0[j] + beta + off
  0.5 * sum(fam$dev.resids(y, fam$linkinv(eta), w)) + fit$lambda[j] * sum(abs(D %*% beta))
}

grid_edges_4 <- function(s) {
  id <- matrix(seq_len(s * s), s, s)
  rbind(cbind(as.vector(id[-s, ]), as.vector(id[-1, ])),
        cbind(as.vector(id[, -s]), as.vector(id[, -1])))
}

cases <- list(
  list(name = "binomial chain", fam = binomial(), D = function() fusion_matrix_1d(40)),
  list(name = "poisson grid", fam = poisson(), D = function() graph_diff_matrix(grid_edges_4(6), 36)),
  list(name = "gamma-log trend", fam = Gamma("log"), D = function() trendfilter_matrix(40, 2))
)

for (k in seq_along(cases)) {
  cs <- cases[[k]]
  test_that(sprintf("x = NULL denoising matches the identity design (%s)", cs$name), {
    set.seed(20261016L + k)
    D <- cs$D(); p <- ncol(D)
    sig <- rep(c(-.4, .5), length.out = p)[order(rep(1:2, length.out = p))]
    off <- runif(p, -.2, .2); w <- sample(1:3, p, TRUE)
    y <- switch(cs$fam$family,
      binomial = rbinom(p, 1, plogis(sig + off)),
      poisson = rpois(p, exp(sig + off + 1)),
      Gamma = rgamma(p, shape = 5, rate = 5 / exp(sig + off)))
    native <- sparsenal(NULL, y, family = cs$fam, penalty = "genlasso", D = D,
                        nlambda = 8, tol = 1e-8, weights = w, offset = off, control = list(fdev = 0, devmax = 2))
    ref <- sparsenal(diag(p), y, family = cs$fam, penalty = "genlasso", D = D,
                     lambda = native$lambda, tol = 1e-8, control = list(sieve = FALSE),
                     weights = w, offset = off)
    expect_identical(native$fit_spec$entry_point, "glm_genlasso_denoise_path_cpp")
    expect_true(all(native$certified))
    expect_true(all(ref$certified))
    expect_lt(max(abs(colSums(as.matrix(native$beta)))), 1e-9)
    o1 <- vapply(seq_along(native$lambda), function(j)
      glm_denoise_objective(native, j, cs$fam, y, w, off, D), 0)
    o0 <- vapply(seq_along(native$lambda), function(j)
      glm_denoise_objective(ref, j, cs$fam, y, w, off, D), 0)
    expect_lt(max(abs(o1 - o0) / (1 + abs(o0))), 1e-8)
  })
}

test_that("x = NULL non-Gaussian denoising rejects unsupported settings", {
  set.seed(20261017L)
  D <- fusion_matrix_1d(20); y <- rpois(20, 3)
  expect_error(sparsenal(NULL, y, family = poisson(), penalty = "genlasso", D = D, gamma = 0.5),
               "gamma = 0")
  Dbad <- D; Dbad[1, 1] <- 2
  expect_error(sparsenal(NULL, y, family = poisson(), penalty = "genlasso", D = Dbad),
               "sum to zero")
  expect_error(sparsenal(NULL, y, family = poisson("identity"), penalty = "genlasso", D = D),
               "x = NULL")
})

test_that("x = diag(n) on a grid generates the same path head as x = NULL", {
  # With a connected D, null(D) = span{1} duplicates the intercept in the head
  # base fit; that once aliased a glm.fit coefficient to NA and failed to
  # bracket the rank-deficient head.
  set.seed(20261018L)
  D <- graph_diff_matrix(grid_edges_4(8), 64)
  for (fam in list(binomial(), poisson())) {
    y <- if (fam$family == "binomial") rbinom(64, 1, 0.4) else rpois(64, 3)
    native <- sparsenal(NULL, y, family = fam, penalty = "genlasso", D = D, nlambda = 5, tol = 1e-8)
    ref <- sparsenal(diag(64), y, family = fam, penalty = "genlasso", D = D, nlambda = 5,
                     tol = 1e-8, control = list(sieve = FALSE))
    expect_equal(ref$lambda, native$lambda, tolerance = 1e-8)
    expect_true(all(ref$certified))
  }
})
