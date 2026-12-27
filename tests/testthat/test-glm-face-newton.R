# Generalized lasso on a graph for the logit link and the Poisson and Gamma log
# links: active-set steps with kept weights and Newton steps on the faces
# (glm_face_newton.h), and the gap screen before the polish (.genlasso_glm_gap).

grid_d <- function(a, b) {
  id <- matrix(seq_len(a * b), a)
  graph_diff_matrix(rbind(cbind(c(id[-a, ]), c(id[-1, ])), cbind(c(id[, -b]), c(id[, -1]))), a * b)
}
glm_graph_data <- function(n, p, family, seed, sparse = FALSE) {
  set.seed(seed)
  x <- matrix(rnorm(n * p), n) + 0.7 * rnorm(n)
  if (sparse) x[abs(x) < 1] <- 0
  eta <- drop(x %*% rnorm(6)[cut(seq_len(p), 6, labels = FALSE)])
  eta <- eta / sd(eta)
  y <- switch(family, binomial = rbinom(n, 1, plogis(1.7 * eta)), poisson = rpois(n, exp(0.5 + 0.7 * eta)),
              Gamma = rgamma(n, 3, 3 / exp(0.5 * eta)))
  list(x = if (sparse) methods::as(Matrix::Matrix(x, sparse = TRUE), "dgCMatrix") else x, y = y,
       family = if (family == "Gamma") Gamma("log") else family)
}
without <- function(name, expr) {
  old <- Sys.getenv(name, unset = NA)
  do.call(Sys.setenv, stats::setNames(list("0"), name))
  on.exit(if (is.na(old)) Sys.unsetenv(name) else do.call(Sys.setenv, stats::setNames(list(old), name)))
  force(expr)
}

test_that("the fits agree with those of the ordinary IRLS loop", {
  seed <- 912300
  for (family in c("binomial", "poisson", "Gamma")) for (size in list(c(240, 48), c(40, 120))) for (extra in 1:4) {
    seed <- seed + 1
    n <- size[1]; p <- size[2]
    d <- glm_graph_data(n, p, family, seed, sparse = extra == 4)
    args <- list(d$x, d$y, family = d$family, penalty = "genlasso", nlambda = 20,
                 D = if (extra == 1) fusion_matrix_1d(p) else grid_d(8, p / 8))
    if (extra == 2) args$gamma <- 0.2
    if (extra == 3) { args$weights <- runif(n, 0.3, 2); args$offset <- rnorm(n, 0, 0.2) }
    new <- do.call(sparsenal, args)
    old <- without("SSNAL_GLM_FACE_NEWTON", do.call(sparsenal, args))
    expect_equal(new$lambda, old$lambda)
    expect_true(all(new$certified))
    expect_lt(max(new$kkt), 1e-8)
    expect_lt(max(new$gap), 1e-8)
    expect_lt(max(abs(new$objective - old$objective) / abs(old$objective)), 1e-10)
  }
})

test_that("a logistic fit on a grid satisfies the balance on every region", {
  d <- glm_graph_data(300, 60, "binomial", 912401)
  D <- grid_d(6, 10)
  f <- sparsenal(d$x, d$y, family = "binomial", penalty = "genlasso", D = D, nlambda = 20)
  B <- as.matrix(f$beta)
  for (j in c(5, 10, length(f$lambda))) {
    b <- B[, j]
    u <- plogis(f$a0[j] + drop(d$x %*% b)) - d$y
    s <- sign(as.numeric(D %*% b)) * (abs(as.numeric(D %*% b)) > 1e-9)
    balance <- drop(crossprod(d$x, u)) + f$lambda[j] * as.numeric(Matrix::crossprod(D, s))
    region <- as.integer(factor(round(b, 8)))         # equal values
    expect_lt(max(abs(rowsum(balance, region))), 1e-8 * (1 + f$lambda[1]))
    expect_lt(abs(sum(u)), 1e-8 * (1 + f$lambda[1]))
  }
})

test_that("accurate points skip the polish, and the fit is the same as with it", {
  d <- glm_graph_data(200, 48, "binomial", 912501)
  args <- list(d$x, d$y, family = "binomial", penalty = "genlasso", D = grid_d(6, 8), nlambda = 20)
  new <- do.call(sparsenal, args)
  old <- without("SSNAL_GAP_SCREEN", do.call(sparsenal, args))
  expect_false(any(new$polished))
  expect_true(all(old$certified))
  expect_equal(as.matrix(new$beta), as.matrix(old$beta), tolerance = 1e-8)
  expect_equal(new$objective, old$objective, tolerance = 1e-12)
  # A point far from accurate is polished, and the gap is that of the new point.
  n <- 200; spec <- glm_family_spec("binomial"); l <- new$lambda[8]
  polished_at <- integer(0)
  off <- new$beta[, 8] * (1 + 1e-7)
  g <- .genlasso_glm_gap(d$x, d$y, args$D, 0, l, matrix(off), new$a0[8], NULL, spec, rep(1, n), rep(0, n),
    kkt = 1e-7, polish = function(idx) {
      polished_at <<- idx
      .genlasso_polish(matrix(off), new$a0[8], 1e-7, l, d$x, d$y, args$D, 0, 1e-6, code = spec$code)
    })
  expect_identical(polished_at, 1L)
  expect_lte(g$gap, 1e-6)
  # With the duals of the solver, accurate points reach the polish only when
  # the screen is off.
  r <- glm_genlasso_path_cpp(d$x, as.double(d$y), rep(1, n), rep(0, n), spec$code, spec$theta, spec$var_power,
                             methods::as(args$D, "dgCMatrix"), new$lambda, 0, 1, 1e-6, 200L, 200L, 100L)
  asked <- function() {
    seen <- integer(0)
    .genlasso_glm_gap(d$x, d$y, args$D, 0, new$lambda, r$beta, r$a0, r$dual_z2, spec, rep(1, n), rep(0, n),
      kkt = r$kkt, polish = function(idx) {
        seen <<- idx
        list(beta = r$beta[, idx, drop = FALSE], a0 = r$a0[idx], kkt = r$kkt[idx], polished = logical(length(idx)))
      })
    seen
  }
  expect_length(asked(), 0)
  expect_identical(without("SSNAL_GAP_SCREEN", asked()), seq_along(new$lambda))
})

test_that("nearly separated data are solved to the end of the path", {
  set.seed(912601)
  n <- 40; p <- 100
  x <- matrix(rnorm(n * p), n); y <- as.numeric(x[, 1] + x[, 2] > 0)
  f <- sparsenal(x, y, family = "binomial", penalty = "genlasso", D = grid_d(10, 10), nlambda = 25,
                 lambda.min.ratio = 1e-4)
  expect_true(all(f$certified))
  expect_true(all(diff(f$objective) < 0))
})

test_that("coefficients do not drift when the columns and the intercept are dependent", {
  # One column per observation: a common shift of the coefficients is
  # undone by the intercept and leaves the objective unchanged.
  D <- grid_d(8, 8)
  for (seed in 912801:912812) for (family in c("poisson", "binomial")) {
    set.seed(seed)
    y <- if (family == "poisson") rpois(64, 3) else rbinom(64, 1, 0.4)
    f <- sparsenal(diag(64), y, family = family, penalty = "genlasso", D = D, nlambda = 5, tol = 1e-7,
                   control = list(sieve = FALSE))
    expect_true(all(f$certified))
    expect_lt(max(abs(f$beta)), 1e3)
  }
})

test_that("fits without stored component columns are the same", {
  seed <- 912900
  for (family in c("binomial", "poisson", "gaussian")) for (size in list(c(240, 48), c(40, 120))) for (gamma in c(0, 0.2)) {
    seed <- seed + 1
    d <- glm_graph_data(size[1], size[2], if (family == "gaussian") "poisson" else family, seed)
    args <- list(d$x, as.double(d$y), family = family, penalty = "genlasso", D = grid_d(8, size[2] / 8), nlambda = 20, gamma = gamma)
    kept <- do.call(sparsenal, args)
    formed <- without("SSNAL_FACE_COLUMNS", do.call(sparsenal, args))
    expect_true(all(formed$certified))
    expect_lt(max(formed$kkt), 1e-8)
    expect_equal(formed$objective, kept$objective, tolerance = 1e-11)
  }
})

test_that("faces with many components stay with the active-set solver", {
  skip_on_cran()
  # The columns of the last faces would take more than 128 MiB, and more than x.
  d <- glm_graph_data(16000, 600, "binomial", 912701)
  f <- sparsenal(d$x, d$y, family = "binomial", penalty = "genlasso", D = grid_d(20, 30), nlambda = 15,
                 lambda.min.ratio = 1e-3)
  sizes <- apply(as.matrix(f$beta), 2, function(b) length(unique(round(b, 9))))
  expect_gt(max(sizes), 480)
  expect_true(all(f$certified))
  expect_false(any(f$polished))
})
