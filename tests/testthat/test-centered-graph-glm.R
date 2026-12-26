# The centered sparse graph equations, used when the active-set solver on
# component sums is off or declines. It is switched off here
# (SSNAL_NO_DENSE_FACE), and the default is compared in the first test.

test_that("weighted sparse graph fits agree with explicit centering", {
  skip_if_not_installed("withr")
  set.seed(99177)
  p <- 150L
  n <- 6L*p
  j <- rep(seq_len(p), 6L)
  x <- Matrix::sparseMatrix(i = rep(seq_len(n), 2L), j = c(j, j %% p + 1L),
    x = c(runif(n, .5, 2), runif(n, -.3, .5)))
  x[, 18] <- 0
  x <- Matrix::drop0(x)
  w <- sample(0:3, n, replace = TRUE)
  off <- runif(n, -.2, .2)
  eta <- .1 + off + as.numeric(x %*% rep(c(-.25, 0, .25), each = p/3))
  # A cycle, two disconnected chains, an isolated vertex and repeated edges.
  edges <- rbind(cbind(1:48, 2:49), c(49, 1), cbind(51:99, 52:100),
                 cbind(101:149, 102:150), c(1, 2))
  D <- graph_diff_matrix(edges, p, runif(nrow(edges), .6, 1.4))
  for (fam in list(binomial(), poisson())) {
    y <- if (fam$family == "binomial") rbinom(n, 1, plogis(eta)) else rpois(n, exp(eta))
    for (gamma in c(0, .2)) {
      fit <- function(disable, faces = "1") withr::with_envvar(
        c(SPARSENAL_NO_CENTERED_GRAM = disable, SSNAL_GRAPH_NEWTON = NA_character_,
          SSNAL_NO_DENSE_FACE = faces),
        sparsenal(x, y, weights = w, offset = off, family = fam, penalty = "genlasso",
                  gamma = gamma, D = D, lambda = c(4, 2, 1), tol = 1e-7, control = list(sieve = FALSE)))
      a <- fit(NA_character_)
      b <- fit("1")
      expect_true(any(grepl("sparse-z", a$diagnostics$solver_route)))
      expect_false(any(grepl("sparse-z", b$diagnostics$solver_route)))
      expect_true(all(a$certified & b$certified))
      expect_equal(a$objective, b$objective, tolerance = 1e-7)
      f <- fit(NA_character_, NA_character_)
      expect_true(all(f$certified))
      expect_true(any(grepl("genlasso-predictor", f$diagnostics$solver_route)))
      expect_equal(f$objective, b$objective, tolerance = 1e-7)
      expect_lt(max(abs(a$a0 - b$a0)), 1e-5)
      expect_lt(max(abs(as.matrix(x %*% (a$beta - b$beta)))), 1e-5)
      mu <- fam$linkinv(off + a$a0[3] + as.numeric(x %*% a$beta[, 3]))
      expect_lt(abs(sum(w * (mu - y))), 1e-4)
    }
  }
})

test_that("the sparse graph solver can retry a poorly centered quadratic", {
  skip_if_not_installed("withr")
  withr::local_envvar(c(SPARSENAL_NO_CENTERED_GRAM = NA_character_, SSNAL_NO_DENSE_FACE = "1",
                         SSNAL_GRAPH_NEWTON = NA_character_))
  set.seed(725)
  p <- 150L
  n <- 4L*p
  x <- Matrix::sparseMatrix(i = 1:n, j = rep(1:p, 4L), x = runif(n, .3, 2))
  y <- rpois(n, 1.2)
  fit <- function(x) sparsenal(x, y, family = "poisson", penalty = "genlasso",
    D = fusion_matrix_1d(p), lambda = c(4, 2), control = list(sieve = FALSE), tol = 1e-7)
  a <- fit(x)
  expect_true(any(grepl("sparse-z", a$diagnostics$solver_route)))
  expect_true(all(a$certified))
  x[, 3] <- 1 + runif(n, -1e-5, 1e-5)
  b <- fit(x)
  ref <- withr::with_envvar(c(SPARSENAL_NO_CENTERED_GRAM = "1"), fit(x))
  expect_gt(sum(b$diagnostics$dense_fallback), 0)
  expect_true(all(b$certified))
  expect_equal(b$objective, ref$objective, tolerance = 1e-8)
})

test_that("generalized MCP uses the centered graph equations in its weighted stages", {
  skip_if_not_installed("withr")
  set.seed(768)
  p <- 210L
  n <- 6L*p
  j <- rep(seq_len(p), 6L)
  x <- Matrix::sparseMatrix(i = rep(seq_len(n), 2L), j = c(j, j %% p + 1L),
    x = c(runif(n, .5, 2), runif(n, -.45, .55)))
  off <- runif(n, -.25, .25)
  w <- sample(0:4, n, TRUE)/2
  eta <- off + .1 + as.numeric(x %*% rep(c(-.32, 0, .32), each = p/3))
  y <- rbinom(n, 1, plogis(eta))
  fit <- function(disable) withr::with_envvar(
    c(SPARSENAL_NO_CENTERED_GRAM = disable, SSNAL_GRAPH_NEWTON = NA_character_,
      SSNAL_NO_DENSE_FACE = "1"),
    sparsenal(x, y, weights = w, offset = off, family = "binomial", penalty = "genmcp",
              gamma = 3, D = fusion_matrix_1d(p), lambda = c(5, 3), tol = 1e-6))
  a <- fit(NA_character_)
  b <- fit("1")
  expect_true(any(grepl("sparse-z", a$diagnostics$solver_route)))
  expect_true(all(a$certified & b$certified))
  expect_equal(a$objective, b$objective, tolerance = 1e-7)
  expect_equal(a$a0, b$a0, tolerance = 1e-6)
})

test_that("a failed sparse factor cost check retries the original quadratic", {
  skip_if_not_installed("withr")
  set.seed(936)
  p <- 150L
  n <- 5L*p
  j <- rep(seq_len(p), 5L)
  x <- Matrix::sparseMatrix(i = rep(seq_len(n), 2L), j = c(j, j %% p + 1L),
    x = runif(2L*n, .1, 2))
  y <- rpois(n, 1.3)
  withr::local_envvar(c(SSNAL_NO_DENSE_FACE = "1", SSNAL_GRAPH_PCG_FLOPS = "1", SSNAL_GRAPH_NEWTON = NA_character_))
  fit <- function(disable) withr::with_envvar(c(SPARSENAL_NO_CENTERED_GRAM = disable),
    sparsenal(x, y, family = "poisson", penalty = "genlasso", D = fusion_matrix_1d(p),
              lambda = c(6, 3), tol = 1e-7, control = list(sieve = FALSE)))
  a <- fit(NA_character_)
  b <- fit("1")
  expect_gt(sum(a$diagnostics$dense_fallback), 0)
  expect_true(all(a$certified & b$certified))
  expect_equal(a$objective, b$objective, tolerance = 1e-8)
})

test_that("sparse Poisson refinement recovers known component slopes and intercept", {
  skip_if_not_installed("withr")
  p <- 144L
  x <- Matrix::sparseMatrix(i = 1:(2L*p), j = rep(1:p, 2L),
                            x = rep(c(1, -1), each = p))
  truth <- rep(rep(c(-.3, .2), 36L), each = 2L)
  y <- rep(3, 2L*p)
  lambda <- .4
  # At truth the offsets give observation residuals (g/2, -g/2). Their
  # sum vanishes and the coefficient score g cancels D' times the dual.
  for (order in list(1:(p-1L), (p-1L):1L)) {
    D <- fusion_matrix_1d(p)[order, , drop = FALSE]
    z <- lambda * sign(as.numeric(D %*% truth))
    g <- -as.numeric(Matrix::crossprod(D, z))
    off <- log(y + c(g, -g)/2) - as.numeric(x %*% truth)
    refit <- function(disable) withr::with_envvar(c(SSNAL_NO_SPARSE_INTERCEPT = disable),
      sparsenal:::.genlasso_polish(matrix(.95 * truth), .1, Inf, lambda, x, y, D,
        gamma = 0, tol = 1e-8, code = sparsenal:::glm_family_spec(poisson())$code,
        offset = off))
    a <- refit(NA_character_)
    b <- refit("1")
    expect_true(a$polished && b$polished)
    expect_lt(abs(a$a0), 1e-8)
    expect_equal(as.numeric(a$beta), truth, tolerance = 1e-8)
    expect_equal(a$beta, b$beta, tolerance = 1e-8)
    expect_lte(a$kkt, 1e-8)
  }
})
