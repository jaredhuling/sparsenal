test_that("second and third differences preserve the centered GLM equations", {
  skip_on_cran()
  skip_if_not_installed("withr")
  p <- 180L
  set.seed(558 + p)
  n <- 6L*p
  i <- seq_len(n)
  j <- rep(seq_len(p), 6L)
  x <- Matrix::sparseMatrix(i = c(i, i), j = c(j, j %% p + 1L),
    x = c(runif(n, .5, 2), runif(n, -.45, .55)))
  off <- runif(n, -.25, .25)
  w <- sample(0:4, n, TRUE)/2
  eta <- off + .1 + as.numeric(x %*% rep(c(-.32, 0, .32), each = p/3))
  responses <- list(binomial = rbinom(n, 1, plogis(eta)), poisson = rpois(n, exp(eta)))
  for (k in 2:3) for (fam in names(responses)) {
    fit <- function(disable) withr::with_envvar(
      c(SPARSENAL_NO_CENTERED_GRAM = disable, SSNAL_GRAPH_NEWTON = NA_character_),
      sparsenal(x, responses[[fam]], family = fam, penalty = "genlasso",
                D = trendfilter_matrix(p, k = k), weights = w, offset = off,
                gamma = if (k == 2L) .2 else 0, lambda = c(4, 2, 1),
                tol = 1e-6, control = list(sieve = FALSE)))
    a <- fit(NA_character_)
    b <- fit("1")
    expect_true(all(grepl("sparse-z", a$diagnostics$solver_route)))
    expect_equal(sum(a$diagnostics$dense_fallback), 0)
    expect_false(any(grepl("sparse-z", b$diagnostics$solver_route)))
    expect_true(all(a$certified & b$certified))
    expect_equal(a$objective, b$objective, tolerance = 1e-7)
    expect_lt(max(abs(a$a0 - b$a0)), 1e-5)
    expect_lt(max(abs(predict(a, x, newoffset = off, type = "link") -
                      predict(b, x, newoffset = off, type = "link"))), 1e-5)
  }
})

test_that("overlapping and dependent contrasts allow a dense retry", {
  skip_if_not_installed("withr")
  set.seed(729)
  p <- 144L
  n <- 5L*p
  x <- Matrix::sparseMatrix(i = seq_len(n), j = rep(seq_len(p), 5L),
                            x = runif(n, .5, 1.5))
  y <- rpois(n, 1.4)
  D <- trendfilter_matrix(p, k = 2) %*% Matrix::Diagonal(p, runif(p, .8, 1.3))
  D <- rbind(D, D[1:3, , drop = FALSE])
  fit <- function(limit, disable) withr::with_envvar(
    c(SSNAL_GRAPH_PCG_FLOPS = limit, SPARSENAL_NO_CENTERED_GRAM = disable,
      SSNAL_GRAPH_NEWTON = NA_character_),
    sparsenal(x, y, family = "poisson", penalty = "genlasso", D = D,
              lambda = c(4, 2), control = list(sieve = FALSE), tol = 1e-6))
  a <- fit(NA_character_, NA_character_)
  retry <- fit("1", NA_character_)
  b <- fit(NA_character_, "1")
  expect_true(any(grepl("sparse-z", a$diagnostics$solver_route)))
  expect_equal(sum(a$diagnostics$dense_fallback), 0)
  expect_gt(sum(retry$diagnostics$dense_fallback), 0)
  expect_true(all(a$certified & retry$certified & b$certified))
  expect_equal(retry$objective, b$objective, tolerance = 1e-8)
  expect_equal(a$objective, b$objective, tolerance = 1e-7)
})

test_that("local curvature calculations agree with full solves for Gaussian penalties", {
  skip_if_not_installed("withr")
  set.seed(834 + 180)
  p <- 180L
  n <- 6L*p
  i <- seq_len(n)
  j <- rep(seq_len(p), 6L)
  x <- Matrix::sparseMatrix(i = c(i, i), j = c(j, j %% p + 1L),
    x = c(runif(n, .5, 2), runif(n, -.45, .55)))
  y <- as.numeric(x %*% sin(seq_len(p)*6*pi/p)) + rnorm(n)
  D <- trendfilter_matrix(p, k = 2)
  for (pen in c("genlasso", "groupfused")) {
    fit <- function(disable) withr::with_envvar(c(SSNAL_NO_SELECTED_INVERSE = disable),
      sparsenal(x, y, penalty = pen, D = D, lambda = c(4, 2, 1), tol = 1e-6,
                d.groups = if (pen == "groupfused") ceiling(seq_len(nrow(D))/2),
                control = list(sieve = FALSE)))
    a <- fit(NA_character_)
    b <- fit("1")
    expect_true(all(a$certified & b$certified))
    expect_equal(a$objective, b$objective, tolerance = 1e-7)
    expect_lt(max(abs(as.matrix(a$beta - b$beta))), 1e-5)
  }
})

test_that("sparse dual corrections agree with QR under column permutation", {
  skip_if_not_installed("withr")
  withr::local_envvar(c(SSNAL_NO_SPARSE_GAP = NA_character_))
  set.seed(582)
  p <- 150L
  n <- 4L*p
  i <- seq_len(n)
  j <- rep(seq_len(p), 4L)
  x <- Matrix::sparseMatrix(i = c(i, i), j = c(j, j %% p + 1L),
    x = c(runif(n, .5, 2), runif(n, -.45, .55)))[, sample.int(p)]
  y <- rnorm(n)
  st <- sparsenal:::.gl_design_setup(x, y, p)
  ref <- sparsenal:::.gl_design_setup(x, y, p)
  qr <- sparsenal:::.gl_factor(ref)
  for (e in list(rnorm(p), runif(p, -1e-4, 1e-4))) {
    q <- sparsenal:::.gl_sparse_correction(st, e)
    expect_equal(q, qr$corr(e), tolerance = 1e-10)
    expect_lt(max(abs(st$At(q) - e)), 1e-10)
  }
  expect_false(isTRUE(st$fcache$built))
  expect_false(is.null(st$fcache$sparse_chol))

  # Nearly aliased columns make the normal equations unreliable. Either
  # decline the correction or demonstrate its accuracy in observation space.
  ill <- x
  ill[, 2] <- x[, 1] + 1e-9 * x[, 2]
  near <- sparsenal:::.gl_design_setup(ill, y, p)
  e <- c(1, -1, numeric(p - 2L))
  q <- sparsenal:::.gl_sparse_correction(near, e)
  expect_true(is.null(q) || max(abs(near$At(q) - e)) <= 2e-9)

  x[, 2] <- 0
  x <- Matrix::drop0(x)
  singular <- sparsenal:::.gl_design_setup(x, y, p)
  expect_null(sparsenal:::.gl_sparse_correction(singular, rep(1, p)))
  expect_false(sparsenal:::.gl_factor(singular)$full_rank)
})

test_that("the sparse correction still needs a valid bound", {
  skip_if_not_installed("withr")
  withr::local_envvar(c(SSNAL_NO_SPARSE_GAP = NA_character_))
  p <- 150L
  x <- Matrix::sparseMatrix(i = 1:p, j = 1:p, x = rep(1, p))
  D <- Matrix::sparseMatrix(i = c(1L, 1L), j = 2:3, x = c(-1, 1), dims = c(1L, p))
  # At the minimizer beta = 1, each residual and coordinate penalty
  # equals one. Only the first coordinate is too small. Scaling
  # the whole residual would introduce error on every other coordinate.
  y <- rep(2, p)
  for (error in c(1e-3, .1)) {
    st <- sparsenal:::.genlasso_gap_setup(x, y, D, 1)
    g <- sparsenal:::.genlasso_gap_point(st, 1, c(1-error, rep(1, p-1L)), tol = 1e-6)
    expect_equal(g$bound, .5 * error^2, tolerance = 1e-8)
    expect_equal(g$relative <= 1e-6, error < .01)
    expect_equal(isTRUE(st$fcache$built), error > .01)
    expect_false(is.null(st$fcache$sparse_chol))
  }
})
