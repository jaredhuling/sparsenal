test_that("graph and inverse reuse preserve sparse Newton solutions as free rows change", {
  skip_if_not_installed("withr")
  set.seed(275)
  p <- 90L
  n <- 3L * p
  x <- Matrix::sparseMatrix(i = rep(seq_len(n), 2L),
    j = c(rep(seq_len(p), 3L), rep(c(2:p, 1L), 3L)),
    x = c(runif(n, .5, 2), runif(n, -.5, .5)))
  # A missing diagonal, adjacent pairs and off-pattern chords exercise all
  # three cases for computing the diagonal of the free system.
  x[, 13] <- 0
  x <- Matrix::drop0(x)
  signal <- as.numeric(x %*% rep(c(-.5, .5, 0), each = 30L))
  edges <- rbind(cbind(1:(p-1L), 2:p), c(1, p), c(3, 12), c(5, 32), c(3, 12))
  D <- graph_diff_matrix(edges, p, runif(nrow(edges), .5, 1.5))
  off <- runif(n, -.1, .1)
  weights <- sample(1:3, n, replace = TRUE)
  for (family in c("gaussian", "poisson")) {
    y <- if (family == "gaussian") signal + rnorm(n) else rpois(n, exp(signal + off))
    for (gamma in c(0, .25)) {
      fit <- function(disable) withr::with_envvar(
        c(SSNAL_NO_FIXED_GRAPH = disable, SSNAL_NO_SELECTED_INVERSE = disable),
        sparsenal(x, y, penalty = "genlasso", family = family, D = D, gamma = gamma,
                  weights = weights, offset = if (family == "poisson") off,
                  lambda = c(6, 3, 1), tol = 1e-7, control = list(sieve = FALSE)))
      a <- fit(NA_character_)
      b <- fit("1")
      expect_true(all(a$certified & b$certified))
      expect_equal(a$objective, b$objective, tolerance = 1e-7)
      expect_lt(max(abs(as.matrix(x %*% (a$beta - b$beta)))), 1e-5)
    }
  }
})

test_that("group fusion reuses only inverse entries present in the current factor", {
  skip_if_not_installed("withr")
  set.seed(26)
  p <- 72L
  x <- Matrix::sparseMatrix(i = c(1:p, 1:(p-1L)), j = c(1:p, 2:p),
    x = c(runif(p, .7, 1.4), runif(p-1L, -.2, .2)))
  y <- rnorm(p)
  D <- fusion_matrix_1d(p)
  groups <- ceiling(seq_len(p-1L)/2)
  fit <- function(disable) withr::with_envvar(c(SSNAL_NO_SELECTED_INVERSE = disable),
    sparsenal(x, y, penalty = "groupfused", D = D, d.groups = groups,
              lambda = c(4, 2, 1), tol = 1e-7))
  a <- fit(NA_character_)
  b <- fit("1")
  expect_true(all(a$certified & b$certified))
  expect_equal(a$objective, b$objective, tolerance = 1e-7)
  expect_lt(max(abs(as.matrix(a$beta - b$beta))), 1e-5)
})
