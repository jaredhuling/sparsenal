test_that("structured fits attain the closed-domain solutions", {
  x <- matrix(-1:1, 3L)
  lambda <- .03
  for (pen in c("genlasso", "genmcp")) {
    # The MCP derivative vanishes at each of these positive slopes.
    l <- if (pen == "genlasso") lambda else 0
    cases <- list(
      list(binomial("log"), c(0, 1, 1), .5 * log1p(2 / (1 + l)), -1),
      list(poisson("identity"), c(0, 0, 5), 5 / (3 + l), 1),
      list(poisson("sqrt"), c(0, 0, 5), (sqrt((l / 10)^2 + 4) - l / 10) / 2, 1)
    )
    for (case in cases) for (sv in if (pen == "genlasso") c(FALSE, TRUE) else FALSE) {
      f <- sparsenal(x, case[[2]], family = case[[1]], penalty = pen,
        lambda = lambda, D = diag(1), tol = 1e-8, control = list(sieve = sv, max_lla = 20L))
      expect_true(all(f$certified))
      expect_lte(max(f$kkt), 1e-8)
      expect_equal(as.numeric(f$beta), case[[3]], tolerance = 1e-7)
      expect_equal(as.numeric(f$a0), case[[4]] * case[[3]], tolerance = 1e-7)
      eta <- as.numeric(x %*% f$beta) + f$a0
      expect_true(all(case[[4]] * eta >= 0))
      expect_true(all(is.finite(f$objective)))
    }
  }
})

test_that("boundary certificates use the weighted score and offsets on a tree", {
  set.seed(238)
  p <- 16L
  n <- 110L
  x <- matrix(rnorm(p * n), n)
  off <- runif(n, -.025, .025)
  w <- sample(1:3, n, TRUE)
  D <- graph_diff_matrix(cbind(2:p, (2:p) %/% 2L), p, runif(p - 1, .7, 1.3))
  eta <- drop(x %*% rep(c(.07, -.04, 0, .03), each = 4)) + off
  invisible(runif(n)) # reproduce the original draw
  y <- rbinom(n, 1, plogis(eta))
  for (pen in c("genlasso", "genmcp")) {
    fit <- function(a) sparsenal(a, y, family = binomial("log"), penalty = pen,
      lambda = c(3, 1), D = D, weights = w, offset = off, tol = 1e-6, control = list(max_lla = 12L))
    f <- fit(x)
    g <- fit(Matrix::Matrix(x, sparse = TRUE))
    expect_true(all(f$certified & g$certified))
    expect_lte(max(f$kkt, g$kkt), 1e-6)
    expect_equal(f$objective, g$objective, tolerance = 1e-6)
    predictor <- sweep(as.matrix(x %*% f$beta), 2, f$a0, "+") + off
    expect_true(all(predictor <= 0))
    expect_true(all(apply(predictor, 2, max) > -1e-5))
  }
})

test_that("a limited budget does not certify an unfinished boundary solve", {
  f <- suppressWarnings(sparsenal(matrix(-1:1, 3L), c(0, 1, 1),
    family = binomial("log"), penalty = "genlasso", lambda = .03, D = diag(1), tol = 1e-8,
    control = list(max_irls = 1L, max_outer = 1L, max_inner = 1L, sieve = FALSE)))
  expect_false(any(f$certified))
  expect_gt(f$kkt[1], 1e-8)
})

test_that("a wide design can reach the boundary and an interior fit avoids ADMM", {
  x <- cbind(-1:1, matrix(0, 3, 4))
  y <- c(0, 1, 1)
  fit <- function() sparsenal(x, y, penalty = "genlasso", family = binomial("log"),
    D = diag(5), lambda = .03, tol = 1e-8, control = list(sieve = FALSE))
  f <- fit()
  # The ADMM is the fallback of the Newton steps (test-domain-newton.R).
  h <- withr::with_envvar(c(SSNAL_DOMAIN_NEWTON = "0"), fit())
  expect_true(all(f$certified) && all(h$certified))
  expect_match(h$solver_route, "domain-admm")
  for (g in list(f, h)) expect_equal(as.numeric(g$beta), c(.5 * log1p(2 / 1.03), rep(0, 4)),
                                     tolerance = 1e-7)
  expect_false(alo_curve(f, x, y)$reliable)

  set.seed(11)
  x <- matrix(rnorm(120 * 15), 120)
  g <- sparsenal(x, rbinom(120, 1, .4), family = binomial("log"),
    penalty = "genlasso", D = diag(15), lambda = 200, tol = 1e-7, control = list(sieve = FALSE))
  expect_true(all(g$certified))
  expect_false(any(grepl("domain-admm", g$solver_route)))
})
