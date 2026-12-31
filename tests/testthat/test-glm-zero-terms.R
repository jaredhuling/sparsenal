test_that("zero weights omit only their terms in a grouped GLM", {
  set.seed(20261231L + 8143L)
  x <- matrix(rnorm(100 * 6), 100)
  y <- list(binomial = rbinom(100, 1, plogis(x[, 1] - .5 * x[, 2])),
            poisson = rpois(100, exp(x[, 1] / 2 - .3 * x[, 2])))
  w <- rep(c(1, .5, 0, 2), 25)
  obs <- w > 0
  off <- rnorm(100, sd = .2)
  D <- diag(6)
  id <- c(3, 1, 2, 1, 2, 3)
  rows <- id != 2
  for (fam in names(y)) {
    fit <- function(I, J, g, lambda = NULL)
      sparsenal(x[I, ], y[[fam]][I], weights = w[I], offset = off[I],
                family = fam, penalty = "groupfused", D = D[J, ],
                d.groups = id[J], group.weights = g, lambda = lambda,
                nlambda = 4, lambda.min.ratio = .15)
    a <- fit(rep(TRUE, 100), rep(TRUE, 6), c(1, 0, 2))
    b <- fit(obs, rows, c(1, 2))
    expect_true(all(a$certified & b$certified))
    expect_equal(a$lambda, b$lambda, tolerance = 1e-7)
    expect_equal(a$objective, b$objective, tolerance = 1e-6)
    expect_equal(as.matrix(a$beta), as.matrix(b$beta), tolerance = 1e-5)
    expect_equal(a$a0, b$a0, tolerance = 1e-5)
    expect_equal(nrow(a$D), nrow(D))
    expect_equal(a$group.weights, c(1, 0, 2))
    expect_equal(a$fit_spec$weights, w)

    groups <- list(1:2, 2:5, 4:6)
    direct <- function(I, J, g)
      sparsenal(x[I, ], y[[fam]][I], weights = w[I], offset = off[I],
                family = fam, penalty = "sgl", groups = groups[J], overlap = "direct",
                alpha = .4, group.weights = g, lambda = c(.12, .05))
    a <- direct(rep(TRUE, 100), 1:3, c(1, 0, 2))
    b <- direct(obs, c(1, 3), c(1, 2))
    expect_true(all(a$certified & b$certified))
    expect_equal(a$objective, b$objective, tolerance = 1e-6)
    expect_equal(as.matrix(a$beta), as.matrix(b$beta), tolerance = 1e-5)
    expect_equal(a$a0, b$a0, tolerance = 1e-5)
  }
})
