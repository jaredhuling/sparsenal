test_that("duplicate free columns preserve a finite Gaussian duality gap", {
  set.seed(20261231L + 7315L)
  n <- 260L
  x <- matrix(rnorm(n * 16), n)
  x[abs(x) < .4] <- 0
  y <- .8 * x[, 1] + .5 * x[, 6] + rnorm(n)
  groups <- rep(1:8, each = 2L)
  gw <- c(0, rep(1, 7))
  pf <- gw[groups]
  for (direction in c(-1, 1)) {
    x[, 2] <- direction * x[, 1]
    for (design in list(x, methods::as(x, "CsparseMatrix"))) {
      for (penalty in c("lasso", "group")) {
        fit <- function(keep) {
          args <- if (penalty == "lasso") list(penalty.factor = pf[keep]) else
            list(groups = groups[keep], group.weights = gw)
          # The lasso normalizes factors by the number of columns.
          # Use the same physical penalty after omitting a duplicate.
          lambda <- if (penalty == "lasso") .25 * sum(pf[keep]) / length(keep) else .25
          do.call(sparsenal, c(list(x = design[, keep], y = y, penalty = penalty,
                                     lambda = lambda), args))
        }
        both <- fit(seq_len(ncol(x)))
        reduced <- fit(c(1L, 3:ncol(x)))
        expect_true(is.finite(both$gap))
        expect_lt(both$gap, 1e-5)
        expect_equal(both$objective, reduced$objective, tolerance = 1e-7)
        expect_lt(max(abs(predict(both, design) -
                          predict(reduced, design[, -2]))), 1e-4)
      }
    }
  }
})

test_that("refinement checks every original score with duplicate free columns", {
  # An orthogonal design with one repeated column. The exact fit has
  # free contribution 1 and two active groups, both of norm 1.
  A <- diag(6L)[, c(1, 1, 2:5)]
  args <- .coef_args("sgl", 6L, rep(0:2, each = 2L), c(0, 1, 1))
  s <- list(center = numeric(6), scale = rep(1, 6))
  tol <- 1e-7
  b <- c(1, 1.1, 0, 1.1, 0, .1)
  x <- matrix(c(.4, .6, 1 + tol / 2, 0, 1 - tol / 2, 0))
  check <- function(polish) .coef_certify_gaussian(
    A, s, b, .1, x, tol / 2, args, tol, polish = polish)
  expect_gt(check(FALSE)$gap, tol)
  f <- check(TRUE)
  expect_lt(f$gap, tol)
  expect_lt(max(abs(drop(A %*% f$beta) - c(1, 1, 0, 1, 0, 0))), tol)
  score <- drop(crossprod(A, A %*% f$beta - b))
  expect_lt(max(abs(score + c(0, 0, .1, 0, .1, 0))), tol)
})
