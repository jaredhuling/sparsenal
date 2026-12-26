# The active-set solver shared by the lasso and by fusion on graphs
# (inst/include/face_solver.h). Optimality is recomputed here from the problem.

face_kkt <- function(A, b, D, x, z, w) {
  C <- rbind(Matrix::Diagonal(ncol(A)), D)
  u <- as.numeric(C %*% x)
  r <- as.numeric(A %*% x) - b
  ok <- is.finite(w)
  c(stationarity = max(abs(as.numeric(crossprod(A, r)) + as.numeric(Matrix::crossprod(C, z)))) / max(abs(crossprod(A, b))),
    bound = max(0, abs(z)[ok] - w[ok]) / max(w[ok]),
    gap = sum((w * abs(u) - z * u)[u != 0]) / (.5 * sum(r^2) + sum((w * abs(u))[u != 0])))
}
face_graph <- function(kind, p) {
  E <- switch(kind,
    chain = cbind(1:(p - 1), 2:p),
    ring = rbind(cbind(1:(p - 1), 2:p), c(p, 1)),
    tree = t(sapply(2:p, function(i) c(i, sample.int(i - 1, 1)))),
    general = t(replicate(2 * p, sample.int(p, 2))),
    lasso = matrix(0, 0, 2))
  m <- nrow(E)
  Matrix::sparseMatrix(i = rep(seq_len(m), 2), j = c(E), dims = c(m, p),
                       x = c(rep(1, m), rep(-1, m)) * rep(sample(c(-1, 1), m, TRUE) * exp(rnorm(m, 0, .4)), 2))
}

test_that("solutions are optimal on random graphs, designs and starts", {
  set.seed(9100)
  singles <- 0
  for (i in 1:120) {
    kind <- sample(c("lasso", "chain", "ring", "tree", "general"), 1)
    p <- sample(c(5, 12, 30), 1)
    n <- p + sample(c(3, 2 * p), 1)
    A <- matrix(rnorm(n * p), n)
    rho <- runif(1, 0, .95)
    for (j in 2:p) A[, j] <- rho * A[, j - 1] + sqrt(1 - rho^2) * A[, j]
    D <- face_graph(kind, p)
    m <- nrow(D)
    gamma <- if (kind == "lasso") 1 else sample(c(0, .3, 1.5), 1)
    coord <- if (kind == "lasso") sample(c(0, .5, 1, 2), p, TRUE, c(.05, .3, .5, .15)) else rep(1, p)
    b <- as.numeric(A %*% (rnorm(p) * (runif(p) < .4))) + rnorm(n)
    lam <- max(abs(crossprod(A, b))) * c(.8, .2, .05, .01)
    start <- if (runif(1) < .5) rnorm(p) * (runif(p) < .3) else numeric(p)
    f <- sparsenal:::.face_solve_probe(A, b, D, lam, gamma, coord, runif(1) < .5, start)
    expect_true(all(f$solved), info = paste(kind, n, p, gamma))
    for (k in seq_along(lam))
      expect_lt(max(face_kkt(A, b, D, f$x[, k], f$z[, k], c(lam[k] * gamma * coord, rep(lam[k], m)))), 1e-9)
    singles <- singles + sum(f$singles)
  }
  # The step along one violated set was needed at times.
  expect_gt(singles, 0)
})

# Cyclic coordinate descent, as an independent reference.
cd_lasso <- function(A, b, lam) {
  x <- numeric(ncol(A))
  r <- b
  d <- colSums(A^2)
  for (it in 1:5000) {
    old <- x
    for (j in seq_along(x)) {
      u <- sum(A[, j] * r) + d[j] * x[j]
      new <- sign(u) * max(abs(u) - lam, 0) / d[j]
      r <- r - A[, j] * (new - x[j])
      x[j] <- new
    }
    if (max(abs(x - old)) < 1e-12) break
  }
  x
}

test_that("factors are repaired along a path and excluded coordinates stay at zero", {
  set.seed(9101)
  A <- matrix(rnorm(200 * 40), 200)
  b <- as.numeric(A[, 1:8] %*% rep(c(1, -1), 4)) + rnorm(200)
  D <- face_graph("lasso", 40)
  coord <- rep(1, 40)
  coord[1] <- Inf
  lam <- max(abs(crossprod(A, b))) * .8^(1:20)
  a <- sparsenal:::.face_solve_probe(A, b, D, lam, 1, coord, FALSE, numeric(40))
  g <- sparsenal:::.face_solve_probe(A, b, D, lam, 1, coord, TRUE, numeric(40))
  expect_true(all(a$solved & g$solved))
  expect_true(all(a$x[1, ] == 0))
  expect_equal(a$x, g$x, tolerance = 1e-10)
  expect_gt(a$factors_repaired, 0)
  for (k in 1:20) {
    f <- cd_lasso(A[, -1], b, lam[k])
    expect_equal(a$x[-1, k], f, tolerance = 1e-6)
  }
})

test_that("duplicate columns give an optimum or a refusal, and the budget is respected", {
  A <- matrix(rnorm(30 * 4), 30)
  A <- cbind(A, A[, 1])
  b <- A[, 1] * 3
  D <- face_graph("lasso", 5)
  f <- sparsenal:::.face_solve_probe(A, b, D, 1e-3, 1, rep(1, 5), FALSE, c(1, 0, 0, 0, 1))
  if (f$solved) expect_lt(max(face_kkt(A, b, D, f$x[, 1], f$z[, 1], rep(1e-3, 5))), 1e-9) else
    expect_identical(f$x[, 1], c(1, 0, 0, 0, 1))
  f <- sparsenal:::.face_solve_probe(A[, 1:4], b, face_graph("lasso", 4), 1e-3, 1, rep(1, 4), FALSE, rep(1, 4), 0L)
  expect_false(f$solved)
})
