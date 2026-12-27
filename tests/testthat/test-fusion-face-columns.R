# Fusion paths on graphs: component columns, cross-products and factors carried
# from face to face (FaceCache), and flows that start from the last ones
# (inst/include/face_solver.h, graph_flow.h). Optimality is recomputed here.

grid_rows <- function(r, k) {
  id <- matrix(seq_len(r * k), r)
  E <- rbind(cbind(c(id[-r, ]), c(id[-1, ])), cbind(c(id[, -k]), c(id[, -1])))
  Matrix::sparseMatrix(i = rep(seq_len(nrow(E)), 2), j = c(E), x = rep(c(1, -1), each = nrow(E)), dims = c(nrow(E), r * k))
}
violation <- function(A, b, D, x, z, lam, gamma = 0) {
  p <- ncol(A); u <- as.numeric(D %*% x); r <- as.numeric(A %*% x) - b; z1 <- z[seq_len(p)]; z2 <- z[-seq_len(p)]
  g <- as.numeric(crossprod(A, r)) + z1 + as.numeric(Matrix::crossprod(D, z2))
  fit <- .5 * sum(r^2) + lam * sum(abs(u)) + lam * gamma * sum(abs(x))
  max(max(abs(g)) / max(abs(crossprod(A, b))), abs(z2) / lam - 1, abs(z1) - lam * gamma,
      (lam * sum(abs(u)) - sum(z2 * u) + lam * gamma * sum(abs(x)) - sum(z1 * x)) / fit)
}

test_that("points reached through many partitions are optimal and equal to cold solutions", {
  set.seed(7301)
  D <- grid_rows(8, 10)
  p <- 80
  for (n in c(50, 200)) for (gamma in c(0, .4)) {
    A <- matrix(rnorm(n * p), n) + rnorm(n)                    # strongly correlated sums
    b <- as.numeric(A %*% rep(c(1, -1, .5, 0), each = 20)) + 3 * rnorm(n)
    top <- max(abs(crossprod(A, b)))
    # Down, then back and forth, so that components split and merge again.
    lam <- top * c(exp(seq(log(.3), log(if (n < p) .01 else .001), length.out = 25)), exp(runif(15, log(.01), log(.3))))
    for (gram in if (n < p) FALSE else c(FALSE, TRUE)) {
      f <- sparsenal:::.face_solve_probe(A, b, D, lam, gamma, rep(1, p), gram, numeric(p))
      expect_true(all(f$solved))
      v <- vapply(seq_along(lam), function(k) violation(A, b, D, f$x[, k], f$z[, k], lam[k], gamma), 0)
      expect_lt(max(v), 1e-9)
      cold <- vapply(lam, function(l) sparsenal:::.face_solve_probe(A, b, D, l, gamma, rep(1, p), gram, numeric(p))$x[, 1], numeric(p))
      pen <- function(x) .5 * colSums((A %*% x - b)^2) + lam * colSums(abs(as.matrix(D %*% x))) + lam * gamma * colSums(abs(x))
      expect_lt(max(abs(pen(f$x) - pen(cold)) / pen(cold)), 1e-11)
      expect_gt(f$factors_repaired, f$factors_built)
    }
  }
})

test_that("rounding of long component columns does not reach the short ones", {
  # The first component has a squared length about p n times that of a predictor.
  set.seed(7302)
  D <- grid_rows(15, 20)
  p <- 300
  n <- 900
  x <- sqrt(.1) * matrix(rnorm(n * p), n) + sqrt(.9) * rnorm(n)
  y <- as.numeric(x %*% rep(rnorm(12), each = 25)) + rnorm(n)
  f <- sparsenal(x, y, penalty = "genlasso", D = D, nlambda = 40, lambda.min.ratio = 1e-4)
  expect_true(all(f$converged))
  expect_lt(max(f$kkt), 1e-9)
  expect_lt(max(f$gap), 1e-9)
  expect_true(all(sparsenal_diagnostics(f)$solver_route == "genlasso-predictor"))
})

test_that("the head of a graph path equals the maximum over all vertex sets", {
  set.seed(7303)
  p <- 9
  sets <- as.matrix(expand.grid(rep(list(0:1), p)))[-c(1, 2^p), ]
  for (i in 1:25) {
    E <- unique(rbind(cbind(1:(p - 1), 2:p), t(replicate(8, sort(sample.int(p, 2))))))
    w <- exp(rnorm(nrow(E)))
    g <- rnorm(p); g <- g - mean(g)
    cut <- drop(abs(sets[, E[, 1]] - sets[, E[, 2]]) %*% w)
    lmax <- max(drop(sets %*% g) / cut)
    expect_equal(sparsenal:::graph_head_lambda_max_cpp(E[, 1] - 1L, E[, 2] - 1L, w, g), lmax, tolerance = 1e-10)
    for (s in c(1 + 1e-6, 1 - 1e-6)) {
      h <- sparsenal:::graph_flow_duals_cpp(E[, 1] - 1L, E[, 2] - 1L, w, g, s * lmax)
      expect_identical(h$feasible, s > 1)
      if (h$feasible) {
        back <- numeric(p)
        for (e in seq_len(nrow(E))) back[E[e, ]] <- back[E[e, ]] + c(1, -1) * w[e] * h$z[e]
        expect_lt(max(abs(back - g)), 1e-9)
        expect_lte(max(abs(h$z)), s * lmax * (1 + 1e-12))
      }
    }
  }
})
