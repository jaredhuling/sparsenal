# Newton steps on the Gaussian generalized MCP objective between LLA stages
# (inst/include/genmcp_face_descent.h), and the active-set solver for rows of
# D with one coefficient in Gaussian fits (inst/include/genlasso_face_fit.h).

chain_D <- function(p) Matrix::bandSparse(p - 1, p, k = 0:1, diagonals = list(rep(-1, p - 1), rep(1, p - 1)))
grid_D <- function(r) {
  id <- matrix(seq_len(r * r), r)
  e <- rbind(cbind(c(id[-r, ]), c(id[-1, ])), cbind(c(id[, -r]), c(id[, -1])))
  Matrix::sparseMatrix(rep(seq_len(nrow(e)), 2), c(e), x = rep(c(-1, 1), each = nrow(e)), dims = c(nrow(e), r * r))
}
sim_gauss <- function(n, p, seed) {
  set.seed(seed)
  x <- matrix(rnorm(n * p), n)
  b <- rep(0, p); k <- p %/% 6; b[(k + 1):(2 * k)] <- 0.5; b[(4 * k + 1):(5 * k)] <- -0.5
  list(x = x, y = drop(x %*% b) + rnorm(n))
}
stages_only <- function(code) withr::with_envvar(c(SSNAL_GENMCP_NEWTON = "0"), code)

test_that("the Newton steps give certified points in fewer stages at comparable objectives", {
  for (n in c(150, 30)) for (type in c("chain", "grid", "sparse")) {
    d <- sim_gauss(n, 36, 9101)
    D <- switch(type, chain = chain_D(36), grid = grid_D(6), sparse = rbind(chain_D(36), Matrix::Diagonal(36)))
    new <- sparsenal(d$x, d$y, penalty = "genmcp", D = D, nlambda = 12, lambda.min.ratio = 0.02)
    old <- stages_only(sparsenal(d$x, d$y, penalty = "genmcp", D = D, lambda = new$lambda))
    expect_true(all(new$certified), info = paste(n, type))
    expect_lt(sum(new$lla_stages), sum(old$lla_stages))
    k <- seq_len(min(length(new$lambda), length(old$lambda)))
    expect_lt(mean(new$objective[k] - old$objective[k]) / old$objective[1], 0.01)
  }
})

test_that("dense, sparse and wide sparse designs give the same path", {
  for (n in c(150, 60)) {
    d <- sim_gauss(n, 40, 9203); if (n == 60) d <- sim_gauss(n, 80, 9205)
    x <- d$x * (abs(d$x) > 0.9); D <- rbind(chain_D(ncol(x)), 0.5 * Matrix::Diagonal(ncol(x)))
    a <- sparsenal(x, d$y, penalty = "genmcp", D = D, nlambda = 10, lambda.min.ratio = 0.05)
    b <- sparsenal(Matrix::Matrix(x, sparse = TRUE), d$y, penalty = "genmcp", D = D, lambda = a$lambda)
    expect_true(all(a$certified) && all(b$certified))
    expect_equal(a$objective, b$objective, tolerance = 1e-6)
  }
})

test_that("the objective is the generalized MCP objective and small moves do not lower it", {
  d <- sim_gauss(120, 24, 9307); p <- 24
  D <- rbind(chain_D(p), Matrix::Diagonal(p)); dw <- rep(c(1, 0.5), c(p - 1, p)); gam <- 3
  f <- sparsenal(d$x, d$y, penalty = "genmcp", D = D, d.weights = dw, gamma = gam, nlambda = 8,
                 lambda.min.ratio = 0.03)
  expect_true(all(f$certified))
  # Gaussian fits have no intercept.
  cc <- sum(d$x^2) / p
  F <- function(b, l) {
    t <- abs(as.numeric(D %*% b)); lw <- l * dw
    0.5 * sum((d$y - d$x %*% b)^2) + sum(ifelse(t <= gam * lw / cc, lw * t - cc * t^2 / (2 * gam), gam * lw^2 / (2 * cc)))
  }
  set.seed(9309)
  for (k in c(3, 6, 8)) {
    b <- f$beta[, k]; at <- F(b, f$lambda[k])
    expect_equal(f$objective[k], at, tolerance = 1e-8)
    for (r in 1:200) {
      v <- if (r %% 2) rnorm(p) else as.numeric(seq_len(p) %in% (sample(p, 1) + 0:sample(6, 1)))
      expect_gt(F(b + sample(c(-1, 1), 1) * 1e-4 * v, f$lambda[k]), at - 1e-9 * abs(at))
    }
  }
})

test_that("Gaussian rows with one coefficient match the lasso part of the sparse fused lasso", {
  for (n in c(120, 30)) for (sparse in c(FALSE, TRUE)) {
    d <- sim_gauss(n, 40, 9401); D <- chain_D(40)
    x <- if (sparse) Matrix::Matrix(d$x * (abs(d$x) > 0.9), sparse = TRUE) else d$x
    lam <- 30 * 0.7^(0:6)
    a <- sparsenal(x, d$y, penalty = "genlasso", D = D, gamma = 0.5, lambda = lam)
    b <- sparsenal(x, d$y, penalty = "genlasso", D = rbind(D, -0.5 * Matrix::Diagonal(40)), lambda = lam)
    expect_true(all(b$certified))
    expect_equal(as.matrix(a$beta), as.matrix(b$beta), tolerance = 1e-5, ignore_attr = TRUE)
  }
})

test_that("denoising and the explicit identity design give the same path, in fewer stages than LLA alone", {
  set.seed(9503)
  p <- 49; D <- rbind(grid_D(7), 0.4 * Matrix::Diagonal(p))
  y <- rep(c(2, -1, 0, 1), length.out = p)[ceiling(4 * seq_len(p) / p)] + rnorm(p, sd = 0.4)
  f <- sparsenal(NULL, y, penalty = "genmcp", D = D, nlambda = 12)
  g <- sparsenal(diag(p), y, penalty = "genmcp", D = D, lambda = f$lambda)
  old <- stages_only(sparsenal(NULL, y, penalty = "genmcp", D = D, lambda = f$lambda))
  expect_true(all(f$certified))
  k <- seq_len(min(length(f$lambda), length(g$lambda), length(old$lambda)))
  expect_equal(f$objective[k], g$objective[k], tolerance = 1e-7)
  expect_lt(sum(f$lla_stages), sum(old$lla_stages))
  expect_lt(mean(f$objective[k] - old$objective[k]) / old$objective[1], 0.01)
})
