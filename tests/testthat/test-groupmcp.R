# Group MCP (penalty = "groupmcp", gamma_scale = "none"): sum_g MCP(||beta_g||; lambda w_g, gamma) by exact block CD.
.gmcp_obj <- function(f, x, y, j) {
  s <- sqrt(colMeans(sweep(x, 2, colMeans(x))^2))
  bs <- f$beta[, j] * s; r <- y - f$a0[j] - drop(x %*% f$beta[, j])
  t <- sqrt(rowsum(bs^2, f$groups, reorder = TRUE)[, 1]); mu <- f$lambda[j] * f$group.weights; g <- f$gamma
  sum(r^2) / (2 * nrow(x)) + sum(ifelse(t <= g * mu, mu * t - t^2 / (2 * g), g * mu^2 / 2))
}

test_that("the block solver is the global minimizer of the group-MCP block problem", {
  skip_on_cran()
  mcp <- function(t, mu, g) ifelse(t <= g * mu, mu * t - t^2 / (2 * g), g * mu^2 / 2)
  f <- function(u, H, c, mu, gam) 0.5 * sum(u * (H %*% u)) - sum(c * u) + mcp(sqrt(sum(u^2)), mu, gam)
  set.seed(20261019)
  for (rep in 1:40) {
    g <- sample(c(1.5, 3), 1); th <- runif(1, 0, pi); Q <- cbind(c(cos(th), sin(th)), c(-sin(th), cos(th)))
    e <- runif(2, 0, 1.2); if (rep %% 4 == 0) e[1] <- 0
    H <- Q %*% diag(e) %*% t(Q); c <- drop(H %*% rnorm(2, sd = 2)); mu <- runif(1, 0.05, 1.2) * sqrt(sum(c^2))
    u <- group_mcp_block_cpp(H, c, mu, g, c(0, 0))
    R <- 3 * max(sqrt(sum(c^2)) / max(min(e[e > 1e-9]), 1e-3), g * mu) + 1
    grid <- expand.grid(th = seq(0, 2 * pi, length.out = 361), r = seq(0, R, length.out = 300))
    best <- min(apply(grid, 1, function(z) f(z[2] * c(cos(z[1]), sin(z[1])), H, c, mu, g)), 0)
    expect_lte(f(u, H, c, mu, g), best + 1e-9 * (1 + abs(best)))
  }
})

test_that("group MCP matches grpreg grMCP on orthonormal groups", {
  skip_if_not_installed("grpreg")
  set.seed(7); n <- 300; k <- 4; ng <- 15; p <- k * ng
  X <- matrix(0, n, p)
  for (g in seq_len(ng)) { idx <- (g - 1) * k + seq_len(k)
    Z <- scale(matrix(rnorm(n * k), n, k), scale = FALSE); X[, idx] <- sqrt(n) * qr.Q(qr(Z)) }
  grp <- rep(seq_len(ng), each = k); y <- drop(X[, 1:8] %*% rnorm(8)) + rnorm(n)
  fg <- grpreg::grpreg(X, y, grp, penalty = "grMCP", gamma = 3, eps = 1e-10, max.iter = 1e6)
  f <- sparsenal(X, y, penalty = "groupmcp", gamma_scale = "none", groups = grp, lambda = fg$lambda, tol = 1e-9)
  expect_lt(max(f$kkt), 1e-9)
  expect_lt(max(abs(f$beta - fg$beta[-1, ])), 1e-6)
  expect_lt(max(abs(f$a0 - fg$beta[1, ])), 1e-6)
})

test_that("group MCP on correlated (nonconvex) groups is certified, and group order does not matter", {
  set.seed(11); n <- 150; k <- 5; ng <- 12; p <- k * ng
  Z <- matrix(rnorm(n * p), n, p); grp <- rep(seq_len(ng), each = k)
  X <- Z + 1.5 * Z[, rep((seq_len(ng) - 1) * k + 1, each = k)]   # within-group correlation about 0.7
  y <- drop(X[, 1:10] %*% rnorm(10)) + rnorm(n)
  f <- sparsenal(X, y, penalty = "groupmcp", gamma_scale = "none", groups = grp, nlambda = 30, control = list(fdev = 0))   # full path
  expect_equal(length(f$lambda), 30L)
  expect_true(all(f$certified))
  perm <- sample(p); grp2 <- grp[perm]
  f2 <- sparsenal(X[, perm], y, penalty = "groupmcp", gamma_scale = "none", groups = grp2, lambda = f$lambda)
  # Same path up to the certified precision (block eigenbases differ by the permutation).
  expect_lt(max(abs(f2$beta[order(perm), ] - f$beta)), 1e-6)
  expect_lt(max(abs(f2$objective - f$objective) / f$objective), 1e-12)
  for (j in c(5, 15, 30)) expect_equal(f$objective[j], .gmcp_obj(f, X, y, j), tolerance = 1e-10)
})

test_that("group MCP is reachable from cv.sparsenal and predict", {
  set.seed(3); n <- 120; p <- 30; X <- matrix(rnorm(n * p), n, p); grp <- rep(1:10, each = 3)
  y <- drop(X[, 1:3] %*% c(1, -1, 1)) + rnorm(n)
  cv <- cv.sparsenal(X, y, penalty = "groupmcp", gamma_scale = "none", groups = grp, nfolds = 3, nlambda = 15)
  expect_true(is.finite(cv$lambda.min))
  expect_equal(dim(predict(cv$sparsenal.fit, X[1:4, ])), c(4L, length(cv$sparsenal.fit$lambda)))
  expect_error(sparsenal(Matrix::Matrix(X, sparse = TRUE), y, penalty = "groupmcp", gamma_scale = "none", groups = grp), "dense")
})

test_that("binomial group MCP matches grpreg grMCP at its effective concavity gamma / v, v = 1/4", {
  # grpreg's GLM group update is F(v ||z||, lambda, 0, gamma) / v with v = 1/4 for
  # the binomial (gdfit_glm.c), the exact minimizer for MCP with concavity gamma / v.
  skip_if_not_installed("grpreg")
  set.seed(9); n <- 400; k <- 4; ng <- 15; p <- k * ng
  X <- matrix(0, n, p)
  for (g in seq_len(ng)) { idx <- (g - 1) * k + seq_len(k)
    Z <- scale(matrix(rnorm(n * k), n, k), scale = FALSE); X[, idx] <- sqrt(n) * qr.Q(qr(Z)) }
  grp <- rep(seq_len(ng), each = k); y <- rbinom(n, 1, plogis(drop(X[, 1:8] %*% rnorm(8, sd = 0.5))))
  fg <- grpreg::grpreg(X, y, grp, penalty = "grMCP", family = "binomial", gamma = 3, eps = 1e-10, max.iter = 1e6)
  f <- sparsenal(X, y, family = "binomial", penalty = "groupmcp", gamma_scale = "none", groups = grp, gamma = 12,
                 lambda = fg$lambda, tol = 1e-9)
  expect_true(all(f$certified))
  expect_lt(max(abs(f$beta - fg$beta[-1, ])), 1e-4)
  expect_lt(max(abs(f$a0 - fg$beta[1, ])), 1e-4)
})

test_that("Poisson group MCP on correlated groups is certified by an independent stationarity check", {
  set.seed(13); n <- 300; k <- 3; ng <- 20; p <- k * ng
  Z <- matrix(rnorm(n * p), n, p); grp <- rep(seq_len(ng), each = k)
  X <- Z + Z[, rep((seq_len(ng) - 1) * k + 1, each = k)]
  y <- rpois(n, exp(0.3 * drop(X[, 1:6] %*% rep(c(1, -1), 3)) / 2))
  f <- sparsenal(X, y, family = "poisson", penalty = "groupmcp", gamma_scale = "none", groups = grp, nlambda = 25)
  expect_true(all(f$certified))
  sc <- sqrt(colMeans(sweep(X, 2, colMeans(X))^2)); Xs <- sweep(sweep(X, 2, colMeans(X)), 2, sc, "/")
  for (j in seq_along(f$lambda)) {
    bs <- f$beta[, j] * sc; mu <- exp(f$a0[j] + drop(X %*% f$beta[, j]))
    g <- drop(crossprod(Xs, mu - y)) / n; lam <- f$lambda[j]; res <- 0
    for (gg in seq_len(ng)) { i <- which(grp == gg); v <- bs[i] - g[i]; t <- sqrt(sum(v^2)); mu_g <- lam * sqrt(k)
      pr <- if (t <= mu_g) 0 * v else if (t <= 3 * mu_g) v * (t - mu_g) / (1 - 1 / 3) / t else v
      res <- res + sum((bs[i] - pr)^2) }
    expect_lt(max(sqrt(res), abs(mean(mu - y))) / (1 + sqrt(sum(bs^2)) + sqrt(sum(g^2))), 1e-6)
  }
})
