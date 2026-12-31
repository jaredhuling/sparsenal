test_that("Gaussian group MCP stopping retains the prefix of an unrestricted path", {
  # Five slopes at each grid location. Correlated predictors can give
  # an almost interpolating intermediate iterate before the fit settles.
  k <- 8L
  m <- k * k
  n <- 106L
  K <- 5L
  seed <- Reduce(function(s, z) (s * 131 + z) %% 2147483629,
                 utf8ToInt("grid|8|106|5|4|gaussian"), 7)
  set.seed(seed)
  x <- sqrt(1 - .85) * matrix(rnorm(n * m * K), n) + sqrt(.85) * rnorm(n)
  a <- matrix(seq_len(m), k)
  edges <- rbind(cbind(c(a[-k, ]), c(a[-1, ])), cbind(c(a[, -k]), c(a[, -1])))
  region <- c(outer(cut(1:k, 4, labels = FALSE), cut(1:k, 5, labels = FALSE),
                    function(i, j) i + 4 * (j - 1)))
  eta <- drop(x %*% c(replicate(K, rnorm(20)[region])))
  y <- 1.7 * eta / sd(eta) + rnorm(n)
  D <- kronecker(Matrix::Diagonal(K), graph_diff_matrix(edges, m))
  id <- rep(seq_len(nrow(edges)), K)
  run <- function(limit) sparsenal(x, y, penalty = "groupfusedmcp", D = D,
    d.groups = id, nlambda = 18, lambda.min.ratio = .05, control = list(devmax = limit))
  full <- run(2)
  dev <- colSums((x %*% as.matrix(full$beta) - y)^2)
  fraction <- 1 - dev / sum((y - mean(y))^2)
  for (limit in c(.9, .999)) {
    fit <- run(limit)
    stop_at <- which(seq_along(fraction) >= 5L & full$kkt <= full$tol & fraction > limit)
    keep <- seq_len(min(c(stop_at, length(full$lambda))))
    expect_equal(fit$lambda, full$lambda[keep], tolerance = 1e-10)
    expect_true(all(fit$certified))
    expect_equal(fit$objective, full$objective[keep], tolerance = 1e-7)
    expect_equal(as.matrix(fit$beta), as.matrix(full$beta)[, keep, drop = FALSE],
                 tolerance = 1e-6)
  }
})
