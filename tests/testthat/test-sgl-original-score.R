test_that("the group GLM sieve checks the likelihood and the intercept", {
  set.seed(8122)
  n <- 85L
  x <- Matrix::rsparsematrix(n, 24, .30)
  pw <- seq(.4, 1.6, length.out = n)
  off <- seq(-.3, .3, length.out = n)
  alpha <- .35
  for (code in c(3L, 7L)) {
    y <- if (code == 3L) rbinom(n, 1, .72) else rpois(n, 2)
    for (latent in c(FALSE, TRUE)) {
      map <- if (latent) c(1:24, 1:4) else 1:24
      gid <- rep(seq_len(length(map) / 4), each = 4)
      gw <- seq(.7, 1.2, length.out = max(gid))
      # With the large penalty the null fit has no active groups. Limit
      # the intercept update to one iteration so its score is observable.
      args <- list(y = y, weights = pw, offset = off, code = code,
                   theta = 1, var_power = 1.5, lambda = c(20, .035),
                   group_id = gid - 1L, weights_grp = gw, alpha = alpha,
                   sigma0 = 1, tol = 1e-7, max_irls = 1L, max_outer = 50L,
                   max_inner = 30L, colmap_r = if (latent) map - 1L)
      for (sparse in c(FALSE, TRUE)) {
        f <- if (sparse)
          do.call(sparsenal:::sparse_glm_sgl_sieve_path_cpp,
                  c(list(X = x, center = numeric(24), scale = rep(1, 24)), args))
        else do.call(sparsenal:::glm_sgl_sieve_path_cpp,
                     c(list(A = as.matrix(x)), args))
        X <- as.matrix(x)[, map, drop = FALSE]
        for (j in seq_along(args$lambda)) {
          b <- f$beta[, j]
          eta <- as.numeric(X %*% b) + f$a0[j] + off
          mu <- if (code == 3L) plogis(eta) else exp(eta)
          d <- if (code == 3L) mu * (1 - mu) else mu
          score <- pw * (mu - y)
          g <- as.numeric(crossprod(X, score)) / n
          lam <- args$lambda[j]
          v <- sign(b - g) * pmax(abs(b - g) - alpha * lam, 0)
          for (k in seq_along(gw)) {
            ix <- gid == k
            nv <- sqrt(sum(v[ix]^2))
            if (nv > 0) v[ix] <- v[ix] * max(1 - lam * (1 - alpha) * gw[k] / nv, 0)
          }
          w <- pw * d
          z <- eta - off + (y - mu) / d
          rhs <- crossprod(X, w * (z - weighted.mean(z, w))) / n
          expected <- max(abs(b - v), abs(mean(score))) /
            (1 + max(abs(b)) + max(abs(rhs)))
          expect_lt(abs(f$kkt[j] - expected), 1e-10)
          if (j == 1L) expect_gt(expected, 1e-5)
        }
      }
    }
  }
})
