test_that("joint sparse GLM updates solve the original weighted score equations", {
  withr::local_envvar(c(SSNAL_GLM_ACTIVE_NEWTON = "0"))   # the coordinate-descent engine
  set.seed(973)
  n <- 360L
  u <- Matrix::rsparsematrix(n, 520L, .07)
  v <- Matrix::rsparsematrix(n, 520L, .07)
  x <- cbind(u, -.97 * u + sqrt(1 - .97^2) * v)
  x <- x[, sample.int(ncol(x))]
  w <- runif(n, .3, 2)
  w[1:5] <- 0
  off <- runif(n, -.15, .15)
  eta <- .65 * as.numeric(scale(u[, 1:6] %*% rep(c(-1, 1), 3))) + off
  for (family in list(binomial(), poisson())) {
    y <- if (family$family == "binomial") rbinom(n, 1, plogis(eta)) else
      rpois(n, exp(.6 * eta))
    for (sv in c(TRUE, FALSE)) {
      fit <- function(flag) withr::with_envvar(
        c(SSNAL_GLM_PAIRS = flag, SSNAL_GLM_WGRAM_CHECK = "1",
          SSNAL_GLM_ACTIVE = "1"),
        sparsenal(x, y, family = family, weights = w, offset = off,
                  nlambda = 24, lambda.min.ratio = .1, control = list(sieve = sv, glm_method = "cd", fdev = 0, devmax = 2)))
      ref <- fit("0")
      f <- fit(NA_character_)
      expect_identical(f$lambda, ref$lambda)
      expect_equal(sum(ref$diagnostics$cd_pair_updates), 0)
      expect_gt(sum(f$diagnostics$cd_pair_updates), 0)
      expect_equal(sum(f$diagnostics$glm_window_gram_check_failed), 0)
      expect_true(all(f$certified & ref$certified))
      expect_lt(max(abs(f$objective - ref$objective)), 1e-8)

      # Recompute the original likelihood score at every lambda.
      b <- as.matrix(f$beta)
      mu <- sweep(as.matrix(x %*% b), 2, f$a0, "+") + off
      mu[] <- family$linkinv(mu)
      r <- w * (mu - y) / sum(w)
      g <- (as.matrix(Matrix::crossprod(x, r)) -
            outer(f$fit_spec$center, colSums(r))) / f$fit_spec$scale
      violation <- pmax(abs(g) - rep(f$lambda, each = ncol(x)), 0)
      active <- b != 0
      violation[active] <- abs(g + sweep(sign(b), 2, f$lambda, "*"))[active]
      expect_lt(max(violation, abs(colSums(r))), 1e-5)
    }
  }
})
