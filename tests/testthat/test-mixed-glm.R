test_that("adjacent slope weights project out all common slopes", {
  set.seed(sum(utf8ToInt("mixed regression slope projection")))
  k <- 16L
  n <- 20L * k
  g <- sample(rep(seq_len(k), 20L))
  x <- rnorm(n)
  z <- .9 * x + .1 * rnorm(n)
  Z <- matrix(0, n, 2L * k)
  Z[cbind(seq_len(n), 2L * g - 1L)] <- x
  Z[cbind(seq_len(n), 2L * g)] <- z
  units <- split(seq_len(2L * k), rep(seq_len(k), each = 2L))
  for (joint in c(FALSE, TRUE)) {
    b <- .term_blocks(fuse(units, joint = joint), NULL, ncol(Z), rep(1, ncol(Z)))
    for (w in list(NULL, runif(n, .2, 2), as.numeric(g > 1))) {
      if (!is.null(w)) w <- w / mean(w)
      xc <- sweep(Z, 2L, colSums((w %||% 1) * Z) / n)
      if (!is.null(w) && any(w == 0)) expect_null(.chain_noise(b, Z, w))
      else expect_equal(.chain_noise(b, Z, w), .fuse_noise(b, xc, w), tolerance = 1e-9)
    }
    # An observation in two strata of one slope invalidates the reduction.
    dense <- Z
    dense[1, c(1, 3)] <- 1
    expect_null(.chain_noise(b, dense, NULL))
    same <- Z
    same[, 2 * seq_len(k)] <- Z[, 2 * seq_len(k) - 1L]
    expect_null(.chain_noise(b, same, NULL))
  }
})

test_that("mixed GLM scores and bounds agree with the dense fits on the original rows", {
  skip_if_not_installed("withr")
  set.seed(sum(utf8ToInt("mixed likelihood curvature")))
  n <- 640L
  g <- sample(rep(1:40, 16))
  d <- data.frame(g = ordered(g), x = rnorm(n), off = runif(n, -.2, .2),
                  w = runif(n, .25, 2), fold = sample(rep(1:4, 160)))
  d$z <- .8 * d$x + .6 * rnorm(n)
  eta <- d$off + .45 * d$z + (g > 20) * .35 * d$x
  for (family in c("binomial", "poisson")) {
    d$y <- if (family == "binomial") rbinom(n, 1, plogis(eta)) else rpois(n, exp(eta))
    for (form in list(y ~ fuse(g) + lasso(x, z), y ~ fuse(g) + group(x, z),
                      y ~ fuse(cbind(x, z), by = g, joint = TRUE))) {
      fit <- function() cv.sparsenal(form, d, family = family, offset = off, weights = w,
        foldid = fold, lambda = c(.08, .04, .02), threads = 1)
      a <- fit()
      b <- withr::with_envvar(c(SSNAL_NO_GLM_ROW_INDEX = "1",
        SSNAL_NO_GF_GLM_GAP_REUSE = "1", SSNAL_TERMS_COMPACT = "0"), fit())
      for (cv in list(a, b)) {
        f <- cv$sparsenal.fit
        expect_true(all(f$certified & f$gap <= f$tol & f$kkt <= f$tol))
        expect_true(all(cv$fold_diagnostics$certified))
      }
      expect_equal(a$cvm, b$cvm, tolerance = 1e-6)
      expect_equal(a$index, b$index)
      expect_equal(a$sparsenal.fit$objective, b$sparsenal.fit$objective, tolerance = 1e-8)
      expect_equal(predict(a, newdata = d, newoffset = d$off),
                   predict(b, newdata = d, newoffset = d$off), tolerance = 1e-6)
    }
  }
})

test_that("a training fold with an absent stratum retains the dense predictions", {
  skip_if_not_installed("withr")
  n <- 1500L
  set.seed(810521L + n + 45L)
  g <- sample(rep(1:45, length.out = n))
  h <- sample(rep(1:12, length.out = n))
  a <- (g > 22.5) - .5
  x <- rnorm(n) + a
  z <- .8 * x + .6 * rnorm(n)
  u <- rnorm(n)
  w <- runif(n, .25, 2)
  off <- runif(n, -.3, .3)
  fold <- sample(rep(1:5, length.out = n))
  fold[g == 23] <- 1L
  eta <- .4*x - .25*z + .25*u + .65*a + .65*a*x - .15*(h > 6) + off
  d <- data.frame(g = ordered(g), x, z, u, w, off, fold, y = rpois(n, exp(.5 * eta)))
  fit <- function() cv.sparsenal(y ~ fuse(cbind(x, z), by = g, joint = TRUE) + lasso(u),
    d, family = "poisson", weights = w, offset = off, foldid = fold,
    lambda = c(.08, .04, .02), threads = 1)
  cv <- fit()
  ref <- withr::with_envvar(c(SSNAL_NO_GLM_ROW_INDEX = "1",
    SSNAL_NO_GF_GLM_GAP_REUSE = "1", SSNAL_TERMS_COMPACT = "0"), fit())
  expect_true(all(cv$fold_diagnostics$certified))
  expect_equal(cv$cvm, ref$cvm, tolerance = 1e-7)
  expect_equal(cv$index, ref$index)
})
