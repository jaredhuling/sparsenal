# Tuning lambda for x = NULL Poisson denoising by Poisson (multinomial) thinning,
# and offsets for x = NULL tuning (R/cv-denoise.R).

# Seeds for this file: a base constant plus a test offset.
.cvp_seed <- function(i) 1700L + as.integer(i)

# Piecewise-constant Poisson chain: 4 jumps in the log rate, exposure varying
# smoothly by a factor of 3, counts y ~ Poisson(exposure * rate).
.cvp_chain <- function(p = 400, seed = 1) {
  set.seed(seed)
  rate <- rep(c(4, 10, 3, 8, 15), length.out = p, each = p / 5)
  expo <- 2 + cos(seq(0, 3 * pi, length.out = p))       # in [1, 3]
  list(D = fusion_matrix_1d(p), rate = rate, expo = expo, offset = log(expo),
       y = stats::rpois(p, expo * rate))
}

test_that("thin pieces sum to y and are integers", {
  set.seed(.cvp_seed(1))
  y <- stats::rpois(200, 5)
  P <- sparsenal:::.thin_pieces(y, 5L, family = "poisson")
  expect_equal(dim(P), c(200L, 5L))
  expect_true(all(P >= 0))
  expect_true(all(P == round(P)))
  expect_identical(as.numeric(rowSums(P)), as.numeric(y))
})

test_that("thinned parts are independent Poisson", {
  set.seed(.cvp_seed(2))
  mu <- 6; K <- 4L; R <- 2000L
  y <- stats::rpois(R, mu)                 # 2,000 replicates of one mu
  P <- sparsenal:::.thin_pieces(y, K, family = "poisson")
  # Under independence the sample correlation has sd about 1 / sqrt(R) (0.022 at
  # R = 2000); a 4-SE bound keeps the check from failing for correct code on an
  # unlucky seed (a 0.03 bound, about 1.3 SE, would fail roughly 1 seed in 5).
  expect_lt(abs(stats::cor(P[, 1], P[, 2])), 4 / sqrt(R))
  se <- sqrt(mu / K / R)                   # Poisson(mu / K): variance mu / K
  expect_lt(abs(mean(P[, 1]) - mu / K), 3 * se)
  expect_lt(abs(mean(P[, 2]) - mu / K), 3 * se)
})

test_that("poisson thinning matches its definition on a small chain", {
  pr <- .cvp_chain(p = 60, seed = .cvp_seed(3))
  set.seed(.cvp_seed(4))
  cv <- cv.sparsenal(NULL, pr$y, penalty = "genlasso", family = "poisson", D = pr$D,
                     offset = pr$offset, nlambda = 12, control = list(fdev = 0, devmax = 2))   # the whole grid
  expect_s3_class(cv, "cv.sparsenal")
  expect_identical(cv$method, "thin")
  expect_identical(cv$type.measure, "deviance")
  ws <- cv$workflow_spec
  K <- ws$nfolds
  expect_equal(K, 5L)
  P <- ws$thinned
  expect_identical(as.numeric(rowSums(P)), as.numeric(pr$y))
  expect_equal(ws$lambda_map, sqrt(K / (K - 1)))
  # Recompute the thinned held-out deviance from the stored parts: fold k fits
  # y - y_k with offset o + log((K - 1) / K) and scores y_k against exp(o + u) / K.
  lam <- cv$lambda
  dev <- sapply(seq_len(K), function(k) {
    f <- sparsenal(NULL, pr$y - P[, k], penalty = "genlasso", family = "poisson", D = pr$D,
                   offset = pr$offset + log((K - 1) / K), lambda = lam)
    U <- sweep(as.matrix(f$beta), 2, f$a0, "+")
    m <- exp(pr$offset + U) / K
    yk <- P[, k]
    ylogy <- (yk > 0) * yk * log(pmax(yk, 1) / m)     # n x nl; 0 where yk = 0
    colMeans(2 * (ylogy - (yk - m)))
  })
  ok <- cv$eligible
  expect_equal(cv$cvm[ok], rowMeans(dev)[ok], tolerance = 1e-8)
  # lambda.min is the thinning argmin mapped by sqrt(K / (K - 1)), rounded to the grid.
  okk <- which(ok)
  j0 <- okk[which.min(cv$cvm[okk])]
  jm <- okk[which.min(abs(log(lam[okk]) - log(lam[j0] * sqrt(K / (K - 1)))))]
  expect_equal(cv$lambda.min, lam[jm])
  # Reproducible from the seed.
  set.seed(.cvp_seed(4))
  cv2 <- cv.sparsenal(NULL, pr$y, penalty = "genlasso", family = "poisson", D = pr$D,
                      offset = pr$offset, nlambda = 12, control = list(fdev = 0, devmax = 2))
  expect_identical(cv2$lambda.min, cv$lambda.min)
  # The offset defaults to zero.
  set.seed(.cvp_seed(5))
  c0 <- cv.sparsenal(NULL, pr$y, penalty = "genlasso", family = poisson(), D = pr$D, nlambda = 8)
  expect_true(is.finite(c0$lambda.min))
})

test_that("poisson thinning selects near the oracle", {
  skip_on_cran()
  # End-to-end sanity check only: at this grid density it does not distinguish
  # the lambda maps (1, sqrt(K / (K - 1)), K / (K - 1)) or a K versus K - 1
  # test-mean factor; the definition test above pins those.
  hits <- vapply(seq_len(10), function(s) {
    pr <- .cvp_chain(p = 400, seed = .cvp_seed(100 + s))
    set.seed(.cvp_seed(200 + s))
    cv <- cv.sparsenal(NULL, pr$y, penalty = "genlasso", family = "poisson", D = pr$D,
                       offset = pr$offset, nlambda = 20)
    f <- cv$sparsenal.fit
    R <- exp(sweep(as.matrix(f$beta), 2, f$a0, "+"))      # rate estimates exp(u)
    err <- colMeans((R - pr$rate)^2)
    err[cv$index["min"]] <= 1.5 * min(err[cv$eligible])
  }, logical(1))
  expect_gte(sum(hits), 8)
})

test_that("gaussian offset equals shifted response", {
  set.seed(.cvp_seed(6))
  p <- 120
  mu <- rep(c(0, 2, -1), each = p / 3)
  o <- sin(seq_len(p) / 7)
  y <- mu + o + stats::rnorm(p, sd = 0.5)
  D <- fusion_matrix_1d(p)
  set.seed(.cvp_seed(7))
  a <- cv.sparsenal(NULL, y, penalty = "genlasso", D = D, offset = o)
  set.seed(.cvp_seed(7))
  b <- cv.sparsenal(NULL, y - o, penalty = "genlasso", D = D)
  expect_identical(a$lambda.min, b$lambda.min)
  expect_identical(a$lambda.1se, b$lambda.1se)
  expect_equal(a$cvm, b$cvm)
  expect_equal(as.matrix(a$sparsenal.fit$beta), as.matrix(b$sparsenal.fit$beta))
  # The object records that its response was shifted.
  expect_equal(a$workflow_spec$offset, o)
  expect_match(a$workflow_spec$offset_handling, "subtracted from y")
  expect_null(b$workflow_spec$offset)
})

test_that("infer on a gaussian offset fit subtracts the stored offset", {
  set.seed(.cvp_seed(9))
  p <- 90
  mu <- rep(c(0, 3, -1), each = p / 3)
  o <- cos(seq_len(p) / 5)
  y <- mu + o + stats::rnorm(p, sd = 0.5)
  D <- fusion_matrix_1d(p)
  set.seed(.cvp_seed(10))
  a <- cv.sparsenal(NULL, y, penalty = "genlasso", D = D, offset = o)
  set.seed(.cvp_seed(11))
  msgs <- character()
  ia <- withCallingHandlers(infer(a, NULL, y, sigma = 0.5),
                            message = function(m) { msgs <<- c(msgs, conditionMessage(m)); invokeRestart("muffleMessage") })
  expect_true(any(grepl("subtracting the stored offset", msgs)))
  set.seed(.cvp_seed(10))
  b <- cv.sparsenal(NULL, y - o, penalty = "genlasso", D = D)
  set.seed(.cvp_seed(11))
  ib <- suppressMessages(infer(b, NULL, y - o, sigma = 0.5))
  expect_equal(ia$table, ib$table)
  expect_error(suppressMessages(infer(a, NULL, y[-1], sigma = 0.5)), "stored offset has length")
})

test_that("infer refuses a poisson thinning fit", {
  pr <- .cvp_chain(p = 60, seed = .cvp_seed(12))
  set.seed(.cvp_seed(13))
  cv <- cv.sparsenal(NULL, pr$y, penalty = "genlasso", family = "poisson", D = pr$D,
                     offset = pr$offset, nlambda = 8)
  expect_identical(cv$workflow_spec$family, "poisson")
  expect_equal(cv$workflow_spec$offset, pr$offset)
  expect_error(infer(cv, NULL, pr$y, sigma = 1), "not available for a Poisson thinning fit")
})

test_that("unsupported combinations stop", {
  pr <- .cvp_chain(p = 40, seed = .cvp_seed(8))
  yb <- as.numeric(pr$y > stats::median(pr$y))
  expect_error(cv.sparsenal(NULL, yb, penalty = "genlasso", family = "binomial", D = pr$D),
               "Gaussian identity.*Poisson")
  expect_error(cv.sparsenal(NULL, pr$y, penalty = "genlasso", family = "poisson", D = pr$D,
                            weights = rep(1, 40)), "weights.*offset")
  expect_error(cv.sparsenal(NULL, pr$y, penalty = "genlasso", D = pr$D, weights = rep(1, 40)),
               "weights.*offset")
  expect_error(cv.sparsenal(NULL, pr$y, penalty = "genlasso", family = "poisson", D = pr$D,
                            method = "sure"), "method = 'thin'")
  expect_error(cv.sparsenal(NULL, pr$y, penalty = "genmcp", family = "poisson", D = pr$D),
               "penalty = 'genlasso'")
  expect_error(cv.sparsenal(NULL, pr$y, penalty = "gentwin.b", family = "poisson", D = pr$D),
               "penalty = 'genlasso'")
  expect_error(cv.sparsenal(NULL, pr$y, penalty = "genlasso", family = "poisson", D = pr$D,
                            gamma = 0.5), "gamma = 0")
  expect_error(cv.sparsenal(NULL, pr$y, penalty = "genlasso", family = poisson(link = "sqrt"),
                            D = pr$D), "log link")
  expect_error(cv.sparsenal(NULL, pr$y, penalty = "genlasso", family = "poisson", D = pr$D,
                            type.measure = "mse"), "deviance")
  expect_error(cv.sparsenal(NULL, pr$y + 0.5, penalty = "genlasso", family = "poisson", D = pr$D),
               "integer")
  expect_error(cv.sparsenal(NULL, pr$y, penalty = "genlasso", family = "poisson", D = pr$D,
                            sigma = 1), "sigma")
  expect_error(cv.sparsenal(NULL, pr$y, penalty = "genlasso", family = "poisson", D = pr$D,
                            offset = rep(0, 39)), "length")
})
