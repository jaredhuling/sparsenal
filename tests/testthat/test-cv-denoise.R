# Tuning lambda for x = NULL Gaussian denoising: data thinning and SURE.
.cvd_chain <- function(p = 150, sd = 0.5, seed = 1) {
  set.seed(seed)
  list(D = fusion_matrix_1d(p), mu = rep(c(0, 2, -1), length.out = p, each = p / 3),
       y = rep(c(0, 2, -1), length.out = p, each = p / 3) + rnorm(p, sd = sd))
}

test_that("thinned parts sum to y and lambda.min is the mapped thinning minimum", {
  pr <- .cvd_chain()
  set.seed(11)
  cv <- cv.sparsenal(NULL, pr$y, penalty = "genlasso", D = pr$D)
  expect_s3_class(cv, "cv.sparsenal")
  expect_identical(cv$method, "thin")
  ws <- cv$workflow_spec
  expect_equal(ws$nfolds, 5L)
  expect_equal(rowSums(ws$thinned), pr$y, tolerance = 1e-12)
  expect_true(ws$sigma > 0.35 && ws$sigma < 0.75)          # true sd 0.5
  ok <- which(cv$eligible)
  j0 <- ok[which.min(cv$cvm[ok])]
  jm <- ok[which.min(abs(log(cv$lambda[ok]) - log(cv$lambda[j0] * sqrt(4 / 5))))]
  expect_equal(cv$lambda.min, cv$lambda[jm])
  expect_true(cv$lambda.min %in% cv$lambda)
  # The fit is reproducible from the seed.
  set.seed(11)
  cv2 <- cv.sparsenal(NULL, pr$y, penalty = "genlasso", D = pr$D)
  expect_identical(cv2$lambda.min, cv$lambda.min)
  expect_equal(cv2$cvm, cv$cvm)
})

test_that("the thinning selection is near the best lambda on the path", {
  pr <- .cvd_chain(p = 300, sd = 0.5, seed = 2)
  set.seed(3)
  cv <- cv.sparsenal(NULL, pr$y, penalty = "genlasso", D = pr$D)
  B <- as.matrix(cv$sparsenal.fit$beta)
  mse <- colMeans((B - pr$mu)^2)
  expect_lt(mse[cv$index["min"]] / min(mse), 2)
})

test_that("a supplied sigma is used and validated", {
  pr <- .cvd_chain(seed = 4)
  set.seed(5)
  cv <- cv.sparsenal(NULL, pr$y, penalty = "genlasso", D = pr$D, sigma = 0.5, nfolds = 3)
  expect_equal(cv$workflow_spec$sigma, 0.5)
  expect_identical(cv$workflow_spec$sigma_source, "supplied")
  expect_equal(ncol(cv$workflow_spec$thinned), 3L)
  expect_error(cv.sparsenal(NULL, pr$y, penalty = "genlasso", D = pr$D, sigma = -1), "positive")
  expect_error(cv.sparsenal(NULL, pr$y, penalty = "genlasso", D = pr$D, nfolds = 1), "at least 2")
})

test_that("SURE equals its formula with df the number of fused regions", {
  pr <- .cvd_chain(seed = 6)
  cv <- cv.sparsenal(NULL, pr$y, penalty = "genlasso", D = pr$D, method = "sure", sigma = 0.5)
  expect_identical(cv$method, "sure")
  B <- as.matrix(cv$sparsenal.fit$beta); p <- length(pr$y)
  df <- apply(B, 2, function(b) 1 + sum(abs(diff(b)) > 1e-8 * (1 + max(abs(b)))))
  expect_equal(cv$workflow_spec$df, df)
  expect_equal(cv$cvm, (colSums((pr$y - B)^2) + 2 * 0.25 * df - p * 0.25) / p, tolerance = 1e-12)
  expect_equal(cv$lambda.min, cv$lambda[which.min(cv$cvm)])
})

test_that("SURE is refused outside the fused lasso on an incidence D", {
  pr <- .cvd_chain(p = 60, seed = 7)
  expect_error(cv.sparsenal(NULL, pr$y, penalty = "genmcp", D = pr$D, method = "sure"), "fused lasso")
  expect_error(cv.sparsenal(NULL, pr$y, penalty = "genlasso", D = pr$D, gamma = 0.5, method = "sure"), "fused lasso")
  D2 <- Matrix::sparseMatrix(i = rep(1:58, 3), j = c(1:58, 2:59, 3:60), x = rep(c(1, -2, 1), each = 58), dims = c(58, 60))
  expect_error(cv.sparsenal(NULL, pr$y, penalty = "genlasso", D = D2, method = "sure"), "incidence")
})

test_that("thinning tunes generalized MCP and graph TWIN", {
  pr <- .cvd_chain(p = 90, seed = 8)
  set.seed(9)
  cm <- cv.sparsenal(NULL, pr$y, penalty = "genmcp", D = pr$D, nlambda = 20)
  expect_identical(cm$method, "thin")
  expect_true(is.finite(cm$lambda.min))
  set.seed(10)
  ct <- cv.sparsenal(NULL, pr$y, penalty = "gentwin.b", D = pr$D, tau = 0.7, nlambda = 12)
  expect_true(is.finite(ct$lambda.min))
  expect_equal(ct$sparsenal.fit$tau, 0.7)
  m <- nrow(pr$D)
  set.seed(10)
  cg <- cv.sparsenal(NULL, pr$y, penalty = "groupfusedtwin.b", D = pr$D, tau = 0.7, d.groups = seq_len(m),
                     group.weights = rep(1, m), nlambda = 12)
  expect_equal(cg$cvm, ct$cvm, tolerance = 1e-6)
})

test_that("denoising tuning refuses row-fold options", {
  pr <- .cvd_chain(p = 60, seed = 12)
  expect_error(cv.sparsenal(NULL, pr$y, penalty = "genlasso", D = pr$D, method = "alo"), "rows cannot be held out")
  expect_error(cv.sparsenal(NULL, pr$y, penalty = "genlasso", D = pr$D, foldid = rep(1:2, 30)), "foldid")
  expect_error(cv.sparsenal(NULL, pr$y, penalty = "genlasso", D = pr$D, weights = rep(1, 60)), "not yet supported")
  expect_error(cv.sparsenal(NULL, pr$y, penalty = "genlasso", D = pr$D, type.measure = "mae"), "mean squared error")
  x <- matrix(rnorm(600), 60, 10)
  expect_error(cv.sparsenal(x, pr$y, method = "thin"), "x = NULL")
})

test_that("inference never reuses a lambda tuned on the same y", {
  # infer() re-tunes on the fission selection copy (test-split-tune.R); it
  # refuses when that is impossible.
  pr <- .cvd_chain(p = 60, seed = 13)
  set.seed(14)
  cv <- cv.sparsenal(NULL, pr$y, penalty = "genlasso", D = pr$D)
  expect_error(infer(cv, x = NULL, y = pr$y), "known sigma")
  sv <- cv.sparsenal(NULL, pr$y, penalty = "genlasso", D = pr$D, method = "sure", sigma = 0.5)
  expect_error(infer(sv, x = NULL, y = pr$y, method = "split", s = sv$lambda.min), "numeric s")
})

test_that("structured TWIN tunes tau with lambda on shared thinned parts", {
  skip_on_cran()
  pr <- .cvd_chain(p = 90, seed = 15)
  set.seed(16)
  cv <- cv.sparsenal(NULL, pr$y, penalty = "gentwin.b", D = pr$D, tau = c(0.4, 1.2), nlambda = 12)
  expect_equal(nrow(cv$tau.grid), 2L)
  expect_equal(cv$tau.min, cv$tau.grid$tau[which.min(cv$tau.grid$min_cvm)])
  expect_equal(cv$sparsenal.fit$tau, cv$tau.min)
  # Each tau value alone, from the same seed, uses the same thinned parts.
  set.seed(16)
  c1 <- cv.sparsenal(NULL, pr$y, penalty = "gentwin.b", D = pr$D, tau = 0.4, nlambda = 12)
  expect_equal(cv$tau.grid$min_cvm[1], min(c1$cvm, na.rm = TRUE), tolerance = 1e-10)
  # The default searches the sigma-relative grid with a 30-value path.
  set.seed(17)
  ca <- cv.sparsenal(NULL, pr$y, penalty = "gentwin.b", D = pr$D)
  expect_equal(ca$tau.grid$multiplier, c(0.5, 1, 1.5, 2, 3, 4, 6, 8, 12))
  expect_equal(ca$tau.grid$tau, ca$tau.grid$multiplier * ca$workflow_spec$sigma)
  expect_lte(length(ca$lambda), 30L)
  expect_error(cv.sparsenal(NULL, pr$y, penalty = "gentwin.b", D = pr$D, tau = "auto", method = "sure"), "thin")
  expect_error(cv.sparsenal(NULL, pr$y, penalty = "gentwin.b", D = pr$D, tau = c(1, -1)), "positive")
  x <- matrix(rnorm(900), 90, 10)
  expect_error(cv.sparsenal(x, pr$y, penalty = "twin.b", tau = c(0.1, 0.2)), "single number")
})
