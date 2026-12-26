# Fission inference for denoising with lambda tuned on the selection copy U.
.st_chain <- function(p = 90, sd = 0.5, seed = 1) {
  set.seed(seed)
  mu <- rep(c(0, 2, -1), length.out = p, each = p / 3)
  list(D = fusion_matrix_1d(p), mu = mu, y = mu + rnorm(p, sd = sd), p = p, sd = sd)
}

test_that("tune = 'thin' selects lambda by thinning on U rebuilt from the seed", {
  pr <- .st_chain()
  si <- split_infer(NULL, pr$y, penalty = "genlasso", D = pr$D, sigma = pr$sd, tune = "thin", seed = 7)
  expect_identical(si$selection_tuning$method, "thin")
  expect_equal(si$selection_tuning$nfolds, 5L)
  expect_equal(si$selection_tuning$sigma_U, pr$sd * sqrt(2))
  # Rebuild U and the thinning draws exactly as split_infer does.
  set.seed(7)
  w <- rnorm(pr$p, sd = pr$sd)
  U <- pr$y + w
  cvU <- cv.sparsenal(NULL, U, penalty = "genlasso", D = pr$D, method = "thin", nfolds = 5, sigma = pr$sd * sqrt(2))
  expect_equal(si$selection_lambda, cvU$lambda.min)
  # The refit on V = y - w: region means of V, standard error sigma sqrt(2) / sqrt(size).
  V <- pr$y - w
  reg <- si$structure$region
  expect_equal(unname(si$table$estimate), as.numeric(tapply(V, reg, mean)), tolerance = 1e-10)
  expect_equal(unname(si$table$std.error), pr$sd * sqrt(2) / sqrt(si$structure$region_size), tolerance = 1e-12)
})

test_that("infer() on a thinning-tuned denoising fit re-tunes on the selection copy", {
  pr <- .st_chain(seed = 2)
  set.seed(3)
  cv <- cv.sparsenal(NULL, pr$y, penalty = "genlasso", D = pr$D)
  expect_message(res <- infer(cv, x = NULL, y = pr$y, sigma = pr$sd, seed = 11), "re-tuned")
  si <- split_infer(NULL, pr$y, penalty = "genlasso", D = pr$D, sigma = pr$sd, tune = "thin", seed = 11)
  expect_equal(res$table, si$table)
  expect_equal(res$selection_lambda, si$selection_lambda)
  expect_identical(res$selected, res$boundary)
})

test_that("SURE tuning on U is available for the fused lasso", {
  pr <- .st_chain(seed = 4)
  si <- split_infer(NULL, pr$y, penalty = "genlasso", D = pr$D, sigma = pr$sd, tune = "sure", seed = 5)
  expect_identical(si$selection_tuning$method, "sure")
  expect_true(nrow(si$table) >= 1L)
})

test_that("tuned denoising inference refuses unsafe requests", {
  pr <- .st_chain(seed = 6)
  expect_error(split_infer(NULL, pr$y, penalty = "genlasso", D = pr$D, sigma = pr$sd, tune = "thin", lambda = 1),
               "either lambda or tune")
  expect_error(split_infer(NULL, pr$y, penalty = "genlasso", D = pr$D, tune = "thin"), "known sigma")
  x <- matrix(rnorm(90 * 5), 90, 5)
  expect_error(split_infer(x, pr$y, tune = "thin", sigma = 1), "x = NULL")
  set.seed(8)
  cv <- cv.sparsenal(NULL, pr$y, penalty = "genlasso", D = pr$D)
  expect_error(infer(cv, x = NULL, y = pr$y), "known sigma")
  expect_error(infer(cv, x = NULL, y = pr$y, sigma = 0.5, s = cv$lambda.min), "numeric s")
  expect_error(infer(cv, x = NULL, y = pr$y, sigma = 0.5, method = "polyhedral"), "Polyhedral")
})

test_that("intervals after tuning on U cover the region-mean projection (smoke)", {
  skip_on_cran()
  pr <- .st_chain(p = 60, seed = 9)
  hits <- 0; total <- 0
  for (r in 1:60) {
    set.seed(1000 + r)
    y <- pr$mu + rnorm(pr$p, sd = pr$sd)
    si <- split_infer(NULL, y, penalty = "genlasso", D = pr$D, sigma = pr$sd, tune = "thin", seed = 2000 + r)
    target <- as.numeric(tapply(pr$mu, si$structure$region, mean))
    hits <- hits + sum(si$table$conf.low <= target & target <= si$table$conf.high)
    total <- total + length(target)
  }
  # Exact 95% coverage given the selection; with several hundred intervals the
  # pooled rate lies well within this band unless the selection leaks V.
  expect_gt(hits / total, 0.90)
  expect_lt(hits / total, 0.99)
})
