test_that("the indexed design preserves training rows, reference levels and fold predictions", {
  set.seed(sum(utf8ToInt("two indexed factors in cross validation")))
  n <- 720L
  d <- data.frame(g = factor(rep(1:30, 24)), a = sample(1:9, n, TRUE),
                  x = rnorm(n), z = rnorm(n), off = runif(n), w = runif(n, .2, 2))
  d$y <- d$x + sin(d$a) + d$off + rnorm(n)
  f <- y ~ fuse(g, neighbors = "adjacent", reference = "3") + fuse(a, order = 2) +
    group(x, z) + offset(off)
  d$fold <- rep(c("north", "south", "west"), each = n / 3)
  d$w[1:10] <- 0
  dense <- .formula_design(f, d, list(), FALSE)$x
  indexed <- .formula_design(f, d, list(), FALSE, indexed = TRUE)$x
  keep <- d$fold != "north"
  train <- .cv_fold_design(indexed, keep, "groupfused")
  expect_s3_class(train, "sparsenal_indexed_formula")
  expect_equal(.terms_expand(train), dense[keep, , drop = FALSE])
  for (pen in c("lasso", "mcp")) {
    fit <- function() cv.sparsenal(f, d, weights = w, foldid = fold, penalty = pen,
                                   lambda = c(.25, .12, .06), type.measure = "mae")
    a <- withr::with_envvar(c(SSNAL_TERMS_CV_MOMENTS = NA_character_), fit())
    b <- withr::with_envvar(c(SSNAL_TERMS_CV_MOMENTS = "0"), fit())
    expect_null(b$sparsenal.fit$fit_spec$moment_rows)
    expect_true(all(vapply(a$fold_diagnostics$specifications,
                           function(s) !is.null(s$moment_rows), NA)))
    expect_equal(a$workflow_spec$foldid, match(d$fold, unique(d$fold)))
    expect_equal(a$cvm, b$cvm, tolerance = 1e-7)
    expect_equal(a$cvsd, b$cvsd, tolerance = 1e-7)
    expect_equal(a$eligible, b$eligible)
    expect_equal(a$index, b$index)
    expect_equal(predict(a, newdata = d), predict(b, newdata = d), tolerance = 1e-6)
  }
})

test_that("a level with weight in only one fold retains the original automatic grid", {
  set.seed(sum(utf8ToInt("held out reference with zero weights")))
  d <- data.frame(g = rep(1:25, 18), fold = rep(c(2, 4, 9), each = 150),
                  x = rnorm(450), y = rnorm(450))
  d$w <- as.numeric(d$g != 1 | d$fold == 2)
  fit <- function(grid = NULL) cv.sparsenal(y ~ fuse(g) + lasso(x), d, weights = w,
    foldid = fold, lambda = grid, nlambda = 5, lambda.min.ratio = .15)
  a <- withr::with_envvar(c(SSNAL_TERMS_CV_MOMENTS = NA_character_), fit())
  b <- withr::with_envvar(c(SSNAL_TERMS_CV_MOMENTS = "0"), fit())
  expect_null(a$sparsenal.fit$fit_spec$moment_rows)
  expect_equal(a$lambda, b$lambda)
  expect_equal(a$cvm, b$cvm)
  u <- withr::with_envvar(c(SSNAL_TERMS_CV_MOMENTS = NA_character_), fit(b$lambda))
  expect_null(u$fold_diagnostics$specifications[[1L]]$moment_rows)
  expect_true(!is.null(u$fold_diagnostics$specifications[[2L]]$moment_rows))
  expect_equal(u$cvm, b$cvm, tolerance = 1e-7)
  d <- d[d$w > 0, ]
  expect_null(fit()$sparsenal.fit$fit_spec$moment_rows)
})

test_that("random folds are drawn once and retain their order in mixed Gaussian CV", {
  set.seed(sum(utf8ToInt("random folds with a trend")))
  d <- data.frame(g = rep(1:24, 20), x = rnorm(480), y = rnorm(480))
  d$y <- d$x + d$y
  fit <- function() {
    set.seed(sum(utf8ToInt("generate the same folds")))
    cv.sparsenal(y ~ fuse(g, order = 2) + lasso(x), d, nfolds = 4,
                 nlambda = 6, lambda.min.ratio = .1)
  }
  a <- withr::with_envvar(c(SSNAL_TERMS_CV_MOMENTS = NA_character_), fit())
  b <- withr::with_envvar(c(SSNAL_TERMS_CV_MOMENTS = "0"), fit())
  expect_true(!is.null(a$sparsenal.fit$fit_spec$moment_rows))
  expect_identical(a$workflow_spec$foldid, b$workflow_spec$foldid)
  expect_equal(a$cvm, b$cvm, tolerance = 1e-7)
  expect_equal(a$cvsd, b$cvsd, tolerance = 1e-7)
  expect_equal(a$index, b$index)
})
