# One-column warm_beta continues a path, and fold.stop = "auto" uses it.

resume_data <- function(n, p, fam, sparse = FALSE) {
  set.seed(6120)
  x <- if (sparse) Matrix::rsparsematrix(n, p, .15) else matrix(rnorm(n * p), n)
  eta <- 1.5 * as.numeric(scale(x[, c(1, 6, 11)] %*% c(1, -1, .8)))
  y <- switch(fam, gaussian = eta + rnorm(n), binomial = rbinom(n, 1, plogis(eta)),
              poisson = rpois(n, exp(.5 * eta)))
  list(x = x, y = y, g = rep(seq_len(p / 5), each = 5), w = runif(n, .5, 1.5))
}

test_that("a path continued from its last solution equals a single pass", {
  skip_on_cran()
  cases <- expand.grid(fam = c("gaussian", "binomial", "poisson"), pen = c("lasso", "group", "sgl"),
                       wide = c(TRUE, FALSE), sparse = c(FALSE, TRUE), stringsAsFactors = FALSE)
  cases <- cases[!(cases$fam == "gaussian" & cases$pen == "lasso"), ]
  for (i in seq_len(nrow(cases))) {
    cs <- cases[i, ]
    d <- if (cs$wide) resume_data(60, 150, cs$fam, cs$sparse) else resume_data(150, 40, cs$fam, cs$sparse)
    f <- function(l, b = NULL, ...) suppressWarnings(do.call(sparsenal, exported_args(list(d$x, d$y, family = cs$fam,
      penalty = if (cs$pen == "lasso") "lasso" else "sgl", alpha = if (cs$pen == "sgl") .5 else 0,
      groups = if (cs$pen != "lasso") d$g, weights = d$w, lambda = l, control = list(warm_beta = b, fdev = 0, devmax = 2), ...))))
    l1 <- f(NULL)$lambda[1]
    l <- l1 * .1^(0:15 / 15)
    all <- f(l)
    head <- f(l[1:8])
    tail <- f(l[9:16], structure(as.matrix(head$beta[, 8]), a0 = head$a0[8]))
    info <- paste(unlist(cs), collapse = " ")
    expect_true(all(all$certified, head$certified, tail$certified), info = info)
    expect_equal(c(head$objective, tail$objective), all$objective, tolerance = 1e-7, info = info)
    expect_equal(as.matrix(d$x %*% tail$beta), as.matrix(d$x %*% all$beta[, 9:16]),
                 tolerance = 1e-4, info = info)
  }
})

test_that("fold.stop = 'auto' keeps the curve and the selected values", {
  skip_on_cran()
  d <- resume_data(160, 300, "binomial")
  fo <- rep(1:4, length.out = 160)
  f <- function(...) suppressWarnings(do.call(cv.sparsenal, exported_args(list(d$x, d$y, family = "binomial", penalty = "group",
                                                   groups = d$g, foldid = fo, ...))))
  a <- f()
  b <- f(fold.stop = FALSE)
  s <- a$workflow_spec$fold_stop
  expect_true(s$stopped)
  expect_gt(length(s$prefixes), 1)
  k <- seq_len(s$fitted)
  expect_equal(a$cvm[k], b$cvm[k], tolerance = 1e-5)
  expect_true(all(is.na(a$cvm[-k])))
  expect_identical(a$lambda, b$lambda)
  expect_equal(c(a$lambda.min, a$lambda.1se), c(b$lambda.min, b$lambda.1se))
  expect_null(b$workflow_spec$fold_stop)
  expect_equal(nrow(a$fold_diagnostics$paths[[1]]), s$fitted)
  expect_equal(a$fold_diagnostics$paths[[1]]$lambda, a$lambda[k])
  diag <- sparsenal_diagnostics(a, folds = TRUE)
  expect_equal(nrow(diag), length(a$lambda) + 4L * s$fitted)
  expect_identical(diag$eligible[diag$sample == "fold-1"], a$eligible[k])
  # Threads and an unreachable rule give the same values.
  t2 <- f(threads = 2)
  expect_equal(t2$cvm, a$cvm)
  full <- f(fold.stop = 60)
  expect_false(full$workflow_spec$fold_stop$stopped)
  expect_equal(full$cvm, b$cvm, tolerance = 1e-5)
})

test_that("fold.stop = 'auto' is off for small, latent and other problems", {
  d <- resume_data(60, 40, "binomial")
  off <- function(cv) expect_null(cv$workflow_spec$fold_stop)
  off(cv.sparsenal(d$x, d$y, family = "binomial", nfolds = 3, nlambda = 10))
  off(suppressWarnings(cv.sparsenal(d$x, d$y, family = "binomial", penalty = "mcp", nfolds = 3, nlambda = 10)))
  off(cv.sparsenal(d$x, d$y, family = "binomial", penalty = "group", nfolds = 3, nlambda = 10,
                   groups = lapply(seq(1, 33, 8), function(i) i:min(i + 9, 40))))
  expect_error(cv.sparsenal(d$x, d$y, family = "binomial", control = list(fold.stop = "yes")), "auto")
})

test_that("a generated binomial MCP path ends at the first separated point", {
  set.seed(731002)
  x <- matrix(rnorm(300 * 120), 300)
  y <- rbinom(300, 1, plogis(-2 + 2 * x[, 1] - 2 * x[, 2]))
  f <- suppressWarnings(sparsenal(x, y, family = "binomial", penalty = "mcp"))
  ud <- f$stopping_reason %in% "unbounded_descent"
  expect_identical(which(ud), length(f$lambda))
  # A supplied grid is fitted as requested.
  l <- c(f$lambda, min(f$lambda) * c(.9, .8))
  g <- suppressWarnings(sparsenal(x, y, family = "binomial", penalty = "mcp", lambda = l, control = list(devmax = 2)))
  expect_length(g$lambda, length(l))
})
