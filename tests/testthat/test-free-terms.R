test_that("latent copies and unpenalized columns use the same original design", {
  set.seed(sum(utf8ToInt("overlap with two free columns")))
  n <- 160L
  X <- matrix(rnorm(n * 8), n)
  h <- X[, 2]
  X[, 2] <- X[, 1] + 1e-8 * h
  off <- runif(n, -0.15, 0.15)
  w <- sample(1:3, n, TRUE)
  y <- off + 0.5 * h - X[, 4] + rnorm(n)
  terms <- list(group(list(3:5, 4:6, 6:8), overlap = "latent"))
  for (pen in c("lasso", "mcp")) {
    f <- suppressMessages(sparsenal(X, y, terms = terms, penalty = pen,
      other = "unpenalized", weights = w, offset = off, lambda = c(0.2, 0.05)))
    expect_true(isTRUE(f$fit_spec$free_recovery))
    expect_true(all(f$certified))
    op <- f$term_penalty
    expect_gt(nrow(f$latent), ncol(X))
    combined <- rowsum(f$latent, op$from)
    expect_lt(max(abs(combined - f$beta)), 1e-10)
    r <- y - predict(f, X, type = "link", newoffset = off)
    expect_equal(as.numeric(f$loss), as.numeric(colSums(w * r^2) / (2 * sum(w))),
                 tolerance = 1e-9)
    expect_lt(max(abs(colSums(w * r * h))) / sum(w), 2e-6)
  }
  cy <- cbind(time = 1 + floor(5 * rexp(n, exp(0.4 * h - X[, 4]))),
              status = rbinom(n, 1, 0.8))
  for (tie in c("efron", "breslow")) {
    f <- suppressMessages(sparsenal(X, cy, terms = terms, family = "cox", ties = tie,
      other = "unpenalized", weights = w, offset = off, lambda = c(0.2, 0.05)))
    expect_true(isTRUE(f$free_recovery))
    expect_true(all(f$certified))
    expect_lt(max(abs(rowsum(f$latent, f$term_penalty$from) - f$beta)), 1e-10)
    expect_lt(max(f$gap), 1e-6)
  }
})

test_that("indexed folds reproduce predictions after recovery of free slopes", {
  set.seed(sum(utf8ToInt("indexed holdout with unpenalized difference")))
  n <- 400L
  a <- rnorm(n)
  h <- rnorm(n)
  d <- data.frame(y = h + rnorm(n), a, b = a + 1e-9 * h, x = rnorm(n),
                  g = rep(1:25, length.out = n))
  off <- runif(n, -0.1, 0.1)
  w <- runif(n, 0.1, 2)
  test <- d$g == 4 | seq_len(n) %% 4 == 1
  for (frm in list(y ~ a + b + fuse(g) + lasso(x), y ~ a + b + fuse(x, by = g))) {
    op <- .formula_design(frm, d, list(), FALSE, indexed = TRUE)
    expect_s3_class(op$x, "sparsenal_indexed_formula")
    X <- .terms_expand(op$x)
    fit <- suppressMessages(sparsenal(X[!test, ], d$y[!test], terms = op$terms,
      weights = w[!test], offset = off[!test], other = "unpenalized", lambda = c(0.2, 0.05)))
    expect_true(isTRUE(fit$fit_spec$free_recovery))
    expect_true(all(fit$certified))
    loss <- .cv_fold_loss(fit, op$x, test, d$y, off, w, gaussian(), "mse")
    pred <- predict(fit, X[test, ], type = "link", newoffset = off[test])
    ref <- colSums(w[test] * (d$y[test] - pred)^2) / sum(w[test])
    expect_equal(as.numeric(loss), as.numeric(ref), tolerance = 1e-12)
  }
})
