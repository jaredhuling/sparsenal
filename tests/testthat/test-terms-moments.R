test_that("mixed formulas preserve the weighted joint Gram matrix including the response", {
  set.seed(sum(utf8ToInt("mixed terms joint gram")))
  n <- 720L
  g <- sample(rep(1:30, length.out = n))
  d <- data.frame(g = factor(g), u = sample(1:15, n, TRUE), x = cos(g) + rnorm(n),
                  z = rnorm(n), y = rnorm(n))
  f <- y ~ fuse(g, neighbors = "adjacent", reference = "3") + group(x, z) + fuse(u, order = 2)
  x <- .formula_design(f, d, list(), FALSE, indexed = TRUE)$x
  full <- .formula_design(f, d, list(), FALSE)$x
  expect_s3_class(x, "sparsenal_indexed_formula")
  expect_equal(.terms_expand(x), full)
  for (w in list(NULL, runif(n) * (seq_len(n) %% 7 != 0))) {
    a <- .terms_moments(x, d$y, w)
    X <- cbind(full, d$y)
    weight <- w %||% rep(1, n)
    X <- sqrt(weight) * sweep(X, 2, colSums(weight * X) / sum(weight))
    Z <- cbind(a$X, a$y)
    expect_equal(unname(crossprod(Z)), unname(crossprod(X)), tolerance = 1e-10)
    expect_lt(max(abs(colSums(Z))), 1e-9)
  }
})

test_that("mixed Gaussian terms preserve the path and the original loss", {
  set.seed(sum(utf8ToInt("mixed Gaussian path")))
  g <- sample(rep(1:30, 20))
  x <- sin(g / 2) + rnorm(length(g), sd = .3)
  d <- data.frame(g, x, w = runif(length(g), .2, 2), u = sample(1:12, length(g), TRUE),
                  z = rnorm(length(g)), off = g / 30, y = x + g / 15 + rnorm(length(g)))
  for (f in list(y ~ fuse(g, order = 2) + group(x, z) + offset(off),
                 y ~ fuse(g) + fuse(u) + offset(off))) for (pen in c("lasso", "mcp")) {
    fit <- function() sparsenal(f, d, weights = w, penalty = pen, nlambda = 8, lambda.min.ratio = .08)
    a <- withr::with_envvar(c(SSNAL_TERMS_MOMENTS = NA_character_), fit())
    b <- withr::with_envvar(c(SSNAL_TERMS_MOMENTS = "0"), fit())
    expect_lt(a$fit_spec$moment_rows, nrow(d))
    expect_equal(unname(a$fit_spec$dimensions["n"]), nrow(d))
    expect_true(all(a$certified & b$certified))
    expect_equal(a$lambda, b$lambda, tolerance = 1e-7)
    expect_equal(a$term_penalty$w, b$term_penalty$w, tolerance = 1e-8)
    expect_equal(a$objective, b$objective, tolerance = 1e-7)
    expect_equal(predict(a, d), predict(b, d), tolerance = 1e-6)
    loss <- colSums(d$w * (d$y - predict(a, d))^2) / (2 * sum(d$w))
    expect_equal(unname(a$loss), unname(loss), tolerance = 1e-8)
  }
})

test_that("singular data and levels of zero weight use the original rows", {
  set.seed(sum(utf8ToInt("dependent mixed terms")))
  g <- rep(1:24, 12)
  d <- data.frame(g, x = rnorm(length(g)), y = rnorm(length(g)))
  x <- .formula_design(y ~ fuse(g) + lasso(x), d, list(), FALSE, indexed = TRUE)$x
  expect_null(.terms_moments(x, d$y, as.numeric(g != 2)))
  expect_null(.terms_moments(x, d$x + g, NULL))
  d$x <- sin(g)
  f <- sparsenal(y ~ fuse(g) + lasso(x), d, lambda = c(.1, .05))
  expect_null(f$fit_spec$moment_rows)
  expect_true(all(f$certified))
})

test_that("latent copies preserve the default lambda range in mixed formulas", {
  set.seed(sum(utf8ToInt("latent copies affect dimensions")))
  n <- 720L
  g <- sample(rep(1:30, length.out = n))
  d <- data.frame(g, x = rnorm(n), z = rnorm(n), u = rnorm(n), v = rnorm(n),
                  y = rnorm(n) + cos(g))
  sets <- list(one = c("x", "z", "u", "v"), two = c("x", "z", "u"), three = c("x", "v"))
  for (pen in c("lasso", "mcp")) {
    fit <- function() sparsenal(y ~ fuse(g) + group(sets), d, penalty = pen, nlambda = 16)
    a <- withr::with_envvar(c(SSNAL_TERMS_MOMENTS = NA_character_), fit())
    b <- withr::with_envvar(c(SSNAL_TERMS_MOMENTS = "0"), fit())
    expect_null(a$fit_spec$moment_rows)
    expect_equal(a$lambda, b$lambda, tolerance = 1e-8)
    expect_equal(a$objective, b$objective, tolerance = 1e-7)
  }
})
