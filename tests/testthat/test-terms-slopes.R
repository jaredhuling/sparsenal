test_that("varying slopes preserve the design and joint weighted cross products", {
  set.seed(sum(utf8ToInt("varying slope column order")))
  g <- sample(rep(1:24, 30))
  n <- length(g)
  d <- data.frame(g = ordered(g, levels = sample(1:24)), h = sample(1:10, n, TRUE),
                  x = rnorm(n), z = rnorm(n), y = rnorm(n))
  w <- runif(n) * (seq_len(n) %% 9 != 0)
  for (f in list(y ~ fuse(x, by = g), y ~ group(x, z, by = g),
                 y ~ fuse(g) + fuse(cbind(z, x), by = g, joint = TRUE),
                 y ~ fuse(x, by = g) + group(z, by = h) + fuse(h))) {
    a <- .formula_design(f, d, list(), FALSE, indexed = TRUE)$x
    X <- .formula_design(f, d, list(), FALSE)$x
    expect_s3_class(a, "sparsenal_indexed_formula")
    expect_equal(.terms_expand(a), X)
    m <- .terms_moments(a, d$y, w)
    Z <- cbind(X, d$y)
    Z <- sqrt(w) * sweep(Z, 2, colSums(w * Z) / sum(w))
    expect_equal(unname(crossprod(cbind(m$X, m$y))), unname(crossprod(Z)), tolerance = 1e-9)
  }
})

test_that("mixed slope fits and held out predictions agree with the original rows", {
  set.seed(sum(utf8ToInt("joint slopes with offsets")))
  n <- 600L
  g <- sample(rep(1:25, 24))
  d <- data.frame(g, x = rnorm(n), z = rnorm(n), v = rnorm(n), off = runif(n),
                  w = runif(n, .2, 1.5), fold = sample(rep(1:3, 200)))
  d$y <- d$off + d$x * (g > 12) + .4 * d$z + rnorm(n)
  for (f in list(y ~ fuse(cbind(x, z), by = g, joint = TRUE) + lasso(v),
                 y ~ group(x, z, by = g) + lasso(v))) for (p in c("lasso", "mcp")) {
    fit <- function() cv.sparsenal(f, d, weights = w, offset = off, penalty = p,
                                    foldid = fold, lambda = c(.2, .1, .05))
    a <- withr::with_envvar(c(SSNAL_TERMS_SLOPES = NA_character_), fit())
    b <- withr::with_envvar(c(SSNAL_TERMS_SLOPES = "0"), fit())
    expect_null(b$sparsenal.fit$fit_spec$moment_rows)
    expect_true(all(vapply(a$fold_diagnostics$specifications,
                           function(s) !is.null(s$moment_rows), NA)))
    expect_true(all(a$fold_diagnostics$certified & b$fold_diagnostics$certified))
    expect_equal(a$sparsenal.fit$objective, b$sparsenal.fit$objective, tolerance = 1e-7)
    expect_equal(a$cvm, b$cvm, tolerance = 1e-7)
    expect_equal(a$cvsd, b$cvsd, tolerance = 1e-7)
    expect_equal(predict(a, newdata = d, newoffset = d$off),
                 predict(b, newdata = d, newoffset = d$off), tolerance = 1e-6)
  }
})

test_that("missing strata and dependent slopes retain the original rows", {
  set.seed(sum(utf8ToInt("slopes in small strata")))
  d <- data.frame(g = rep(1:25, 12), x = rnorm(300), z = rnorm(300), y = rnorm(300))
  d$z[d$g == 2] <- d$x[d$g == 2]
  f <- y ~ fuse(cbind(x, z), by = g)
  x <- .formula_design(f, d, list(), FALSE, indexed = TRUE)$x
  expect_null(.terms_moments(x, d$y, NULL))
  expect_null(.terms_moments(x, d$y, as.numeric(d$g != 3)))
  expect_true(.cv_absent_level(x, 1 + d$g %% 3, NULL))
  keep <- d$g != 1
  expect_equal(.cv_fold_design(x, keep, "groupfused"), .terms_expand(x)[keep, , drop = FALSE])
})
