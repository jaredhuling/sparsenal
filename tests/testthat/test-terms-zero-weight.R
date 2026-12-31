test_that("a level of zero weight does not shift the means of later levels", {
  t <- rep(1:9, 5)
  x <- outer(t, 2:9, "==") * 1
  y <- sin(seq_along(t)) + seq_along(t) / 10
  for (order in 1:2) for (absent in list(integer(), 6L)) {
    use <- !t %in% absent
    w <- as.numeric(t[use] != 4L)
    fit <- function() sparsenal(x[use, ], y[use], weights = w, lambda = c(.1, .03, .005),
                                terms = fuse(1:8, reference = TRUE, order = order))
    expect_no_warning(a <- fit())
    b <- withr::with_envvar(c(SSNAL_TERMS_SMOOTH = "0"), fit())
    expect_true(all(a$certified & b$certified))
    expect_equal(a$objective, b$objective, tolerance = 1e-6)
    xp <- x[use, ][w > 0, ]
    expect_equal(predict(a, xp), predict(b, xp), tolerance = 1e-5)
  }
})

test_that("a single fuse term uses the weights and offset on the original rows", {
  i <- seq_len(54)
  d <- data.frame(t = rep(c(7, 3, 5, 1, 2, 9, 6, 8, 4), 6), e = i / 50)
  d$y <- sin(d$t / 2) + d$e + cos(i) / 10
  d$w <- (1 + i %% 5) * (!d$t %in% c(1, 4, 8))
  for (form in list(y ~ fuse(t) + offset(e), y ~ fuse(t, order = 2) + offset(e))) {
    fit <- function(tol = 1e-6) sparsenal(form, data = d, weights = w, lambda = c(.1, .03, .005), tol = tol)
    expect_no_warning(a <- fit())
    b <- withr::with_envvar(c(SSNAL_TERMS_SMOOTH = "0"), fit())
    expect_true(all(a$certified & b$certified))
    expect_true(all(grepl("fused1d-exact|trend-exact", a$diagnostics$solver_route)))
    p <- predict(a, d)
    expect_equal(p[d$w > 0, ], predict(b, d)[d$w > 0, ], tolerance = 1e-6)
    op <- a$term_penalty
    loss <- colSums(d$w * (d$y - p)^2) / (2 * sum(d$w))
    penalty <- a$lambda * colSums(op$w * abs(as.matrix(op$D %*% as.matrix(a$beta))))
    expect_equal(as.numeric(loss + penalty), as.numeric(b$objective), tolerance = 1e-6)

    # The gap alone rules out the fast path for at least one point.
    expect_true(any(a$kkt < 1e-8 & a$gap > 1e-8))
    strict <- fit(1e-8)
    expect_false(any(grepl("fused1d-exact|trend-exact", strict$diagnostics$solver_route)))
    expect_true(all(strict$certified & strict$gap <= 1e-8 & strict$kkt <= 1e-8))
  }
})

test_that("a fold can leave only rows of weight zero at an interior level", {
  i <- seq_len(54)
  d <- data.frame(t = rep(c(7, 3, 5, 1, 2, 9, 6, 8, 4), 6), fold = rep(1:3, each = 18), e = i / 50)
  d$y <- sin(d$t / 2) + d$e + cos(i) / 10
  d$w <- (1 + i %% 5) * (d$t != 4 | d$fold == 1)
  cv <- function() cv.sparsenal(y ~ fuse(t, order = 2) + offset(e), data = d, weights = w,
                                foldid = fold, lambda = c(.1, .03, .005), threads = 1)
  expect_no_warning(a <- cv())
  b <- withr::with_envvar(c(SSNAL_TERMS_SMOOTH = "0"), cv())
  expect_true(all(is.finite(a$cvm)))
  expect_equal(a$cvm, b$cvm, tolerance = 1e-6)
  expect_equal(a$lambda.min, b$lambda.min)

  # First differences can give several optimal predictions at the missing
  # level. Compare with predictions from fits on the same training rows.
  first <- cv.sparsenal(y ~ fuse(t) + offset(e), data = d, weights = w, foldid = fold,
                        lambda = a$lambda, threads = 1)
  pred <- matrix(NA_real_, nrow(d), length(first$lambda))
  for (k in 1:3) {
    test <- d$fold == k
    f <- sparsenal(y ~ fuse(t) + offset(e), data = d[!test, ], weights = w, lambda = first$lambda)
    pred[test, ] <- predict(f, d[test, ])
  }
  expect_equal(first$cvm, colSums(d$w * (d$y - pred)^2) / sum(d$w), tolerance = 1e-6)
  level <- (pred - d$e)[match(3:5, d$t), ]
  expect_true(all(level[2, ] >= pmin(level[1, ], level[3, ]) - 1e-6 &
                  level[2, ] <= pmax(level[1, ], level[3, ]) + 1e-6))
})

test_that("fused MCP fits satisfy the score equations on the original rows", {
  d <- data.frame(t = rep(1:9, 5), y = sin(1:45) + (1:45) / 10)
  d$w <- as.numeric(d$t != 4)
  for (form in list(y ~ fuse(t), y ~ fuse(t, order = 2))) {
    expect_no_warning(f <- sparsenal(form, data = d, weights = w, penalty = "mcp", lambda = c(.1, .03, .005)))
    expect_true(all(f$certified))
    # Recover the dual from the level scores. It must balance the scores
    # and belong to the MCP subgradient at each fitted difference.
    M <- as.matrix(f$term_penalty$D)
    D <- cbind(-rowSums(M), M)
    p <- predict(f, d)
    score <- rowsum(d$w * (d$y - p), d$t) / sum(d$w)
    dual <- qr.solve(t(D), score)
    expect_lt(max(abs(score - crossprod(D, dual))), 1e-6)
    z <- D %*% p[1:9, ]
    slope <- pmax(outer(f$term_penalty$w, f$lambda) - abs(z) / f$gamma, 0)
    error <- ifelse(abs(z) > 1e-7, abs(dual - sign(z) * slope), pmax(abs(dual) - slope, 0))
    expect_lt(max(error), 1e-6)
  }
})

test_that("an extrapolated trend is checked on the positive weight rows", {
  d <- data.frame(t = rep(1:5, 3))
  d$w <- as.numeric(d$t <= 3)
  d$y <- 0.01 * (d$t - 2)
  # A straight line attains zero loss and zero second differences. The
  # relative gap can be ill conditioned when both are at machine precision.
  a <- suppressWarnings(sparsenal(y ~ fuse(t, order = 2), data = d,
                                  weights = w, lambda = 0.0003))
  expect_lt(max(abs(predict(a, d) - d$y)), 1e-7)
  expect_lt(a$objective, 1e-12)
})
