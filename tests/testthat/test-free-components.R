test_that("a weak difference of two free group means is retained", {
  set.seed(sum(utf8ToInt("free means for paired predictors")))
  n <- 516L
  k <- 130L
  x <- matrix(rnorm(n * 2L * k), n)
  # The sum of the third and fourth columns nearly equals the sum
  # of the first two. Both sums are unpenalized.
  u <- x[, 3L]
  x[, 3L] <- x[, 1L] + x[, 2L] - x[, 4L] + 1e-8 * u
  y <- .35 * u + rnorm(n)
  w <- rep(c(1, 2, 0, 1), length.out = n)
  D <- Matrix::sparseMatrix(i = rep(seq_len(k), each = 2L), j = seq_len(2L * k),
                            x = rep(c(1, -1), k))
  id <- rep(seq_len(k / 2L), each = 2L)
  opts <- list(penalty = "groupfused", D = D, d.groups = id, weights = w,
               lambda = n * c(.18, .10))
  fit <- do.call(sparsenal, c(list(x = x, y = y), opts))
  expect_true(all(fit$certified))
  # Reconstruct the linear predictor before multiplying by the large
  # coefficient. Check an independent change that leaves D beta fixed.
  eta <- function(f) {
    b <- as.matrix(f$beta)
    a <- b[3L, ]
    b[1:2, ] <- sweep(b[1:2, ], 2L, a, "+")
    b[3:4, ] <- sweep(b[3:4, ], 2L, a, "-")
    x %*% b + outer(u, 1e-8 * a)
  }
  expect_lt(max(abs(crossprod(w * u, y - eta(fit)))) / sum(w), 1e-6)
  y[seq(2L, n, 19L)] <- 6
  run <- function() do.call(fit_robust, c(list(x = x, y = y, delta = 1.35), opts))
  h <- run()
  expect_true(all(vapply(h$fits, function(f) isTRUE(f$audit$valid), TRUE)))
  r <- sweep(y - eta(h), 2L, h$intercept)
  score <- w * pmax(pmin(r, 1.35), -1.35)
  expect_lt(max(abs(crossprod(u, score))) / sum(w), 1e-6)
  old <- Sys.getenv("SSNAL_HUBER_PROJECTION", unset = NA_character_)
  on.exit(if (is.na(old)) Sys.unsetenv("SSNAL_HUBER_PROJECTION") else
    Sys.setenv(SSNAL_HUBER_PROJECTION = old), add = TRUE)
  Sys.setenv(SSNAL_HUBER_PROJECTION = "0")
  ref <- run()
  expect_true(all(vapply(ref$fits, function(f) isTRUE(f$audit$valid), TRUE)))
  expect_equal(h$objective, ref$objective, tolerance = 1e-8)
  expect_equal(predict(h, x), predict(ref, x), tolerance = 1e-7)
})

test_that("Huber score corrections use the current interior rows", {
  set.seed(sum(utf8ToInt("projection on interior observations")))
  H <- matrix(rnorm(96L * 34L), 96L)
  e <- rnorm(ncol(H))
  cache <- new.env(parent = emptyenv())
  for (count in c(96L, 83L, 41L, 76L, 96L)) {
    inside <- seq_len(nrow(H)) <= count
    delta <- .robust_free_step(H, inside, e, cache)
    expect_false(is.null(delta))
    target <- H[inside, ] %*% solve(crossprod(H[inside, ]), e)
    expect_equal(delta[inside], as.numeric(target), tolerance = 1e-8)
    expect_lt(max(abs(delta[!inside]), 0), 1e-12)
    expect_lt(max(abs(crossprod(H, delta) - e)), 1e-8)
  }
  H[1:80, 2L] <- H[1:80, 1L]
  cache <- new.env(parent = emptyenv())
  expect_null(.robust_free_step(H, seq_len(nrow(H)) <= 80L, e, cache))
  expect_null(.robust_free_step(H, seq_len(nrow(H)) <= 20L, e, cache))
})

test_that("the component screen finds a late dependence in a sparse design", {
  set.seed(sum(utf8ToInt("late group mean in a sparse matrix")))
  n <- 720L
  k <- 260L
  p <- 2L * k
  D <- Matrix::sparseMatrix(i = rep(seq_len(k), each = 2L), j = seq_len(p),
                            x = rep(c(1, -1), k))
  x <- matrix(rnorm(n * p), n)
  x[abs(x) < 1.4] <- 0
  w <- rep(c(1, 1, 1, 0), length.out = n)
  screen <- function(X) .free_screen(X, D, integer(), w, TRUE, n, p, .Machine$double.eps^0.25)
  expect_length(screen(x), 0L)
  # The two levels agree only on positive weight rows, up to a shift
  # and a weak direction. The screen requests a check of the full data.
  on <- w > 0
  x[on, p] <- 1 + x[on, 1] + x[on, 2] - x[on, p - 1L] + 1e-8 * x[on, p]
  expected <- rep(seq_len(k), each = 2L)
  expect_equal(screen(x), expected)
  expect_equal(screen(methods::as(x, "CsparseMatrix")), expected)
})
