test_that("a failed warm start can be replaced only by a certified cold fit", {
  set.seed(301221L)
  x <- matrix(rnorm(240), 60, 4)
  y <- rpois(60, exp(.25 * x[, 1]))
  D <- diag(4)
  D <- .as_dgC_matrix(D)
  w <- runif(60, .4, 1.6)
  off <- runif(60, -.1, .1)
  grp <- list(id = 1:4, w = rep(1, 4))
  grid <- c(8, 4, 2)
  fit <- function(lam) .groupfused_glm(x, y, D, grp$id, "poisson", lambda = lam,
                                     weights = w, offset = off, tol = 1e-7)
  good <- fit(grid)
  expect_true(all(good$certified))
  alt <- fit(grid[2])
  alt$solved <- 1L
  partial <- good
  partial$beta[, 2] <- 0
  partial$dual[, 2] <- 0
  partial$objective[2] <- alt$objective + 1
  calls <- targets <- numeric()
  check <- function(candidate, gap = c(good$gap[1], Inf, good$gap[3]), last = 3L,
                    tighter = candidate) {
    restart <- function(lam, target) {
      calls <<- c(calls, lam)
      targets <<- c(targets, target)
      if (target < 1e-7) tighter else candidate
    }
    .groupfused_glm_result(partial, gap, grid, 1e-7, seq_len(last), restart, TRUE,
                           x, y, D, glm_family_spec("poisson"), w, off, grp)
  }
  out <- check(alt)
  expect_equal(calls, grid[2])
  expect_equal(targets, 1e-7)
  expect_true(all(out$certified))
  expect_equal(out$beta[, 2], alt$beta[, 1])
  expect_equal(out$dual[, 2], alt$dual[, 1])
  expect_equal(out$objective[2], alt$objective)
  expect_equal(out$a0[2], alt$a0)
  expect_gt(out$steps[2], good$steps[2])
  for (i in c(1, 3)) {
    expect_equal(out$beta[, i], good$beta[, i])
    expect_equal(out$gap[i], good$gap[i])
  }
  expect_false(check(stop("failed restart"), tighter = stop("failed tighter solve"))$certified[2])
  for (candidate in list(list(), within(alt, kkt <- 1), within(alt, objective <- objective + 2),
                         within(alt, dual[1, 1] <- Inf), within(alt, beta[1, 1] <- beta[1, 1] + 2))) {
    z <- check(candidate)
    expect_false(z$certified[2])
    expect_equal(z$beta, partial$beta)
    expect_equal(z$objective, partial$objective)
  }
  # The first cold fit meets the KKT target but fails the independent gap.
  calls <- targets <- numeric()
  miss <- within(alt, beta[1, 1] <- beta[1, 1] + 2)
  out <- check(miss, tighter = alt)
  expect_equal(calls, rep(grid[2], 2))
  expect_equal(targets / 1e-7, c(1, .01))
  expect_true(all(out$certified))
  expect_equal(out$beta[, 2], alt$beta[, 1])
  expect_equal(out$steps[2], good$steps[2] + miss$steps + alt$steps)
  expect_equal(out$diagnostics$glm_outer, out$steps)
  expect_false(check(miss, tighter = within(alt, objective <- objective + 2))$certified[2])

  # The first point is already cold. A point outside the completed
  # Newton prefix belongs to the IRLS continuation and cannot be retried.
  calls <- targets <- numeric()
  out <- check(list(), c(Inf, good$gap[2], Inf), last = 2L)
  expect_equal(calls, grid[1])
  expect_equal(targets / 1e-7, .01)
  expect_false(out$certified[1])
  expect_false(out$certified[3])
  calls <- numeric()
  out <- check(alt, c(good$gap[1:2], Inf), last = 2L)
  expect_false(out$certified[3])
  expect_length(calls, 0)
})

test_that("a weighted Poisson trend at irregular spacings passes both checks", {
  skip_on_cran()
  k <- 250L
  set.seed(20261230L + k + 8L)
  t <- sample(rep(seq_len(k), 8L))
  shift <- runif(length(t), -.2, .2)
  d <- data.frame(u = cumsum(1 + seq_len(k) %% 3)[t], w = runif(length(t), .5, 2), shift)
  d$y <- rpois(length(t), exp(.5 * sin(t / 5) + cos(t / 19) + shift))
  fit <- sparsenal(y ~ fuse(u, order = 4), data = d, weights = w, offset = shift,
                   family = "poisson", nlambda = 30L)
  expect_length(fit$certified, 30L)
  expect_true(all(fit$certified & fit$kkt <= fit$tol & fit$gap <= fit$tol))
  mu <- predict(fit, d, newoffset = d$shift, type = "response")
  loss <- colSums(d$w * (mu - d$y * log(mu) + ifelse(d$y > 0, d$y * log(d$y) - d$y, 0))) / sum(d$w)
  penalty <- colSums(fit$term_penalty$w * abs(as.matrix(fit$term_penalty$D %*% fit$beta))) * fit$lambda
  expect_lt(max(abs(fit$objective - loss - penalty)), 1e-7)

  # Summation order can change the last Newton step. Check the same
  # observations at the smallest penalty with no preceding warm start.
  set.seed(1423L)
  rows <- sample.int(nrow(d))
  one <- sparsenal(y ~ fuse(u, order = 4), data = d[rows, ], weights = w, offset = shift,
                   family = "poisson", lambda = fit$lambda[30L])
  expect_true(isTRUE(one$certified) && one$kkt <= one$tol && one$gap <= one$tol)
  expect_equal(one$objective, fit$objective[30L], tolerance = fit$tol)
})
