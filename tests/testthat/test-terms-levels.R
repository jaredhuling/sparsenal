test_that("a single factor uses the level means on graphs and higher order trends", {
  set.seed(20261230L)
  k <- 12L
  t <- sample(rep(seq_len(k), each = 12L))
  n <- length(t)
  d <- data.frame(t = t, g = factor(t), u = cumsum(1 + seq_len(k) %% 3)[t], w = runif(n, .5, 2))
  edges <- cbind(as.character(c(1:11, 1, 1, 2)), as.character(c(2:12, 12, 5, 6)))
  ew <- seq(.5, 1.3, length.out = nrow(edges))
  forms <- list(y ~ fuse(t), y ~ fuse(u, order = 2), y ~ fuse(u, order = 3), y ~ fuse(u, order = 4),
                y ~ fuse(g, neighbors = edges, reference = "4", weights = ew))
  routes <- c("fused1d-exact", rep("trend-exact", 3), "graph-exact")
  z <- sin(t / 2) + .2
  for (fam in c("gaussian", "binomial", "poisson")) {
    d$shift <- if (fam == "binomial") .1 * z else runif(n, -.2, .2)
    d$y <- switch(fam, gaussian = z + rnorm(n), binomial = rbinom(n, 1, plogis(z)),
                  poisson = rpois(n, exp(z)))
    if (fam != "gaussian") forms[3:4] <- list(y ~ fuse(t, order = 3), y ~ fuse(t, order = 4))
    for (j in seq_along(forms)) {
      fit <- function(lam = NULL) sparsenal(forms[[j]], data = d, family = fam, weights = w, offset = shift,
        nlambda = 6, lambda = lam, lambda.min.ratio = .1, control = sparsenal.control(fdev = 0, devmax = 2))
      a <- fit()
      b <- withr::with_envvar(c(SSNAL_TERMS_SMOOTH = "0"), fit(a$lambda))
      expect_true(any(grepl(routes[j], a$diagnostics$solver_route)))
      expect_false(any(grepl("exact", b$diagnostics$solver_route)))
      expect_true(all(a$certified & b$certified))
      expect_equal(a$lambda, b$lambda, tolerance = 1e-8)
      expect_equal(a$objective, b$objective, tolerance = 1e-6)
      expect_equal(predict(a, d, type = "link"), predict(b, d, type = "link"), tolerance = 1e-5)
    }
  }
})

test_that("a logistic offset varying within levels keeps the full likelihood", {
  d <- data.frame(g = rep(1:6, each = 6), y = rep(c(1, 0, 1, 0, 0, 1), 6),
                  shift = seq(-1, 1, length.out = 36))
  fit <- function() sparsenal(y ~ fuse(g), data = d, family = "binomial", offset = shift, lambda = .01)
  a <- fit()
  b <- withr::with_envvar(c(SSNAL_TERMS_SMOOTH = "0"), fit())
  expect_false(any(grepl("exact", a$diagnostics$solver_route)))
  expect_true(all(a$certified & b$certified))
  expect_equal(a$objective, b$objective, tolerance = 1e-7)
})

test_that("an empty level on a graph or higher order trend uses the full design", {
  u <- rep(1:9, 4)
  x <- outer(u, 2:9, "==") * 1
  edges <- rbind(cbind(1:8, 2:9), c(1, 6), c(3, 7))
  y <- sin(u) + cos(seq_along(u))
  for (term in list(fuse(1:8, neighbors = edges, reference = TRUE),
                    fuse(1:8, order = 3, reference = TRUE))) {
    fit <- function() sparsenal(x[u != 4, ], y[u != 4], terms = term, lambda = c(.05, .02))
    a <- fit()
    b <- withr::with_envvar(c(SSNAL_TERMS_SMOOTH = "0"), fit())
    expect_false(any(grepl("exact", a$diagnostics$solver_route)))
    expect_true(all(a$certified & b$certified))
    expect_equal(predict(a, x), predict(b, x), tolerance = 1e-6)
  }
})

test_that("higher order MCP trends retain the general solver and the original penalty", {
  set.seed(20261231L)
  t <- sample(rep(1:11, each = 10))
  d <- data.frame(t = t, y = round(sin(t / 2) + rnorm(length(t))), w = 1 + seq_along(t) %% 3)
  for (order in 3:4) {
    fit <- function() sparsenal(y ~ fuse(t, order = order), data = d, weights = w,
                                penalty = "mcp", gamma = 4, lambda = c(.1, .03, .01))
    a <- fit()
    b <- withr::with_envvar(c(SSNAL_TERMS_SMOOTH = "0"), fit())
    expect_true(all(a$certified & b$certified))
    expect_false(any(grepl("trend-exact", a$diagnostics$solver_route)))
    expect_equal(a$objective, b$objective, tolerance = 1e-6)
    for (f in list(a, b)) {
      r <- d$y - predict(f, d)
      u <- abs(as.matrix(f$term_penalty$D %*% f$beta))
      s <- outer(f$term_penalty$w, f$lambda)
      mcp <- ifelse(u <= 4 * s, s * u - u^2 / 8, 2 * s^2)
      expect_equal(unname(f$objective), unname(colSums(d$w * r^2) / (2 * sum(d$w)) + colSums(mcp)),
                   tolerance = 1e-6)
    }
  }
})

test_that("a fold missing whole levels preserves the original validation loss", {
  set.seed(20261230L)
  d <- data.frame(t = rep(1:10, 10), g = factor(rep(1:10, 10)),
                  fold = rep(rep(1:5, each = 2), 10), w = 1 + (1:100 %% 4) / 10)
  edges <- cbind(as.character(c(1:9, 1, 1, 3)), as.character(c(2:10, 10, 6, 9)))
  for (family in c("gaussian", "binomial", "poisson")) {
    d$y <- switch(family, gaussian = rnorm(100) + d$t / 5,
                  binomial = rbinom(100, 1, .5), poisson = rpois(100, 2))
    for (form in list(y ~ fuse(g, neighbors = edges, reference = "3"), y ~ fuse(t, order = 3))) {
      fit <- function() cv.sparsenal(form, data = d, family = family, weights = w, foldid = fold,
                                     lambda = c(.1, .03, .01), threads = 1)
      a <- fit()
      b <- withr::with_envvar(c(SSNAL_TERMS_SMOOTH = "0"), fit())
      expect_equal(a$cvm, b$cvm, tolerance = 1e-5)
      expect_identical(a$eligible, b$eligible)
    }
  }
})

test_that("fourth differences respect the spacing of a numeric predictor", {
  k <- 48L
  set.seed(20261230L + k + 4L)
  t <- sample(rep(seq_len(k), 4))
  d <- data.frame(u = cumsum(1 + seq_len(k) %% 3)[t], w = runif(length(t), .5, 2))
  d$y <- rbinom(length(t), 1, plogis(.5 * sin(t / 5) + cos(t / 19) + .1 * cos(t)))
  d$shift <- .1 * cos(t)
  d$t <- t
  fit <- function(form) sparsenal(form, data = d, weights = w,
                 family = "binomial", nlambda = 8, lambda.min.ratio = .05)
  uneven <- fit(y ~ fuse(u, order = 4) + offset(shift))
  expect_false(any(grepl("trend-exact", uneven$diagnostics$solver_route)))
  a <- fit(y ~ fuse(t, order = 4) + offset(shift))
  expect_true(all(grepl("trend-exact", a$diagnostics$solver_route)))
  expect_true(all(a$certified & a$kkt <= a$tol & a$gap <= a$tol))
  eta <- predict(a, d, type = "link")
  loss <- colSums(d$w * (pmax(eta, 0) - d$y * eta + log1p(exp(-abs(eta))))) / sum(d$w)
  penalty <- colSums(a$term_penalty$w * abs(as.matrix(a$term_penalty$D %*% a$beta))) * a$lambda
  expect_equal(unname(a$objective), unname(loss + penalty), tolerance = 1e-6)
})

test_that("a single graph term can use the level means for Gaussian MCP", {
  t <- rep(1:12, 6)
  d <- data.frame(g = factor(t), y = sin(t / 2) + cos(seq_along(t)), w = 1 + t %% 3)
  edges <- cbind(as.character(c(1:11, 1, 2)), as.character(c(2:12, 5, 8)))
  a <- sparsenal(y ~ fuse(g, neighbors = edges, reference = "4"), data = d, weights = w,
                 penalty = "mcp", gamma = 4, lambda = c(.1, .03, .01))
  expect_true(all(a$certified))
  expect_true(any(grepl("lla", a$diagnostics$solver_route)))
  r <- d$y - predict(a, d)
  u <- abs(as.matrix(a$term_penalty$D %*% a$beta))
  s <- outer(a$term_penalty$w, a$lambda)
  penalty <- colSums(ifelse(u <= 4 * s, s * u - u^2 / 8, 2 * s^2))
  expect_equal(unname(a$objective), unname(colSums(d$w * r^2) / (2 * sum(d$w)) + penalty),
               tolerance = 1e-6)
})

test_that("the fourth difference GLM grid starts at the constrained fit", {
  k <- 250L
  set.seed(20261230L + k + 8L)
  t <- sample(rep(seq_len(k), 8))
  d <- data.frame(t = t, w = runif(length(t), .5, 2), shift = .1 * cos(t))
  d$y <- rbinom(length(t), 1, plogis(.5 * sin(t / 5) + cos(t / 19) + d$shift))
  fit <- function() sparsenal(y ~ fuse(t, order = 4) + offset(shift), data = d, weights = w,
                               family = "binomial", nlambda = 4, lambda.min.ratio = .25)
  a <- fit()
  b <- withr::with_envvar(c(SSNAL_TERMS_SMOOTH = "0"), fit())
  expect_true(all(grepl("trend-exact", a$diagnostics$solver_route)))
  expect_true(all(a$certified))
  expect_equal(a$lambda, b$lambda, tolerance = 1e-6)
  expect_lt(max(abs(a$objective - b$objective)), 1e-6)
})
