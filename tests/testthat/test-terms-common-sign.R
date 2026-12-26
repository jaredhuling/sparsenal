# Groups with direction = "common": the penalty w (||u_+|| + ||u_-||) of each group.

common_data <- function(seed, family = "gaussian", n = 160, k = 4, q = 6) {
  set.seed(seed)
  X <- matrix(rnorm(n * k * q), n) %*% diag(rep(c(1, 2), length.out = k * q)) + 0.4 * rnorm(n)
  colnames(X) <- paste0("x", seq_len(k * q))
  groups <- lapply(seq_len(q), function(j) (j - 1) * k + seq_len(k))
  b <- numeric(k * q); b[1:4] <- c(.5, .4, .3, 0); b[5:8] <- -c(.4, .2, 0, .3); b[9:12] <- c(.5, -.5, .4, 0)
  eta <- drop(X %*% b)
  y <- switch(family, gaussian = eta + rnorm(n), binomial = rbinom(n, 1, plogis(eta)), poisson = rpois(n, exp(0.3 * eta)),
              cox = survival::Surv(rexp(n, exp(eta)), rbinom(n, 1, .7)))
  list(X = X, y = y, groups = groups)
}

# The proximal map acts on the positive and on the negative entries of a group separately.
common_reference <- function(X, y, groups, lambda, w, s, iterations = 50000) {
  n <- nrow(X); X <- sweep(scale(X, TRUE, FALSE), 2, s, "/"); y <- y - mean(y)
  L <- max(eigen(crossprod(X) / n, TRUE, TRUE)$values)
  b <- z <- numeric(ncol(X)); t <- 1
  for (i in seq_len(iterations)) {
    v <- z - drop(crossprod(X, X %*% z - y)) / n / L; a <- v
    for (g in seq_along(groups)) for (sign in c(1, -1)) {
      id <- groups[[g]][sign * v[groups[[g]]] > 0]
      if (length(id)) a[id] <- v[id] * max(0, 1 - lambda * w[g] / L / sqrt(sum(v[id]^2)))
    }
    t_new <- (1 + sqrt(1 + 4 * t^2)) / 2
    z <- a + (t - 1) / t_new * (a - b)
    if (max(abs(a - b)) < 1e-14) return(a / s)
    b <- a; t <- t_new
  }
  b / s
}

test_that("Gaussian fits agree with a proximal gradient method", {
  d <- common_data(20270201)
  s <- apply(d$X, 2, function(v) sqrt(mean((v - mean(v))^2)))
  for (w in list(NULL, c(1, 2, 1, 3, 2, 1))) {
    fit <- sparsenal(d$X, d$y, terms = group(d$groups, weights = w, direction = "common"), nlambda = 20, lambda.min.ratio = 0.02)
    expect_true(all(fit$certified))
    for (l in c(5, 12, 20))
      expect_equal(unname(fit$beta[, l]), unname(common_reference(d$X, d$y, d$groups, fit$lambda[l], w %||% rep(2, 6), s)), tolerance = 1e-6)
  }
})

test_that("groups of one column give the lasso and the signs can be exchanged", {
  d <- common_data(20270202)
  one <- sparsenal(d$X, d$y, terms = group(as.list(1:24), direction = "common"), nlambda = 15)
  lasso <- sparsenal(d$X, d$y, terms = lasso(1:24), lambda = one$lambda)
  expect_equal(one$beta, lasso$beta, tolerance = 1e-6)
  a <- sparsenal(d$X, d$y, terms = group(d$groups, direction = "common"), nlambda = 15)
  b <- sparsenal(d$X, -d$y, terms = group(d$groups, direction = "common"), lambda = a$lambda)
  expect_equal(a$beta, -b$beta, tolerance = 1e-6)
})

test_that("the optimality conditions hold in the other families", {
  for (family in c("binomial", "poisson", "cox")) {
    if (family == "cox") skip_if_not_installed("survival")
    d <- common_data(20270203, family)
    fit <- sparsenal(d$X, d$y, family = family, terms = group(d$groups, direction = "common"), standardize = FALSE, nlambda = 12, lambda.min.ratio = 0.05)
    expect_true(all(fit$certified))
    b <- fit$beta[, 10]; n <- nrow(d$X)
    eta <- drop(d$X %*% b) + if (family == "cox") 0 else fit$a0[10]
    r <- if (family == "binomial") d$y - plogis(eta) else if (family == "poisson") d$y - exp(eta) else
      stats::residuals(survival::coxph(d$y ~ offset(eta), ties = "breslow"), "martingale")
    score <- drop(crossprod(d$X, r)) / n
    # A part of a group at zero has a score of norm at most lambda w; otherwise the score follows the part.
    for (g in d$groups) for (sign in c(1, -1)) {
      u <- pmax(sign * b[g], 0); z <- sign * score[g]; bound <- fit$lambda[10] * 2
      if (any(u > 0)) {
        expect_equal(unname(z[u > 0]), unname(bound * u[u > 0] / sqrt(sum(u^2))), tolerance = 1e-4)
      } else expect_lte(sqrt(sum(pmax(z, 0)^2)), bound * (1 + 1e-5))
    }
  }
})

test_that("overlapping groups use the latent or the direct penalty", {
  d <- common_data(20270204)
  sets <- list(1:6, 5:10, 11:14, 13:24)
  latent <- sparsenal(d$X, d$y, terms = group(sets, direction = "common"), nlambda = 12)
  copies <- unlist(sets)
  wide <- sparsenal(d$X[, copies], d$y, terms = group(split(seq_along(copies), rep(1:4, lengths(sets))), direction = "common"), lambda = latent$lambda)
  expect_equal(unname(as.matrix(latent$beta)), unname(rowsum(as.matrix(wide$beta), copies)), tolerance = 1e-5)
  direct <- sparsenal(d$X, d$y, terms = group(sets, overlap = "direct", direction = "common"), lambda = latent$lambda)
  expect_true(all(latent$certified) && all(direct$certified))
  objective <- function(fit, l) {
    s <- apply(d$X, 2, function(v) sqrt(mean((v - mean(v))^2))); u <- s * fit$beta[, l]
    mean((d$y - fit$a0[l] - d$X %*% fit$beta[, l])^2) / 2 +
      fit$lambda[l] * sum(vapply(sets, function(g) sqrt(length(g)) * (sqrt(sum(pmax(u[g], 0)^2)) + sqrt(sum(pmax(-u[g], 0)^2))), 0))
  }
  for (l in c(5, 12)) expect_lte(objective(direct, l), objective(latent, l) + 1e-9)
})

test_that("formulas, summaries, cross-validation and weights work", {
  d <- common_data(20270205)
  data <- data.frame(d$X, y = d$y)
  sets <- lapply(d$groups, function(g) paste0("x", g))
  cv <- cv.sparsenal(y ~ group(sets, direction = "common"), data = data, nlambda = 15, foldid = rep_len(1:5, 160))
  fit <- sparsenal(d$X, d$y, terms = group(d$groups, direction = "common"), lambda = cv$lambda)
  expect_equal(unname(as.matrix(cv$sparsenal.fit$beta)), unname(as.matrix(fit$beta)), tolerance = 1e-6)
  z <- summary(cv, s = "lambda.min")$tables[[1]]
  expect_true(all(z$sign %in% c("", "positive", "negative", "both")))
  expect_identical(z$sign == "", !z$selected)
  expect_output(print(summary(cv, s = "lambda.min")), "sign")
  w <- rep(1:2, 80)
  a <- sparsenal(d$X, d$y, weights = w, terms = group(d$groups, direction = "common"), nlambda = 10)
  at <- rep(1:160, w)
  b <- sparsenal(d$X[at, ], d$y[at], terms = group(d$groups, direction = "common"), lambda = a$lambda)
  expect_equal(unname(as.matrix(a$beta)), unname(as.matrix(b$beta)), tolerance = 1e-6)
})

test_that("a common sign combines with other terms, and invalid input gives an error", {
  d <- common_data(20270206)
  fit <- sparsenal(d$X, d$y, terms = list(group(d$groups[1:3], direction = "common"), lasso(13:18), fuse(19:24)), nlambda = 10)
  expect_true(all(fit$certified))
  g <- group(d$groups, direction = "common")
  expect_error(sparsenal(d$X, d$y, terms = list(g, lasso(1:3))), "another term")
  expect_error(sparsenal(d$X, d$y, terms = group(d$groups, weights = 1:2, direction = "common")), "weights must be 6")
  expect_error(group(1:3, multiplier = 0, direction = "common"), "positive multiplier")
  expect_error(group(1:3, direction = "positive"), "direction must be")
})

test_that("the MCP satisfies its optimality conditions and does not shrink large groups", {
  for (family in c("gaussian", "binomial", "poisson", "cox")) {
    if (family == "cox") skip_if_not_installed("survival")
    d <- common_data(20270207, family, n = 400)
    fit <- sparsenal(d$X, d$y, family = family, terms = group(d$groups, direction = "common"), penalty = "mcp",
                     standardize = FALSE, nlambda = 12, lambda.min.ratio = 0.1)
    expect_true(all(fit$certified))
    lasso <- sparsenal(d$X, d$y, family = family, terms = group(d$groups, direction = "common"), standardize = FALSE, lambda = fit$lambda)
    n <- nrow(d$X); past <- 0
    for (l in c(4, 8, length(fit$lambda))) {
      b <- fit$beta[, l]; eta <- drop(d$X %*% b) + if (family == "cox") 0 else fit$a0[l]
      r <- switch(family, gaussian = d$y - eta, binomial = d$y - plogis(eta), poisson = d$y - exp(eta),
                  cox = stats::residuals(survival::coxph(d$y ~ offset(eta), ties = "breslow"), "martingale"))
      score <- drop(crossprod(d$X, r)) / n
      for (g in d$groups) for (sign in c(1, -1)) {
        u <- pmax(sign * b[g], 0); z <- sign * score[g]; bound <- fit$lambda[l] * 2; size <- sqrt(sum(u^2))
        if (size > 0) {                 # the score follows the part, with a norm that falls to zero
          a <- sqrt(sum(z[u > 0]^2)); past <- past + (a < 1e-6)
          expect_lte(a, bound * (1 + 1e-6))
          if (a > 1e-6) expect_equal(unname(z[u > 0]), unname(a * u[u > 0] / size), tolerance = 1e-4)
        } else expect_lte(sqrt(sum(pmax(z, 0)^2)), bound * (1 + 1e-5))
      }
    }
    if (family == "gaussian") expect_gt(past, 0)      # some parts have no penalty at the margin
    expect_gt(sum(abs(fit$beta[1:12, 8])), sum(abs(lasso$beta[1:12, 8])))
  }
})

test_that("both solvers of the common sign agree", {
  d <- common_data(20270208, n = 100)
  run <- function(on, ...) { old <- Sys.getenv("SSNAL_SIGNED_GROUPS", NA); Sys.setenv(SSNAL_SIGNED_GROUPS = on)
    on.exit(if (is.na(old)) Sys.unsetenv("SSNAL_SIGNED_GROUPS") else Sys.setenv(SSNAL_SIGNED_GROUPS = old))
    sparsenal(d$X, d$y, terms = group(d$groups, direction = "common"), ...) }
  a <- run("1", nlambda = 15)
  expect_equal(a$beta, run("0", lambda = a$lambda)$beta, tolerance = 1e-6)
  a <- run("1", penalty = "mcp", nlambda = 8, lambda.min.ratio = 0.2)
  b <- run("0", penalty = "mcp", lambda = a$lambda)
  expect_true(all(a$certified) && all(b$certified))
  expect_lte(max(a$objective / b$objective), 1 + 1e-6)
})

test_that("a path ends where the MCP has no finite minimizer", {
  set.seed(20270209); n <- 200
  X <- matrix(rnorm(n * 20), n); y <- rep(0:1, n / 2)
  X[, 1] <- ifelse(y == 1 & seq_len(n) <= 40, 1, 0)      # positive only for some of the ones: partly separated
  g <- split(1:20, rep(1:5, each = 4))
  expect_message(fit <- sparsenal(X, y, family = "binomial", terms = group(g, direction = "common"), penalty = "mcp", nlambda = 30), "The path ends at")
  expect_true(all(fit$certified)); expect_lt(length(fit$lambda), 30)
  expect_equal(ncol(fit$beta), length(fit$lambda)); expect_length(fit$kkt, length(fit$lambda))
})

test_that("group(z, by = f) groups the slopes of a predictor over the levels", {
  set.seed(20270210); n <- 300
  d <- data.frame(site = factor(sample(c("A", "B", "C"), n, TRUE)), z1 = rnorm(n), z2 = rnorm(n), z3 = rnorm(n))
  d$y <- d$z1 * c(1, .8, .5)[d$site] + rnorm(n)
  M <- do.call(cbind, lapply(d[c("z1", "z2", "z3")], function(z) z * model.matrix(~ 0 + site, d)))
  for (direction in c("none", "common")) for (penalty in c("lasso", "mcp")) {
    fit <- sparsenal(y ~ group(z1, z2, z3, by = site, direction = direction), data = d, penalty = penalty, nlambda = 12)
    by_hand <- sparsenal(M, d$y, terms = group(list(1:3, 4:6, 7:9), direction = direction), penalty = penalty, lambda = fit$lambda)
    at <- paste0(rep(c("z1", "z2", "z3"), each = 3), ":site", c("A", "B", "C"))
    expect_equal(unname(as.matrix(fit$beta)[at, ]), unname(as.matrix(by_hand$beta)), tolerance = 1e-6)
  }
  same <- sparsenal(y ~ group(cbind(z1, z2, z3), by = site), data = d, nlambda = 5)
  apart <- sparsenal(y ~ group(z1, z2, z3, by = site), data = d, nlambda = 5)
  expect_equal(unname(as.matrix(same$beta)), unname(as.matrix(apart$beta)))
  cv <- cv.sparsenal(y ~ site + group(z1, z2, z3, by = site, direction = "common"), data = d, nlambda = 12, foldid = rep_len(1:5, n))
  z <- summary(cv, s = "lambda.1se")$tables[[1]]
  expect_identical(z$group, c("z1", "z2", "z3")); expect_identical(z$sign[1], "positive")
  part <- d[d$site == "B", ][1:4, ]; part$site <- factor("B")
  expect_equal(unname(predict(cv, part)), unname(predict(cv, d[d$site == "B", ][1:4, ])))
  expect_error(sparsenal(y ~ group(list(c("z1", "z2")), by = site), data = d), "without by")
  d$one <- factor("A"); expect_error(sparsenal(y ~ group(z1, by = one), data = d), "single level")
})

test_that("the MCP with a common sign combines with other terms", {
  d <- common_data(20270211, n = 300)
  fit <- sparsenal(d$X, d$y, terms = list(group(d$groups[1:4], direction = "common"), lasso(17:20), fuse(21:24)), penalty = "mcp",
                   nlambda = 8, lambda.min.ratio = 0.2)
  expect_true(all(fit$certified))
})
