# Terms with a direction: coefficients or differences of one sign.

dir_data <- function(n = 300, seed = 20270111) {
  set.seed(seed)
  stage <- factor(sample(6, n, TRUE), ordered = TRUE)
  z <- matrix(rnorm(n * 4), n, dimnames = list(NULL, paste0("z", 1:4)))
  eta <- c(0, .3, .1, .8, .7, 1.2)[stage] + .6 * z[, 1] - .5 * z[, 2]
  d <- data.frame(stage, z, y = eta + rnorm(n), b = rbinom(n, 1, plogis(eta - .5)), k = rpois(n, exp(eta / 2)),
                  time = rexp(n, exp(eta)), status = rbinom(n, 1, .7), w = 1 + seq_len(n) %% 2)
  d
}
dir_formula <- function(lhs, direction = "increasing")
  eval(bquote(.(lhs) ~ fuse(stage, direction = .(direction)) + lasso(z1, z2, z3, z4)))
dir_lhs <- list(gaussian = quote(y), binomial = quote(b), poisson = quote(k), cox = quote(survival::Surv(time, status)))
dir_steps <- function(fit) diff(rbind(0, as.matrix(fit$beta)[grep("^stage", rownames(fit$beta)), , drop = FALSE]))

test_that("ordered effects are certified and monotone in every model", {
  d <- dir_data()
  for (family in names(dir_lhs)) for (penalty in c("lasso", "mcp")) {
    f <- sparsenal(dir_formula(dir_lhs[[family]]), data = d, family = family, penalty = penalty, nlambda = 30)
    expect_true(all(f$converged), info = paste(family, penalty))
    expect_gte(min(dir_steps(f)), -1e-9)
    # the starting value is the largest lambda with every coefficient zero
    active <- colSums(abs(as.matrix(f$beta)) > 1e-9)
    expect_equal(active[[1L]], 0, info = paste(family, penalty))
    expect_gt(sum(active[1:4]), 0)
  }
})

test_that("ordered effects equal nonnegative coefficients of cumulative indicators", {
  skip_if_not_installed("glmnet")
  d <- dir_data()
  step <- outer(as.integer(d$stage), 2:6, ">=") * 1
  z <- as.matrix(d[paste0("z", 1:4)])
  X <- cbind(step, z)
  lambda <- c(.1, .03, .01)
  for (family in names(dir_lhs)) {
    f <- sparsenal(eval(bquote(.(dir_lhs[[family]]) ~ fuse(stage, direction = "increasing", weights = rep(1, 5)) +
                                 lasso(z1, z2, z3, z4))),
                   data = d, family = family, lambda = lambda, standardize = FALSE)
    y <- switch(family, gaussian = d$y, binomial = d$b, poisson = d$k, cox = survival::Surv(d$time, d$status))
    g <- glmnet::glmnet(X, y, family = if (family == "gaussian") stats::gaussian() else family, lambda = lambda,
                        standardize = FALSE, lower.limits = c(rep(0, 5), rep(-Inf, 4)), thresh = 1e-14, maxit = 1e7)
    expect_equal(unname(dir_steps(f)), unname(as.matrix(g$beta)[1:5, ]), tolerance = 1e-5, info = family)
    expect_equal(unname(as.matrix(f$beta)[6:9, ]), unname(as.matrix(g$beta)[6:9, ]), tolerance = 1e-5, info = family)
  }
})

test_that("signs of single coefficients are respected, also with p > n", {
  skip_if_not_installed("glmnet")
  set.seed(20270112)
  x <- matrix(rnorm(80 * 160), 80); y <- drop(x[, 1:4] %*% c(1, -1, .7, -.7)) + rnorm(80)
  sign <- rep(c("positive", "negative", "none", "positive"), 40)
  f <- sparsenal(x, y, terms = list(lasso(1:160, direction = sign)), nlambda = 20)
  expect_true(all(f$converged))
  g <- glmnet::glmnet(x, y, family = stats::gaussian(), lambda = f$lambda, thresh = 1e-15, maxit = 1e7,
                      lower.limits = ifelse(sign == "positive", 0, -Inf), upper.limits = ifelse(sign == "negative", 0, Inf))
  expect_equal(unname(as.matrix(f$beta)), unname(as.matrix(g$beta)), tolerance = 1e-5)
})

test_that("weights equal repeated rows, with a direction in every model", {
  d <- dir_data(); copies <- d[rep(seq_len(nrow(d)), d$w), ]
  for (family in names(dir_lhs)) {
    # repeated rows are tied events, which the method of Efron does not treat as one weighted event
    ties <- if (family == "cox") list(ties = "breslow")
    fit <- function(...) do.call(sparsenal, c(list(dir_formula(dir_lhs[[family]]), ..., family = family, lambda = c(.05, .01), standardize = FALSE), ties))
    a <- fit(data = d, weights = quote(w))
    b <- fit(data = copies)
    expect_equal(as.matrix(a$beta), as.matrix(b$beta), tolerance = 1e-7, info = family)
  }
})

test_that("a multiplier of zero gives isotonic regression", {
  d <- dir_data()
  f <- sparsenal(y ~ fuse(stage, direction = "increasing", multiplier = 0) + lasso(z1), data = d, lambda = 10)
  m <- tapply(d$y, d$stage, mean); size <- table(d$stage)
  iso <- stats::isoreg(seq_len(nrow(d)), d$y[order(d$stage, -d$y)])   # ties get one value: the largest y first
  levels <- tapply(iso$yf, sort(d$stage), mean)
  expect_equal(unname(as.numeric(predict(f, newdata = data.frame(stage = factor(1:6, ordered = TRUE), z1 = mean(d$z1))))),
               unname(as.numeric(levels)), tolerance = 1e-6)
  expect_equal(sum(levels * size), sum(m * size))
})

test_that("a wrong direction gives equal effects, and the two directions mirror each other", {
  d <- dir_data(); d$m <- -d$y
  f <- sparsenal(dir_formula(quote(m), "decreasing"), data = d, lambda = c(.05, .01))
  g <- sparsenal(dir_formula(quote(y), "increasing"), data = d, lambda = c(.05, .01))
  expect_equal(as.matrix(f$beta), -as.matrix(g$beta), tolerance = 1e-7)
  d$up <- as.integer(d$stage) + .1 * d$z3
  h <- sparsenal(up ~ fuse(stage, direction = "decreasing"), data = d, lambda = c(.05, .001))
  expect_lt(max(abs(as.matrix(h$beta))), 1e-7)
})

test_that("curves are convex or concave, and a table is ordered in both factors", {
  set.seed(20270113)
  d <- data.frame(u = round(runif(250), 2)); d$y <- 4 * (d$u - .4)^2 + .3 * rnorm(250)
  u <- sort(unique(d$u))
  for (shape in c("convex", "concave")) {
    f <- sparsenal(eval(bquote(y ~ fuse(u, order = 2, direction = .(shape)))), data = d, nlambda = 20)
    expect_true(all(f$converged))
    p <- as.matrix(predict(f, newdata = data.frame(u = u)))
    change <- apply(p, 2, function(v) diff(diff(v) / diff(u))) * if (shape == "convex") 1 else -1
    expect_gte(min(change), -1e-6)
  }
  g <- expand.grid(a = 1:4, b = 1:4); at <- sample(16, 300, TRUE)
  cell <- function(a, b) paste(a, b, sep = ".")
  t2 <- data.frame(cell = factor(cell(g$a, g$b)[at]), y = .4 * (g$a > 2)[at] + .4 * (g$b > 1)[at] + rnorm(300))
  low <- subset(g, a < 4); left <- subset(g, b < 4)
  pairs <- rbind(cbind(cell(low$a, low$b), cell(low$a + 1, low$b)), cbind(cell(left$a, left$b), cell(left$a, left$b + 1)))
  f <- sparsenal(y ~ fuse(cell, neighbors = pairs, direction = "increasing"), data = t2, nlambda = 20)
  expect_true(all(f$converged))
  p <- matrix(predict(f, newdata = data.frame(cell = cell(g$a, g$b)))[, 20], 4)
  expect_gte(min(diff(p), diff(t(p))), -1e-9)
})

test_that("directions work with cross-validation and inference, and misuse gives an error", {
  d <- dir_data()
  cv <- cv.sparsenal(dir_formula(quote(y)), data = d, nfolds = 5)
  expect_gte(min(dir_steps(cv$sparsenal.fit)), -1e-9)
  expect_s3_class(infer(cv, data = d), "split_terms")
  expect_error(fuse(1:4, direction = "up"), "direction must be")
  expect_error(fuse(1:4, order = 2, direction = "increasing"), "convex")
  expect_error(fuse(list(1:2, 3:4), joint = TRUE, direction = "increasing"), "joint")
  expect_error(lasso(1:3, direction = "increasing"), "direction must be")
  d$region <- factor(d$stage, ordered = FALSE)
  expect_error(sparsenal(y ~ fuse(region, direction = "increasing"), data = d), "order of the levels")
})

test_that("the MCP with directions is certified for a table and many selected columns", {
  # Differences just below the knot of the MCP have a slope close to zero.
  set.seed(20270114)
  g <- expand.grid(a = 1:5, b = 1:5); cell <- function(a, b) paste(a, b, sep = ".")
  at <- c(1:25, sample(25, 375, TRUE)); z <- matrix(rnorm(400 * 40), 400, dimnames = list(NULL, paste0("z", 1:40)))
  low <- subset(g, a < 5); left <- subset(g, b < 5)
  pairs <- rbind(cbind(cell(low$a, low$b), cell(low$a + 1, low$b)), cbind(cell(left$a, left$b), cell(left$a, left$b + 1)))
  d <- data.frame(cell = factor(cell(g$a, g$b)[at]), z)
  eta <- (.5 * (g$a > 2) + .6 * (g$b > 3))[at] + drop(z[, 1:2] %*% c(.5, -.5))
  d$y <- rbinom(400, 1, plogis(eta - .7))
  form <- as.formula(paste("y ~ fuse(cell, neighbors = pairs, direction = 'increasing') + lasso(", paste0("z", 1:40, collapse = ", "), ")"))
  f <- sparsenal(form, data = d, family = "binomial", penalty = "mcp")
  expect_true(all(f$converged))
})

test_that("directions are certified when the penalty makes numeric columns equal", {
  # equal coefficients other than zero have differences at rounding level
  for (seed in 20271354:20271355) {
    set.seed(seed)
    x <- matrix(rnorm(180 * 20), 180); eta <- drop(x %*% rep(c(0, 0.6, 0, -0.6), each = 5))
    y <- list(gaussian = eta + rnorm(180), binomial = rbinom(180, 1, plogis(eta / 2)), poisson = rpois(180, exp(eta / 2)),
              cox = cbind(time = rexp(180, exp(eta)), status = 1))
    for (family in names(y)) for (penalty in c("lasso", "mcp")) {
      f <- sparsenal(x, y[[family]], family = family, penalty = penalty, terms = fuse(1:10, direction = "increasing"), nlambda = 8,
                     lambda.min.ratio = 0.05)
      expect_true(all(f$certified), label = paste(family, penalty, "certified"))
      expect_gte(min(diff(as.matrix(f$beta)[1:10, ])), -1e-10)
    }
  }
})
