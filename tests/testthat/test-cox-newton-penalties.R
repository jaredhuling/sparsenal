# Active-set Newton solvers for the Cox model with MCP, TWIN, group and graph
# penalties, against the optimality conditions computed here from the
# definition of the partial likelihood and against the linear-predictor driver
# (SPARSENAL_NO_COX_ACTIVE_NEWTON=1, SPARSENAL_NO_COX_GROUP_NEWTON=1).

cox_np_sim <- function(n, p, size = 0.6) {
  x <- sqrt(0.7) * matrix(rnorm(n * p), n) + sqrt(0.3) * rnorm(n)
  b <- numeric(p); b[round(seq(1, p, length.out = 6))] <- size * c(1, -1)
  t0 <- rexp(n, exp(drop(x %*% b))); cens <- rexp(n, 0.3)
  list(x = x, y = cbind(time = pmin(t0, cens), status = as.numeric(t0 <= cens)))
}
# Negative log partial likelihood over n without ties, and its gradient in b.
cox_np_loss <- function(eta, y) {
  dead <- which(y[, 2] == 1)
  sum(vapply(dead, function(i) log(sum(exp(eta[y[, 1] >= y[i, 1]]))) - eta[i], 0)) / length(eta)
}
cox_np_score <- function(x, eta, y) {
  g <- numeric(length(eta))
  for (i in which(y[, 2] == 1)) {
    risk <- y[, 1] >= y[i, 1]; a <- exp(eta[risk])
    g[risk] <- g[risk] + a / sum(a); g[i] <- g[i] - 1
  }
  drop(crossprod(x, g)) / length(eta)
}

test_that("Cox MCP paths meet the optimality conditions computed from the definition", {
  set.seed(20261241L)
  for (size in list(c(150, 30), c(80, 200))) {
    d <- cox_np_sim(size[1], size[2]); gamma <- 3
    f <- sparsenal(d$x, d$y, family = "cox", penalty = "mcp", gamma = gamma, standardize = FALSE, nlambda = 20,
                   lambda.min.ratio = if (size[1] > size[2]) 0.05 else 0.5)
    expect_true(all(f$certified))
    expect_gt(sum(f$diagnostics$newton_steps), 0)
    for (l in seq_along(f$lambda)) {
      b <- f$beta[, l]; lam <- f$lambda[l]
      g <- cox_np_score(d$x, drop(d$x %*% b), d$y)
      on <- b != 0
      expect_lt(max(abs(g[!on])), lam * (1 + 1e-5))
      if (any(on)) expect_lt(max(abs(g + sign(b) * pmax(0, lam - abs(b) / gamma))[on]), 1e-5 * lam)
    }
  }
})

test_that("no single coefficient at zero lowers the objective of a Cox TWIN path", {
  set.seed(20261242L)
  d <- cox_np_sim(120, 25); tau <- 0.3
  rho <- function(b) { b <- abs(b); ifelse(b < 1.5 * tau, 1 - ((b - tau) / tau)^2, ifelse(b <= 2 * tau, ((b - 2 * tau) / tau)^2 + 0.5, 0.5)) }
  f <- sparsenal(d$x, d$y, family = "cox", penalty = "twin.b", tau = tau, standardize = FALSE, nlambda = 12)
  expect_true(all(f$certified))
  expect_gt(max(f$df), 5)
  for (l in c(1, 4, 8, 12)) {
    b <- f$beta[, l]; eta <- drop(d$x %*% b); F0 <- cox_np_loss(eta, d$y)
    for (j in which(b == 0)) {
      change <- vapply(seq(-1.2, 1.2, by = 0.1), function(v) cox_np_loss(eta + v * d$x[, j], d$y) - F0 + f$lambda[l] * rho(v), 0)
      expect_gt(min(change), -1e-9)
    }
  }
})

test_that("the head of a Cox TWIN path is the largest threshold of a coordinate", {
  set.seed(20261243L)
  d <- cox_np_sim(100, 12); tau <- 0.3
  rho <- function(b) ifelse(b < 1.5 * tau, 1 - ((b - tau) / tau)^2, ifelse(b <= 2 * tau, ((b - 2 * tau) / tau)^2 + 0.5, 0.5))
  f <- sparsenal(d$x, d$y, family = "cox", penalty = "twin.b", tau = tau, standardize = FALSE, nlambda = 5)
  L0 <- cox_np_loss(numeric(100), d$y); g <- cox_np_score(d$x, numeric(100), d$y)
  b <- exp(seq(log(1e-3 * tau), log(9), length.out = 1500))
  top <- max(vapply(1:12, function(j) max(vapply(b, function(v) L0 - cox_np_loss(-sign(g[j]) * v * d$x[, j], d$y), 0) / rho(b)), 0))
  expect_equal(f$lambda[1], top, tolerance = 1e-4)
  expect_gte(f$lambda[1], top * (1 - 1e-9))
})

test_that("Cox group lasso and sparse group lasso agree with the linear-predictor driver", {
  set.seed(20261244L)
  driver <- function(...) withr::with_envvar(c(SPARSENAL_NO_COX_GROUP_NEWTON = "1"), sparsenal(...))
  for (size in list(c(200, 60), c(80, 200))) {
    d <- cox_np_sim(size[1], size[2]); g <- rep(seq_len(size[2] / 4), each = 4)
    d$y[, 1] <- ceiling(6 * d$y[, 1]) / 6
    strata <- rep(1:2, length.out = size[1]); off <- 0.3 * rnorm(size[1]); w <- rexp(size[1])
    for (pen in c("group", "sgl")) {
      a <- list(d$x, d$y, family = "cox", penalty = pen, groups = g, nlambda = 15, lambda.min.ratio = if (size[1] > size[2]) 0.1 else 0.5,
                strata = strata, offset = off, weights = w, ties = "efron")
      if (pen == "sgl") a$alpha <- 0.5
      u <- do.call(sparsenal, a); v <- do.call(driver, a)
      expect_equal(u$lambda, v$lambda)
      expect_true(all(u$certified))
      expect_lt(max(u$objective / v$objective - 1), 1e-9)
    }
  }
})

test_that("Cox group MCP paths meet the optimality conditions computed from the definition", {
  set.seed(20261246L)
  for (size in list(c(150, 60), c(80, 200))) {
    d <- cox_np_sim(size[1], size[2]); g <- rep(seq_len(size[2] / 4), each = 4); gamma <- 4
    f <- sparsenal(d$x, d$y, family = "cox", penalty = "groupmcp", groups = g, gamma = gamma, standardize = FALSE,
                   nlambda = 12, lambda.min.ratio = if (size[1] > size[2]) 0.2 else 0.65)
    expect_true(all(f$certified))
    for (l in seq_along(f$lambda)) {
      b <- f$beta[, l]; lam <- 2 * f$lambda[l]         # the weight of a group is the root of its size
      s <- cox_np_score(d$x, drop(d$x %*% b), d$y)
      excess <- vapply(split(seq_along(b), g), function(i) {
        t <- sqrt(sum(b[i]^2))
        if (t == 0) max(0, sqrt(sum(s[i]^2)) - lam) else max(abs(s[i] + b[i] / t * max(0, lam - t / gamma)))
      }, 0)
      expect_lt(max(excess), 1e-5 * lam)
    }
  }
})

test_that("Cox MCP on a grid takes no step of the general solver when free coefficients are many", {
  set.seed(20261245L)
  k <- 12; p <- k * k; d <- cox_np_sim(60, p)
  id <- matrix(seq_len(p), k)
  e <- rbind(cbind(c(id[-k, ]), c(id[-1, ])), cbind(c(id[, -k]), c(id[, -1])))
  D <- Matrix::sparseMatrix(rep(seq_len(nrow(e)), 2), c(e), x = rep(c(-1, 1), each = nrow(e)), dims = c(nrow(e), p))
  f <- sparsenal(d$x, d$y, family = "cox", penalty = "genmcp", D = D, nlambda = 15, lambda.min.ratio = 0.05)
  expect_true(all(f$certified))
  expect_equal(sum(f$diagnostics$general_solves), 0)
})
