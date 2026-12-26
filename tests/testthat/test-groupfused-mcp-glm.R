# Group MCP of D beta for logistic and Poisson models, and the group lasso by
# the same Newton steps (src/structured_paths.cpp).
set.seed(20261227)
n <- 160; p <- 18
x <- matrix(rnorm(n * p), n); w <- runif(n, 0.5, 2); o <- rnorm(n) / 4
eta <- drop(x %*% rep(c(0, 0.6, -0.5), each = 6)) + o
ys <- list(binomial = rbinom(n, 1, plogis(eta)), poisson = rpois(n, exp(0.5 * eta)))
# differences along the coefficients, in pairs, and one group of coefficients
D <- rbind(Matrix::bandSparse(p - 1, p, 0:1, list(rep(-1, p - 1), rep(1, p - 1))), Matrix::Diagonal(p)[1:4, ])
id <- c(rep(1:9, length.out = p - 1), rep(10, 4))
fams <- list(binomial = binomial(), poisson = poisson())
half_dev <- function(f, a, b) {
  mu <- fams[[f]]$linkinv(a + drop(x %*% b) + o)
  sum(fams[[f]]$dev.resids(ys[[f]], mu, w)) / 2
}
n_x <- mean(colSums(w * sweep(x, 2, colSums(w * x) / sum(w))^2))
mcp <- function(t, mu, g) ifelse(t <= g * mu / n_x, mu * t - n_x * t^2 / (2 * g), g * mu^2 / (2 * n_x))
norms <- function(b, id) sqrt(rowsum(as.numeric(D %*% b)^2, id)[, 1])

test_that("the group MCP objective is the one stated and is not lowered by small moves", {
  for (f in names(ys)) {
    a <- sparsenal(x, ys[[f]], family = f, penalty = "groupfusedmcp", D = D, d.groups = id, weights = w, offset = o,
                   nlambda = 10, lambda.min.ratio = 0.05, gamma = 4)
    expect_true(all(a$converged), label = f)
    expect_lt(max(a$local_gap), 1e-6)
    mu <- sqrt(tabulate(id))
    value <- function(a0, b, lam) half_dev(f, a0, b) + sum(mcp(norms(b, id), lam * mu, 4))
    for (k in c(2, 6, length(a$lambda))) {
      at <- value(a$a0[k], a$beta[, k], a$lambda[k])
      expect_equal(a$objective[k], at, tolerance = 1e-10)
      moves <- replicate(60, value(a$a0[k] + rnorm(1) * 1e-4, a$beta[, k] + rnorm(p) * 10^runif(1, -5, -3), a$lambda[k]))
      expect_gte(min(moves), at * (1 - 1e-10))
    }
    expect_equal(predict(a, x, newoffset = o, type = "link")[, 6], a$a0[6] + drop(x %*% a$beta[, 6]) + o,
                 tolerance = 1e-10, ignore_attr = TRUE)
  }
})

test_that("groups of one row give generalized MCP, and a large gamma the group lasso", {
  for (f in names(ys)) {
    fit <- function(...) do.call(sparsenal, exported_args(list(x, ys[[f]], family = f, D = D, weights = w, offset = o, ...)))
    a <- fit(penalty = "groupfusedmcp", d.groups = seq_len(nrow(D)), nlambda = 8, lambda_min_ratio = 0.1)
    b <- fit(penalty = "genmcp", lambda = a$lambda)
    k <- seq_len(min(length(a$lambda), length(b$lambda)))
    expect_lt(max(a$objective[k] / b$objective[k] - 1), 1e-7)       # stationary points may differ
    g <- fit(penalty = "groupfused", d.groups = id, nlambda = 8)
    m <- fit(penalty = "groupfusedmcp", d.groups = id, lambda = g$lambda, gamma = 1e9)
    expect_equal(m$beta, g$beta, tolerance = 1e-5, ignore_attr = TRUE)
    expect_equal(m$a0, g$a0, tolerance = 1e-5)
  }
})

test_that("the group lasso agrees with the sequence of weighted regressions", {
  skip_if_not_installed("withr")
  for (f in names(ys)) {
    fit <- function() sparsenal(x, ys[[f]], family = f, penalty = "groupfused", D = D, d.groups = id, weights = w,
                                offset = o, nlambda = 10, lambda.min.ratio = 0.02)
    a <- fit()
    b <- withr::with_envvar(c(SSNAL_NO_GF_GLM_NEWTON = "1"), fit())
    expect_true(all(a$certified & b$certified), label = f)
    expect_true(all(a$diagnostics$solver_route == "active-newton"))
    expect_equal(a$lambda, b$lambda)
    expect_equal(a$objective, b$objective, tolerance = 1e-9)
    expect_equal(a$beta, b$beta, tolerance = 1e-4, ignore_attr = TRUE)
  }
})

test_that("points left unfinished by the Newton steps are fitted by the earlier route", {
  fit <- function() sparsenal(x, ys$binomial, family = "binomial", penalty = "groupfused", D = D, d.groups = id,
                              nlambda = 6, lambda.min.ratio = 0.05)
  full <- fit()
  solver <- sparsenal:::glm_structured_path_cpp
  local_mocked_bindings(glm_structured_path_cpp = function(...) {
    r <- solver(...)
    r$kkt[4:6] <- 1
    r
  }, .package = "sparsenal")
  part <- fit()
  expect_identical(part$diagnostics$solver_route == "active-newton", rep(c(TRUE, FALSE), each = 3))
  expect_true(all(part$certified))
  expect_equal(part$objective, full$objective, tolerance = 1e-8)
})

test_that("cross-validation, unsupported models and invalid arguments", {
  y <- ys$binomial
  fold <- rep_len(1:4, n)
  cv <- cv.sparsenal(x, y, family = "binomial", penalty = "groupfusedmcp", D = D, d.groups = id, foldid = fold, nlambda = 6)
  tr <- fold != 1
  a <- sparsenal(x[tr, ], y[tr], family = "binomial", penalty = "groupfusedmcp", D = D, d.groups = id, lambda = cv$lambda)
  expect_true(all(is.finite(cv$cvm)))
  expect_equal(predict(a, x[1:3, ], type = "response"), plogis(sweep(x[1:3, ] %*% a$beta, 2, a$a0, "+")), ignore_attr = TRUE)
  fit <- function(...) do.call(sparsenal, exported_args(list(x, y, penalty = "groupfusedmcp", D = D, d.groups = id, ...)))
  expect_error(fit(family = binomial("probit")), "binomial logit or Poisson log")
  expect_error(fit(family = "binomial", gamma = 0), "gamma > 0")
  expect_error(fit(family = "binomial", group.weights = c(0, rep(1, 9))), "positive group weights")
  expect_error(split_infer(x, y, family = "binomial", penalty = "groupfusedmcp", D = D, d.groups = id))
})

test_that("graphs with more coefficients than observations need no general solver", {
  set.seed(20261228)
  q <- 100; n <- 150
  v <- matrix(seq_len(q), 10)
  E <- rbind(cbind(c(v[-10, ]), c(v[-1, ])), cbind(c(v[, -10]), c(v[, -1])), cbind(sample(q, 80), sample(q, 80)))
  Dg <- graph_diff_matrix(E[E[, 1] != E[, 2], ], q)
  D2 <- Matrix::bdiag(Dg, Dg); id2 <- rep(seq_len(nrow(Dg)), 2)
  X <- matrix(rnorm(2 * n * q), n)
  e <- drop(X %*% rep(c(rep(0, 60), rep(0.2, 40)), 2))
  for (f in names(fams)) {
    z <- if (f == "binomial") rbinom(n, 1, plogis(e)) else rpois(n, exp(0.5 * e))
    for (pen in c("groupfused", "groupfusedmcp")) {
      a <- sparsenal(X, z, family = f, penalty = pen, D = D2, d.groups = id2, nlambda = 10, lambda.min.ratio = 0.1)
      expect_true(all(a$converged), label = paste(f, pen))
      if (pen == "groupfusedmcp") expect_equal(sum(a$diagnostics$general_solves), 0)
    }
  }
})
