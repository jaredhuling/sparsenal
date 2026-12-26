# Active-set Newton path solver for TWIN and for Gamma models with the log link
# (inst/include/glm_active_newton.h), and the search for the head of a GLM TWIN
# path (src/utilities.cpp).

sim_glm <- function(fam, n, p, seed, rho = 0.3) {
  set.seed(seed)
  x <- matrix(rnorm(n * p), n)
  for (j in 2:p) x[, j] <- rho * x[, j - 1] + sqrt(1 - rho^2) * x[, j]
  e <- drop(x[, c(2, 5, 8, 11)] %*% c(0.8, -0.7, 0.6, -0.5))
  y <- switch(fam, binomial = rbinom(n, 1, plogis(e)), poisson = rpois(n, exp(e)),
              gamma = rgamma(n, 2, 2 / exp(e)))
  list(x = x, y = y, family = switch(fam, binomial = binomial(), poisson = poisson(), gamma = Gamma("log")))
}
active <- function(fit) grepl("active-set-newton", fit$diagnostics$solver_route)
rho_twin <- function(b, tau, type) {
  b <- abs(b)
  if (type == "twin.a") ifelse(b <= 4 / 3 * tau, 1 - ((b - tau) / tau)^2, 32 / 27 * tau / b)
  else ifelse(b < 1.5 * tau, 1 - ((b - tau) / tau)^2, ifelse(b <= 2 * tau, ((b - 2 * tau) / tau)^2 + 0.5, 0.5))
}

test_that("GLM TWIN paths are certified and no single coefficient move lowers the objective", {
  skip_on_cran()
  for (fam in c("binomial", "poisson", "gamma")) for (type in c("twin.b", "twin.a")) {
    d <- sim_glm(fam, 200, 20, 7101)
    f <- sparsenal(d$x, d$y, family = d$family, penalty = type, tau = 0.3, nlambda = 8,
                   lambda.min.ratio = 0.05, standardize = FALSE)
    expect_true(all(active(f)), info = paste(fam, type))
    expect_true(all(f$certified), info = paste(fam, type))
    loss <- function(eta) switch(fam, binomial = mean(log1p(exp(eta)) - d$y * eta),
      poisson = mean(exp(eta) - d$y * eta), gamma = mean(d$y * exp(-eta) + eta))
    for (k in c(3, 6)) {
      b <- f$beta[, k]; lam <- f$lambda[k]
      full <- function(b, a) loss(a + drop(d$x %*% b)) + lam * sum(rho_twin(b, 0.3, type))
      at <- full(b, f$a0[k]); lowest <- Inf
      for (j in seq_along(b)) for (v in seq(-1.6, 1.6, length.out = 17)) {
        bj <- b; bj[j] <- v
        lowest <- min(lowest, optimize(function(a) full(bj, a), f$a0[k] + c(-3, 3), tol = 1e-8)$objective)
      }
      expect_gt(lowest, at - 1e-7)
    }
  }
})

test_that("the active-set solver reaches objectives comparable to the previous TWIN route", {
  for (fam in c("binomial", "poisson", "gamma")) {
    d <- sim_glm(fam, 300, 40, 7203)
    new <- sparsenal(d$x, d$y, family = d$family, penalty = "twin.b", nlambda = 12, lambda.min.ratio = 0.02)
    old <- withr::with_envvar(c(SSNAL_GLM_ACTIVE_NEWTON = "0"),
      sparsenal(d$x, d$y, family = d$family, penalty = "twin.b", lambda = new$lambda))
    expect_false(any(active(old)))
    expect_true(all(new$certified))
    expect_lt(mean(new$objective / old$objective - 1), 0.02)
  }
})

test_that("sparse and dense designs give the same TWIN path", {
  d <- sim_glm("poisson", 250, 30, 7307)
  x <- d$x * (abs(d$x) > 0.9)
  dense <- sparsenal(x, d$y, family = "poisson", penalty = "twin.b", nlambda = 10, lambda.min.ratio = 0.05)
  sparse <- sparsenal(Matrix::Matrix(x, sparse = TRUE), d$y, family = "poisson", penalty = "twin.b",
                      lambda = dense$lambda)
  expect_true(all(active(sparse)) && all(sparse$certified))
  expect_equal(sparse$objective, dense$objective, tolerance = 1e-6)
})

test_that("weights, offsets and penalty factors enter the TWIN fit", {
  d <- sim_glm("gamma", 200, 15, 7411)
  set.seed(7412); w <- sample(1:3, 200, TRUE); off <- rnorm(200, 0, 0.3)
  pf <- c(0, rep(1, 14)); i <- rep(seq_len(200), w)
  a <- sparsenal(d$x, d$y, family = d$family, penalty = "twin.b", weights = w, offset = off,
                 penalty.factor = pf, nlambda = 6, lambda.min.ratio = 0.1, standardize = FALSE)
  b <- sparsenal(d$x[i, ], d$y[i], family = d$family, penalty = "twin.b", offset = off[i],
                 penalty.factor = pf, lambda = a$lambda, standardize = FALSE)
  expect_true(all(active(a)) && all(a$certified))
  expect_true(all(a$beta[1, ] != 0))
  expect_equal(as.matrix(a$beta), as.matrix(b$beta), tolerance = 1e-5, ignore_attr = TRUE)
})

test_that("a logistic TWIN path with separated classes ends at a finite certified fit", {
  set.seed(7517)
  x <- matrix(rnorm(60 * 90), 60); y <- as.numeric(x[, 1] + 0.3 * rnorm(60) > 0)
  for (type in c("twin.a", "twin.b")) {
    f <- sparsenal(x, y, family = "binomial", penalty = type, nlambda = 30)
    expect_true(all(f$certified)); expect_lt(length(f$lambda), 30)
    expect_lt(max(abs(f$beta)), 1e4)
    g <- suppressWarnings(sparsenal(x, y, family = "binomial", penalty = type,
                                    lambda = exp(seq(log(f$lambda[1]), log(f$lambda[1] / 1000), length.out = 12))))
    expect_true(all(is.finite(g$kkt)) && all(is.finite(as.matrix(g$beta))))
  }
})

test_that("the head of a GLM TWIN path matches the threshold of every column", {
  for (code in c(3L, 7L, 10L)) for (variant in 0:1) {
    d <- sim_glm(c("3" = "binomial", "7" = "poisson", "10" = "gamma")[[as.character(code)]], 120, 25, 7600 + code)
    x <- scale(d$x); w <- rep(1, 120)
    eta <- rep(d$family$linkfun(mean(d$y)), 120)
    all <- twin_glm_zero_thresholds_dense_cpp(x, eta, d$y, w, code, 0, 0, variant, 0.15)
    pf <- rep(c(1, 2, 0.5, 1, 1), 5)
    top <- function(pf) twin_glm_zero_head_dense_cpp(x, eta, d$y, w, code, 0, 0, variant, 0.15, pf)
    expect_equal(top(numeric(0)), max(all), tolerance = 2e-3)
    expect_equal(top(pf), max(all / pf), tolerance = 2e-3)
    expect_equal(twin_glm_zero_head_sparse_cpp(methods::as(Matrix::Matrix(d$x, sparse = TRUE), "CsparseMatrix"),
      attr(x, "scaled:center"), attr(x, "scaled:scale"), eta, d$y, w, code, 0, 0, variant, 0.15, numeric(0)),
      top(numeric(0)), tolerance = 1e-8)
  }
})

test_that("Gamma lasso and MCP paths use the active-set solver", {
  d <- sim_glm("gamma", 150, 60, 7701)
  for (type in c("lasso", "mcp")) {
    new <- sparsenal(d$x, d$y, family = d$family, penalty = type, nlambda = 15, lambda.min.ratio = 0.02)
    old <- withr::with_envvar(c(SSNAL_GLM_ACTIVE_NEWTON = "0"),
      sparsenal(d$x, d$y, family = d$family, penalty = type, lambda = new$lambda))
    expect_true(all(active(new)) && all(new$certified))
    expect_false(any(active(old)))
    if (type == "lasso") expect_equal(new$objective, old$objective, tolerance = 1e-8)
    else expect_lt(mean(new$objective / old$objective - 1), 0.02)
  }
})

test_that("the head fit with unpenalized columns recovers from a failed default start", {
  set.seed(5123)
  z <- matrix(rnorm(80), 40) * (matrix(runif(80), 40) < 0.1) * 4
  y <- rgamma(40, 0.5, 0.5)
  expect_error(suppressWarnings(glm.fit(cbind(1, z), y, family = Gamma("log"),
                                        control = glm.control(1e-12, 100))))
  set.seed(5124); x <- cbind(z, matrix(rnorm(40 * 6), 40))
  f <- sparsenal(x, y, family = Gamma("log"), penalty = "lasso", penalty.factor = c(0, 0, rep(1, 6)), nlambda = 5)
  expect_true(all(f$certified))
})
