# Newton steps on the generalized MCP objective of a GLM between LLA stages
# (inst/include/genmcp_glm_face.h), fused lasso rows with one coefficient in
# the active-set solver (inst/include/genlasso_face_fit.h), and the head fit
# of GLM generalized lasso paths (R/family.R).

chain_D <- function(p) Matrix::bandSparse(p - 1, p, k = 0:1, diagonals = list(rep(-1, p - 1), rep(1, p - 1)))
grid_D <- function(r) {
  id <- matrix(seq_len(r * r), r)
  e <- rbind(cbind(c(id[-r, ]), c(id[-1, ])), cbind(c(id[, -r]), c(id[, -1])))
  Matrix::sparseMatrix(rep(seq_len(nrow(e)), 2), c(e), x = rep(c(-1, 1), each = nrow(e)), dims = c(nrow(e), r * r))
}
sim_fused <- function(fam, n, p, seed, size = 1.2) {
  set.seed(seed)
  x <- matrix(rnorm(n * p), n)
  b <- rep(0, p); k <- p %/% 6; b[(k + 1):(2 * k)] <- 1; b[(4 * k + 1):(5 * k)] <- -1
  e <- drop(x %*% b) * size / sqrt(sum(b^2))
  list(x = x, y = switch(fam, binomial = rbinom(n, 1, plogis(e)), poisson = rpois(n, exp(e)),
                         gamma = rgamma(n, 2, 2 / exp(e)), cloglog = rbinom(n, 1, 1 - exp(-exp(e)))),
       family = switch(fam, binomial = binomial(), poisson = poisson(), gamma = Gamma("log"),
                       cloglog = binomial("cloglog")))
}
stages_only <- function(code) withr::with_envvar(c(SSNAL_GENMCP_GLM_FACE = "0"), code)

test_that("the Newton steps give certified points in few stages at comparable objectives", {
  for (fam in c("binomial", "poisson", "gamma")) for (type in c("chain", "grid", "sparse")) {
    d <- sim_fused(fam, 200, 36, 8101)
    D <- switch(type, chain = chain_D(36), grid = grid_D(6), sparse = rbind(chain_D(36), Matrix::Diagonal(36)))
    new <- sparsenal(d$x, d$y, family = d$family, penalty = "genmcp", D = D, nlambda = 12, lambda.min.ratio = 0.01)
    old <- stages_only(sparsenal(d$x, d$y, family = d$family, penalty = "genmcp", D = D, lambda = new$lambda))
    expect_true(all(new$certified), info = paste(fam, type))
    expect_lt(sum(new$lla_stages), sum(old$lla_stages))
    expect_lt(mean(new$objective / old$objective - 1), 0.02)
  }
})

test_that("the reported objective is the generalized MCP objective and small moves do not lower it", {
  d <- sim_fused("poisson", 150, 24, 8203)
  D <- rbind(chain_D(24), Matrix::Diagonal(24)); dw <- rep(c(1, 0.5), c(23, 24)); gam <- 3
  set.seed(8204); w <- sample(1:2, 150, TRUE); off <- rnorm(150, 0, 0.2)
  f <- sparsenal(d$x, d$y, family = "poisson", penalty = "genmcp", D = D, d.weights = dw, gamma = gam,
                 weights = w, offset = off, nlambda = 8, lambda.min.ratio = 0.02)
  expect_true(all(f$certified))
  xc <- sweep(d$x, 2, colSums(w * d$x) / sum(w)); cc <- sum(w * xc^2) / 24
  F <- function(b, a, l) {
    eta <- a + drop(d$x %*% b) + off; t <- abs(as.numeric(D %*% b)); lw <- l * dw
    0.5 * sum(poisson()$dev.resids(d$y, exp(eta), w)) +
      sum(ifelse(t <= gam * lw / cc, lw * t - cc * t^2 / (2 * gam), gam * lw^2 / (2 * cc)))
  }
  set.seed(8205)
  for (k in c(3, 6)) {
    b <- f$beta[, k]; a <- f$a0[k]; at <- F(b, a, f$lambda[k])
    expect_equal(f$objective[k], at, tolerance = 1e-10)
    for (r in 1:200) {
      v <- if (r %% 2) rnorm(24) else as.numeric(seq_len(24) %in% (sample(24, 1) + 0:sample(6, 1)))
      expect_gt(F(b + sample(c(-1, 1), 1) * 1e-4 * v, a + 1e-5 * rnorm(1), f$lambda[k]), at - 1e-9 * abs(at))
    }
  }
})

test_that("a cloglog path that reaches the unpenalized fit is certified to its end", {
  d <- sim_fused("cloglog", 150, 30, 8301)
  f <- sparsenal(d$x, d$y, family = d$family, penalty = "genmcp", D = chain_D(30), nlambda = 12)
  expect_true(all(f$converged)); expect_lt(max(f$kkt), 1e-8)
})

test_that("sparse and dense designs give the same path", {
  d <- sim_fused("gamma", 160, 30, 8407)
  x <- d$x * (abs(d$x) > 0.8)
  a <- sparsenal(x, d$y, family = d$family, penalty = "genmcp", D = chain_D(30), nlambda = 10, lambda.min.ratio = 0.02)
  b <- sparsenal(Matrix::Matrix(x, sparse = TRUE), d$y, family = d$family, penalty = "genmcp", D = chain_D(30),
                 lambda = a$lambda)
  expect_true(all(a$certified) && all(b$certified))
  expect_equal(a$objective, b$objective, tolerance = 1e-6)
})

test_that("rows with one coefficient in D match the lasso part of the sparse fused lasso", {
  d <- sim_fused("binomial", 120, 40, 8509)
  D <- chain_D(40)
  lam <- 20 * 0.7^(0:6)
  a <- sparsenal(d$x, d$y, family = "binomial", penalty = "genlasso", D = D, gamma = 0.5, lambda = lam)
  b <- sparsenal(d$x, d$y, family = "binomial", penalty = "genlasso", D = rbind(D, -0.5 * Matrix::Diagonal(40)),
                 lambda = lam)
  expect_true(all(b$certified))
  expect_equal(as.matrix(a$beta), as.matrix(b$beta), tolerance = 1e-5, ignore_attr = TRUE)
})

test_that("the head of a path on a graph with several components needs no canonical link", {
  p <- 24; D <- chain_D(p)[-c(6, 12, 13, 20), ]
  for (fam in c("gamma", "cloglog")) for (seed in 8601:8604) {
    d <- sim_fused(fam, 90, p, seed)
    f <- sparsenal(d$x, d$y, family = d$family, penalty = "genmcp", D = D, nlambda = 4, lambda.min.ratio = 0.2)
    expect_true(all(f$converged)); expect_lt(max(abs(D %*% f$beta[, 1])), 1e-6)
  }
})

test_that("the unpenalized fit succeeds where glm.fit has no valid start", {
  set.seed(8701)
  x <- matrix(rnorm(150 * 9), 150); w <- rep(1, 150); off <- numeric(150)
  y <- rpois(150, 6 + 0.3 * x[, 1])
  Z <- cbind(1, x)
  for (link in c("log", "sqrt", "identity")) {
    fam <- poisson(link)
    f <- sparsenal:::.glm_unpenalized_fit(Z, y, sparsenal:::glm_family_spec(fam), w, off)
    mu <- fam$linkinv(f$linear.predictors)
    expect_lt(max(abs(crossprod(Z, (y - mu) * fam$mu.eta(f$linear.predictors) / mu))), 1e-8)
    expect_equal(drop(Z %*% f$coefficients), f$linear.predictors, tolerance = 1e-10)
  }
  # A dependent column does not change the fit.
  y <- rgamma(150, 2, 2 / exp(0.3 * x[, 1])); Z2 <- cbind(Z, x[, 1] - x[, 2])
  f <- sparsenal:::.glm_unpenalized_fit(Z2, y, sparsenal:::glm_family_spec(Gamma("log")), w, off)
  g <- glm.fit(Z, y, family = Gamma("log"), control = glm.control(1e-14, 200))
  expect_equal(f$linear.predictors, as.numeric(g$linear.predictors), tolerance = 1e-6)
})

test_that("an offset outside the domain of the link does not stop a Gamma fit", {
  set.seed(8803)
  x <- matrix(rnorm(100 * 12), 100); off <- rnorm(100, 0, 0.1)
  y <- rgamma(100, 2, rate = 2 / 6)
  expect_true(any(1 / mean(y) + off <= 0))
  fam <- Gamma("inverse")
  a0 <- sparsenal:::.glm_null_intercept(y, sparsenal:::glm_family_spec(fam), rep(1, 100), off)
  g <- glm(y ~ 1, family = fam, offset = off, start = 1 / mean(y) - min(off))
  expect_equal(a0, unname(coef(g)), tolerance = 1e-6)
  f <- sparsenal(x, y, family = fam, offset = off, nlambda = 5, lambda.min.ratio = 0.3)
  expect_true(all(f$converged))
})

test_that("a separated generalized MCP fit at supplied lambda values gives a warning", {
  n <- 40; y <- rep(c(0, 1), each = n / 2); D <- trendfilter_matrix(n, 1)     # the classes separate
  x <- diag(n)
  w <- NULL
  f <- withCallingHandlers(sparsenal(x, y, family = "binomial", penalty = "genmcp", D = D, lambda = c(3, 0.01, 0.001)),
    sparsenal_separated = function(e) { w <<- c(w, conditionMessage(e)); invokeRestart("muffleWarning") },
    warning = function(e) invokeRestart("muffleWarning"))
  dr <- 1 - f$deviance / (2 * n * log(2))
  expect_identical(length(w) > 0, any(!f$certified & dr > 0.999))
  expect_true(any(!f$certified & dr > 0.999)); expect_match(w, "separated")
  # overlapping classes give none
  y2 <- rep(c(0, 1, 1, 0, 1), n / 5)
  expect_no_warning(sparsenal(x, y2, family = "binomial", penalty = "genmcp", D = D, lambda = c(3, 1)), class = "sparsenal_separated")
})
