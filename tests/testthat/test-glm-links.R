# Non-canonical binomial links (probit, cloglog): no glmnet oracle, so use
# (a) irls<->direct route equivalence (meaningful only post-gradient-fix),
# (b) corrected-gradient KKT residuals recomputed in R via the family functions,
# (c) lambda_max head/entry behavior, (d) lambda->0 limit vs glm().

link_kkt <- function(x, y, a0, beta, lambda, link) {
  fam <- binomial(link = link)
  ctr <- colMeans(x); scale <- sqrt(colMeans(sweep(x, 2, ctr)^2))
  eta <- a0 + as.numeric(x %*% beta)
  mu <- fam$linkinv(eta); me <- fam$mu.eta(eta); v <- fam$variance(mu)
  g <- as.numeric(crossprod(x, (mu - y) * me / v)) / nrow(x)
  nz <- beta != 0
  r_nz <- if (any(nz)) max(abs(g[nz] + lambda * scale[nz] * sign(beta[nz]))) else 0
  r_z  <- if (any(!nz)) max(pmax(abs(g[!nz]) - lambda * scale[!nz], 0)) else 0
  max(r_nz, r_z)
}

for (lk in c("probit", "cloglog")) {
  test_that(paste0(lk, ": route equivalence n>p and p>n"), {
    for (shape in list(c(300, 40), c(80, 150))) {
      set.seed(21)
      x <- matrix(rnorm(shape[1] * shape[2]), shape[1], shape[2])
      y <- rbinom(shape[1], 1,
                  binomial(link = lk)$linkinv(0.2 + 0.8 * x[, 1] - 0.5 * x[, 2]))
      f0 <- sparsenal(x, y, family = binomial(link = lk))
      lam <- f0$lambda[seq_len(min(15, length(f0$lambda)))]
      fi <- sparsenal(x, y, family = binomial(link = lk), control = list(glm_method = "irls"),
                      lambda = lam, tol = 1e-9)
      fd <- sparsenal(x, y, family = binomial(link = lk), control = list(glm_method = "direct"),
                      lambda = lam, tol = 1e-9)
      k <- floor(length(lam) * 0.6)
      expect_lt(max(abs(fd$beta[, k] - fi$beta[, k])), 1e-6)
    }
  })

  test_that(paste0(lk, ": KKT residual holds with the corrected gradient"), {
    set.seed(22)
    n <- 300; p <- 40
    x <- matrix(rnorm(n * p), n, p)
    y <- rbinom(n, 1, binomial(link = lk)$linkinv(0.2 + 0.8 * x[, 1]))
    f <- sparsenal(x, y, family = binomial(link = lk), control = list(glm_method = "direct"),
                   tol = 1e-9)
    ks <- unique(pmin(c(5L, 15L, 30L), length(f$lambda)))
    for (k in ks)
      expect_lt(link_kkt(x, y, f$a0[k], f$beta[, k], f$lambda[k], lk), 1e-6)
  })

  test_that(paste0(lk, ": lambda_max gives zero head and prompt entry"), {
    set.seed(23)
    n <- 300; p <- 40
    x <- matrix(rnorm(n * p), n, p)
    y <- rbinom(n, 1, binomial(link = lk)$linkinv(0.2 + 0.8 * x[, 1]))
    f <- sparsenal(x, y, family = binomial(link = lk))
    expect_true(all(f$beta[, 1] == 0))
    expect_true(any(f$beta[, seq_len(min(5, ncol(f$beta)))] != 0))
  })

  test_that(paste0(lk, ": lambda->0 limit matches glm()"), {
    set.seed(24)
    n <- 400; p <- 4
    x <- matrix(rnorm(n * p), n, p)
    y <- rbinom(n, 1, binomial(link = lk)$linkinv(0.3 + 0.7 * x[, 1] - 0.5 * x[, 2]))
    f <- sparsenal(x, y, family = binomial(link = lk), control = list(glm_method = "direct"),
                   lambda = 1e-7, tol = 1e-10)
    fit0 <- glm(y ~ x, family = binomial(link = lk))
    expect_lt(max(abs(c(f$a0[1], f$beta[, 1]) - as.numeric(coef(fit0)))), 1e-4)
  })
}

test_that("cloglog survives a skewed-probability design", {
  set.seed(25)
  n <- 250; p <- 15
  x <- matrix(rnorm(n * p), n, p)
  y <- rbinom(n, 1, binomial(link = "cloglog")$linkinv(-2 + 1.5 * x[, 1]))
  f <- sparsenal(x, y, family = binomial(link = "cloglog"), control = list(glm_method = "direct"))
  expect_true(all(is.finite(f$beta)))
  expect_true(all(is.finite(f$a0)))
})
