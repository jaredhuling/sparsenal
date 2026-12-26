test_that("glm_family_spec maps binomial to the native logit code", {
  sp <- sparsenal:::glm_family_spec("binomial")
  expect_equal(sp$code, 3L)
  expect_false(sp$fallback)

  sp2 <- sparsenal:::glm_family_spec(binomial(link = "probit"))
  expect_equal(sp2$code, 4L)
})

test_that("glm_lambda_max zeros all penalized coefficients", {
  set.seed(11)
  n <- 200; p <- 20
  x <- matrix(rnorm(n * p), n, p)
  eta <- 0.5 + x[, 1] - x[, 2]
  y <- rbinom(n, 1, binomial()$linkinv(eta))
  lmax <- sparsenal:::glm_lambda_max(scale(x), y, sparsenal:::glm_family_spec("binomial"),
                                     weights = rep(1, n), offset = rep(0, n))
  expect_true(is.finite(lmax) && lmax > 0)
  # at lambda slightly above lmax, glmnet's first coef column is all-zero;
  # cross-check magnitude against glmnet's lambda_max within 5%.
  skip_if_not_installed("glmnet")
  g <- glmnet::glmnet(x, y, family = "binomial", standardize = TRUE, intercept = TRUE)
  expect_equal(lmax, max(g$lambda), tolerance = 0.05)
})

test_that("glm_solve_path_cpp returns correct dimensions and a finite path", {
  set.seed(21)
  n <- 150; p <- 8
  x <- matrix(rnorm(n * p), n, p); xs <- scale(x)
  y <- rbinom(n, 1, binomial()$linkinv(0.3 + xs[, 1] - 0.5 * xs[, 2]))
  lam <- exp(seq(log(0.5), log(0.005), length.out = 10))
  res <- sparsenal:::glm_solve_path_cpp(xs, y, rep(1, n), rep(0, n),
                                        code = 3L, theta = 1.0, var_power = 0.0,
                                        lambda = lam, sigma_init = 1,
                                        solver_code = 1L, tol = 1e-8,
                                        max_irls = 100L, max_outer = 200L,
                                        max_inner = 50L, sigma_scale = 1.5,
                                        sigma_max = 1e6, glm_method = 0L)
  expect_equal(dim(res$beta), c(p, length(lam)))
  expect_length(res$a0, length(lam))
  expect_true(all(is.finite(res$beta)) && all(is.finite(res$a0)))
  # sparsity should increase as lambda decreases (monotone-ish active set)
  expect_true(sum(res$beta[, 1] != 0) <= sum(res$beta[, length(lam)] != 0))
})

test_that("sparsenal(family='binomial') returns a usable fit", {
  set.seed(31)
  n <- 200; p <- 10
  x <- matrix(rnorm(n * p), n, p)
  y <- rbinom(n, 1, binomial()$linkinv(0.4 + x[, 1] - x[, 3]))
  fit <- sparsenal(x, y, family = "binomial")
  expect_s3_class(fit, "sparsenal")
  expect_equal(fit$family, "binomial")
  expect_equal(nrow(fit$beta), p)
  expect_length(fit$a0, length(fit$lambda))
  # first column (largest lambda) should be the null model: all coefs zero
  # (up to floating-point epsilon — the solver may leave ~1e-16 residual).
  expect_true(all(abs(fit$beta[, 1]) < 1e-10))
})

test_that("penalized logistic matches glmnet across the path (n > p)", {
  skip_if_not_installed("glmnet")
  set.seed(41)
  n <- 400; p <- 30
  x <- matrix(rnorm(n * p), n, p)
  beta <- c(1.5, -1, 0.8, rep(0, p - 3))
  y <- rbinom(n, 1, binomial()$linkinv(0.3 + x %*% beta))

  g <- glmnet::glmnet(x, y, family = "binomial", standardize = TRUE,
                      intercept = TRUE, thresh = 1e-12)
  fit <- sparsenal(x, y, family = "binomial", lambda = g$lambda, tol = 1e-9)

  # compare coefficients at a mid-path lambda (well inside the path)
  k <- floor(length(g$lambda) * 0.6)
  gb <- as.numeric(coef(g)[, k])            # (Intercept) + p
  sb <- c(fit$a0[k], fit$beta[, k])
  cat(sprintf("[n>p] k=%d, lambda=%.6f, max|sb-gb|=%.2e\n",
              k, g$lambda[k], max(abs(sb - gb))))
  cat(sprintf("[n>p] max discrepancy at position %d\n", which.max(abs(sb - gb))))
  expect_equal(sb, gb, tolerance = 1e-3)
})

test_that("penalized logistic matches glmnet (p > n wide)", {
  skip_if_not_installed("glmnet")
  set.seed(42)
  n <- 80; p <- 200
  x <- matrix(rnorm(n * p), n, p)
  y <- rbinom(n, 1, binomial()$linkinv(0.2 + x[, 1] - x[, 2] + 0.7 * x[, 5]))
  g <- glmnet::glmnet(x, y, family = "binomial", standardize = TRUE,
                      intercept = TRUE, thresh = 1e-12)
  fit <- sparsenal(x, y, family = "binomial", lambda = g$lambda, tol = 1e-9)
  k <- floor(length(g$lambda) * 0.5)
  gb <- as.numeric(coef(g)[, k]); sb <- c(fit$a0[k], fit$beta[, k])
  cat(sprintf("[p>n] k=%d, lambda=%.6f, max|sb-gb|=%.2e\n",
              k, g$lambda[k], max(abs(sb - gb))))
  cat(sprintf("[p>n] max discrepancy at position %d\n", which.max(abs(sb - gb))))
  expect_equal(sb, gb, tolerance = 5e-3)
})

test_that("separable data converges (step-halving engages, no NaN)", {
  set.seed(61)
  n <- 60; p <- 4
  x <- matrix(rnorm(n * p), n, p)
  y <- as.numeric(x[, 1] > 0)            # perfectly separable on x1
  fit <- sparsenal(x, y, family = "binomial", nlambda = 20, tol = 1e-8)
  expect_true(all(is.finite(fit$beta)) && all(is.finite(fit$a0)))
})

test_that("offset shifts the linear predictor like glmnet", {
  skip_if_not_installed("glmnet")
  set.seed(62)
  n <- 250; p <- 10
  x <- matrix(rnorm(n * p), n, p)
  off <- runif(n, -0.5, 0.5)
  y <- rbinom(n, 1, binomial()$linkinv(off + 0.3 + x[, 1] - x[, 2]))
  g <- glmnet::glmnet(x, y, family = "binomial", offset = off,
                      standardize = TRUE, thresh = 1e-12)
  fit <- sparsenal(x, y, family = "binomial", offset = off,
                   lambda = g$lambda, tol = 1e-9)
  k <- floor(length(g$lambda) * 0.6)
  expect_equal(c(fit$a0[k], fit$beta[, k]), as.numeric(coef(g)[, k]),
               tolerance = 5e-3)
})

test_that("prior weights match glmnet", {
  skip_if_not_installed("glmnet")
  set.seed(63)
  n <- 250; p <- 10
  x <- matrix(rnorm(n * p), n, p)
  wts <- sample(1:3, n, replace = TRUE)
  y <- rbinom(n, 1, binomial()$linkinv(0.2 + x[, 1] - x[, 4]))
  g <- glmnet::glmnet(x, y, family = "binomial", weights = wts,
                      standardize = TRUE, thresh = 1e-12)
  fit <- sparsenal(x, y, family = "binomial", weights = wts,
                   lambda = g$lambda, tol = 1e-9)
  k <- floor(length(g$lambda) * 0.6)
  expect_equal(c(fit$a0[k], fit$beta[, k]), as.numeric(coef(g)[, k]),
               tolerance = 5e-3)
})

test_that("predict(type='response') applies the inverse link", {
  set.seed(71)
  n <- 120; p <- 6
  x <- matrix(rnorm(n * p), n, p)
  y <- rbinom(n, 1, binomial()$linkinv(0.3 + x[, 1]))
  fit <- sparsenal(x, y, family = "binomial", nlambda = 15)
  k <- 10
  lp <- predict(fit, x, s = fit$lambda[k], type = "link")
  pr <- predict(fit, x, s = fit$lambda[k], type = "response")
  expect_equal(as.numeric(pr), binomial()$linkinv(as.numeric(lp)), tolerance = 1e-10)
  expect_true(all(pr >= 0 & pr <= 1))
})

test_that("logistic solutions satisfy the GLM-KKT stationarity condition", {
  set.seed(51)
  n <- 300; p <- 25
  x <- matrix(rnorm(n * p), n, p)
  y <- rbinom(n, 1, binomial()$linkinv(0.5 + x[, 1] - 0.8 * x[, 2]))
  fit <- sparsenal(x, y, family = "binomial", nlambda = 30, tol = 1e-9,
                   dfmax = -1L, pmax = -1L, control = list(fdev = 0, devmax = 2))

  # KKT stationarity on the ORIGINAL (unstandardized) scale.
  #
  # Our solver minimizes (1/n) * logistic_loss(Xs * beta_std) + lambda * ||beta_std||_1
  # where Xs is the column-standardized design (population sd = 1).  The L1 penalty
  # is applied to the STANDARDIZED coefficients, so on the original scale each column j
  # has an effective per-column threshold of lambda * scale_j (not a flat lambda).
  # The stationarity condition is therefore:
  #   |g_j| <= lambda * scale_j              (zero coefficient)
  #   g_j == -lambda * scale_j * sign(beta_j) (nonzero coefficient)
  # where g_j = (1/n) x_j^T (mu - y) is the gradient of the logistic loss on
  # the original scale, and scale_j = population_sd(x_j) is the column standardization
  # factor used internally by sparsenal (matching glmnet's convention).
  #
  # Attempting a flat-lambda threshold (ignoring scale_j) yields worst ~ 1e-3 even
  # for a correctly converged fit, because scale_j != 1 introduces a systematic
  # O(scale_j - 1) residual.  The per-column-scaled form below attains ~ 1e-13.
  s <- sparsenal:::standardize_inputs(x, y)
  scale <- s$scale   # population sd of each column

  worst <- 0
  for (k in c(10, 20, 30)) {
    eta <- fit$a0[k] + as.numeric(x %*% fit$beta[, k])
    mu  <- binomial()$linkinv(eta)
    g   <- as.numeric(crossprod(x, mu - y)) / n   # gradient on original scale
    lam <- fit$lambda[k]
    nz  <- fit$beta[, k] != 0
    # Effective per-column threshold: lambda * scale_j
    r_nz <- if (any(nz))  max(abs(g[nz]  + lam * scale[nz]  * sign(fit$beta[nz, k]))) else 0
    r_z  <- if (any(!nz)) max(pmax(abs(g[!nz]) - lam * scale[!nz], 0))                else 0
    worst <- max(worst, r_nz, r_z)
  }
  expect_lt(worst, 1e-5)
})
