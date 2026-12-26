# Genlasso-GLM (C++ driver): Gaussian reduction, CVXR oracle, lambda->0,
# dispatch-hole regression, offset/weights, lambda_max head behavior.

fused_D <- function(p) { D <- matrix(0, p - 1, p); for (i in 1:(p - 1)) { D[i, i] <- -1; D[i, i + 1] <- 1 }; D }

test_that("gaussian family through the GLM genlasso driver reduces to the raw path", {
  set.seed(41)
  n <- 120; p <- 24; D <- fused_D(p)
  x <- matrix(rnorm(n * p), n, p)
  y <- as.numeric(x %*% rep(c(0.5, -0.5), each = p / 2) + rnorm(n))
  lam <- c(2, 1, 0.5, 0.1)
  Dsp <- methods::as(Matrix::Matrix(D, sparse = TRUE), "dgCMatrix")
  cp <- sparsenal:::glm_genlasso_path_cpp(x, y, rep(1, n), rep(0, n), 0L, 1.0, 0.0,
          Dsp, lam, 0.3, 1, 1e-9, 200L, 200L, 100L)
  xc <- sweep(x, 2, colMeans(x)); yc <- y - mean(y)
  gp <- sparsenal:::ssnal_genlasso_path_cpp(xc, yc, Dsp, lam, 0.3, 1, 1e-9, 200L, 100L)
  expect_lt(max(abs(cp$beta - gp$beta)), 1e-6)
})

test_that("logistic fused lasso matches CVXR", {
  skip_if_not_installed("CVXR")
  skip_if_not_installed("ECOSolveR")
  set.seed(42)
  n <- 80; p <- 12; D <- fused_D(p)
  x <- matrix(rnorm(n * p), n, p)
  y <- rbinom(n, 1, binomial()$linkinv(0.3 + x %*% rep(c(0.8, -0.8), each = p / 2)))
  lam <- 0.5; gm <- 0.3
  f <- sparsenal(x, y, family = "binomial", penalty = "genlasso", D = D,
                 gamma = gm, lambda = lam, tol = 1e-10)
  b <- CVXR::Variable(p); a <- CVXR::Variable(1)
  eta <- a + x %*% b
  objv <- sum(CVXR::logistic(eta)) - sum(y * eta) +
    gm * lam * CVXR::p_norm(b, 1) + lam * CVXR::p_norm(D %*% b, 1)
  opt_val <- CVXR::psolve(CVXR::Problem(CVXR::Minimize(objv)), solver = "ECOS")
  bcv <- as.numeric(CVXR::value(b)); acv <- as.numeric(CVXR::value(a))
  eta_o <- f$a0[1] + as.numeric(x %*% f$beta[, 1])
  obj_o <- sum(log(1 + exp(eta_o))) - sum(y * eta_o) +
    gm * lam * sum(abs(f$beta[, 1])) + lam * sum(abs(D %*% f$beta[, 1]))
  expect_lt(obj_o - opt_val, 1e-6)   # objective domination
  expect_lt(max(abs(c(acv, bcv) - c(f$a0[1], f$beta[, 1]))), 1e-3)
})

test_that("lambda->0 limit matches glm() for binomial and poisson", {
  set.seed(43)
  n <- 200; p <- 6; D <- fused_D(p)
  x <- matrix(rnorm(n * p), n, p)
  yb <- rbinom(n, 1, binomial()$linkinv(0.2 + 0.9 * x[, 1] - 0.6 * x[, 4]))
  fb <- sparsenal(x, yb, family = "binomial", penalty = "genlasso", D = D,
                  lambda = 1e-8, tol = 1e-12)
  gb <- glm(yb ~ x, family = binomial())
  expect_lt(max(abs(c(fb$a0[1], fb$beta[, 1]) - as.numeric(coef(gb)))), 1e-4)
  yp <- rpois(n, exp(0.2 + 0.5 * x[, 1] - 0.3 * x[, 4]))
  fp <- sparsenal(x, yp, family = "poisson", penalty = "genlasso", D = D,
                  lambda = 1e-8, tol = 1e-12)
  gp <- glm(yp ~ x, family = poisson())
  expect_lt(max(abs(c(fp$a0[1], fp$beta[, 1]) - as.numeric(coef(gp)))), 1e-4)
})

test_that("non-gaussian + genlasso no longer silently fits gaussian", {
  set.seed(44)
  n <- 100; p <- 10; D <- fused_D(p)
  x <- matrix(rnorm(n * p), n, p)
  y <- rbinom(n, 1, 0.5)
  f <- sparsenal(x, y, family = "binomial", penalty = "genlasso", D = D,
                 lambda = 0.3)
  fg <- sparsenal(x, y, family = "gaussian", penalty = "genlasso", D = D,
                  lambda = 0.3)
  expect_gt(max(abs(f$beta[, 1] - fg$beta[, 1])) + abs(f$a0[1] - fg$a0[1]), 1e-4)
  expect_false(all(f$a0 == 0))        # GLM genlasso has a real intercept
})

test_that("offset and prior weights are respected (vs glm refit)", {
  set.seed(45)
  n <- 150; p <- 8; D <- fused_D(p)
  x <- matrix(rnorm(n * p), n, p)
  off <- runif(n, -0.5, 0.5); pw <- runif(n, 0.5, 2)
  y <- rbinom(n, 1, binomial()$linkinv(0.2 + 0.8 * x[, 1] + off))
  f1 <- sparsenal(x, y, family = "binomial", penalty = "genlasso", D = D,
                  lambda = 1e-8, tol = 1e-12, offset = off, weights = pw)
  g1 <- glm(y ~ x, family = binomial(), offset = off, weights = pw)
  expect_lt(max(abs(c(f1$a0[1], f1$beta[, 1]) - as.numeric(coef(g1)))), 1e-4)
})

test_that("lambda_max head: penalty structure flat at the path head", {
  set.seed(46)
  n <- 120; p <- 15; D <- fused_D(p)
  x <- matrix(rnorm(n * p), n, p)
  y <- rbinom(n, 1, binomial()$linkinv(0.3 + x %*% rep(c(0.6, -0.6), c(8, 7))))
  f <- sparsenal(x, y, family = "binomial", penalty = "genlasso", D = D, gamma = 0)
  expect_lt(max(abs(D %*% f$beta[, 1])), 1e-6)   # Dbeta = 0 at lambda_max
})
