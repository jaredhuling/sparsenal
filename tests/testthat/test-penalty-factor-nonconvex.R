# penalty.factor for MCP and TWIN: coordinate j carries MCP(|b_j|; lambda pf_j,
# gamma) or lambda pf_j rho(|b_j|; tau), on the standardized scale, with pf
# renormalized so its entries sum to p (the glmnet convention).
set.seed(20261021)
.pf_n <- 150; .pf_p <- 20
.pf_x <- matrix(rnorm(.pf_n * .pf_p), .pf_n, .pf_p)
.pf_y <- drop(.pf_x[, 1:5] %*% c(1.2, -1, 0.8, 0.6, -0.5)) + rnorm(.pf_n)
.pf_f <- c(0, runif(.pf_p - 1, 0.2, 3))           # first coordinate unpenalized
.pf_std <- function(x, y) {
  s <- sparsenal:::standardize_inputs(x, y)
  list(A = s$Xs / sqrt(nrow(x)), b = s$yc / sqrt(nrow(x)), scale = s$scale)
}
.pf_rho <- function(u, v, t) if (v == 0) ifelse(u <= 0, 0, ifelse(u <= 4 * t / 3, 1 - ((u - t) / t)^2, (32 * t / 27) / u)) else
  ifelse(u <= 0, 0, ifelse(u < 1.5 * t, 1 - ((u - t) / t)^2, ifelse(u <= 2 * t, ((u - 2 * t) / t)^2 + .5, .5)))

test_that("unit factors reproduce the unfactored MCP and TWIN fits", {
  for (pen in c("mcp", "twin.a", "twin.b")) {
    f0 <- sparsenal(.pf_x, .pf_y, penalty = pen, nlambda = 15)
    f1 <- sparsenal(.pf_x, .pf_y, penalty = pen, penalty.factor = rep(2, .pf_p), lambda = f0$lambda)
    expect_equal(unname(as.matrix(f1$beta)), unname(as.matrix(f0$beta)), tolerance = 1e-10)
    expect_equal(f1$objective, f0$objective, tolerance = 1e-12)
  }
})

test_that("MCP with factors satisfies coordinate-wise stationarity at lambda pf_j", {
  pf <- .pf_f * .pf_p / sum(.pf_f); gam <- 3
  f <- sparsenal(.pf_x, .pf_y, penalty = "mcp", penalty.factor = .pf_f, nlambda = 20)
  expect_true(all(f$certified))
  expect_equal(f$penalty.factor, pf)
  st <- .pf_std(.pf_x, .pf_y)
  # The unpenalized coordinate is active from the head of the path.
  expect_true(all(f$beta[1, ] != 0))
  for (j in seq_along(f$lambda)) {
    b <- as.numeric(f$beta[, j]) * st$scale
    g <- drop(crossprod(st$A, st$A %*% b - st$b)); lj <- f$lambda[j] * pf
    r <- ifelse(b == 0, pmax(abs(g) - lj, 0),
                g + sign(b) * pmax(lj - abs(b) / gam, 0))
    expect_lt(max(abs(r)), 1e-5)
  }
  # The reported objective uses lambda pf_j.
  j <- 10; b <- as.numeric(f$beta[, j]) * st$scale; lj <- f$lambda[j] * pf; u <- abs(b)
  obj <- 0.5 * sum((st$A %*% b - st$b)^2) + sum(ifelse(u <= gam * lj, lj * u - u^2 / (2 * gam), gam * lj^2 / 2))
  expect_equal(f$objective[j], obj, tolerance = 1e-10)
})

test_that("TWIN with factors: each coefficient is its global scalar minimizer at lambda pf_j", {
  skip_on_cran()
  pf <- .pf_f * .pf_p / sum(.pf_f); tau <- 0.15
  st <- .pf_std(.pf_x, .pf_y)
  for (pen in c("twin.a", "twin.b")) {
    v <- if (pen == "twin.a") 0 else 1
    f <- sparsenal(.pf_x, .pf_y, penalty = pen, penalty.factor = .pf_f, nlambda = 12, tau = tau)
    expect_true(all(f$certified))
    for (j in c(2, 6, 12)) {
      b <- as.numeric(f$beta[, j]) * st$scale
      g <- drop(crossprod(st$A, st$A %*% b - st$b))
      for (k in seq_len(.pf_p)) {
        z <- b[k] - g[k]; t <- f$lambda[j] * pf[k]
        grid <- c(0, seq(-3, 3, length.out = 60001) * max(1, abs(z)))
        L <- 0.5 * (grid - z)^2 + t * .pf_rho(abs(grid), v, tau)
        Lb <- 0.5 * (b[k] - z)^2 + t * .pf_rho(abs(b[k]), v, tau)
        expect_lte(Lb, min(L) + 1e-6 * (1 + abs(min(L))))
      }
    }
  }
})

test_that("the path head zeroes every penalized coordinate", {
  for (pen in c("mcp", "twin.b")) {
    f <- sparsenal(.pf_x, .pf_y, penalty = pen, penalty.factor = .pf_f, nlambda = 10)
    expect_true(all(f$beta[-1, 1] == 0))
    expect_true(f$beta[1, 1] != 0)
    g <- sparsenal(.pf_x, .pf_y, penalty = pen, penalty.factor = .pf_f, lambda = f$lambda[1] * 0.9)
    expect_true(any(g$beta[-1, 1] != 0))
  }
})

test_that("sparse x matches dense x, GLM fits are certified, and CV runs", {
  xs <- .pf_x; xs[abs(xs) < 0.7] <- 0; Xs <- Matrix::Matrix(xs, sparse = TRUE)
  for (pen in c("mcp", "twin.b")) {
    fd <- sparsenal(xs, .pf_y, penalty = pen, penalty.factor = .pf_f, nlambda = 12)
    fs <- sparsenal(Xs, .pf_y, penalty = pen, penalty.factor = .pf_f, lambda = fd$lambda)
    expect_true(all(fs$certified))
    expect_equal(fs$objective, fd$objective, tolerance = 1e-7)
  }
  yb <- rbinom(.pf_n, 1, plogis(drop(.pf_x[, 1:3] %*% c(1, -1, 0.8))))
  for (pen in c("mcp", "twin.b")) {
    fb <- sparsenal(.pf_x, yb, family = "binomial", penalty = pen, penalty.factor = .pf_f,
                    nlambda = 10, lambda.min.ratio = 0.1)
    expect_true(all(fb$certified))
    expect_true(all(fb$beta[-1, 1] == 0)); expect_true(fb$beta[1, 1] != 0)
    f0 <- sparsenal(.pf_x, yb, family = "binomial", penalty = pen, nlambda = 10, lambda.min.ratio = 0.1)
    f1 <- sparsenal(.pf_x, yb, family = "binomial", penalty = pen, penalty.factor = rep(1, .pf_p),
                    lambda = f0$lambda)
    expect_equal(f1$objective, f0$objective, tolerance = 1e-10)
  }
  cv <- cv.sparsenal(.pf_x, .pf_y, penalty = "mcp", penalty.factor = .pf_f, nfolds = 3, nlambda = 8)
  expect_true(is.finite(cv$lambda.min))
  expect_error(sparsenal(.pf_x, .pf_y, penalty = "mcp", penalty.factor = c(Inf, rep(1, .pf_p - 1))), "finite")
  expect_error(sparsenal(.pf_x, .pf_y, penalty = "sgl", groups = rep(1:4, each = 5), penalty.factor = .pf_f), "penalty.factor")
})

test_that("SSL with factors: rates lambda0 pf_j and lambda1 pf_j, coordinate-wise stationarity", {
  f0 <- sparsenal(.pf_x, .pf_y, penalty = "ssl", nlambda = 8)
  f1 <- sparsenal(.pf_x, .pf_y, penalty = "ssl", penalty.factor = rep(3, .pf_p), lambda0 = f0$lambda)
  expect_equal(unname(as.matrix(f1$beta)), unname(as.matrix(f0$beta)), tolerance = 1e-10)
  pf <- .pf_f * .pf_p / sum(.pf_f); n <- .pf_n
  f <- sparsenal(.pf_x, .pf_y, penalty = "ssl", penalty.factor = .pf_f, nlambda = 8)
  expect_true(all(f$certified)); expect_true(all(f$theta_converged))
  st <- .pf_std(.pf_x, .pf_y)
  for (j in c(2, 5, 8)) {
    b <- as.numeric(f$beta[, j]) * st$scale; th <- f$theta[j]
    g <- drop(crossprod(st$A, st$A %*% b - st$b))
    l0 <- f$lambda[j] * pf; l1 <- f$lambda1 * pf
    pst <- ifelse(pf > 0, 1 / (1 + (1 - th) / th * l0 / l1 * exp(-(l0 - l1) * abs(b))), 1)
    ls <- (l1 * pst + l0 * (1 - pst)) / n                 # pen_scale = 1/n
    r <- ifelse(b == 0, pmax(abs(g) - ls, 0), g + sign(b) * ls)
    expect_lt(max(abs(r)), 1e-5)
    expect_true(b[1] != 0)                                 # unpenalized coordinate
    # theta solves its conditional stationarity over the penalized coordinates.
    k <- pf > 0
    expect_lt(abs(th - (1 + sum(pst[k])) / (sum(k) + 2)), 1e-7)
  }
  yb <- rbinom(.pf_n, 1, plogis(drop(.pf_x[, 1:3] %*% c(1, -1, 0.8))))
  fb <- sparsenal(.pf_x, yb, family = "binomial", penalty = "ssl", penalty.factor = .pf_f, nlambda = 6)
  expect_true(all(fb$certified))
  g0 <- sparsenal(.pf_x, yb, family = "binomial", penalty = "ssl", nlambda = 6)
  g1 <- sparsenal(.pf_x, yb, family = "binomial", penalty = "ssl", penalty.factor = rep(1, .pf_p),
                  lambda0 = g0$lambda)
  expect_equal(g1$objective, g0$objective, tolerance = 1e-10)
})

test_that("GLM TWIN reports the penalty factors used for the fit", {
  pf <- .pf_f * .pf_p / sum(.pf_f)
  for (family in c("binomial", "poisson")) for (variant in 0:1) {
    y <- if (family == "binomial") as.numeric(.pf_y > 0) else round(exp(.pf_y / 3))
    fit <- sparsenal(.pf_x, y, family = family, penalty = c("twin.a", "twin.b")[variant + 1L],
                     penalty.factor = .pf_f, lambda = c(0.25, 0.02), tau = 0.4)
    expect_equal(fit$penalty.factor, pf)
    expect_equal(fit$fit_spec$resolved$penalty.factor, pf)
    B <- abs(as.matrix(fit$beta) * fit$fit_spec$scale)
    pen <- fit$lambda * colSums(pf * .pf_rho(B, variant, fit$tau))
    expect_equal(fit$penalty_value, pen, tolerance = 1e-11)
    expect_equal(fit$objective, fit$loss + pen, tolerance = 1e-11)
  }
})
