mcp_raw_objective <- function(A, b, beta, lambda, gamma) {
  z <- abs(beta)
  penalty <- sum(ifelse(
    z <= gamma * lambda,
    lambda * z - z^2 / (2 * gamma),
    gamma * lambda^2 / 2
  ))
  as.numeric(0.5 * sum((A %*% beta - b)^2) + penalty)
}

# The baseline is the retained SSNAL path (SSNAL_MCP_CD = 0), not the default
# coordinate-descent route: these tests compare the experimental direct
# corrector with the SSNAL solve it falls back to.
with_mcp_direct <- function(value, code) {
  old <- Sys.getenv("SSNAL_MCP_DIRECT", unset = NA_character_)
  old_cd <- Sys.getenv("SSNAL_MCP_CD", unset = NA_character_)
  on.exit({
    if (is.na(old)) Sys.unsetenv("SSNAL_MCP_DIRECT")
    else Sys.setenv(SSNAL_MCP_DIRECT = old)
    if (is.na(old_cd)) Sys.unsetenv("SSNAL_MCP_CD")
    else Sys.setenv(SSNAL_MCP_CD = old_cd)
  }, add = TRUE)
  if (value) Sys.setenv(SSNAL_MCP_DIRECT = "1")
  else Sys.unsetenv("SSNAL_MCP_DIRECT")
  Sys.setenv(SSNAL_MCP_CD = "0")
  force(code)
}

make_mcp_direct_problem <- function(n, p, seed, correlation,
                                    duplicate = FALSE) {
  set.seed(seed)
  common <- rnorm(n)
  X <- matrix(rnorm(n * p), n, p) + correlation * common
  if (duplicate) {
    X[, p] <- X[, 1]
    X[, p - 1L] <- X[, 2L] + 1e-10 * rnorm(n)
  }
  X <- scale(X, center = TRUE, scale = FALSE)
  A <- sweep(X, 2L, sqrt(colSums(X^2)), "/")
  truth <- numeric(p)
  truth[1:6] <- c(2, -1.7, 1.4, -1.1, 0.8, -0.6)
  b <- as.numeric(A %*% truth + rnorm(n, sd = 0.12))
  list(A = unclass(A), b = b - mean(b))
}

solve_mcp_raw_path <- function(A, b, lambda, gamma, direct) {
  with_mcp_direct(direct, sparsenal:::ssnal_mcp_path_cpp(
    A, b, lambda, gamma, 1, 1L, 1e-7, 200L, 50L, 1, 1e6
  ))
}

test_that("direct MCP KKT corrector solves a warm Gaussian path in few steps", {
  dat <- make_mcp_direct_problem(200, 60, 8801, 0.55)
  gamma <- 3
  lmax <- max(abs(crossprod(dat$A, dat$b)))
  lambda <- exp(seq(log(lmax), log(0.05 * lmax), length.out = 20))

  baseline <- solve_mcp_raw_path(dat$A, dat$b, lambda, gamma, FALSE)
  direct <- solve_mcp_raw_path(dat$A, dat$b, lambda, gamma, TRUE)
  baseline_obj <- vapply(seq_along(lambda), function(j)
    mcp_raw_objective(dat$A, dat$b, baseline$beta[, j], lambda[j], gamma),
    numeric(1))
  direct_obj <- vapply(seq_along(lambda), function(j)
    mcp_raw_objective(dat$A, dat$b, direct$beta[, j], lambda[j], gamma),
    numeric(1))

  expect_equal(direct$direct_accepts, length(lambda))
  expect_equal(direct$direct_fallbacks, 0)
  expect_lte(direct$direct_steps, 5L * length(lambda))
  expect_lt(sum(direct$npasses), sum(baseline$npasses))
  expect_lt(max(direct$kkt), 1e-6)
  expect_lte(max(direct_obj - baseline_obj), 1e-8)
})

test_that("direct MCP route falls back safely when sparse curvature fails", {
  dat <- make_mcp_direct_problem(240, 80, 9104, 0.70, duplicate = TRUE)
  gamma <- 3
  lmax <- max(abs(crossprod(dat$A, dat$b)))
  lambda <- exp(seq(log(lmax), log(0.05 * lmax), length.out = 30))

  baseline <- solve_mcp_raw_path(dat$A, dat$b, lambda, gamma, FALSE)
  direct <- solve_mcp_raw_path(dat$A, dat$b, lambda, gamma, TRUE)
  baseline_obj <- vapply(seq_along(lambda), function(j)
    mcp_raw_objective(dat$A, dat$b, baseline$beta[, j], lambda[j], gamma),
    numeric(1))
  direct_obj <- vapply(seq_along(lambda), function(j)
    mcp_raw_objective(dat$A, dat$b, direct$beta[, j], lambda[j], gamma),
    numeric(1))

  expect_gt(direct$direct_fallbacks, 0)
  expect_gt(sum(direct$direct_curvature_failed), 0)
  expect_equal(direct$direct_accepts + direct$direct_fallbacks, length(lambda))
  expect_lt(max(direct$kkt), 1e-6)
  expect_lte(max(direct_obj - baseline_obj), 1e-8)
})

test_that("repaired MCP fallback certifies a correlated large path independently", {
  set.seed(9405)
  n <- 500; p <- 200
  common <- rnorm(n)
  X <- matrix(rnorm(n * p), n, p) + 0.55 * common
  X <- scale(X, center = TRUE, scale = FALSE)
  A <- sweep(X, 2L, sqrt(colSums(X^2)), "/")
  truth <- numeric(p)
  truth[1:8] <- c(2, -1.8, 1.5, -1.2, 1, -0.8, 0.6, -0.5)
  b <- as.numeric(A %*% truth + rnorm(n, sd = 0.12))
  b <- b - mean(b)
  gamma <- 3
  lmax <- max(abs(crossprod(A, b)))
  lambda <- exp(seq(log(lmax), log(0.05 * lmax), length.out = 30))

  direct <- solve_mcp_raw_path(unclass(A), b, lambda, gamma, TRUE)
  baseline <- solve_mcp_raw_path(unclass(A), b, lambda, gamma, FALSE)

  expect_gt(direct$direct_fallbacks, 0)
  expect_lt(max(direct$kkt), 1e-6)
  expect_lt(max(baseline$kkt),1e-7)
  # A polish is unnecessary when the repaired retained fallback already
  # converges. Check the original problem instead of requiring that old event.
  independent <- vapply(seq_along(lambda),function(j) {
    beta <- direct$beta[,j]; r <- as.numeric(A%*%beta-b)
    v <- beta-as.numeric(crossprod(A,r)); u <- abs(v); l <- lambda[j]
    prox <- sign(v)*ifelse(u<=l,0,ifelse(u<=gamma*l,(u-l)/(1-1/gamma),u))
    sqrt(sum((beta-prox)^2))/(1+sqrt(sum(beta^2))+sqrt(sum(r^2)))
  },numeric(1))
  expect_lt(max(abs(as.numeric(direct$kkt)-independent)),1e-12)
  direct_obj <- vapply(seq_along(lambda),function(j)
    mcp_raw_objective(A,b,direct$beta[,j],lambda[j],gamma),numeric(1))
  baseline_obj <- vapply(seq_along(lambda),function(j)
    mcp_raw_objective(A,b,baseline$beta[,j],lambda[j],gamma),numeric(1))
  expect_lte(max(direct_obj-baseline_obj),1e-8)
})
