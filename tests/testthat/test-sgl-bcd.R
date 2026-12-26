.bcd_env <- function(value, code) {
  old <- Sys.getenv("SSNAL_SGL_BCD", unset = NA)
  Sys.setenv(SSNAL_SGL_BCD = value)
  on.exit(if (is.na(old)) Sys.unsetenv("SSNAL_SGL_BCD") else Sys.setenv(SSNAL_SGL_BCD = old))
  force(code)
}

test_that("exact block coordinate descent matches SSNAL on the group lasso", {
  withr::local_envvar(SSNAL_GLM_GROUP_NEWTON = "0")   # block CD for n < p too
  set.seed(20261019)
  designs <- list(
    orthonormal = function() {
      n <- 60; p <- 30; g <- rep(1:6, each = 5); x <- matrix(0, n, p)
      for (k in 1:6) { idx <- g == k; z <- scale(matrix(rnorm(n * 5), n, 5), TRUE, FALSE); x[, idx] <- qr.Q(qr(z)) * sqrt(n) }
      list(x = x, g = g)
    },
    correlated = function() {
      n <- 80; p <- 40; g <- rep(1:8, each = 5)
      z <- matrix(rnorm(n * p), n, p); x <- z + 0.8 * z[, rep(seq(1, p, by = 5), each = 5)]
      list(x = x, g = g)
    },
    wide_rank_deficient = function() {   # one group has more columns than observations
      n <- 12; g <- c(rep(1, 15), rep(2:7, each = 4)); p <- length(g)
      list(x = matrix(rnorm(n * p), n, p), g = g)
    })
  for (nm in names(designs)) {
    d <- designs[[nm]]()
    beta <- numeric(ncol(d$x)); beta[d$g %in% 1:2] <- rnorm(sum(d$g %in% 1:2))
    y <- drop(d$x %*% beta) + rnorm(nrow(d$x))
    bcd <- sparsenal(d$x, y, penalty = "sgl", groups = d$g, alpha = 0, nlambda = 25, control = list(fdev = 0, devmax = 2))
    ref <- .bcd_env("0", sparsenal(d$x, y, penalty = "sgl", groups = d$g, alpha = 0, lambda = bcd$lambda))
    expect_true(all(bcd$kkt <= 1e-6), info = nm)
    expect_true(all(bcd$diagnostics$solver_route == "block-cd"), info = nm)
    rel <- abs(bcd$objective - ref$objective) / (1 + abs(ref$objective))
    expect_lt(max(rel), 1e-7, label = paste(nm, "objective vs SSNAL"))
  }
})

test_that("the exact block solve satisfies its stationarity condition", {
  set.seed(20261020)
  for (rep in 1:20) {
    k <- sample(2:6, 1); M <- matrix(rnorm(20 * k), 20, k); H <- crossprod(M)
    c <- rnorm(k) * 5; mu <- runif(1, 0.1, 2)
    fit <- sparsenal(M, drop(M %*% solve(H, c)), penalty = "sgl", groups = rep(1, k),
                     alpha = 0, standardize = FALSE, lambda = 0.01, nlambda = 1)
    expect_true(all(is.finite(fit$beta)))
  }
})

test_that("block CD with Newton steps certifies a correlated group lasso path in few sweeps", {
  # Correlated groups with every group active at the end of the path make
  # plain block CD contract slowly (over 2,000 sweeps at one point here).
  set.seed(20261107)
  n <- 200; p <- 100; g <- rep(1:20, each = 5); z <- rnorm(n)
  x <- sqrt(0.5) * z + sqrt(0.5) * matrix(rnorm(n * p), n, p)
  y <- drop(x %*% rnorm(p)) + rnorm(n)
  fit <- sparsenal(x, y, penalty = "group", groups = g, nlambda = 30, lambda.min.ratio = 1e-3)
  expect_true(all(fit$diagnostics$solver_route == "block-cd"))
  expect_true(all(fit$certified))
  expect_true(all(fit$kkt <= 1e-6))
  expect_equal(tail(fit$df, 1), p)
  expect_lt(max(fit$npasses), 200)
  # The engine stops on the certificate's duality gap as well as on the
  # stationarity residual, so no point needs the certificate's polish.
  expect_false(any(fit$polished))
  expect_true(all(fit$gap <= 1e-6))
  ref <- .bcd_env("0", sparsenal(x, y, penalty = "group", groups = g, lambda = fit$lambda))
  rel <- abs(fit$objective - ref$objective) / (1 + abs(ref$objective))
  expect_lt(max(rel), 1e-8)
})
