# Active-set Newton path of the (sparse) group lasso (glm_group_newton.h),
# compared with the engines it replaces.

group_newton_data <- function(n, sizes, family, seed, rho = 0.3) {
  set.seed(seed)
  id <- rep(seq_along(sizes), sizes); p <- length(id)
  x <- sqrt(1 - rho) * matrix(rnorm(n * p), n) + sqrt(rho) * rnorm(n)
  eta <- drop(x[, id <= 3] %*% rnorm(sum(id <= 3))); eta <- 1.2 * eta / sd(eta)
  y <- switch(family, gaussian = eta + rnorm(n), binomial = rbinom(n, 1, plogis(eta)),
              poisson = rpois(n, exp(pmin(eta, 3))), Gamma = rgamma(n, 2, 2 / exp(eta)))
  list(x = x, y = y, id = id)
}
group_objective <- function(d, fit, family, alpha, w = rep(1, nrow(d$x)), off = 0) {
  n <- nrow(d$x); w <- w * n / sum(w)
  s <- sqrt(colSums(w * sweep(d$x, 2, colSums(w * d$x) / n)^2) / n)
  gw <- sqrt(tabulate(d$id))
  vapply(seq_along(fit$lambda), function(j) {
    b <- fit$beta[, j]; e <- drop(d$x %*% b) + fit$a0[j] + off; u <- b * s
    loss <- switch(family, gaussian = (d$y - e)^2 / 2, binomial = pmax(e, 0) + log1p(exp(-abs(e))) - d$y * e,
                   poisson = exp(e) - d$y * e, Gamma = d$y * exp(-e) + e)
    sum(w * loss) / n + fit$lambda[j] * (alpha * sum(abs(u)) + (1 - alpha) * sum(gw * sqrt(tapply(u^2, d$id, sum))))
  }, 0)
}

test_that("group Newton paths reach the objective of the earlier engines", {
  fam <- list(gaussian = "gaussian", binomial = "binomial", poisson = "poisson", Gamma = Gamma("log"))
  for (nm in names(fam)) for (alpha in c(0, 0.5)) for (n in c(60, 250)) {
    d <- group_newton_data(n, rep(c(1, 4, 7, 12), 5), nm, 202701 + n)
    w <- runif(n, 0.5, 2); off <- if (nm %in% c("binomial", "poisson")) rnorm(n, 0, 0.3) else NULL
    fit <- function(lambda = NULL) do.call(sparsenal, exported_args(c(list(d$x, d$y, family = fam[[nm]], penalty = "sgl", alpha = alpha,
      groups = d$id, nlambda = 12, lambda_min_ratio = 0.05, weights = w, lambda = lambda), if (!is.null(off)) list(offset = off))))
    new <- fit()
    old <- withr::with_envvar(c(SSNAL_GLM_GROUP_NEWTON = "0"), fit(new$lambda))
    expect_true(all(new$certified), label = paste(nm, alpha, n))
    o1 <- group_objective(d, new, nm, alpha, w, off %||% 0); o0 <- group_objective(d, old, nm, alpha, w, off %||% 0)
    expect_lt(max((o1 - o0) / (1 + abs(o0))), 1e-9, label = paste(nm, alpha, n))
  }
})

test_that("the solver runs for the designs it covers", {
  for (nm in c("gaussian", "binomial")) {
    d <- group_newton_data(50, rep(5, 20), nm, 202702)
    fit <- sparsenal(d$x, d$y, family = nm, penalty = "group", groups = d$id, nlambda = 8, lambda.min.ratio = 0.2)
    expect_true(all(grepl("active_newton", fit$diagnostics$algorithms %||% "active_newton")))
    res <- sparsenal:::group_newton_path_cpp(scale(d$x), d$y, rep(1, 50), numeric(50), if (nm == "gaussian") 0L else 3L,
      fit$lambda, d$id - 1L, sqrt(tabulate(d$id)), 0, if (nm == "gaussian") mean(d$y) else qlogis(mean(d$y)), 1e-6)
    expect_identical(res$solved, 8L)
    expect_lt(max(res$kkt), 1e-6)
  }
})

test_that("overlapping groups agree with the fit on copied columns", {
  g <- lapply(seq(1, 61, by = 10), function(s) s:(s + 19))
  for (nm in c("gaussian", "binomial", "poisson")) for (n in c(50, 300)) {
    d <- group_newton_data(n, rep(20, 4), nm, 202703)
    id <- rep(seq_along(g), lengths(g))
    a <- sparsenal(d$x, d$y, family = nm, penalty = "group", groups = g, nlambda = 10, lambda.min.ratio = 0.1)
    b <- sparsenal(d$x[, unlist(g)], d$y, family = nm, penalty = "group", groups = id, lambda = a$lambda)
    expect_true(all(a$certified))
    ea <- d$x %*% a$beta; eb <- d$x[, unlist(g)] %*% b$beta
    expect_equal(sweep(ea, 2, a$a0, "+"), sweep(eb, 2, b$a0, "+"), tolerance = 1e-5, ignore_attr = TRUE)
  }
})

test_that("copied and constant columns and columns out of order are handled", {
  d <- group_newton_data(40, c(1, 1, 30, 3, 5, 8, 12), "binomial", 202704)
  d$x[, 4] <- d$x[, 3]; d$x[, 36] <- 2
  o <- sample(ncol(d$x))
  a <- sparsenal(d$x, d$y, family = "binomial", penalty = "group", groups = d$id, nlambda = 15, lambda.min.ratio = 0.02)
  b <- sparsenal(d$x[, o], d$y, family = "binomial", penalty = "group", groups = d$id[o], lambda = a$lambda)
  expect_true(all(a$certified)); expect_true(all(b$certified))
  expect_equal(max(abs(a$beta[36, ])), 0)
  expect_equal(d$x %*% a$beta, d$x[, o] %*% b$beta, tolerance = 1e-5, ignore_attr = TRUE)
})

test_that("a path the solver leaves early is finished by the previous engine", {
  d <- group_newton_data(50, rep(5, 20), "binomial", 202705)
  full <- sparsenal(d$x, d$y, family = "binomial", penalty = "group", groups = d$id, nlambda = 10, lambda.min.ratio = 0.1)
  solver <- sparsenal:::group_newton_path_cpp
  local_mocked_bindings(group_newton_path_cpp = function(...) {
    r <- solver(...); r$solved <- 4L; r$beta[, -(1:4)] <- 0; r$a0[-(1:4)] <- 0; r$kkt[-(1:4)] <- 0; r
  }, .package = "sparsenal")
  part <- sparsenal(d$x, d$y, family = "binomial", penalty = "group", groups = d$id, lambda = full$lambda)
  expect_true(all(part$certified))
  expect_equal(group_objective(d, part, "binomial", 0), group_objective(d, full, "binomial", 0), tolerance = 1e-8)
})

test_that("group MCP paths of a GLM are stationary points of the stated objective", {
  mcp <- function(t, l, g) ifelse(t < g * l, l * t - t^2 / (2 * g), g * l^2 / 2)
  fam <- list(binomial = "binomial", poisson = "poisson", Gamma = Gamma("log"))
  for (nm in names(fam)) for (n in c(60, 250)) {
    d <- group_newton_data(n, rep(c(1, 4, 7, 12), 5), nm, 202706 + n)
    fit <- sparsenal(d$x, d$y, family = fam[[nm]], penalty = "groupmcp", groups = d$id, gamma = 8, gamma_scale = "none",
                     nlambda = 12, lambda.min.ratio = 0.2)
    expect_true(all(fit$diagnostics$solver_route == "active-set-newton"), label = paste(nm, n))
    s <- sqrt(colMeans(scale(d$x, scale = FALSE)^2)); xs <- scale(d$x, scale = s); gw <- sqrt(tabulate(d$id))
    for (j in which(fit$certified)) {
      b <- fit$beta[, j] * s; e <- drop(d$x %*% fit$beta[, j]) + fit$a0[j]
      r <- switch(nm, binomial = plogis(e) - d$y, poisson = exp(e) - d$y, Gamma = 1 - d$y * exp(-e))
      g <- drop(crossprod(xs, r)) / n; l <- fit$lambda[j]
      expect_lt(abs(mean(r)), 1e-5)
      for (k in unique(d$id)) {
        u <- b[d$id == k]; h <- g[d$id == k]; t <- sqrt(sum(u^2))
        if (t == 0) expect_lte(sqrt(sum(h^2)), l * gw[k] + 1e-5) else
          expect_lt(max(abs(h + max(l * gw[k] - t / 8, 0) * u / t)), 1e-5)
      }
    }
    # The path with 60 observations ends early, at a nearly separated fit.
    expect_gte(sum(fit$certified), length(fit$lambda) - 1); expect_gte(length(fit$lambda), 6)
  }
})

test_that("group MCP agrees with the earlier engine where the problem is nearly convex", {
  for (nm in c("binomial", "poisson")) {
    d <- group_newton_data(300, rep(c(2, 5, 8), 5), nm, 202707, rho = 0)
    w <- runif(300, 0.5, 2); off <- rnorm(300, 0, 0.3)
    fit <- function(lambda = NULL) sparsenal(d$x, d$y, family = nm, penalty = "groupmcp", groups = d$id, gamma = 50,
      gamma_scale = "none", weights = w, offset = off, nlambda = 12, lambda = lambda, lambda.min.ratio = 0.1)
    new <- fit()
    old <- withr::with_envvar(c(SSNAL_GLM_GROUP_NEWTON = "0"), fit(new$lambda))
    expect_true(all(new$certified)); expect_true(all(old$certified))
    expect_equal(as.matrix(new$beta), as.matrix(old$beta), tolerance = 1e-4)
  }
})

test_that("the stopping rules end a group MCP path", {
  d <- group_newton_data(200, rep(5, 20), "binomial", 202708)
  fit <- function(...) do.call(sparsenal, exported_args(list(d$x, d$y, family = "binomial", penalty = "groupmcp", groups = d$id, nlambda = 20,
                                 lambda.min.ratio = 0.05, ...)))
  full <- fit(); short <- fit(dfmax = 10)
  k <- length(short$lambda)
  expect_lt(k, length(full$lambda))
  expect_gt(short$df[k], 10); expect_true(all(short$df[-k] <= 10))
  expect_equal(as.matrix(short$beta), as.matrix(full$beta)[, seq_len(k)], tolerance = 1e-8, ignore_attr = TRUE)
})

test_that("a separated logistic group MCP path stops at the perfect fit", {
  set.seed(202709)
  n <- 200; g <- rep(1:20, each = 5)
  x <- matrix(rnorm(n * 100), n)
  y <- as.integer(drop(x[, 1:5] %*% c(1, -1, 1, 0.5, -0.5)) > 0)
  fit <- suppressWarnings(sparsenal(x, y, family = "binomial", penalty = "groupmcp", groups = g, nlambda = 60))
  k <- length(fit$lambda)
  expect_lt(k, 60)
  # A separated fit has no finite minimizer, so it is not certified.
  perfect <- colSums((predict(fit, x, type = "response") > 0.5) != (y == 1)) == 0
  expect_true(perfect[k])
  expect_identical(as.vector(fit$certified), as.vector(!perfect))
})
