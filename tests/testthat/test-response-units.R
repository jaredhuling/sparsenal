# Gaussian responses on a very small scale (R/response-units.R).

unit_flat <- function(z, pre = "") {
  o <- list()
  for (nm in names(z)) {
    v <- z[[nm]]
    if (methods::is(v, "Matrix")) v <- as.matrix(v)
    if (is.numeric(v)) o[[paste0(pre, nm)]] <- as.numeric(v) else
      if (is.list(v) && nm %in% c("fit_spec", "diagnostics", "resolved", "penalty_parameters"))
        o <- c(o, unit_flat(v, paste0(pre, nm, "$")))
  }
  o
}

test_that("a Gaussian fit does not depend on the units of the response", {
  skip_on_cran()
  set.seed(811)
  n <- 80
  p <- 30
  x <- matrix(rnorm(n * p), n)
  y <- as.numeric(x[, 1] - x[, 2] + rnorm(n))
  y <- y * 1.5 / sd(y)                       # internal unit 1
  off <- rnorm(n) / 10
  g <- rep(1:10, each = 3)
  dg <- ceiling((1:(p - 1)) / 2)
  D <- fusion_matrix_1d(p)
  Dn <- fusion_matrix_1d(n)
  latent <- lapply(seq(1, 26, 5), function(i) i:min(i + 7, 30))
  cases <- list(
    list(x = x, penalty = "lasso", weights = runif(n, .5, 1.5), offset = off),
    list(x = x, penalty = "mcp"), list(x = x, penalty = "twin.b", tau = .2),
    list(x = x, penalty = "sgl", groups = g, alpha = .4), list(x = x, penalty = "group", groups = latent),
    list(x = x, penalty = "groupmcp", groups = g), list(x = x, penalty = "grouptwin.b", groups = g, tau = .2),
    list(x = x, penalty = "genlasso", D = D, gamma = .3), list(x = x, penalty = "genmcp", D = D),
    list(x = x, penalty = "groupfused", D = D, d.groups = dg),
    list(x = NULL, penalty = "genmcp", D = Dn), list(x = NULL, penalty = "gentwin.b", D = Dn, tau = 1))
  unit <- 2^-20
  by <- function(leaf, twin, k) switch(leaf, beta = , a0 = , dual = , z = , offset = unit,
    tau = if (twin) unit else 1, lambda = if (twin) unit^2 else unit, gamma = if (k > 1) unit else 1,
    deviance = , nulldev = , objective = , loss = , penalty_value = , penalty = , joint_objective = ,
    conditional_objective = unit^2, 1)
  for (cs in cases) {
    twin <- grepl("twin", cs$penalty)
    f <- function(k) {
      a <- cs
      if (twin) a$tau <- a$tau * k
      if (!is.null(a$offset)) a$offset <- a$offset * k
      do.call(sparsenal, exported_args(c(a, list(y = y * k, nlambda = 8, lambda_min_ratio = .05))))
    }
    a <- unit_flat(f(1))
    small <- f(unit)
    b <- unit_flat(small)
    expect_equal(small$fit_spec$response_unit, unit, info = cs$penalty)
    expect_true(all(small$certified), info = cs$penalty)
    b$`fit_spec$response_unit` <- NULL
    expect_identical(names(a), names(b), info = cs$penalty)
    for (k in names(a)) {
      leaf <- sub(".*\\$", "", k)
      expected <- a[[k]] * by(leaf, twin, length(a[[k]]))
      # Residuals and gaps are near rounding error (helper-blas.R).
      if (reference_blas()) expect_identical(expected, b[[k]], info = paste(cs$penalty, k)) else
        if (grepl("kkt|gap|residual", leaf)) expect_lt(max(0, abs(expected - b[[k]]), na.rm = TRUE), 1e-7) else
          expect_equal(expected, b[[k]], tolerance = 1e-9, info = paste(cs$penalty, k))
    }
  }
})

test_that("small units carry through prediction, cross-validation and supplied values", {
  set.seed(812)
  x <- matrix(rnorm(100 * 20), 100)
  y <- as.numeric(x[, 1] - x[, 2] + rnorm(100))
  y <- 3 + y * 1.5 / sd(y)
  k <- 2^-16
  fo <- rep(1:5, 20)
  a <- cv.sparsenal(x, y, penalty = "mcp", foldid = fo, nlambda = 12)
  b <- cv.sparsenal(x, y * k, penalty = "mcp", foldid = fo, nlambda = 12)
  expect_equal(b$lambda, a$lambda * k)
  expect_equal(b$cvm, a$cvm * k^2, tolerance = 1e-6)
  expect_equal(b$lambda.min, a$lambda.min * k)
  expect_equal(as.numeric(predict(b, x)), as.numeric(predict(a, x)) * k, tolerance = 1e-6)
  w <- as.matrix(coef(a$sparsenal.fit))[-1, ]
  e <- sparsenal(x, y, lambda = a$lambda[1:5], control = list(sieve = TRUE, warm_beta = w[, 1:5]))
  f <- sparsenal(x, y * k, lambda = a$lambda[1:5] * k, control = list(sieve = TRUE, warm_beta = w[, 1:5] * k))
  expect_identical(as.matrix(f$beta), as.matrix(e$beta) * k)
  expect_identical(f$call$y, quote(y * k))
  # An omitted tau keeps its default in the units of y.
  g <- sparsenal(x, y * k, penalty = "twin.b", nlambda = 5)
  expect_identical(g$tau, .15)
  expect_identical(g$lambda, sparsenal(x, y * k, penalty = "twin.b", tau = .15, nlambda = 5)$lambda)
})

test_that("ordinary, constant and invalid responses are left alone", {
  u <- sparsenal:::.response_unit
  expect_identical(u(rnorm(50), NULL, "lasso"), 1)
  expect_identical(u(rnorm(50) * 1e5, NULL, "lasso"), 1)
  expect_identical(u(rep(1e-8, 5), NULL, "lasso"), 1)
  expect_identical(u(c(1e-9, NA), NULL, "lasso"), 1)
  expect_identical(u(rnorm(50) * 1e-8, NULL, "ssl"), 1)
  expect_identical(u(letters, NULL, "lasso"), 1)
  # An argument is evaluated once.
  count <- 0
  set.seed(1)
  x <- matrix(rnorm(200), 50)
  sparsenal(x, { count <- count + 1; x[, 1] * 1e-6 + rnorm(50) * 1e-7 })
  expect_identical(count, 1)
})
