# Exact solver for third and fourth differences on a unit grid
# (inst/include/trend_order_exact.h). SSNAL_TREND_EXACT=0 gives the general
# solver, which is the reference on short series.

toe_general <- function(code) withr::with_envvar(c(SSNAL_TREND_EXACT = "0"), code)
toe_signal <- function(n, seed) {
  set.seed(seed); u <- seq_len(n) / n
  ifelse(u < 0.5, 8 * u^2, 2 + 12 * (u - 0.5) - 20 * (u - 0.5)^2) + rnorm(n, sd = 0.3)
}
toe_objective <- function(beta, y, D, lambda, w = rep(1, length(y)))
  colSums(w * (y - beta)^2) / 2 + lambda * colSums(abs(as.matrix(D %*% beta)))

test_that("third and fourth differences take the exact route and match the general route", {
  skip_if_not_installed("withr")
  for (k in 3:4) for (n in c(12, 60, 150)) {
    y <- toe_signal(n, 51200 + 10 * n + k); D <- trendfilter_matrix(n, k)
    f <- sparsenal(NULL, y, penalty = "genlasso", D = D, nlambda = 12)
    g <- toe_general(suppressWarnings(sparsenal(NULL, y, penalty = "genlasso", D = D, lambda = f$lambda)))
    expect_true(all(f$certified)); expect_true(all(grepl("trend-exact", f$solver_route)))
    expect_false(any(grepl("trend-exact", g$solver_route)))
    a <- toe_objective(as.matrix(f$beta), y, D, f$lambda); b <- toe_objective(as.matrix(g$beta), y, D, f$lambda)
    ok <- g$certified
    expect_true(any(ok))
    expect_lt(max((a - b) / b), 1e-7)                      # never higher
    expect_lt(max(abs(a - b)[ok] / b[ok]), 2e-6)
  }
})

test_that("a large lambda gives the least squares polynomial, and adding a polynomial shifts the fit", {
  n <- 200; y <- toe_signal(n, 51301); u <- seq_len(n) / n
  for (k in 3:4) {
    D <- trendfilter_matrix(n, k); P <- stats::poly(u, k - 1)
    f <- sparsenal(NULL, y, penalty = "genlasso", D = D, lambda = c(1e9, 50))
    expect_equal(as.matrix(f$beta)[, 1], as.numeric(stats::fitted(stats::lm(y ~ P))), tolerance = 1e-7)
    s <- 3 - 5 * u + 4 * u^2
    f2 <- sparsenal(NULL, y + s, penalty = "genlasso", D = D, lambda = c(1e9, 50))
    expect_equal(as.matrix(f2$beta), as.matrix(f$beta) + s, tolerance = 1e-6)
    f3 <- sparsenal(NULL, 100 * y, penalty = "genlasso", D = D, lambda = 100 * c(1e9, 50))
    expect_equal(as.matrix(f3$beta), 100 * as.matrix(f$beta), tolerance = 1e-6)
  }
})

test_that("observation weights, scaled rows and several series are solved exactly", {
  skip_if_not_installed("withr")
  n <- 70; y <- toe_signal(n, 51401); set.seed(51402); w <- runif(n, 0.2, 3); w <- w * n / sum(w)
  for (k in 3:4) {
    D <- trendfilter_matrix(n, k); set.seed(51410 + k)
    s <- runif(nrow(D), 0.5, 2) * sample(c(-1, 1), nrow(D), TRUE)
    Ds <- (Matrix::Diagonal(x = s) %*% D)[sample(nrow(D)), ]
    f <- sparsenal(NULL, y, penalty = "genlasso", D = Ds, weights = w, nlambda = 8)
    g <- toe_general(suppressWarnings(sparsenal(NULL, y, penalty = "genlasso", D = Ds, weights = w, lambda = f$lambda)))
    expect_true(all(f$certified)); expect_true(all(grepl("trend-exact", f$solver_route)))
    a <- toe_objective(as.matrix(f$beta), y, Ds, f$lambda, w); b <- toe_objective(as.matrix(g$beta), y, Ds, f$lambda, w)
    expect_lt(max((a - b) / b), 1e-7); expect_lt(max(abs(a - b)[g$certified] / b[g$certified]), 2e-6)
    # two series in one D equal the separate fits
    y2 <- toe_signal(50, 51403); lam <- c(30, 3, 0.3)
    both <- sparsenal(NULL, c(y, y2), penalty = "genlasso", D = Matrix::bdiag(D, trendfilter_matrix(50, k)), lambda = lam)
    one <- sparsenal(NULL, y, penalty = "genlasso", D = D, lambda = lam); two <- sparsenal(NULL, y2, penalty = "genlasso", D = trendfilter_matrix(50, k), lambda = lam)
    expect_true(all(both$certified))
    expect_equal(as.matrix(both$beta), rbind(as.matrix(one$beta), as.matrix(two$beta)), tolerance = 1e-6, ignore_attr = TRUE)
  }
})

test_that("tied and polynomial data are certified", {
  n <- 90; u <- seq_len(n); set.seed(51501)
  data <- list(ties = sample(0:2, n, TRUE), steps = rep(c(0, 1, 0), each = 30), quadratic = (u - 40)^2 / 100)
  for (k in 3:4) for (nm in names(data)) {
    # the quadratic is fitted without error, where a relative gap is not defined
    f <- suppressWarnings(sparsenal(NULL, as.numeric(data[[nm]]), penalty = "genlasso", D = trendfilter_matrix(n, k), lambda = c(1000, 50, 2, 0.1)))
    expect_true(all(f$kkt <= 1e-6), info = paste(nm, k))
    if (nm == "quadratic") expect_equal(as.matrix(f$beta), matrix(data[[nm]], n, 4), tolerance = 1e-7, ignore_attr = TRUE)
  }
})

test_that("Poisson, logistic and MCP trends use the exact solver for their steps", {
  skip_if_not_installed("withr")
  n <- 80; u <- seq_len(n) / n; D <- trendfilter_matrix(n, 3); set.seed(51601)
  data <- list(poisson = rpois(n, exp(1 + 2 * sin(4 * u))), binomial = rbinom(n, 1, plogis(3 * sin(6 * u))))
  for (fam in names(data)) {
    f <- sparsenal(NULL, data[[fam]], family = fam, penalty = "genlasso", D = D, nlambda = 8)
    g <- toe_general(suppressWarnings(sparsenal(NULL, data[[fam]], family = fam, penalty = "genlasso", D = D, lambda = f$lambda)))
    expect_true(all(f$certified)); expect_true(any(grepl("trend-exact", f$solver_route)))
    expect_lt(max((f$objective - g$objective) / abs(g$objective)), 1e-6)
  }
  y <- toe_signal(n, 51602); f <- sparsenal(NULL, y, penalty = "genmcp", D = D, nlambda = 8)
  expect_true(all(f$certified)); expect_true(any(grepl("trend-exact", f$solver_route)))
})

test_that("rows of other patterns are left to the general route", {
  n <- 40; y <- toe_signal(n, 51701); D <- trendfilter_matrix(n, 3); D2 <- D; D2[5, 5] <- D2[5, 5] * 1.01
  for (M in list(D2, trendfilter_matrix(n, 5), Matrix::rbind2(D, D[7, , drop = FALSE])))
    expect_false(any(grepl("trend-exact", suppressWarnings(sparsenal(NULL, y, penalty = "genlasso", D = M, lambda = c(5, 1)))$solver_route)))
})

test_that("Poisson fits without predictors reach the solution at a single lambda value", {
  n <- 400; u <- seq_len(n) / n; set.seed(51801); y <- rpois(n, exp(1 + 2 * sin(4 * u)))
  id <- matrix(seq_len(n), 20); edges <- rbind(cbind(c(id[-20, ]), c(id[-1, ])), cbind(c(id[, -20]), c(id[, -1])))
  operators <- list(line = trendfilter_matrix(n, 1), linear = trendfilter_matrix(n, 2), quadratic = trendfilter_matrix(n, 3), image = graph_diff_matrix(edges, n))
  for (nm in names(operators)) {
    path <- sparsenal(NULL, y, family = "poisson", penalty = "genlasso", D = operators[[nm]], nlambda = 10)
    for (j in c(3, 5, 7)[c(3, 5, 7) <= length(path$lambda)]) {
      f <- sparsenal(NULL, y, family = "poisson", penalty = "genlasso", D = operators[[nm]], lambda = path$lambda[j])
      expect_true(f$certified, info = paste(nm, j))
      expect_equal(f$objective, path$objective[j], tolerance = 1e-6, info = paste(nm, j))
    }
  }
})

uneven_positions <- list(
  jitter = function(n) cumsum(runif(n, 0.5, 1.5)),
  exponential = function(n) cumsum(rexp(n)),
  pairs = function(n) cumsum(rep(c(0.01, 1), length.out = n)),
  heavy = function(n) cumsum(exp(2 * rnorm(n))))

test_that("trends at unequal spacing agree with the general solver", {
  for (k in 3:4) for (nm in names(uneven_positions)) {
    set.seed(51900 + 10 * k + match(nm, names(uneven_positions)))
    n <- 40; x <- uneven_positions[[nm]](n); u <- (x - x[1]) / (x[n] - x[1]); y <- 3 * sin(6 * u) + rnorm(n, sd = 0.4)
    w <- if (k == 3) NULL else runif(n, 0.5, 2)
    D <- trendfilter_matrix_irregular(x, k)
    f <- suppressWarnings(sparsenal(NULL, y, penalty = "genlasso", D = D, weights = w, nlambda = 8))
    expect_true(all(f$certified), info = paste(k, nm))
    expect_true(all(grepl("trend-exact", f$solver_route)), info = paste(k, nm))
    old <- Sys.getenv("SSNAL_TREND_EXACT", NA); Sys.setenv(SSNAL_TREND_EXACT = "0")
    r <- suppressWarnings(sparsenal(NULL, y, penalty = "genlasso", D = D, weights = w, lambda = f$lambda))
    if (is.na(old)) Sys.unsetenv("SSNAL_TREND_EXACT") else Sys.setenv(SSNAL_TREND_EXACT = old)
    m <- seq_len(min(length(r$objective), length(f$objective)))
    expect_true(all(f$objective[m] <= r$objective[m] * (1 + 1e-6)), info = paste(k, nm))
  }
})

test_that("the largest lambda at unequal spacing is the one without knots", {
  for (k in 3:4) {
    set.seed(52000 + k); n <- 200; x <- uneven_positions$heavy(n); u <- 2 * (x - x[1]) / (x[n] - x[1]) - 1
    y <- 3 * sin(3 * u) + rnorm(n, sd = 0.4); D <- trendfilter_matrix_irregular(x, k)
    f <- suppressWarnings(sparsenal(NULL, y, penalty = "genlasso", D = D, nlambda = 5))
    P <- qr.Q(qr(outer(u, seq_len(k) - 1, `^`))); fit <- as.numeric(P %*% crossprod(P, y))
    expect_true(all(f$certified))
    expect_equal(as.numeric(f$beta[, 1]), fit, tolerance = 1e-6)
    lower <- suppressWarnings(sparsenal(NULL, y, penalty = "genlasso", D = D, lambda = f$lambda[1] * 0.95))
    expect_gt(max(abs(as.numeric(lower$beta) - fit)), 1e-6)
  }
})

test_that("long trends with very unequal spacing are certified", {
  for (k in 3:4) {
    set.seed(52100 + k); n <- 2000; x <- uneven_positions$heavy(n); u <- (x - x[1]) / (x[n] - x[1]); y <- 8 * sin(5 * u) + rnorm(n)
    f <- suppressWarnings(sparsenal(NULL, y, penalty = "genlasso", D = trendfilter_matrix_irregular(x, k), nlambda = 12))
    expect_true(all(f$certified)); expect_true(all(grepl("trend-exact", f$solver_route)))
  }
})

test_that("unequal spacing allows rows of any scale and sign, missing rows and logistic models", {
  set.seed(52201); n <- 60; x <- uneven_positions$exponential(n); u <- (x - x[1]) / (x[n] - x[1]); y <- 3 * sin(6 * u) + rnorm(n, sd = 0.4)
  D <- trendfilter_matrix_irregular(x, 3); scale <- exp(rnorm(nrow(D))) * rep(c(1, -1), length.out = nrow(D))
  two <- Matrix::Diagonal(x = scale) %*% D; two <- two[-(28:30), ]
  f <- suppressWarnings(sparsenal(NULL, y, penalty = "genlasso", D = two, nlambda = 8))
  expect_true(all(f$certified))
  z <- rbinom(n, 1, plogis(2 * sin(6 * u)))
  g <- suppressWarnings(sparsenal(NULL, z, family = "binomial", penalty = "genlasso", D = D, nlambda = 6))
  expect_true(all(g$certified))
})
