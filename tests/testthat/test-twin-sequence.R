# TWIN on first and second differences of a sequence (inst/include/twin_sequence.h).

rho_twin <- function(r, tau, v) if (v == "b") ifelse(r < 1.5 * tau, 1 - ((r - tau) / tau)^2, ifelse(r <= 2 * tau, ((r - 2 * tau) / tau)^2 + 0.5, 0.5)) else
  ifelse(r <= 4 / 3 * tau, 1 - ((r - tau) / tau)^2, 32 / 27 * tau / pmax(r, 1e-300))
slope_twin <- function(r, tau, v) if (v == "b") ifelse(r < 1.5 * tau, -2 * (r - tau) / tau^2, ifelse(r <= 2 * tau, 2 * (r - 2 * tau) / tau^2, 0)) else
  ifelse(r <= 4 / 3 * tau, -2 * (r - tau) / tau^2, -32 / 27 * tau / pmax(r, 1e-300)^2)
steps <- function(n, seed) { set.seed(seed); u <- seq_len(n) / n; 2 * (u > 0.3) - 1.5 * (u > 0.7) + rnorm(n, sd = 0.4) }
bends <- function(n, seed) { set.seed(seed); u <- seq_len(n) / n; 6 * abs(u - 0.4) - 5 * pmax(u - 0.7, 0) + rnorm(n, sd = 0.3) }
stages <- function(code) withr::with_envvar(c(SSNAL_TWIN_SEQUENCE = "0"), code)

# The objective and the conditions of a stationary point, from the definition.
# D has independent rows, so D'z = y - b determines z.
check_twin <- function(f, y, D, tau, v, w = rep(1, nrow(D))) {
  expect_true(all(f$certified))
  expect_true(all(grepl("twin-sequence", f$diagnostics$solver_route)))
  G <- as.matrix(D %*% Matrix::t(D))
  for (j in seq_along(f$lambda)) {
    b <- as.numeric(f$beta[, j]); u <- as.numeric(D %*% b); l <- f$lambda[j] * w
    z <- solve(G, as.numeric(D %*% (y - b)))
    expect_equal(f$objective[j], sum((y - b)^2) / 2 + sum(l * rho_twin(abs(u), tau, v)), tolerance = 1e-6)
    on <- abs(u) > 1e-7 * max(abs(u), tau)
    size <- max(2 * l / tau)
    expect_lt(max(abs(y - b - as.numeric(Matrix::crossprod(D, z)))), 1e-6 * (1 + max(abs(y))))
    if (any(on)) expect_lt(max(abs(z[on] - (l * slope_twin(abs(u), tau, v) * sign(u))[on])), 1e-4 * size)
    if (any(!on)) expect_lt(max((abs(z) - 2 * l / tau)[!on]), 1e-4 * size)
  }
}

test_that("TWIN fits on signals and trends are stationary points of the objective", {
  for (v in c("a", "b")) {
    y <- steps(150, 20270201L); D <- fusion_matrix_1d(150)
    check_twin(sparsenal(NULL, y, penalty = paste0("gentwin.", v), D = D, tau = 0.4, nlambda = 12), y, D, 0.4, v)
    y <- bends(120, 20270202L); D <- trendfilter_matrix(120, 2)
    check_twin(sparsenal(NULL, y, penalty = paste0("gentwin.", v), D = D, tau = 0.02, nlambda = 12), y, D, 0.02, v)
  }
})

test_that("weights, uneven spacing, several series and the order of the coefficients", {
  y <- bends(100, 20270203L); set.seed(20270204L)
  Di <- trendfilter_matrix_irregular(cumsum(rexp(100) + 0.2), 2); w <- runif(98, 0.5, 2)
  check_twin(sparsenal(NULL, y, penalty = "gentwin.b", D = Di, d.weights = w, tau = 0.02, nlambda = 10), y, Di, 0.02, "b", w)
  Ds <- methods::as(methods::as(Matrix::bdiag(fusion_matrix_1d(40), -2 * fusion_matrix_1d(60)), "generalMatrix"), "CsparseMatrix")
  y <- steps(100, 20270205L); o <- sample(100)
  f <- sparsenal(NULL, y, penalty = "gentwin.a", D = Ds, tau = 0.5, nlambda = 10)
  g <- sparsenal(NULL, y[o], penalty = "gentwin.a", D = Ds[, o], tau = 0.5, nlambda = 10)
  check_twin(f, y, Ds, 0.5, "a"); check_twin(g, y[o], Ds[, o], 0.5, "a")
})

test_that("the objective is not larger on average than that of the stages", {
  change <- vapply(1:6, function(k) {
    y <- bends(150, 20270210L + k); D <- trendfilter_matrix(150, 2)
    a <- sparsenal(NULL, y, penalty = "gentwin.b", D = D, tau = 0.02, nlambda = 12)
    b <- stages(sparsenal(NULL, y, penalty = "gentwin.b", D = D, tau = 0.02, nlambda = 12))
    expect_false(any(grepl("twin-sequence", b$diagnostics$solver_route)))
    expect_equal(a$lambda, b$lambda[seq_along(a$lambda)])
    mean(a$objective / b$objective[seq_along(a$lambda)] - 1)
  }, 0)
  expect_lt(mean(change), 1e-3)
})

test_that("long trends are certified, and other penalties keep their solvers", {
  y <- bends(10000, 20270220L); D <- trendfilter_matrix(10000, 2)
  f <- sparsenal(NULL, y, penalty = "gentwin.b", D = D, tau = 1e-4, nlambda = 10)
  expect_true(all(f$certified)); expect_true(all(f$npasses == 0))
  y <- steps(60, 20270221L)
  for (D in list(trendfilter_matrix(60, 3), graph_diff_matrix(cbind(1:60, c(2:60, 1L)), 60)))
    expect_false(any(grepl("twin-sequence", sparsenal(NULL, y, penalty = "gentwin.b", D = D, tau = 0.3, nlambda = 5)$diagnostics$solver_route)))
  h <- sparsenal(NULL, y, penalty = "groupfusedtwin.b", D = fusion_matrix_1d(60), d.groups = rep(1:30, length.out = 59), tau = 0.5, nlambda = 5)
  expect_false(any(grepl("twin-sequence", h$diagnostics$solver_route)))
})
