test_that("dense GLM component fits check the full weighted problem", {
  skip_if_not_installed("withr")
  p <- 120L
  n <- 3L*p
  set.seed(722)
  x <- matrix(rnorm(n*p), n)
  for (j in 2:p) x[, j] <- .85*x[, j-1] + sqrt(1-.85^2)*x[, j]
  off <- runif(n, -.12, .12)
  w <- sample(0:4, n, TRUE)/2
  eta <- off + .4*as.numeric(scale(x %*% rep(c(-1, 0, 1), each = p/3)))
  responses <- list(binomial = rbinom(n, 1, plogis(eta)), poisson = rpois(n, exp(eta)))
  chain <- fusion_matrix_1d(p)
  extra <- graph_diff_matrix(cbind(1:(p-10L), 11:p), p)
  cycle <- rbind(chain, extra, chain[1:3, , drop = FALSE])
  for (D in list(chain, cycle)) for (fam in names(responses)) for (g in c(0, .2)) {
    fit <- function(disable) withr::with_envvar(
      c(SSNAL_NO_DENSE_FACE = disable, SSNAL_GRAPH_NEWTON = NA_character_),
      sparsenal(x, responses[[fam]], family = fam, penalty = "genlasso",
                D = D, gamma = g, weights = w, offset = off,
                lambda = sqrt(n)*c(5, 2, 1), tol = 1e-6, control = list(sieve = FALSE)))
    a <- fit(NA_character_)
    b <- fit("1")
    expect_true(all(a$certified & b$certified))
    expect_false(any(grepl("genlasso-predictor", b$diagnostics$solver_route)))
    if (g == 0) expect_true(any(grepl("genlasso-predictor", a$diagnostics$solver_route)))
    expect_equal(a$objective, b$objective, tolerance = 1e-7)
    expect_lt(max(abs(predict(a, x, newoffset = off, type = "link") -
                      predict(b, x, newoffset = off, type = "link"))), 1e-5)
  }
})

test_that("coupled changes agree with the full tangent solve", {
  withr::local_envvar(c(SSNAL_GFMCP_NEWTON = "0"))      # counts work in the LLA stages
  skip_if_not_installed("withr")
  withr::local_envvar(c(SSNAL_NO_GF_FACE = "1"))   # the earlier engines
  set.seed(2001)
  p <- 160L
  n <- 2L*p
  x <- matrix(rnorm(n*p), n)
  for (j in 2:p) x[, j] <- .85*x[, j-1] + sqrt(1-.85^2)*x[, j]
  y <- as.numeric(scale(x %*% rep(c(-1, 0, 1, 0), each = p/4))) + rnorm(n)
  d <- fusion_matrix_1d(p/2)
  D <- Matrix::bdiag(d, d)
  gid <- rep(seq_len(nrow(d)), 2L)
  for (pen in c("groupfused", "groupfusedmcp")) {
    fit <- function(disable) withr::with_envvar(
      c(SSNAL_NO_GF_COMPONENT = disable, SSNAL_GF_TANGENT_NEWTON = NA_character_),
      sparsenal(x, y, penalty = pen, D = D, d.groups = gid,
                lambda = sqrt(n)*c(5, 2, 1), tol = 1e-6))
    a <- fit(NA_character_)
    b <- fit("1")
    expect_true(all(a$certified & b$certified))
    expect_equal(a$objective, b$objective, tolerance = 1e-7)
    expect_lt(max(abs(a$beta - b$beta)), 1e-5)
    expect_gt(sum(a$diagnostics$groupfused_tangent_newton_accepted), 0)
    expect_lt(sum(a$diagnostics$genlasso_graph_newton_accepted),
              sum(b$diagnostics$genlasso_graph_newton_accepted))
  }
})

test_that("group fusion checks both gap and stationarity on a redundant grid", {
  p <- 240L
  n <- 2L*p
  set.seed(1841 + p)
  x <- matrix(rnorm(n*p), n)
  for (j in 2:p) x[, j] <- .85*x[, j-1] + sqrt(1-.85^2)*x[, j]
  # Reproduce a path where the first solve can pass only one of the checks.
  invisible(sample(0:4, n, TRUE))
  invisible(runif(n, -.15, .15))
  y <- as.numeric(scale(x %*% rep(c(-1, 0, 1, 0), each = p/4))) + rnorm(n)
  i <- which(seq_len(p-1) %% 15L != 0L)
  D <- graph_diff_matrix(rbind(cbind(i, i+1L), cbind(1:(p-15L), 16:p)), p)
  fit <- sparsenal(x, y, penalty = "groupfused", D = D,
                   d.groups = ceiling(seq_len(nrow(D))/2),
                   lambda = sqrt(n)*c(5, 2, 1), tol = 1e-6)
  expect_true(all(fit$certified))
  expect_lte(max(fit$kkt), 1e-6)
  expect_lte(max(fit$gap), 1e-6)
})
