.with_env <- function(vars, code) {
  old <- Sys.getenv(names(vars), unset = NA, names = TRUE)
  do.call(Sys.setenv, as.list(vars))
  on.exit(for (k in names(old)) if (is.na(old[[k]])) Sys.unsetenv(k) else do.call(Sys.setenv, as.list(old[k])))
  force(code)
}

.random_graph <- function(p, m, weighted = FALSE) {
  ed <- unique(t(apply(matrix(sample.int(p, 2 * m, TRUE), ncol = 2), 1, sort)))
  ed <- ed[ed[, 1] != ed[, 2], , drop = FALSE]
  graph_diff_matrix(ed, p, weights = if (weighted) runif(nrow(ed), 0.3, 2) else NULL)
}

test_that("max-flow path head equals the brute-force max over vertex sets", {
  set.seed(20261017)
  for (rep in 1:40) {
    p <- sample(4:9, 1)
    D <- .random_graph(p, sample(p:(3 * p), 1), weighted = rep %% 2 == 0)
    Ds <- sparsenal:::.as_dgC_matrix(D)
    gi <- sparsenal:::.graph_incidence(Ds)
    g <- as.numeric(Matrix::t(Ds) %*% rnorm(nrow(Ds)))   # in the row space of D
    best <- 0
    for (k in 1:(2^p - 2)) {
      S <- as.logical(intToBits(k))[1:p]
      cut <- sum(gi$w[S[gi$from + 1] != S[gi$to + 1]])
      if (cut > 0) best <- max(best, sum(g[S]) / cut)
    }
    expect_equal(sparsenal:::graph_head_lambda_max_cpp(gi$from, gi$to, gi$w, g), best,
                 tolerance = 1e-12)
  }
})

test_that("rank-deficient graph heads use the exact head, not a singular LU", {
  # A cycle: DD' is singular, and its sparse LU used to return a finite but
  # wrong certificate (34 percent above the head on this example).
  p <- 30L
  D <- graph_diff_matrix(cbind(1:p, c(2:p, 1L)), p)
  set.seed(104)
  y <- c(rep(2, 10), rep(-1, 10), rep(0.5, 10)) + rnorm(p, sd = 0.3)
  g <- y - mean(y)
  arcs <- 0
  for (s in 1:p) for (len in 1:(p - 1))
    arcs <- max(arcs, abs(sum(g[((s - 1 + 0:(len - 1)) %% p) + 1])) / 2)
  expect_equal(sparsenal:::lambda_max_genlasso(NULL, y, D), arcs * (1 + 5e-3), tolerance = 1e-10)
})

test_that("graph Newton steps give the factorization's path (tall, denoising, CG)", {
  skip_if_not_installed("withr")
  # without the solvers that come before these steps by default
  withr::local_envvar(c(SSNAL_NO_GAUSSIAN_FACE = "1", SSNAL_GRAPH_EXACT = "0"))
  set.seed(20261018)
  p <- 60L; n <- 120L
  D <- .random_graph(p, 2 * p, weighted = TRUE)
  x <- matrix(rnorm(n * p), n, p)
  beta <- rep(c(1, -1, 0), each = p / 3)
  y <- drop(x %*% beta) + rnorm(n)
  yd <- beta + rnorm(p, sd = 0.3)
  fits <- list(
    tall = function() sparsenal(x, y, penalty = "genlasso", D = D, nlambda = 15),
    tall_sfl = function() sparsenal(x, y, penalty = "genlasso", D = D, gamma = 0.5, nlambda = 15),
    denoise = function() sparsenal(NULL, yd, penalty = "genlasso", D = D, nlambda = 15),
    denoise_sfl = function() sparsenal(NULL, yd, penalty = "genlasso", D = D, gamma = 0.5, nlambda = 15))
  for (nm in names(fits)) {
    off <- .with_env(c(SSNAL_GRAPH_NEWTON = "0"), fits[[nm]]())
    on <- fits[[nm]]()
    cg <- .with_env(c(SSNAL_GRAPH_PCG = "1"), fits[[nm]]())
    expect_true(all(on$certified), info = nm)
    expect_true(all(cg$certified), info = nm)
    k <- min(length(on$lambda), length(off$lambda), length(cg$lambda))
    expect_equal(on$lambda[seq_len(k)], off$lambda[seq_len(k)], info = nm)
    # All three are certified at tol = 1e-6, so objectives may differ at
    # that scale (on the tall sparse fused path the graph step is the more
    # accurate one: 4e-12 from Clarabel at the first lambda, against 5.6e-7
    # for the factorization).
    rel <- function(a, b) (a[seq_len(k)] - b[seq_len(k)]) / (1 + abs(b[seq_len(k)]))
    expect_lt(max(abs(rel(on$objective, off$objective))), 1e-6, label = paste(nm, "graph step vs factorization"))
    expect_lt(max(abs(rel(cg$objective, on$objective))), 1e-6, label = paste(nm, "CG vs graph step"))
    expect_gt(sum(on$diagnostics$genlasso_graph_newton_accepted), 0, label = nm)
    expect_gt(sum(cg$diagnostics$genlasso_graph_pcg_accepted), 0, label = nm)
  }
})

test_that("genMCP pattern jumps certify and do not raise the objective", {
  set.seed(20261019)
  p <- 40L; n <- 80L
  D <- .random_graph(p, 2 * p)
  x <- matrix(rnorm(n * p), n, p)
  y <- drop(x %*% rep(c(2, -1), each = p / 2)) + rnorm(n)
  on <- sparsenal(x, y, penalty = "genmcp", D = D, gamma = 3, nlambda = 12)
  off <- .with_env(c(SSNAL_GENMCP_JUMP = "0"),
                   sparsenal(x, y, penalty = "genmcp", D = D, gamma = 3, nlambda = 12))
  expect_true(all(on$certified))
  d <- on$diagnostics
  expect_true(all(d$genmcp_jump_accepted <= d$genmcp_jump_attempted))
  # Nonconvex: different stage sequences may stop at different stationary
  # points, so compare by objective, allowing tolerance-level differences.
  k <- min(length(on$lambda), length(off$lambda))
  expect_true(all(on$objective[seq_len(k)] <= off$objective[seq_len(k)] * (1 + 1e-6) + 1e-8))
})

test_that("wide graph fits take the z-form and match the y-form", {
  skip_if_not_installed("withr")
  withr::local_envvar(c(SSNAL_NO_GAUSSIAN_FACE = "1"))
  set.seed(20261020)
  p <- 80L; n <- 30L
  D <- .random_graph(p, 2 * p, weighted = TRUE)
  x <- matrix(rnorm(n * p), n, p)
  y <- drop(x %*% rep(c(1, -1, 0, 0.5), each = p / 4)) + rnorm(n)
  for (gamma in c(0, 0.5)) {
    z <- sparsenal(x, y, penalty = "genlasso", D = D, gamma = gamma, nlambda = 15)
    yf <- .with_env(c(SSNAL_WIDE_ZFORM = "0"),
                    sparsenal(x, y, penalty = "genlasso", D = D, gamma = gamma, nlambda = 15))
    expect_true(all(z$certified), info = paste("gamma", gamma))
    expect_true(any(grepl("genlasso-z", z$diagnostics$solver_route)), info = paste("gamma", gamma))
    k <- min(length(z$lambda), length(yf$lambda))
    rel <- abs(z$objective[seq_len(k)] - yf$objective[seq_len(k)]) / (1 + abs(yf$objective[seq_len(k)]))
    expect_lt(max(rel), 1e-6, label = paste("gamma", gamma, "z-form vs y-form"))
  }
})

test_that("genMCP denoising (x = NULL) matches the explicit identity design", {
  set.seed(20261021)
  p <- 60L
  D <- .random_graph(p, 2 * p)
  y <- rep(c(2, -1, 0.5), each = p / 3) + rnorm(p, sd = 0.4)
  f <- sparsenal(NULL, y, penalty = "genmcp", D = D, gamma = 3, nlambda = 12)
  g <- sparsenal(diag(p), y, penalty = "genmcp", D = D, gamma = 3, lambda = f$lambda)
  expect_true(all(f$certified))
  expect_lt(max(abs(f$objective - g$objective) / (1 + abs(g$objective))), 1e-7)
  expect_error(sparsenal(NULL, rbinom(p, 1, 0.5), family = "binomial",
                         penalty = "genmcp", D = D, gamma = 3, nlambda = 5),
               "x = NULL")
})

test_that("max-flow duals are feasible when a box dual exists and report the cut otherwise", {
  set.seed(20261022)
  p <- 30L
  D <- .random_graph(p, 2 * p, weighted = TRUE)
  gi <- sparsenal:::.graph_incidence(sparsenal:::.as_dgC_matrix(D))
  z0 <- runif(nrow(D), -1, 1)
  h <- as.numeric(Matrix::t(D) %*% z0)                  # feasible at lam = 1
  # The probe takes the row coefficient c of c (e_a - e_b), recovered per row.
  Dt <- as.data.frame(Matrix::summary(sparsenal:::.as_dgC_matrix(D))); Dt <- Dt[order(Dt$i, Dt$j), ]
  cc <- Dt$x[c(TRUE, FALSE)]
  ok <- sparsenal:::graph_flow_duals_cpp(gi$from, gi$to, cc, h, 1)
  expect_true(ok$feasible)
  expect_lte(max(abs(ok$z)), 1 + 1e-12)
  expect_lt(max(abs(as.numeric(Matrix::t(D) %*% ok$z) - h)), 1e-9 * (1 + max(abs(h))))
  bad <- sparsenal:::graph_flow_duals_cpp(gi$from, gi$to, cc, 10 * h, 1)
  expect_false(bad$feasible)
  expect_true(any(bad$source_side) && !all(bad$source_side))
})

test_that("genMCP paths stop at separation with a warning and keep explicit grids", {
  set.seed(2)
  n <- 100L; p <- 20L
  D <- fusion_matrix_1d(p)
  x <- matrix(rnorm(n * p), n, p)
  y <- as.numeric(x %*% rep(c(2, -2), each = p / 2) + rnorm(n, sd = 0.1) > 0)   # nearly separable
  # The separated last point is uncertified, so the usual stationarity
  # warning accompanies the separation warning.
  msgs <- character(0)
  f <- withCallingHandlers(
    sparsenal(x, y, family = "binomial", penalty = "genmcp", D = D, gamma = 3, nlambda = 30),
    warning = function(w) { msgs <<- c(msgs, conditionMessage(w)); invokeRestart("muffleWarning") })
  expect_true(any(grepl("path stopped at lambda", msgs)))
  expect_lt(length(f$lambda), 30L)
  nulldev <- -2 * sum(dbinom(y, 1, mean(y), log = TRUE))
  expect_gt(1 - f$deviance[length(f$lambda)] / nulldev, 0.999)
  # An explicit lambda grid is never truncated (matched-grid callers such as CV).
  g <- suppressWarnings(sparsenal(x, y, family = "binomial", penalty = "genmcp", D = D,
                                  gamma = 3, lambda = f$lambda[1:3]))
  expect_length(g$lambda, 3L)
})
