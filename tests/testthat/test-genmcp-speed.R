# Speed mechanisms of generalized MCP and group fused MCP denoising (November
# 2026) must return the same points as the reference computations
# they replace: the fixed elimination order of the graph Newton steps
# (SSNAL_GRAPH_FIXED_ORDER=0 restores a fresh AMD order per factorization),
# and the certificate-aware tightening of the group fused MCP stage tolerance
# with its tight finishing solve (SSNAL_GFMCP_TIGHTEN=objective and
# SSNAL_GFMCP_FINISH=0 restore the earlier rule). Nonconvex fits are compared
# by objective and certificate, not by coefficients. Tolerances are about ten
# times the measured differences (November 2026).

.with_env <- function(vars, code) {
  old <- vapply(names(vars), function(k) Sys.getenv(k, unset = NA), character(1))
  do.call(Sys.setenv, as.list(vars))
  on.exit(for (k in names(vars)) if (is.na(old[[k]])) Sys.unsetenv(k) else
    do.call(Sys.setenv, stats::setNames(list(old[[k]]), k)), add = TRUE)
  force(code)
}

.grid_case <- function(s, seed) {
  set.seed(seed)
  p <- s * s; id <- matrix(seq_len(p), s, s)
  e <- rbind(cbind(as.vector(id[-s, ]), as.vector(id[-1, ])), cbind(as.vector(id[, -s]), as.vector(id[, -1])))
  lab <- outer(seq_len(s), seq_len(s), function(i, j) 1 + (i > s / 2) + 2 * (j > s / 2))
  list(y = c(0, 2, -1, 1)[as.vector(lab)] + rnorm(p), D = graph_diff_matrix(e, p))
}

test_that("genMCP graph denoising: fixed elimination order gives the same points", {
  skip_if_not_installed("withr")
  withr::local_envvar(c(SSNAL_GRAPH_EXACT = "0"))   # without minimum cuts, which need no factorization
  g <- .grid_case(12, 20261102)
  # The fixed order is used: the path's solve scope reports its solves.
  msgs <- character(0)
  zz <- textConnection("msgs", "w", local = TRUE)
  sink(zz, type = "message")
  f_new <- .with_env(c(SSNAL_GRAPH_SOLVE_TRACE = "1"),
    suppressWarnings(sparsenal(NULL, g$y, penalty = "genmcp", D = g$D, nlambda = 25)))
  sink(type = "message"); close(zz)
  line <- grep("fixed-order solves", msgs, value = TRUE)
  expect_length(line, 1L)
  expect_gt(as.numeric(sub(".*: ([0-9]+) fixed-order.*", "\\1", line)), 0)
  f_ref <- .with_env(c(SSNAL_GRAPH_FIXED_ORDER = "0"),
    suppressWarnings(sparsenal(NULL, g$y, penalty = "genmcp", D = g$D, nlambda = 25)))
  expect_equal(f_new$lambda, f_ref$lambda)
  d_new <- sparsenal_diagnostics(f_new); d_ref <- sparsenal_diagnostics(f_ref)
  expect_true(all(d_new$certified >= d_ref$certified))
  # measured 6.5e-16
  expect_lt(max(abs(d_new$objective - d_ref$objective) / abs(d_ref$objective)), 1e-14)
  expect_equal(f_new$lla_stages, f_ref$lla_stages)
})

test_that("genMCP single-lambda fit does not repeat the warm attempt from zero", {
  g <- .grid_case(10, 20261103)
  lam <- 0.6
  f <- suppressWarnings(sparsenal(NULL, g$y, penalty = "genmcp", D = g$D, lambda = lam))
  dg <- sparsenal_diagnostics(f)
  expect_equal(dg$cold_restart_attempted[1], 0)
  expect_true(is.finite(dg$objective[1]))
  # The fit is the warm (= cold) attempt: the same point as the default path
  # machinery run from zero, certified when that one is.
  expect_true(dg$certified[1] || f$lla_stages[1] >= 1000L)
})

test_that("group fused MCP: the tightening rule and the finishing solve keep the points", {
  set.seed(20261104)
  p <- 120; K <- 2
  mu <- cbind(rep(c(0, 2, -1, 1), each = p / 4), rep(c(1, 1, -1, 0), each = p / 4))
  y <- as.vector(mu + matrix(rnorm(p * K), ncol = K))
  Dg <- sparsenal:::fusion_matrix_1d(p); me <- nrow(Dg)
  D <- kronecker(Matrix::Diagonal(K), Dg)[as.vector(t(matrix(seq_len(K * me), me, K))), ]
  grp <- rep(seq_len(me), each = K)
  f_new <- suppressWarnings(sparsenal(NULL, y, penalty = "groupfusedmcp", D = D, d.groups = grp, nlambda = 20))
  f_ref <- .with_env(c(SSNAL_GFMCP_TIGHTEN = "objective", SSNAL_GFMCP_FINISH = "0"),
    suppressWarnings(sparsenal(NULL, y, penalty = "groupfusedmcp", D = D, d.groups = grp, nlambda = 20)))
  expect_equal(f_new$lambda, f_ref$lambda)
  expect_true(all(f_new$kkt <= 1e-6))
  expect_true(all(f_ref$kkt <= 1e-6))
  o_new <- sparsenal_diagnostics(f_new)$objective; o_ref <- sparsenal_diagnostics(f_ref)$objective
  # measured: at most 3.8e-13 relative
  expect_lt(max(abs(o_new - o_ref) / abs(o_ref)), 4e-12)
  # The first point certifies in one stage solved at the loose inner
  # tolerance (residual 1.8e-10 before November 2026); the finishing solve
  # re-solves it tightly (measured 3.9e-14).
  expect_identical(f_new$npasses[1], 1L)
  expect_lt(f_new$kkt[1], 1e-12)
})

test_that("genMCP regression stages on component sums give the engine's path", {
  for (n in c(60L, 200L)) {            # fewer and more observations than coefficients
    g <- .grid_case(10, 20261221)
    p <- ncol(g$D)
    set.seed(20261222 + n)
    X <- matrix(rnorm(n * p), n)
    y <- as.numeric(X %*% g$y) / 5 + rnorm(n)
    dw <- runif(nrow(g$D), .5, 2)
    w <- runif(n, .5, 2)
    fit <- function() sparsenal(X, y, penalty = "genmcp", D = g$D, d.weights = dw, weights = w,
                                nlambda = 10, lambda.min.ratio = .1)
    a <- fit()
    ref <- .with_env(c(SSNAL_NO_GAUSSIAN_FACE = "1"), fit())
    expect_true(all(a$certified & ref$certified))
    expect_equal(a$lambda, ref$lambda)
    expect_lt(max((a$objective - ref$objective) / abs(ref$objective)), 1e-6)
    expect_true(any(grepl("genlasso-predictor", a$diagnostics$solver_route)))
    expect_false(any(grepl("genlasso-predictor", ref$diagnostics$solver_route)))
  }
})

test_that("sparse designs use component sums and give the dense fits", {
  g <- .grid_case(10, 20261223)
  p <- ncol(g$D)
  n <- 300L
  set.seed(20261224)
  X <- Matrix::rsparsematrix(n, p, .1)
  X[, 3] <- 1 * (X[, 3] != 0)
  eta <- as.numeric(X %*% g$y) / 2
  w <- runif(n, .5, 2)
  off <- runif(n, -.2, .2)
  y <- list(gaussian = eta + rnorm(n), binomial = rbinom(n, 1, plogis(eta)), poisson = rpois(n, exp(eta / 2)))
  for (penalty in c("genlasso", "genmcp")) for (family in names(y)) {
    fit <- function(x) sparsenal(x, y[[family]], family = family, penalty = penalty, D = g$D,
                                 weights = w, offset = if (family == "gaussian") NULL else off,
                                 nlambda = 8, lambda.min.ratio = .15)
    a <- fit(X)
    ref <- fit(as.matrix(X))
    label <- paste(penalty, family)
    expect_true(all(a$certified & ref$certified), info = label)
    expect_equal(a$lambda, ref$lambda, tolerance = 1e-10)
    expect_equal(a$objective, ref$objective, tolerance = 1e-6, info = label)
    if (penalty == "genmcp" || family != "gaussian")
      expect_true(any(grepl("genlasso-predictor", a$diagnostics$solver_route)), info = label)
  }
})

test_that("a sparse logistic path that separates stops with a warning", {
  g <- .grid_case(10, 9602)
  set.seed(9602)
  X <- Matrix::rsparsematrix(120, 100, .05)
  eta <- as.numeric(X %*% rep(rnorm(4), each = 25))
  y <- as.numeric(eta > 0)
  fit <- NULL
  expect_warning(fit <- sparsenal(X, y, family = "binomial", penalty = "genmcp", D = g$D,
                                  nlambda = 15, lambda.min.ratio = .01), "separated")
  expect_true(all(is.finite(fit$kkt)))
})
