# The C++ local gap of the MCP penalties (inst/include/ncg_local_gap.h) against
# the R evaluation of .ncg_certify (SPARSENAL_NO_CPP_LOCAL_GAP=1), which is
# the reference: the same local_gap up to rounding, the same certified flags.

.ncg_fit_both <- function(...) {
  old <- Sys.getenv("SPARSENAL_NO_CPP_LOCAL_GAP", NA)
  on.exit(if (is.na(old)) Sys.unsetenv("SPARSENAL_NO_CPP_LOCAL_GAP") else
    Sys.setenv(SPARSENAL_NO_CPP_LOCAL_GAP = old))
  Sys.setenv(SPARSENAL_NO_CPP_LOCAL_GAP = "1")
  fr <- suppressWarnings(sparsenal(...))
  Sys.unsetenv("SPARSENAL_NO_CPP_LOCAL_GAP")
  # count the points the C++ evaluation decided, so that a context that fails
  # to build (both fits then use R) cannot pass the comparison trivially
  orig <- sparsenal:::.ncg_certify
  ev <- new.env(); ev$cpp <- 0L
  testthat::local_mocked_bindings(.ncg_certify = function(...) {
    r <- orig(...); ev$cpp <- ev$cpp + as.integer(r$gap_evals[["cpp"]]); r }, .package = "sparsenal")
  fc <- suppressWarnings(sparsenal(...))
  list(r = fr, c = fc, cpp = ev$cpp)
}
.ncg_expect_same <- function(f, tol = 1e-6) {
  expect_gt(f$cpp, 0)
  expect_equal(length(f$c$lambda), length(f$r$lambda))
  expect_identical(f$c$certified, f$r$certified)
  g1 <- f$r$local_gap; g2 <- f$c$local_gap
  expect_identical(is.finite(g1), is.finite(g2))
  ok <- is.finite(g1)
  # rounding: the bounds are sums of terms of the size of tol times F, so
  # agreement to 1e-3 tol absolutely (or 1e-6 relatively) is far above it
  expect_true(all(abs(g1[ok] - g2[ok]) <= pmax(1e-3 * tol, 1e-6 * abs(g1[ok]))))
  expect_equal(f$c$beta, f$r$beta, tolerance = 1e-10)
}
.ncg_chain <- function(p) Matrix::sparseMatrix(i = rep(seq_len(p - 1), 2),
  j = c(seq_len(p - 1), seq_len(p - 1) + 1), x = rep(c(-1, 1), each = p - 1), dims = c(p - 1, p))
.ncg_grid <- function(k) { ch <- .ncg_chain(k); I <- Matrix::Diagonal(k)
  methods::as(rbind(kronecker(I, ch), kronecker(ch, I)), "CsparseMatrix") }
.ncg_signal <- function(p) { b <- numeric(p); b[seq(p %/% 4, p %/% 2)] <- 1; b[seq(3 * p %/% 4, p)] <- -0.7; b }

test_that("C++ local gap matches the R evaluation: Gaussian generalized MCP, tall and wide", {
  set.seed(5101)
  p <- 36; D <- .ncg_grid(6)
  for (n in c(90, 24)) {
    x <- matrix(rnorm(n * p), n, p); y <- as.numeric(x %*% .ncg_signal(p) + rnorm(n))
    .ncg_expect_same(.ncg_fit_both(x, y, penalty = "genmcp", D = D, gamma = 3, nlambda = 15))
  }
})

test_that("C++ local gap matches the R evaluation: binomial and Poisson generalized MCP", {
  set.seed(5102)
  n <- 200; p <- 30; D <- .ncg_chain(p)
  x <- matrix(rnorm(n * p), n, p) / 2
  eta <- as.numeric(x %*% .ncg_signal(p))
  yb <- rbinom(n, 1, plogis(eta)); yp <- rpois(n, exp(0.2 + 0.5 * eta))
  .ncg_expect_same(.ncg_fit_both(x, yb, family = "binomial", penalty = "genmcp", D = D, gamma = 3, nlambda = 12))
  .ncg_expect_same(.ncg_fit_both(x, yp, family = "poisson", penalty = "genmcp", D = D, gamma = 3, nlambda = 12))
})

test_that("C++ local gap matches the R evaluation: group fused MCP and denoising", {
  set.seed(5103)
  p <- 24; D <- .ncg_chain(p)
  n <- 80; x <- matrix(rnorm(n * p), n, p); y <- as.numeric(x %*% .ncg_signal(p) + rnorm(n))
  # The Newton solver returns its own gap, so this check uses the other solver.
  withr::with_envvar(c(SSNAL_GFMCP_NEWTON = "0"),
    .ncg_expect_same(.ncg_fit_both(x, y, penalty = "groupfusedmcp", D = D, d.groups = seq_len(nrow(D)),
                                   gamma = 3, nlambda = 12)))
  yd <- .ncg_signal(60) + rnorm(60, sd = 0.3)
  .ncg_expect_same(.ncg_fit_both(NULL, yd, penalty = "genmcp", D = .ncg_chain(60), gamma = 3, nlambda = 12))
  .ncg_expect_same(.ncg_fit_both(NULL, yd, penalty = "groupfusedmcp", D = .ncg_chain(60),
                                 d.groups = seq_len(59), gamma = 3, nlambda = 12))
})

test_that("C++ local gap evaluates the points and reports what it handed to R", {
  set.seed(5104)
  n <- 120; p <- 25; D <- .ncg_grid(5)
  x <- matrix(rnorm(n * p), n, p); y <- as.numeric(x %*% .ncg_signal(p) + rnorm(n))
  fit <- suppressWarnings(sparsenal(x, y, penalty = "genmcp", D = D, gamma = 3, nlambda = 8))
  par <- sparsenal:::.ncg_par("mcp", fit$D, seq_len(nrow(D)), rep(1, nrow(D)), gamma = 3,
                              c = sum(x^2) / p)
  cert <- sparsenal:::.ncg_certify("gauss", par, x, y, fit$lambda, fit$beta, fit$kkt,
                                   matrix(0, nrow(D), length(fit$lambda)), 1e-6)
  expect_true(cert$gap_evals[["cpp"]] + cert$gap_evals[["r"]] >= length(fit$lambda))
  expect_length(cert$local_gap, length(fit$lambda))
  expect_gt(cert$gap_evals[["cpp"]], 0)
})

test_that("C++ local gap matches the R evaluation: multi-row groups, weights, offset and d.weights", {
  set.seed(5105)
  D <- .ncg_grid(6); p <- 36; dg <- rep(seq_len(nrow(D) / 3), each = 3)
  n <- 120; x <- matrix(rnorm(n * p), n, p); y <- as.numeric(x %*% .ncg_signal(p) + rnorm(n))
  withr::with_envvar(c(SSNAL_GFMCP_NEWTON = "0"),
    .ncg_expect_same(.ncg_fit_both(x, y, penalty = "groupfusedmcp", D = D, d.groups = dg, gamma = 3, nlambda = 12)))
  yd <- .ncg_signal(p) + rnorm(p, sd = 0.3)
  .ncg_expect_same(.ncg_fit_both(NULL, yd, penalty = "groupfusedmcp", D = D, d.groups = dg, gamma = 3, nlambda = 12))
  n <- 250; p <- 30; D <- .ncg_chain(p)
  x <- matrix(rnorm(n * p), n, p) / 2; eta <- as.numeric(x %*% .ncg_signal(p))
  yb <- rbinom(n, 1, plogis(eta)); w <- runif(n, 0.5, 2); o <- rnorm(n, sd = 0.2)
  .ncg_expect_same(.ncg_fit_both(x, yb, family = "binomial", penalty = "genmcp", D = D, gamma = 3, nlambda = 12,
                                 weights = w, offset = o, d.weights = runif(p - 1, 0.5, 1.5)))
})

# A dual that lowers the local gap at an unchanged beta replaces the
# current one only together with its own stationarity residual.
.ncg_a3_setup <- function() {
  set.seed(5106)
  p <- 60; D <- .ncg_chain(p); y <- .ncg_signal(p) + rnorm(p, sd = 0.3)
  fit <- suppressWarnings(sparsenal(NULL, y, penalty = "genmcp", D = D, gamma = 3, nlambda = 12))
  par <- sparsenal:::.ncg_par("mcp", fit$D, seq_len(nrow(D)), rep(1, nrow(D)), gamma = 3, c = 1)
  list(fit = fit, par = par, y = y, m = nrow(D))
}
.ncg_resid <- function(par, b, y, xi, lam) sparsenal:::.ncg_kkt_mcp_single(par, b, b - y, xi, lam)

test_that("A3: swapped or refined points report the residual at their returned dual", {
  s <- .ncg_a3_setup(); f <- s$fit; tol <- 1e-6
  # a deliberately poor engine dual (zero) makes the refinement look for duals
  cert <- sparsenal:::.ncg_certify("denoise", s$par, NULL, s$y, f$lambda, f$beta, f$kkt,
                                   matrix(0, s$m, length(f$lambda)), tol)
  sw <- cert$dual_swaps
  expect_false(is.null(sw))
  expect_gt(sum(sw[, "taken"]), 0)
  js <- sort(unique(c(sw[sw[, "taken"] == 1, "j"], which(cert$refined))))
  for (j in js) {
    r <- .ncg_resid(s$par, cert$beta[, j], s$y, cert$xi[, j], f$lambda[j])
    expect_equal(cert$kkt[j], r, tolerance = 1e-12)
    if (cert$kkt[j] <= tol && cert$local_gap[j] <= tol) expect_lte(r, tol)
  }
  # every taken swap passed the residual at its own dual
  expect_true(all(sw[sw[, "taken"] == 1, "kkt_new"] <= tol))
})

test_that("A3: a swap whose residual fails leaves kkt and local_gap as they were", {
  s <- .ncg_a3_setup(); f <- s$fit; tol <- 1e-6
  # a perturbed beta claimed stationary (kkt 0): the candidates' duals lower the
  # gap there, but the residual at them fails, and the candidates fuse rows the
  # perturbed point does not, so beta is never replaced
  set.seed(5107)
  bp <- as.matrix(f$beta) + matrix(rnorm(length(f$beta), sd = 1e-2), nrow(f$beta))
  nl <- length(f$lambda); z0 <- matrix(0, s$m, nl)
  full <- sparsenal:::.ncg_certify("denoise", s$par, NULL, s$y, f$lambda, bp, rep(0, nl), z0, tol)
  none <- sparsenal:::.ncg_certify("denoise", s$par, NULL, s$y, f$lambda, bp, rep(0, nl), z0, tol, max_rounds = 0L)
  sw <- full$dual_swaps
  expect_false(is.null(sw))
  rej <- unique(sw[sw[, "taken"] == 0, "j"])
  expect_gt(length(rej), 0)
  expect_true(all(sw[sw[, "taken"] == 0, "kkt_new"] > tol))
  untouched <- setdiff(rej, c(sw[sw[, "taken"] == 1, "j"], which(full$refined)))
  expect_gt(length(untouched), 0)
  expect_identical(full$kkt[untouched], rep(0, length(untouched)))
  expect_identical(full$local_gap[untouched], none$local_gap[untouched])
  expect_identical(full$beta[, untouched], bp[, untouched])
})

test_that("C++ local gap matches the R evaluation: wide binomial genMCP (Gram from A N)", {
  set.seed(5108)
  n <- 60; p <- 100; D <- .ncg_chain(p)
  x <- matrix(rnorm(n * p), n, p) / 2
  yb <- rbinom(n, 1, plogis(as.numeric(x %*% .ncg_signal(p))))
  .ncg_expect_same(.ncg_fit_both(x, yb, family = "binomial", penalty = "genmcp", D = D, gamma = 3, nlambda = 12))
})
