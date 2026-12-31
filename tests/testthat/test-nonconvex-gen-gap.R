# Local-gap certificate of the nonconvex generalized penalties:
# genmcp, gentwin.*, groupfusedmcp, groupfusedtwin.*.
# Seeds 18131x: task 18, letter m (the 13th), design x.

ncg_spectra_design <- function(seed, n = 60, p = 40, eps = 1e-3) {
  set.seed(seed)
  tt <- seq(0, 1, length.out = p)
  basis <- sapply(1:5, function(k) exp(-((tt - k / 6) / 0.15)^2))
  x <- 3 + rnorm(n) + matrix(rnorm(n * 5), n, 5) %*% t(basis) + eps * matrix(rnorm(n * p), n, p)
  y <- 10 + 5 * rnorm(n) + drop(x %*% rnorm(p, sd = 0.1))
  list(x = x, y = y)
}
ncg_gnorm <- function(u, gid) sqrt(as.numeric(rowsum(u^2, gid, reorder = TRUE)[, 1]))
ncg_twin_rhop <- function(t, tau, v) if (v == "a")
  ifelse(t <= 4 * tau / 3, -2 * (t - tau) / tau^2, -(32 * tau / 27) / t^2) else
  ifelse(t < 1.5 * tau, -2 * (t - tau) / tau^2, ifelse(t <= 2 * tau, 2 * (t - 2 * tau) / tau^2, 0))

# The convex majorant at the point j of a fit, minimized exactly by CVXR
# (better of ECOS and CLARABEL); returns (Q(beta_j) - min Q) / F(beta_j),
# the majorant's constant cancelling. Gaussian (x or denoising) and binomial.
ncg_majorant_excess <- function(f, x, y, j) {
  D <- f$D; Dm <- as.matrix(D); p <- ncol(D); lam <- f$lambda[j]; b0 <- as.numeric(as.matrix(f$beta)[, j])
  pen <- f$penalty; gid <- if (pen == "genmcp") seq_len(nrow(D)) else f$d.groups + 1L
  gw <- if (pen == "genmcp") (f$d.weights %||% rep(1, nrow(D))) else f$group.weights
  u0 <- as.numeric(D %*% b0); t0 <- ncg_gnorm(u0, gid); G <- length(t0)
  binom <- identical(f$family, "binomial")
  quad <- logical(G); r <- numeric(G); kq <- dsl <- numeric(G)
  if (pen %in% c("genmcp", "groupfusedmcp")) {
    # c computed here from x (not by the package): the mean squared column
    # norm, centered for the binomial model's intercept, 1 for denoising
    cc <- if (is.null(x)) 1 else if (binom) sum(scale(x, scale = FALSE)^2) / p else sum(x^2) / p
    g <- f$fit_spec$gamma
    r <- pmax(0, lam * gw - cc * t0 / g)
    Pen <- sum(ifelse(t0 <= g * lam * gw / cc, lam * gw * t0 - cc * t0^2 / (2 * g), g * (lam * gw)^2 / (2 * cc)))
  } else {
    v <- if (grepl("\\.a$", pen)) "a" else "b"; tau <- f$tau
    quad <- t0 > tau
    r[!quad] <- lam * gw[!quad] * ncg_twin_rhop(t0[!quad], tau, v)
    kq[quad] <- lam * gw[quad] * sparsenal:::twin_kappa_majorant_cpp(t0[quad], if (v == "a") 0L else 1L, tau)
    dsl[quad] <- lam * gw[quad] * ncg_twin_rhop(t0[quad], tau, v)
    rho <- if (v == "a") ifelse(t0 <= 0, 0, ifelse(t0 <= 4 * tau / 3, 1 - ((t0 - tau) / tau)^2, (32 * tau / 27) / t0)) else
      ifelse(t0 <= 0, 0, ifelse(t0 < 1.5 * tau, 1 - ((t0 - tau) / tau)^2, ifelse(t0 <= 2 * tau, ((t0 - 2 * tau) / tau)^2 + 0.5, 0.5)))
    Pen <- lam * sum(gw * rho)
  }
  loss <- function(b, a) { eta <- if (is.null(x)) b else as.numeric(x %*% b)
    if (!binom) return(0.5 * sum((y - eta)^2))
    eta <- eta + a; sum(log1p(exp(-abs(eta))) + pmax(eta, 0) - y * eta) }
  Qc <- function(b, a) {
    u <- as.numeric(D %*% b); t <- ncg_gnorm(u, gid); v <- loss(b, a) + sum(r[!quad] * t[!quad])
    for (g in which(quad)) { i <- which(gid == g); du <- u[i] - u0[i]
      v <- v + dsl[g] * sum(u0[i] / t0[g] * du) + kq[g] / 2 * sum(du^2) }
    v
  }
  # the majorant touches the objective at the point: F computed here equals
  # the package's objective
  testthat::expect_equal(loss(b0, f$a0[j]) + Pen, f$objective[j], tolerance = 1e-10)
  best <- Inf
  for (sv in c("ECOS", "CLARABEL")) {
    val <- tryCatch({
      bb <- CVXR::Variable(p); aa <- if (binom) CVXR::Variable(1)
      eta <- if (is.null(x)) bb else x %*% bb
      obj <- if (binom) sum(CVXR::logistic(eta + aa)) - sum(y * (eta + aa)) else 0.5 * CVXR::sum_squares(y - eta)
      u <- Dm %*% bb
      for (g in which(!quad & r > 0)) obj <- obj + r[g] * CVXR::p_norm(u[which(gid == g)], 2)
      for (g in which(quad)) { i <- which(gid == g); du <- u[i] - u0[i]
        obj <- obj + dsl[g] * sum((u0[i] / t0[g]) * du) + kq[g] / 2 * CVXR::sum_squares(du) }
      suppressWarnings(CVXR::psolve(CVXR::Problem(CVXR::Minimize(obj)), solver = sv))
      Qc(as.numeric(CVXR::value(bb)), if (binom) as.numeric(CVXR::value(aa)) else 0)
    }, error = function(e) Inf)
    best <- min(best, val)
  }
  (Qc(b0, f$a0[j]) - best) / f$objective[j]
}

test_that("genmcp: certified points of a collinear path minimize their majorant to within tol", {
  skip_on_cran()
  skip_if_not_installed("CVXR")
  d <- ncg_spectra_design(1813121); D <- fusion_matrix_1d(40)
  f <- suppressWarnings(sparsenal(d$x, d$y, penalty = "genmcp", D = D, gamma = 3,
                                  nlambda = 30, lambda.min.ratio = 1e-8))
  expect_false(is.null(f$local_gap))
  expect_true(all(is.finite(f$local_gap)))
  expect_true(all(f$local_gap[f$certified] <= 1e-6))
  expect_equal(sparsenal_diagnostics(f)$relative_local_gap, f$local_gap)
  # every point is certified on this path (30 of 30); on an earlier build
  # 11 certified points were up to 3.8e-3 above their majorant's minimum
  expect_equal(sum(f$certified), 30L)
  for (j in which(f$certified)) expect_lte(ncg_majorant_excess(f, d$x, d$y, j), 1e-6)
})

test_that("groupfusedmcp: certified regression points minimize their majorant to within tol", {
  skip_on_cran()
  skip_if_not_installed("CVXR")
  d <- ncg_spectra_design(1813121); D <- fusion_matrix_1d(40)
  f <- suppressWarnings(sparsenal(d$x, d$y, penalty = "groupfusedmcp", D = D, gamma = 3, nlambda = 30,
                                  lambda.min.ratio = 1e-8, d.groups = rep(1:13, each = 3)[1:39]))
  expect_false(is.null(f$local_gap))
  expect_equal(sum(f$certified), 30L)
  expect_true(all(f$local_gap[f$certified] <= 1e-6))
  for (j in which(f$certified)) expect_lte(ncg_majorant_excess(f, d$x, d$y, j), 1e-6)
})

test_that("the local gap bounds the majorant's excess (binomial genmcp, denoising TWIN)", {
  skip_on_cran()
  skip_if_not_installed("CVXR")
  set.seed(1813122); n <- 150; p <- 30
  x <- matrix(rnorm(n * p), n, p) %*% chol(0.8^abs(outer(1:p, 1:p, "-")))
  y <- rbinom(n, 1, plogis(drop(x %*% rep(c(0, 1, -1), each = 10))))
  f <- suppressWarnings(sparsenal(x, y, penalty = "genmcp", D = fusion_matrix_1d(p), family = "binomial",
                                  gamma = 3, nlambda = 12))
  expect_false(is.null(f$local_gap))
  for (j in seq(1, length(f$lambda), by = 3)) if (is.finite(f$local_gap[j]))
    expect_lte(ncg_majorant_excess(f, x, y, j), f$local_gap[j] + 1e-8)
  set.seed(1813123); yd <- rep(c(0, 2, -1), each = 40) + rnorm(120, sd = 0.4)
  for (pen in c("gentwin.a", "gentwin.b")) {
    g <- sparsenal(NULL, yd, penalty = pen, D = fusion_matrix_1d(120), tau = 0.6, nlambda = 10)
    expect_true(all(g$certified))
    expect_true(all(g$local_gap <= 1e-6))
    for (j in unique(round(seq(2, length(g$lambda), length.out = 3))))
      expect_lte(ncg_majorant_excess(g, NULL, yd, j), g$local_gap[j] + 1e-8)
  }
})

test_that("group fused penalties on a three-channel chain report a valid local gap", {
  skip_on_cran()
  skip_if_not_installed("CVXR")
  set.seed(1813124); q <- 40
  D <- methods::as(kronecker(fusion_matrix_1d(q), Matrix::Diagonal(3)), "CsparseMatrix")
  mu <- cbind(rep(c(0, 1), each = 20), rep(c(1, 0), each = 20), rep(c(-1, 1), each = 20))
  y <- as.numeric(t(mu)) + rnorm(3 * q, sd = 0.4); dg <- rep(seq_len(q - 1), each = 3)
  for (pen in c("groupfusedmcp", "groupfusedtwin.b")) {
    f <- sparsenal(NULL, y, penalty = pen, D = D, d.groups = dg, nlambda = 8)
    expect_true(all(f$certified))
    expect_true(all(f$local_gap <= 1e-6))
    for (j in unique(round(seq(2, length(f$lambda), length.out = 3))))
      expect_lte(ncg_majorant_excess(f, NULL, y, j), f$local_gap[j] + 1e-8)
  }
})

test_that("every genmcp route reports the local gap (denoising, weights, sparse x, convex start)", {
  set.seed(1813125); p <- 60
  yd <- rep(c(0, 1.5, -1), each = 20) + rnorm(p, sd = 0.4); D <- fusion_matrix_1d(p)
  f1 <- sparsenal(NULL, yd, penalty = "genmcp", D = D, nlambda = 10)
  f2 <- sparsenal(NULL, yd, penalty = "genmcp", D = D, nlambda = 10, weights = runif(p, 0.5, 2))
  d <- ncg_spectra_design(1813125, n = 50, p = 20, eps = 1e-2); D2 <- fusion_matrix_1d(20)
  f3 <- sparsenal(Matrix::Matrix(d$x, sparse = TRUE), d$y, penalty = "genmcp", D = D2, nlambda = 10)
  f4 <- sparsenal(d$x, d$y, penalty = "genmcp", D = D2, nlambda = 10, control = list(lla_start = "convex"))
  f5 <- sparsenal(d$x, d$y, penalty = "genmcp", D = D2, nlambda = 10, d.weights = rep(c(1, 2), length.out = 19))
  for (f in list(f1, f2, f3, f4, f5)) {
    expect_false(is.null(f$local_gap))
    expect_true(all(f$certified))
    expect_true(all(f$local_gap <= 1e-6))
    expect_equal(sparsenal_diagnostics(f)$relative_local_gap, f$local_gap)
  }
})

test_that("genmcp with identity rows stacked under D (sparsity on beta) is certified accurately", {
  skip_on_cran()
  skip_if_not_installed("CVXR")
  d <- ncg_spectra_design(1813126); p <- 40
  D <- rbind(fusion_matrix_1d(p), Matrix::Diagonal(p))
  f <- suppressWarnings(sparsenal(d$x, d$y, penalty = "genmcp", D = D, gamma = 3, nlambda = 20,
                                  lambda.min.ratio = 1e-8, d.weights = c(rep(1, p - 1), rep(0.05, p))))
  expect_false(is.null(f$local_gap))
  expect_true(all(f$local_gap[f$certified] <= 1e-6))
  expect_gt(sum(f$certified), 0)
  for (j in which(f$certified)) expect_lte(ncg_majorant_excess(f, d$x, d$y, j), 1e-6)
})

test_that("a local model with all MCP slopes zero has an empty dual", {
  # In the last LLA stage all differences can be past the MCP knot.
  # D then has zero rows. The primal solves R b = c at every lambda.
  R <- matrix(c(3, 0, 0, 1, 2, 0, -1, 0.5, 4), 3L)
  D <- Matrix::sparseMatrix(i = integer(), j = integer(), x = numeric(),
                            dims = c(0L, 3L))
  rhs <- c(1, -1, 2)
  ans <- genlasso_dual_refine_cpp(R, rhs, D, c(3, 0.5), 0, matrix(numeric(), 0L, 2L))
  expect_equal(dim(ans$dual), c(0L, 2L))
  expect_equal(ans$beta, matrix(backsolve(R, rhs), 3L, 2L), tolerance = 1e-12)
  empty <- ncg_bvls_cpp(matrix(numeric(), 3L, 0L), rhs, numeric(), numeric(), numeric())
  expect_true(empty$converged)
  expect_length(empty$u, 0L)
  # An empty operator still leaves the lasso part when gamma is positive.
  z <- genlasso_dual_refine_cpp(diag(3L), rhs, D, 1, 0.5, matrix(0, 3L, 1L))
  expect_equal(as.numeric(z$beta), c(0.5, -0.5, 1.5), tolerance = 1e-12)
})
