# Generalized MCP scaling (November 2026). The penalty on a difference u is
#   n_X MCP(u; lambda / n_X, gamma) = lambda u - n_X u^2 / (2 gamma)  for u <= gamma lambda / n_X,
#                                   = gamma lambda^2 / (2 n_X)       beyond,
# with n_X = ||X||_F^2 / p the mean squared column norm of the design: n_X = 1
# for denoising (x = NULL), so the knot is gamma lambda and the maximum
# gamma lambda^2 / 2. Before November 2026 n_X was n for every design.

.gs_mcp <- function(u, a, g) ifelse(u <= g * a, a * u - u^2 / (2 * g), g * a^2 / 2)
.gs_obj <- function(b, y, D, lam, g = 3, nx = 1, x = NULL) {
  r <- if (is.null(x)) y - b else y - drop(x %*% b)
  0.5 * sum(r^2) + sum(nx * .gs_mcp(abs(as.numeric(D %*% b)), lam / nx, g))
}

test_that("two-point denoising has slope lambda, knot gamma lambda and maximum gamma lambda^2 / 2", {
  # y = (0, d), D = (-1, 1). With the mean fixed at d / 2 the objective in
  # t = beta_2 - beta_1 is (d - t)^2 / 4 + MCP(|t|; lambda, gamma), strictly
  # convex for gamma = 3 (curvature 1/2 against concavity 1/3), with minimizer
  # t = 0 for d <= 2 lambda, t = (d - 2 lambda) / (1 - 2 / gamma) for
  # 2 lambda < d <= gamma lambda, and t = d beyond the knot.
  D <- Matrix::sparseMatrix(i = c(1, 1), j = 1:2, x = c(-1, 1), dims = c(1, 2))
  lam <- 1; gam <- 3
  for (case in list(c(d = 1.5, t = 0), c(d = 2.5, t = 1.5), c(d = 4, t = 4))) {
    d <- case[["d"]]; t <- case[["t"]]
    f <- sparsenal(NULL, c(0, d), penalty = "genmcp", D = D, lambda = lam, gamma = gam, tol = 1e-10)
    b <- as.numeric(as.matrix(f$beta)[, 1])
    expect_true(f$certified[1])
    expect_equal(b[2] - b[1], t, tolerance = 1e-7)
    expect_equal(mean(b), d / 2, tolerance = 1e-7)
    expected <- (d - t)^2 / 4 + .gs_mcp(t, lam, gam)
    expect_equal(f$objective[1], expected, tolerance = 1e-8)
    expect_equal(sparsenal_diagnostics(f)$objective[1], expected, tolerance = 1e-8)
  }
  # Beyond the knot the penalty is its maximum gamma lambda^2 / 2 = 1.5.
  f <- sparsenal(NULL, c(0, 4), penalty = "genmcp", D = D, lambda = lam, gamma = gam)
  expect_equal(f$objective[1], gam * lam^2 / 2, tolerance = 1e-8)
  # d.weights c multiplies lambda: slope 2 lambda, knot 2 gamma lambda = 6.
  f2 <- sparsenal(NULL, c(0, 5), penalty = "genmcp", D = D, lambda = lam, gamma = gam, d.weights = 2,
                  tol = 1e-10)
  b2 <- as.numeric(as.matrix(f2$beta)[, 1])
  expect_equal(b2[2] - b2[1], (5 - 4) / (1 - 2 / 3), tolerance = 1e-7)
  expect_equal(f2$objective[1], (5 - 3)^2 / 4 + .gs_mcp(3, 2 * lam, gam), tolerance = 1e-8)
})

test_that("chain and graph denoising objectives match the direct formula and are not above b = y", {
  set.seed(20261102)
  p <- 90L
  mu <- rep(c(0, 3, -1.5), each = p / 3)
  y <- mu + rnorm(p)
  graphs <- list(chain = sparsenal:::fusion_matrix_1d(p),
                 graph = graph_diff_matrix(rbind(cbind(1:(p - 1), 2:p),
                                                 cbind(sample(p, 60, TRUE), sample(p, 60, TRUE))), p))
  for (nm in names(graphs)) {
    D <- graphs[[nm]]
    keep <- Matrix::rowSums(abs(D)) > 0
    D <- D[keep, , drop = FALSE]
    f <- sparsenal(NULL, y, penalty = "genmcp", D = D, nlambda = 25)
    expect_true(all(f$certified), label = nm)
    direct <- vapply(seq_along(f$lambda), function(j)
      .gs_obj(as.numeric(as.matrix(f$beta)[, j]), y, D, f$lambda[j]), 0)
    expect_equal(f$objective, direct, tolerance = 1e-9, label = nm)
    at_y <- vapply(f$lambda, function(l) .gs_obj(y, y, D, l), 0)
    expect_true(all(f$objective <= at_y * (1 + 1e-9)), label = nm)
    # LLA started at b = y (and at zero) descends strictly below f(y) at
    # interior lambdas, and its reported objective is the n_X = 1 formula.
    # Under the old scaling b = y was itself stationary, with a much smaller
    # objective than this formula gives there.
    for (j in unique(round(length(f$lambda) * c(0.5, 0.75)))) {
      r <- sparsenal:::ssnal_genmcp_denoise_lla_path_cpp(y, sparsenal:::.as_dgC_matrix(D), f$lambda[j], 3,
             sigma0 = 1, tol = 1e-6, max_lla = 1000L, max_outer = 300L, max_inner = 150L,
             convex_beta = matrix(y))
      expect_equal(r$objective[1], .gs_obj(r$beta[, 1], y, D, f$lambda[j]), tolerance = 1e-9, label = nm)
      expect_lt(r$objective[1], at_y[j] * (1 - 1e-3), label = nm)
    }
  }
})

test_that("n_X is the mean weight for weighted denoising", {
  set.seed(20261104)
  p <- 50L; D <- sparsenal:::fusion_matrix_1d(p)
  y <- rep(c(0, 2, -1, 1, 0), each = p / 5) + rnorm(p, sd = 0.4)
  # w = 2: 2 [(1/2)||y - b||^2 + MCP(|D b|; lambda / 2, gamma)], since
  # n_X MCP(u; lambda / n_X, gamma) = 2 MCP(u; lambda / 2, gamma) for n_X = 2.
  fw <- sparsenal(NULL, y, penalty = "genmcp", D = D, weights = rep(2, p), nlambda = 10)
  fu <- sparsenal(NULL, y, penalty = "genmcp", D = D, lambda = fw$lambda / 2)
  expect_true(all(fw$certified)); expect_true(all(fu$certified))
  expect_lt(max(abs(fw$objective - 2 * fu$objective) / (1 + abs(fw$objective))), 1e-7)
  # Unequal weights: the objective is (1/2) sum w (y - b)^2 + mean(w) MCP(.; lambda / mean(w), gamma).
  w <- rep(c(1, 3), length.out = p)
  f <- sparsenal(NULL, y, penalty = "genmcp", D = D, weights = w, nlambda = 10)
  expect_true(all(f$certified))
  nx <- mean(w)
  for (j in seq_along(f$lambda)) {
    b <- as.numeric(as.matrix(f$beta)[, j])
    o <- 0.5 * sum(w * (y - b)^2) + sum(nx * .gs_mcp(abs(as.numeric(D %*% b)), f$lambda[j] / nx, 3))
    expect_equal(sparsenal_diagnostics(f)$objective[j], o, tolerance = 1e-9)
    expect_equal(f$objective[j], o, tolerance = 1e-9)
  }
})

test_that("GLM n_X is the prior-weighted, centered mean column curvature", {
  set.seed(20261105)
  n <- 120L; p <- 8L; S <- 4L
  lab <- rep(seq_len(S), each = n / S)
  z <- matrix(rnorm(n * 2), n, 2)
  x <- do.call(cbind, lapply(seq_len(S), function(s) (lab == s) * z))   # block design, 4 x 2 columns
  w <- runif(n, 0.5, 2)
  y <- rpois(n, exp(0.3 + 0.4 * z[, 1]))
  D <- sparsenal:::fusion_matrix_1d(p)
  f <- sparsenal(x, y, family = "poisson", penalty = "genmcp", D = D, weights = w, nlambda = 8)
  expect_true(all(f$certified))
  nx <- sum(colSums(w * x^2) - colSums(w * x)^2 / sum(w)) / p
  expect_lt(nx, sum(w) / 2)                  # far from n and sum(w)
  for (j in seq_along(f$lambda)) {
    b <- as.numeric(as.matrix(f$beta)[, j])
    mu <- exp(f$a0[j] + drop(x %*% b))
    o <- 0.5 * sum(poisson()$dev.resids(y, mu, w)) +
      sum(nx * .gs_mcp(abs(as.numeric(D %*% b)), f$lambda[j] / nx, 3))
    expect_equal(f$objective[j], o, tolerance = 1e-8)
    expect_equal(sparsenal_diagnostics(f)$objective[j], o, tolerance = 1e-8)
  }
})

test_that("n_X follows the design: x = k I at lambda equals denoising at lambda / k", {
  # (1/2)||y - k beta||^2 + k^2 MCP(|D beta|; lambda / k^2, gamma) with
  # theta = k beta is (1/2)||y - theta||^2 + MCP(|D theta|; lambda / k, gamma).
  set.seed(20261103)
  p <- 40L; k <- 2
  D <- sparsenal:::fusion_matrix_1d(p)
  y <- rep(c(0, 2, -1, 1), each = p / 4) + rnorm(p, sd = 0.5)
  fx <- sparsenal(k * diag(p), y, penalty = "genmcp", D = D, nlambda = 12)
  fd <- sparsenal(NULL, y, penalty = "genmcp", D = D, lambda = fx$lambda / k)
  expect_true(all(fx$certified)); expect_true(all(fd$certified))
  expect_lt(max(abs(fx$objective - fd$objective) / (1 + abs(fd$objective))), 1e-7)
  # Each objective is the stated one: n_X = k^2 for the design, 1 for x = NULL.
  for (j in seq_along(fx$lambda)) {
    expect_equal(fx$objective[j], .gs_obj(as.numeric(as.matrix(fx$beta)[, j]), y, D, fx$lambda[j],
                                          nx = k^2, x = k * diag(p)), tolerance = 1e-9)
    expect_equal(fd$objective[j], .gs_obj(as.numeric(as.matrix(fd$beta)[, j]), y, D, fd$lambda[j]),
                 tolerance = 1e-9)
  }
})

test_that("group fused MCP shares the denoising scale: singleton groups reproduce two-point genMCP", {
  D <- Matrix::sparseMatrix(i = c(1, 1), j = 1:2, x = c(-1, 1), dims = c(1, 2))
  f <- sparsenal(NULL, c(0, 2.5), penalty = "groupfusedmcp", D = D, d.groups = 1L,
                 group.weights = 1, lambda = 1, gamma = 3, tol = 1e-10)
  b <- as.numeric(as.matrix(f$beta)[, 1])
  expect_true(f$certified[1])
  expect_equal(b[2] - b[1], 1.5, tolerance = 1e-7)
  expect_equal(f$objective[1], 0.25 + .gs_mcp(1.5, 1, 3), tolerance = 1e-8)
})

test_that("fit_robust structured MCP uses n_X: knot gamma lambda for an identity design", {
  # Huber in its quadratic zone (delta large), no intercept, x = I: the same
  # two-point problem as above, so t = 0, 1.5 and 4 at lambda = 1, gamma = 3.
  D <- Matrix::sparseMatrix(i = c(1, 1), j = 1:2, x = c(-1, 1), dims = c(1, 2))
  for (pen in c("genmcp", "groupfusedmcp")) {
    for (case in list(c(d = 1.5, t = 0), c(d = 2.5, t = 1.5), c(d = 4, t = 4))) {
      extra <- if (pen == "groupfusedmcp") list(d.groups = 1L, group.weights = 1) else list()
      f <- do.call(fit_robust, c(list(diag(2), c(0, case[["d"]]), penalty = pen, D = D, lambda = 1,
                                      delta = 1e6, intercept = FALSE, gamma = 3), extra))
      b <- as.numeric(coef(f))
      b <- b[length(b) - 1:0]
      expect_equal(b[2] - b[1], case[["t"]], tolerance = 1e-5, label = paste(pen, case[["d"]]))
      expect_equal(mean(b), case[["d"]] / 2, tolerance = 1e-5, label = paste(pen, case[["d"]]))
    }
  }
  # The scale itself: mean centered weighted column sum of squares.
  ns <- asNamespace("sparsenal")
  x <- cbind(c(1, 2, 0, 0), c(0, 0, 3, 1)); w <- c(1, 2, 1, 1)
  ss <- colSums(w * x^2) - colSums(w * x)^2 / sum(w)
  expect_equal(ns$.robust_mcp_curvature(x, w, TRUE, list(group.weights = 1), plain = FALSE,
                                       structured = TRUE), mean(ss))
  # groupmcp: the mean of the column curvatures within each group.
  expect_equal(ns$.robust_mcp_curvature(x, w, TRUE, list(group.weights = c(1, 1), id = 1:2), plain = FALSE), ss)
  expect_equal(ns$.robust_mcp_curvature(x, w, TRUE, list(group.weights = 1, id = c(1L, 1L)), plain = FALSE),
               mean(ss))
})

test_that("fit_robust genmcp with unequal weights and an intercept matches sparsenal on the centered problem", {
  # Huber quadratic zone, gamma large enough that the problem is convex
  # (smallest eigenvalue of the centered weighted Gram above 4 n_X / gamma,
  # the largest concavity D'D n_X / gamma of the chain), so the minimizer is
  # unique and coefficients can be compared. With the intercept profiled out
  # the problem is sparsenal's genmcp on the weighted-centered design.
  set.seed(20261106)
  n <- 80; S <- 4; lab <- rep(1:S, each = n / S)
  X <- sapply(1:S, function(s) (lab == s) * rnorm(n, 1, 1.5))
  y <- drop(X %*% c(1, 1, -1, -1)) + rnorm(n, sd = 0.3) + 2
  w <- runif(n, 0.5, 2.5); D <- sparsenal:::fusion_matrix_1d(S); gam <- 12; lam <- 3
  xm <- colSums(w * X) / sum(w); Xc <- sweep(X, 2, xm); yc <- y - sum(w * y) / sum(w)
  nx <- sum(colSums(w * Xc^2)) / S
  expect_gt(min(eigen(crossprod(Xc, w * Xc), only.values = TRUE)$values), 4 * nx / gam)
  fr <- fit_robust(X, y, penalty = "genmcp", D = D, lambda = lam, delta = 1e6, intercept = TRUE,
                   gamma = gam, weights = w)
  expect_identical(fr$status, "validated_numerically")
  br <- as.numeric(coef(fr)); br <- br[length(br) - (S - 1):0]
  fs <- sparsenal(Xc, yc, penalty = "genmcp", D = D, lambda = lam, gamma = gam, weights = w, tol = 1e-10)
  bs <- as.numeric(as.matrix(fs$beta)[, 1])
  expect_equal(br, bs, tolerance = 1e-6)
  db <- abs(as.numeric(D %*% bs))
  # A difference lies strictly inside (0, knot), where n_X and sum(w) give different solutions.
  expect_true(any(db > 1e-4 & db < gam * lam / nx))
  expect_gt(gam * lam / nx, 1.2 * gam * lam / sum(w))
  obj <- function(b) 0.5 * sum(w * (yc - Xc %*% b)^2) + sum(nx * .gs_mcp(abs(as.numeric(D %*% b)), lam / nx, gam))
  expect_equal(obj(br), obj(bs), tolerance = 1e-9)
  # fit_robust's own scale and objective are the n_X ones (before November
  # 2026 both packages used sum(w), so the comparison above alone would not
  # discriminate).
  expect_equal(fr$nonconvex$curvature, rep(nx, nrow(D)), tolerance = 1e-12)
  b0 <- as.numeric(coef(fr))[1]
  expect_equal(fr$nonconvex$objective, 0.5 * sum(w * (y - b0 - X %*% br)^2) +
                 sum(nx * .gs_mcp(abs(as.numeric(D %*% br)), lam / nx, gam)), tolerance = 1e-9)
})

test_that("fit_robust groupmcp with singleton groups reproduces mcp on columns of unequal scale", {
  set.seed(20261107)
  n <- 60; p <- 3
  X <- sweep(matrix(rnorm(n * p), n, p), 2, c(3, 1, 0.4), "*")
  y <- drop(X %*% c(0.4, 0, -0.3)) + rnorm(n)
  for (lam in c(10, 40)) {
    fm <- fit_robust(X, y, penalty = "mcp", lambda = lam, delta = 1e6, gamma = 3)
    fg <- fit_robust(X, y, penalty = "groupmcp", groups = 1:p, group.weights = rep(1, p),
                     lambda = lam, delta = 1e6, gamma = 3)
    expect_identical(fm$status, "validated_numerically"); expect_identical(fg$status, "validated_numerically")
    # Same curvatures, hence the same objective function.
    expect_equal(fg$nonconvex$curvature, fm$nonconvex$curvature, tolerance = 1e-12)
    expect_lte(fm$nonconvex$stationarity, 1e-6); expect_lte(fg$nonconvex$stationarity, 1e-6)
    cj <- fm$nonconvex$curvature
    F <- function(f) {
      b <- as.numeric(coef(f)); 0.5 * sum((y - b[1] - X %*% b[-1])^2) +
        sum(ifelse(abs(b[-1]) < 3 * lam / cj, lam * abs(b[-1]) - cj * b[-1]^2 / 6, 3 * lam^2 / (2 * cj)))
    }
    expect_equal(F(fg), F(fm), tolerance = 1e-8)
    expect_equal(fg$nonconvex$objective, F(fg), tolerance = 1e-8)
    # Unique minimizer when the centered Gram dominates the concavity diag(c_j) / gamma.
    Xc <- sweep(X, 2, colMeans(X))
    if (min(eigen(crossprod(Xc) - diag(cj) / 3, only.values = TRUE)$values) > 0)
      expect_equal(as.numeric(coef(fg)), as.numeric(coef(fm)), tolerance = 1e-6)
  }
})
