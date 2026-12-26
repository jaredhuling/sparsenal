# Group fused MCP (penalty = "groupfusedmcp"): sum_g n_X MCP(||(D beta)_g||; lambda w_g / n_X, gamma),
# n_X = ||X||_F^2 / p the mean squared column norm (1 for denoising).
.gfm_grid <- function(s) {
  id <- matrix(seq_len(s * s), s, s)
  e <- rbind(cbind(as.vector(id[-s, ]), as.vector(id[-1, ])), cbind(as.vector(id[, -s]), as.vector(id[, -1])))
  Matrix::sparseMatrix(i = rep(seq_len(nrow(e)), 2), j = c(e[, 1], e[, 2]),
                       x = rep(c(1, -1), each = nrow(e)), dims = c(nrow(e), s * s))
}
.gfm_obj <- function(beta, x, y, D, dg, w, lam, gam) {
  ns <- if (is.null(x)) 1 else sum(x^2) / ncol(x)
  Db <- as.numeric(D %*% beta); t <- sqrt(rowsum(Db^2, dg, reorder = TRUE)[, 1]); mu <- lam * w
  r <- if (is.null(x)) y - beta else y - drop(x %*% beta)
  0.5 * sum(r^2) + sum(ifelse(t <= gam * mu / ns, mu * t - ns * t^2 / (2 * gam), gam * mu^2 / (2 * ns)))
}

test_that("singleton groups reproduce genMCP", {
  set.seed(1); p <- 150; D <- sparsenal:::fusion_matrix_1d(p)
  y <- rep(c(0, 2, -1), each = 50) + rnorm(p, sd = 0.5)
  old <- Sys.getenv("SSNAL_GENMCP_JUMP", unset = NA); Sys.setenv(SSNAL_GENMCP_JUMP = "0")
  on.exit(if (is.na(old)) Sys.unsetenv("SSNAL_GENMCP_JUMP") else Sys.setenv(SSNAL_GENMCP_JUMP = old))
  fg <- sparsenal(NULL, y, penalty = "genmcp", D = D, nlambda = 15, control = list(lla_start = "path"))
  ff <- sparsenal(NULL, y, penalty = "groupfusedmcp", D = D, d.groups = seq_len(nrow(D)),
                  group.weights = rep(1, nrow(D)), lambda = fg$lambda)
  expect_true(all(ff$certified))
  og <- sapply(seq_along(fg$lambda), function(j) .gfm_obj(fg$beta[, j], NULL, y, D, 0:(nrow(D) - 1), 1, fg$lambda[j], 3))
  of <- sapply(seq_along(fg$lambda), function(j) .gfm_obj(ff$beta[, j], NULL, y, D, 0:(nrow(D) - 1), 1, fg$lambda[j], 3))
  expect_lt(max((of - og) / abs(og)), 1e-6)
  expect_equal(ff$objective, of, tolerance = 1e-10)
})

test_that("grid denoising with K = 2 signals is certified by an independent stationarity check", {
  set.seed(2); s <- 10; Dg <- .gfm_grid(s); K <- 2
  D <- .as_dgC_matrix(kronecker(Matrix::Diagonal(K), Dg)); ne <- nrow(Dg); dg <- rep(seq_len(ne), times = K)
  lab <- 1 + (seq_len(s * s) > 50); y <- as.vector(outer(c(0, 1.5)[lab], c(1, -1))) + rnorm(K * s * s, sd = 0.4)
  f <- sparsenal(NULL, y, penalty = "groupfusedmcp", D = D, d.groups = dg, nlambda = 12)
  expect_true(all(f$certified))
  w <- rep(sqrt(K), ne); p <- length(y); nx <- 1; tau <- min(1, 3 / (2 * nx))
  r <- groupfused_mcp_path_cpp(matrix(0, 1, 1), y, D, dg - 1L, w, f$lambda, 3, 1e-6,
                               is_identity = TRUE, rank_deficient = TRUE)
  for (j in seq_along(f$lambda)) {
    be <- r$beta[, j]; z <- r$dual[, j]; Db <- as.numeric(D %*% be); grad <- be - y
    st <- sqrt(sum((grad + as.numeric(Matrix::crossprod(D, z)))^2)); nrm2 <- 0; feas <- 0
    for (g in seq_len(ne)) {
      i <- which(dg == g); mu <- f$lambda[j] * w[g]; v <- Db[i] + tau * z[i]; vn <- sqrt(sum(v^2))
      rn <- if (vn <= tau * mu) 0 else if (vn <= 3 * mu / nx) (vn - tau * mu) / (1 - tau * nx / 3) else vn
      nrm2 <- nrm2 + sum(((Db[i] - (if (vn > 0) rn / vn else 0) * v) / tau)^2)
      feas <- max(feas, max(0, sqrt(sum(z[i]^2)) - mu) / (1 + mu))
    }
    expect_lt(max(feas, max(st, sqrt(nrm2)) / (1 + sqrt(sum(be^2)) + sqrt(sum(grad^2)))), 1e-6)
    expect_equal(f$objective[j], .gfm_obj(f$beta[, j], NULL, y, D, dg, w, f$lambda[j], 3), tolerance = 1e-10)
  }
})

test_that("a tall fit on a graph with cycles is certified, and the workflow functions accept it", {
  set.seed(3); s <- 6; D <- .as_dgC_matrix(.gfm_grid(s)); p <- s * s; n <- 120
  x <- matrix(rnorm(n * p), n, p); y <- drop(x %*% rep(c(1, -1), each = p / 2)) + rnorm(n)
  f <- sparsenal(x, y, penalty = "groupfusedmcp", D = D, d.groups = seq_len(nrow(D)), nlambda = 10)
  expect_true(all(f$certified))
  cv <- cv.sparsenal(x, y, penalty = "groupfusedmcp", D = D, d.groups = seq_len(nrow(D)), nfolds = 3, nlambda = 8)
  expect_true(is.finite(cv$lambda.min))
  expect_error(sparsenal(Matrix::Matrix(x, sparse = TRUE), y, penalty = "groupfusedmcp", D = D,
                         d.groups = seq_len(nrow(D))), "dense")
})

test_that("a rejected group MCP stage can recover on correlated overlapping groups", {
  withr::local_envvar(c(SSNAL_GF_ACTIVE_CORRECTION = "1", SSNAL_GF_SELECTION_NEWTON = "1"))
  set.seed(163)
  X <- matrix(rnorm(120 * 24), 120)
  for (j in 2:24) X[, j] <- .98 * X[, j - 1] + sqrt(1 - .98^2) * X[, j]
  y <- as.numeric(scale(X[, 1] - X[, 3] + X[, 11] + rnorm(120)))
  X <- scale(X)
  groups <- lapply(1:22, function(j) j:(j + 2))
  op <- overlap_group_matrix(groups, 24)
  fit <- sparsenal(X, y, penalty = "groupfusedmcp", D = op$D, d.groups = op$d.groups,
                   gamma = 3, nlambda = 12, control = list(fdev = 0, devmax = 2))
  expect_true(all(fit$certified))
  expect_true(all(fit$kkt <= 1e-6 & fit$local_gap <= 1e-6))
  # Whether a stage needs correction depends on rounding. Check the original
  # group MCP objective for every point, including those reached after a retry.
  objective <- vapply(seq_along(fit$lambda), function(j)
    .gfm_obj(fit$beta[, j], X, y, op$D, op$d.groups, sqrt(lengths(groups)),
             fit$lambda[j], 3), numeric(1))
  expect_equal(fit$objective, objective, tolerance = 1e-10)
})
