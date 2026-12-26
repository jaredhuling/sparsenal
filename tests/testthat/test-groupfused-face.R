# The active-set solver for group fusion on graphs (inst/include/groupfused_face.h)
# against the earlier engines (SSNAL_NO_GF_FACE = "1") and the optimality conditions.
face_edges <- function(kind, v) {
  if (kind == "chain") return(cbind(seq_len(v - 1L), 2:v))
  k <- as.integer(sqrt(v))
  i <- matrix(seq_len(v), k)
  rbind(cbind(as.vector(i[-k, ]), as.vector(i[-1, ])), cbind(as.vector(i[, -k]), as.vector(i[, -1])))
}
face_design <- function(kind, n, v, k) {
  E <- face_edges(kind, v)
  D <- methods::as(kronecker(graph_diff_matrix(E, v), Matrix::Diagonal(k)), "CsparseMatrix")
  B <- matrix(rnorm(3 * k), k)[, rep(1:3, each = ceiling(v / 3))[seq_len(v)]]
  X <- matrix(rnorm(n * v * k), n)
  eta <- as.numeric(X %*% as.vector(B))
  list(X = X, eta = eta / sd(eta), D = D, id = rep(seq_len(nrow(E)), each = k), m = nrow(E))
}
face_old <- function(code) withr::with_envvar(c(SSNAL_NO_GF_FACE = "1"), code)

test_that("group fused lasso paths meet the optimality conditions on grids and chains", {
  skip_if_not_installed("withr")
  set.seed(20261221)
  for (kind in c("grid", "chain")) for (n in c(40L, 150L)) {
    d <- face_design(kind, n, 36L, 2L)
    y <- 2 * d$eta + rnorm(n)
    w <- runif(d$m, .5, 2)
    fit <- function() sparsenal(d$X, y, penalty = "groupfused", D = d$D, d.groups = d$id,
      group.weights = w, nlambda = 12, lambda.min.ratio = .02, control = list(fdev = 0, devmax = 2))
    f <- fit()
    g <- face_old(fit())
    label <- paste(kind, n)
    expect_true(all(f$diagnostics$solver_route == "groupfused-face"), label = label)
    expect_true(all(f$certified), label = label)
    expect_lt(max(f$objective / g$objective - 1), 1e-7, label = label)
    # The dual vector is recomputed from the path entry point.
    r <- sparsenal:::ssnal_groupfused_path_cpp(d$X, y, sparsenal:::.as_dgC_matrix(d$D), d$id - 1L, w,
      f$lambda, 1, 1e-8, 500L, 500L, return_dual = TRUE)
    scale <- 1 + max(abs(crossprod(d$X, y)))
    for (j in seq_along(f$lambda)) {
      z <- r$dual[, j]
      station <- crossprod(d$X, d$X %*% r$beta[, j] - y) + Matrix::crossprod(d$D, z)
      expect_lt(max(abs(station)) / scale, 1e-8, label = paste(label, j))
      Db <- as.numeric(d$D %*% r$beta[, j])
      nz <- sqrt(rowsum(z^2, d$id))
      nd <- sqrt(rowsum(Db^2, d$id))
      expect_lt(max(nz / (f$lambda[j] * w)) - 1, 1e-8, label = paste(label, j))
      expect_equal(sum(z * Db), sum(f$lambda[j] * w * nd), tolerance = 1e-8, label = paste(label, j))
    }
  }
})

test_that("one row per group gives the fused lasso", {
  set.seed(20261222)
  d <- face_design("grid", 60L, 25L, 1L)
  y <- 2 * d$eta + rnorm(60)
  lam <- sparsenal(d$X, y, penalty = "genlasso", D = d$D, nlambda = 10)$lambda
  a <- sparsenal(d$X, y, penalty = "genlasso", D = d$D, lambda = lam, control = list(fdev = 0, devmax = 2))
  b <- sparsenal(d$X, y, penalty = "groupfused", D = d$D, d.groups = d$id, lambda = lam, control = list(fdev = 0, devmax = 2))
  expect_equal(as.matrix(a$beta), as.matrix(b$beta), tolerance = 1e-6, ignore_attr = TRUE)
})

test_that("group fused MCP stages end at certified points no worse than the earlier engine", {
  skip_if_not_installed("withr")
  set.seed(20261223)
  for (n in c(50L, 200L)) {
    d <- face_design("grid", n, 25L, 2L)
    y <- 2 * d$eta + rnorm(n)
    fit <- function() sparsenal(d$X, y, penalty = "groupfusedmcp", D = d$D, d.groups = d$id,
      nlambda = 10, lambda.min.ratio = .05, control = list(fdev = 0, devmax = 2))
    f <- fit()
    g <- face_old(fit())
    expect_true(all(f$certified))
    expect_lt(max(f$objective / g$objective - 1), 1e-6)
  }
})

test_that("logistic and Poisson group fusion match the earlier engine", {
  skip_if_not_installed("withr")
  set.seed(20261224)
  for (family in c("binomial", "poisson")) for (n in c(40L, 200L)) {
    d <- face_design("grid", n, 25L, 2L)
    y <- if (family == "binomial") rbinom(n, 1, plogis(1.2 * d$eta)) else rpois(n, exp(.5 * d$eta))
    fit <- function() sparsenal(d$X, y, family = family, penalty = "groupfused", D = d$D,
      d.groups = d$id, nlambda = 8, lambda.min.ratio = .1)
    f <- withr::with_envvar(c(SSNAL_NO_GF_GLM_NEWTON = "1"), fit())
    g <- face_old(fit())
    h <- fit()
    label <- paste(family, n)
    expect_true(all(f$certified & h$certified), label = label)
    expect_true(all(f$diagnostics$solver_route == "irls+groupfused-face"), label = label)
    expect_true(all(h$diagnostics$solver_route == "active-newton"), label = label)
    expect_equal(f$objective, g$objective, tolerance = 1e-7, label = label)
    expect_equal(h$objective, g$objective, tolerance = 1e-7, label = label)
  }
})

test_that("a sparse design gives the dense fit", {
  set.seed(20261225)
  for (n in c(60L, 400L)) {
    d <- face_design("grid", n, 49L, 2L)
    X <- Matrix::rsparsematrix(n, ncol(d$X), .08)
    y <- as.numeric(X %*% rep(c(1, 0, -1, 0), length.out = ncol(X))) + rnorm(n)
    fit <- function(x) sparsenal(x, y, penalty = "groupfused", D = d$D, d.groups = d$id, nlambda = 10,
                                 lambda.min.ratio = .05, control = list(fdev = 0, devmax = 2))
    a <- fit(X)
    b <- fit(as.matrix(X))
    expect_true(all(a$certified))
    expect_true(all(a$diagnostics$solver_route == "groupfused-face"))
    expect_equal(a$objective, b$objective, tolerance = 1e-9)
  }
})
