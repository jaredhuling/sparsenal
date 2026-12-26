# Coefficient-space (beta) ALM route: denoising and wide fits on graphs with cycles.
.gf_beta_graph <- function(nr, nc, K) {
  id <- matrix(seq_len(nr * nc), nr, nc)
  e <- rbind(cbind(as.vector(id[-nr, ]), as.vector(id[-1, ])),
             cbind(as.vector(id[, -nc]), as.vector(id[, -1])))
  ne <- nrow(e); nn <- nr * nc
  Dg <- Matrix::sparseMatrix(i = rep(seq_len(ne), 2), j = c(e[, 1], e[, 2]),
                             x = rep(c(1, -1), each = ne), dims = c(ne, nn))
  D <- .as_dgC_matrix(kronecker(Matrix::Diagonal(K), Dg))
  list(D = D, dg = rep(seq_len(ne) - 1L, times = K), w = rep(sqrt(K), ne), p = nn * K)
}
.gf_beta_obj <- function(beta, A, b, D, dg, w, lam) {
  Db <- as.numeric(D %*% beta)
  r <- if (is.null(A)) b - beta else b - as.numeric(A %*% beta)
  0.5 * sum(r^2) + lam * sum(w * sqrt(rowsum(Db^2, dg, reorder = TRUE)[, 1]))
}
.gf_with_env <- function(val, expr) {
  old <- Sys.getenv("SSNAL_GF_BETA", unset = NA)
  Sys.setenv(SSNAL_GF_BETA = val)
  on.exit(if (is.na(old)) Sys.unsetenv("SSNAL_GF_BETA") else Sys.setenv(SSNAL_GF_BETA = old))
  expr
}

test_that("denoising on a grid takes the beta route, certified by a duality gap", {
  set.seed(20261019); G <- .gf_beta_graph(8, 8, 2)
  lab <- rep(1:2, each = G$p / 4); y <- c(lab, -lab) + rnorm(G$p, sd = 0.5)
  f <- sparsenal(x = NULL, y, penalty = "groupfused", D = G$D, d.groups = G$dg, nlambda = 15,
                 control = list(fdev = 0, devmax = 2))
  expect_true(all(grepl("groupfused-beta", f$diagnostics$solver_route)))
  expect_lt(max(f$kkt), 1e-6)
  r <- ssnal_groupfused_path_cpp(matrix(0, 1, 1), y, G$D, G$dg, G$w, f$lambda, 1, 1e-6,
                                 500L, 500L, is_identity = TRUE, return_dual = TRUE,
                                 rank_deficient = TRUE)
  z0 <- .gf_with_env("0", ssnal_groupfused_path_cpp(matrix(0, 1, 1), y, G$D, G$dg, G$w, f$lambda,
                     1, 1e-6, 500L, 500L, is_identity = TRUE, rank_deficient = TRUE))
  for (k in seq_along(f$lambda)) {
    lam <- f$lambda[k]; z <- r$dual[, k]
    zn <- sqrt(rowsum(z^2, G$dg, reorder = TRUE)[, 1])
    expect_true(all(zn <= lam * G$w * (1 + 1e-12)))
    dual <- 0.5 * sum(y^2) - 0.5 * sum((y - as.numeric(Matrix::crossprod(G$D, z)))^2)
    P <- .gf_beta_obj(r$beta[, k], NULL, y, G$D, G$dg, G$w, lam)
    expect_lt((P - dual) / abs(P), 1e-8)
    expect_lt(P, .gf_beta_obj(z0$beta[, k], NULL, y, G$D, G$dg, G$w, lam) + 1e-8 * abs(P))
  }
})

test_that("wide fit on a grid takes the beta route and matches the y-form objective", {
  skip_if_not_installed("withr")
  withr::local_envvar(c(SSNAL_NO_GF_FACE = "1"))   # the earlier engines
  set.seed(20261020); G <- .gf_beta_graph(6, 6, 2); n <- 40
  A <- matrix(rnorm(n * G$p), n, G$p)
  beta0 <- rep(c(1, -1, 0.5), length.out = G$p)
  b <- as.numeric(A %*% beta0) + rnorm(n)
  f <- sparsenal(A, b, penalty = "groupfused", D = G$D, d.groups = G$dg, nlambda = 12)
  expect_true(all(grepl("groupfused-beta", f$diagnostics$solver_route)))
  expect_lt(max(f$kkt), 1e-6)
  y0 <- .gf_with_env("0", ssnal_groupfused_path_cpp(A, b, G$D, G$dg, G$w, f$lambda, 1, 1e-8,
                     500L, 500L, rank_deficient = TRUE))
  for (k in seq_along(f$lambda)) {
    P1 <- .gf_beta_obj(f$beta[, k], A, b, G$D, G$dg, G$w, f$lambda[k])
    P0 <- .gf_beta_obj(y0$beta[, k], A, b, G$D, G$dg, G$w, f$lambda[k])
    expect_lt(P1, P0 + 1e-7 * abs(P0))
  }
})

test_that("full-row-rank D (chain) keeps the dual routes", {
  set.seed(5); Tn <- 40; K <- 2
  Dc <- sparsenal:::fusion_matrix_1d(Tn)
  D <- .as_dgC_matrix(kronecker(diag(K), as.matrix(Dc))); dg <- rep(seq_len(Tn - 1), times = K)
  y <- rnorm(Tn * K)
  f <- sparsenal(x = NULL, y, penalty = "groupfused", D = D, d.groups = dg, nlambda = 8,
                 control = list(fdev = 0, devmax = 2))
  expect_false(any(grepl("groupfused-beta", f$diagnostics$solver_route)))
  expect_false(.groupfused_rank_deficient(D))
  expect_true(.groupfused_rank_deficient(.gf_beta_graph(3, 3, 1)$D))
})
