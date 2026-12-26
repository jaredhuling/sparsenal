# Penalties whose rows are differences or single coefficients, solved as a
# graph with a further vertex at zero (GfFaceSolver, groupfused_face.h).

set.seed(20261224)
n <- 300
f1 <- factor(sample(8, n, TRUE), 1:8); f2 <- factor(sample(6, n, TRUE), 1:6)
z <- matrix(rnorm(n * 4), n); g <- matrix(rnorm(n * 5), n)
x <- scale(cbind(model.matrix(~ f1)[, -1], model.matrix(~ f2)[, -1], z, g, rnorm(n)), scale = FALSE)
all2 <- t(combn(6, 2))
D <- methods::as(cbind(Matrix::bdiag(fusion_matrix_1d(8)[, -1], graph_diff_matrix(all2, 6, seq(0.5, 2, length.out = 15))[, -1],
                                     Matrix::Diagonal(4), Matrix::Diagonal(x = 1:5 / 3)), 0), "CsparseMatrix")
id <- c(1:22, rep(23, 4), 24:28)
eta <- drop(scale(c(0, 0, 0, 1, 1, 1, -1, -1)[f1] + c(0, 1, 1, 0, 0, 1)[f2] + z %*% c(1, 1, 0, 0) + g[, 1], scale = FALSE))
y <- eta + rnorm(n); y <- y - mean(y)

test_that("combined terms are certified and minimize the stated objective", {
  a <- sparsenal(x, y, penalty = "groupfused", D = D, d.groups = id, nlambda = 12)
  expect_true(all(a$certified))
  w <- sqrt(tabulate(id)); k <- 7; b <- a$beta[, k]
  norms <- function(b) sqrt(as.numeric(rowsum(as.numeric(D %*% b)^2, id)))
  value <- function(b) sum((y - x %*% b)^2) / 2 + a$lambda[k] * sum(w * norms(b))
  expect_equal(value(b), a$objective[k], tolerance = 1e-10)
  # no coordinate or random direction lowers it
  for (d in c(split(diag(22), 1:22), lapply(1:20, function(i) rnorm(22)), list(b)))
    for (s in c(1e-4, -1e-4)) expect_gte(value(b + s * d), value(b) * (1 - 1e-12))
  # merged levels are equal exactly and dropped groups are exactly zero
  b1 <- a$beta[, 2]
  expect_lt(length(unique(c(0, b1[1:7]))), 8)
  expect_true(any(b1[17:21] == 0) || all(b1[13:16] == 0))
})

test_that("the previous solver gives the same fits", {
  new <- sparsenal(x, y, penalty = "groupfused", D = D, d.groups = id, nlambda = 8)
  old <- withr::with_envvar(c(SSNAL_NO_GF_FACE = "1"),
                            sparsenal(x, y, penalty = "groupfused", D = D, d.groups = id, lambda = new$lambda))
  expect_equal(new$objective, old$objective, tolerance = 1e-9)
})

test_that("Cox and MCP paths with combined terms are certified", {
  skip_if_not_installed("survival")
  s <- survival::Surv(rexp(n, exp(eta)), rbinom(n, 1, 0.7))
  for (pen in c("groupfused", "groupfusedmcp")) {
    a <- sparsenal(x, s, family = "cox", ties = "breslow", penalty = pen, D = D, d.groups = id, nlambda = 12)
    expect_true(all(a$certified))
    expect_true(all(a$diagnostics$general_solves == 0))
    expect_true(all(sparsenal(x, y, penalty = pen, D = D, d.groups = id, nlambda = 12)$certified))
  }
})

test_that("factors with many levels use the same solver", {
  K <- 25; f <- factor(sample(K, 500, TRUE), 1:K); e <- t(combn(K, 2))
  v <- scale(model.matrix(~ f)[, -1], scale = FALSE); u <- rep(c(0, 1, -1), length.out = K)[f] + rnorm(500)
  a <- sparsenal(v, u - mean(u), penalty = "groupfused", D = graph_diff_matrix(e, K)[, -1], d.groups = seq_len(nrow(e)), nlambda = 8)
  expect_true(all(a$certified))
})
