test_that("group fusion recovers a bounded dual for the original wide regression", {
  skip_if_not_installed("withr")
  withr::local_envvar(c(SSNAL_NO_GF_FACE = "1"))   # the earlier engines
  set.seed(620)
  n <- 64L
  k <- 56L
  X <- matrix(rnorm(n*2*k), n)
  D <- Matrix::bdiag(fusion_matrix_1d(k), fusion_matrix_1d(k))
  id <- rep(seq_len(k-1L), 2L)
  # Different orientations, scales and block weights on the two chains.
  D <- Matrix::Diagonal(nrow(D), rep(c(-1, .75, 1.25), length.out = nrow(D))) %*% D
  D <- sparsenal:::.as_dgC_matrix(D)
  w <- rep(c(1, 1.4), length.out = k-1L)
  b <- rep(c(.1, -.1, -.2, 0), each = k/2)
  y <- drop(X %*% b) + rnorm(n, sd = .3)
  lambda <- sqrt(n)*c(80, 12, 5, .3)
  fit <- function(disable, budget = 500L) withr::with_envvar(
    c(SSNAL_NO_GF_PARTITION = disable, SSNAL_GF_BETA = NA_character_),
    sparsenal:::ssnal_groupfused_path_cpp(X, y, D, id-1L, w, lambda,
      1, 1e-6, budget, 500L, return_dual = TRUE, allow_nested = TRUE))
  f <- fit(NA_character_)
  ref <- fit("1")
  fast <- f$diagnostics$algorithms == "groupfused-partition"
  expect_true(fast[1])
  expect_false(any(ref$diagnostics$algorithms == "groupfused-partition"))
  expect_false(any(fit(NA_character_, 200L)$diagnostics$algorithms == "groupfused-partition"))
  expect_true(all(f$kkt < 1e-6))
  expect_true(all(ref$kkt < 1e-6))
  for (j in which(fast)) {
    z <- f$dual[, j]
    u <- as.numeric(D %*% f$beta[, j])
    r <- y - drop(X %*% f$beta[, j])
    norm <- function(v) sqrt(as.numeric(rowsum(v^2, id)))
    expect_lt(max(abs(drop(crossprod(X, r)) - as.numeric(Matrix::crossprod(D, z)))), 1e-5)
    expect_lte(max(norm(z) - lambda[j]*w), 1e-7)
    expect_lt(abs(sum(z*u) - lambda[j]*sum(w*norm(u))), 1e-6)
  }
  objective <- function(a) {
    u <- as.matrix(D %*% a$beta)
    .5*colSums((y - X %*% a$beta)^2) + lambda*colSums(w*sqrt(rowsum(u^2, id)))
  }
  expect_equal(objective(f), objective(ref), tolerance = 1e-5)
  expect_lt(max(abs(X %*% (f$beta - ref$beta))), 1e-4)
})

test_that("wide group paths retain full certification and reject ineligible graphs", {
  skip_if_not_installed("withr")
  withr::local_envvar(c(SSNAL_NO_GF_FACE = "1"))   # the earlier engines
  withr::local_envvar(c(SSNAL_NO_GF_PARTITION = NA_character_, SSNAL_GF_BETA = NA_character_))
  set.seed(2183)
  X <- matrix(rnorm(64*120), 64)
  D <- Matrix::bdiag(fusion_matrix_1d(60), fusion_matrix_1d(60))
  id <- rep(1:59, 2)
  y <- rnorm(64)
  fit <- function(d, weights = NULL) sparsenal(X, y, penalty = "groupfused",
    D = d, d.groups = id, group.weights = weights, lambda = c(400, 80, 30), tol = 1e-6)
  fast <- function(x) any(grepl("groupfused-partition", x$diagnostics$solver_route))
  f <- fit(D)
  expect_true(fast(f))
  expect_true(all(f$certified))
  expect_true(all(f$gap <= 1e-6))
  expect_false(fast(fit(D, c(0, rep(1, 58)))))
  D[2, ] <- D[1, ]
  expect_false(fast(fit(D)))
})

test_that("wide group fusion retries a failed certificate in coefficient space", {
  skip_if_not_installed("withr")
  withr::local_envvar(c(SSNAL_GF_BETA = NA_character_, SSNAL_GF_ACTIVE_CORRECTION = NA_character_))
  set.seed(7163)
  X <- matrix(rnorm(40*64), 40)
  y <- rnorm(40)
  D <- Matrix::bdiag(fusion_matrix_1d(32), fusion_matrix_1d(32))
  id <- rep(0:30, 2)
  w <- rep(1, 31)
  lam <- c(20, 8)
  r <- sparsenal:::ssnal_groupfused_path_cpp(X, y, D, id, w, lam,
    1, 1e-6, 500L, 500L, return_dual = TRUE, active_correction = TRUE)
  expect_true(all(r$diagnostics$algorithms == "groupfused-beta"))
  # Give the checker a failed point and a valid neighbor.
  beta <- r$beta
  beta[, 1] <- 0
  cert <- sparsenal:::.groupfused_gap_certify(X, y, D, id, w, lam, beta,
    c(Inf, r$kkt[2]), r$dual, 1e-6, eng = list(A = X, is_identity = FALSE,
      Xsparse = NULL, rank_deficient = FALSE))
  expect_true(cert$resolved[1])
  expect_true(all(cert$kkt <= 1e-6 & cert$gap <= 1e-6))
  expect_equal(cert$beta[, 2], r$beta[, 2])
})
