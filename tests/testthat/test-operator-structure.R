test_that("group thresholds agree with independent block searches", {
  set.seed(6121901)
  gid <- sample(rep(0:19, 1:20))
  s <- rnorm(length(gid))
  w <- runif(20, 0.3, 2)
  for (a in c(0, 1e-6, 0.35, 0.999, 1)) {
    if (a > 0) w[7] <- 0
    for (v in list(s, rev(s), s * 0, sign(s))) {
      ref <- vapply(seq_along(w), function(i)
        sparsenal:::sgl_block_lambda_max(v[gid == i - 1L], w[i], a), 0)
      expect_equal(sparsenal:::.lambda_max_sgl_from_grad(v, gid, w, a), max(ref), tolerance = 1e-10)
    }
  }
})

test_that("selection operators distinguish overlap from distinct unit rows", {
  D <- Matrix::sparseMatrix(i = c(1, 2, 3, 1), j = c(3, 1, 3, 2),
                            x = c(2, -1, 1, 0), dims = c(3, 5))
  expect_identical(sparsenal:::.selection_columns(D), c(3L, 1L, 3L))
  expect_null(sparsenal:::.robust_selection_D(D))
  N <- sparsenal:::.sparse_null_basis(D)
  expect_equal(as.matrix(N), diag(5)[, c(2, 4, 5)])
  expect_equal(ncol(sparsenal:::.sparse_null_basis(Matrix::Diagonal(5))), 0L)
  expect_null(sparsenal:::.selection_columns(D[c(1, 2), ] * 0))
  expect_null(sparsenal:::.selection_columns(fusion_matrix_1d(4)))
  E <- D[integer(), , drop = FALSE]
  expect_identical(sparsenal:::.robust_selection_D(E), integer())
  expect_null(sparsenal:::.robust_selection_columns(E))
})

test_that("a nested selection head satisfies the original block constraints", {
  # The two child norms are 5 and 12. After shrinking each by lambda,
  # their combined norm must be <= 2 lambda. The separate root needs 2.
  og <- overlap_group_matrix(list(1:4, 3:4, 1:2, 5L), 6)
  perm <- c(9, 4, 6, 2, 3, 8, 1, 7, 5)
  D <- og$D[perm, ]
  D@x[seq(1, length(D@x), 2)] <- -1
  gid <- og$d.groups[perm]
  w <- c(2, 1, 1, 1)
  b <- c(3, 4, 0, 12, 2, 7)
  exact <- (sqrt(34^2 + 8 * 169) - 34) / 4
  # Crossing and repeated-within-block selections cannot use the tree recursion.
  expect_null(sparsenal:::.selection_forest(c(1, 2, 2, 3), c(1, 1, 2, 2), 3, 2))
  expect_null(sparsenal:::.selection_forest(c(1, 1), c(1, 1), 1, 1))
  testthat::local_mocked_bindings(
    groupfused_lambda_max_ratio_cpp = function(...) stop("unexpected fallback"),
    .package = "sparsenal")
  head <- sparsenal:::lambda_max_groupfused(NULL, b, D, gid - 1L, w)
  expect_equal(head, 1.005 * exact, tolerance = 1e-10)
  fit <- sparsenal(NULL, b, penalty = "groupfused", D = D, d.groups = gid,
                   group.weights = w, lambda = exact * c(1.005, 0.98))
  expect_true(all(fit$certified))
  expect_equal(as.numeric(fit$beta[, 1]), c(rep(0, 5), 7), tolerance = 1e-6)
  expect_gt(abs(fit$beta[4, 2]), 0.01)
})

test_that("disconnected graph projections agree with a general basis", {
  D <- graph_diff_matrix(rbind(c(1, 2), c(2, 3), c(1, 3), c(4, 5)), 6)
  N <- sparsenal:::.sparse_null_basis(D)
  v <- c(1, 2, 6, 5, 9, -8)
  for (basis in list(N, N %*% (diag(3) + 1))) {
    solver <- sparsenal:::.genlasso_row_space_solver(D, basis)
    np <- solver$null_part(v)
    expect_equal(np, c(3, 3, 3, 7, 7, -8), tolerance = 1e-10)
    expect_equal(as.numeric(Matrix::crossprod(D, solver$solve(v))), v - np,
                 tolerance = 1e-10)
  }
})

test_that("weighted denoising projects in both coefficient and observation space", {
  D <- graph_diff_matrix(rbind(c(1, 3), c(2, 4), c(3, 5)), 6)
  N <- sparsenal:::.sparse_null_basis(D)
  w <- c(2, 5, 1, 3, 9, 0.5)
  y <- c(4, -1, 1, 4, 2, -3)
  st <- sparsenal:::.genlasso_gap_setup(NULL, y, D, 0, w)
  expect_null(st$Nmat)
  expect_equal(st$component_AN(y), qr.fitted(qr(sqrt(w) * as.matrix(N)), y))
  expect_equal(sparsenal:::.gl_null_part(st, y), qr.fitted(qr(as.matrix(N)), y))
  expect_null(sparsenal:::.component_projection(N, c(rep(1, 5), 0)))
  base <- sparsenal:::.gl_design_setup(NULL, y, 6, w)
  ref <- sparsenal:::.gl_operator_setup(base, D, 0, N = as.matrix(N))
  gap <- function(s) sparsenal:::.genlasso_gap_point(s, 2, y / 2, c(0, 1, -1), tol = 1e-8)
  expect_equal(gap(st), gap(ref), tolerance = 1e-10)
  h <- sparsenal:::lambda_max_groupfused(NULL, y, D, 0:2, c(1, 0, 2),
                                        with_rank = TRUE, weights = w)
  expect_equal(h$head$beta, c(27/12, -1, 27/12, 4, 27/12, -3))
  expect_equal(h$head$dual[2], 0)
  expect_equal(as.numeric(Matrix::crossprod(D, h$head$dual)), w * (y - h$head$beta))
})

test_that("a constrained candidate must pass the original KKT and gap tests", {
  D <- fusion_matrix_1d(4)
  y <- c(1, 2, 3, 4)
  h <- sparsenal:::lambda_max_groupfused(NULL, y, D, 0:2, rep(1, 3), with_rank = TRUE)
  check <- function(head, idx = 1L) sparsenal:::.groupfused_gap_certify(
    NULL, y, D, 0:2, rep(1, 3), h$lambda_max, matrix(y), 1, matrix(0, 3, 1),
    tol = 1e-6, head_zero = idx, head = head)
  expect_true(check(h$head)$head_used)
  expect_false(check(h$head, integer())$head_used)
  bad <- h$head
  bad$dual <- -bad$dual
  expect_false(check(bad)$head_used)
  testthat::local_mocked_bindings(.genlasso_gap_point = function(...)
    list(relative = 1e-5, bound = 1, objective = 1e5), .package = "sparsenal")
  expect_false(check(h$head)$head_used)
})

test_that("regression projects the design and coefficient spaces separately", {
  set.seed(667)
  D <- rbind(graph_diff_matrix(rbind(c(1, 2), c(3, 4), c(4, 5)), 7),
             Matrix::Diagonal(7)[2, , drop = FALSE])
  N <- sparsenal:::.sparse_null_basis(D)
  X <- matrix(rnorm(105), 15)
  X[, 7] <- X[, 6] + 0.1 * X[, 7]
  y <- rnorm(15)
  for (x in list(X, Matrix::Matrix(X, sparse = TRUE))) {
    base <- sparsenal:::.gl_design_setup(x, y, 7)
    st <- sparsenal:::.gl_operator_setup(base, D, 0)
    ref <- sparsenal:::.gl_operator_setup(base, D, 0, N = as.matrix(N))
    expect_null(st$qrN)
    expect_equal(st$AN, X %*% as.matrix(N))
    expect_equal(st$component_N(1:7), c(0,0,4,4,4,6,7))
    gap <- function(s) sparsenal:::.genlasso_gap_point(s, 2, y[1:7], 1:4, tol = 1e-8)
    expect_equal(gap(st), gap(ref), tolerance = 1e-10)
  }
})

test_that("group MCP face updates agree with independent block shrinkage", {
  # Orthogonal design, first pair fused, second below the MCP knot, last
  # past the knot. Interleave rows so membership cannot be inferred by runs.
  X <- diag(6)
  y <- c(0.1, -0.1, 1.5, 2, 6, 8)
  order <- c(5, 1, 4, 6, 3, 2)
  D <- X[order, ]
  gid <- rep(1:3, each = 2)[order]
  par <- sparsenal:::.ncg_par("mcp", D, gid, rep(1, 3), gamma = 3)
  for (b in list(c(0,0,.6,.8,6,8), c(0,0,6,8,6,8), rep(5,6))) {
    M <- sparsenal:::.ncg_majorant(par, drop(D %*% b), 1)
    z <- sparsenal:::.ncg_face_group(par, X, y, b, 1, M)
    scale <- pmax(0, 1 - M$r / sqrt(colSums(matrix(y^2, 2))))
    expect_equal(z$beta, y * rep(scale, each = 2), tolerance = 1e-9)
    expect_equal(z$beta + drop(crossprod(D, z$xi)), y, tolerance = 1e-9)
  }
})

test_that("Cox CV uses the same held-out scores with either product", {
  set.seed(6121902)
  x <- matrix(rnorm(80 * 12), 80)
  y <- cbind(time = rexp(80), status = rep(0:1, 40))
  fold <- sample(rep(1:4, 20))
  run <- function(m) cv.sparsenal(x, y, family = "cox", ties = "breslow", foldid = fold,
    type.measure = m, nlambda = 6, weights = seq(1, 2, length.out = 80),
    offset = x[, 2] / 10, strata = rep(1:2, each = 40))
  for (m in c("C", "deviance.lp", "deviance")) {
    native <- run(m)
    ref <- withr::with_envvar(c(SSNAL_CV_NATIVE_OVERHEAD = "0"),
      withr::with_options(list(sparsenal.lean = FALSE), run(m)))
    for (field in c("cvm", "cvsd", "index"))
      expect_equal(native[[field]], ref[[field]], tolerance = 1e-10)
  }
  y[, 2] <- as.numeric(fold == 1)
  expect_error(run("deviance.lp"), "training fold needs an event with positive weight")
})

test_that("crossing groups divide a shared score between the two blocks", {
  # After absorbing signs the norms are sqrt(9 + x^2) and
  # sqrt(9 + (8-x)^2). Their maximum is minimized at x = 4.
  D <- Matrix::sparseMatrix(i = 1:4, j = c(3, 2, 2, 1), x = c(-1, 1, -1, 1))
  id <- c(2L, 1L, 2L, 1L)
  w <- c(1, 1)
  s <- c(3, -8, -3)
  for (a in c(1, 1e-24, 1e24)) {
    value <- sparsenal:::.crossing_selection_head(a * s, D, id, w)
    expect_equal(value / a, 5, tolerance = 1e-10)
  }
  expect_null(sparsenal:::.crossing_selection_head(s, 2 * D, id, w))
  expect_length(sparsenal:::.selection_gauge_cpp(c(s, 1), c(3, 2, 2, 1), id, w), 0)
  expect_length(sparsenal:::.selection_gauge_cpp(s, c(3, 2, 2, 1), id, c(1, 2), 1L), 0)
  testthat::local_mocked_bindings(groupfused_lambda_max_ratio_cpp = function(...)
    stop("unexpected denoising solve"))
  expect_equal(sparsenal:::lambda_max_groupfused(NULL, s, D, id - 1L, w), 5 * 1.005)
})

test_that("weighted graph head agrees with exhaustive cuts after removing a bridge", {
  # Two triangles, parallel edges, a zero-weight bridge, an isolated vertex.
  u <- c(1, 2, 3, 1, 4, 5, 6, 2)
  v <- c(2, 3, 1, 2, 5, 6, 4, 4)
  a <- c(-2, 1, -3, 1, .5, 1, -1, 4)
  D <- Matrix::sparseMatrix(i = rep(1:8, 2), j = c(u, v), x = c(a, -a), dims = c(8, 7))
  gid <- c(3L, 1L, 4L, 5L, 8L, 7L, 6L, 2L)
  w <- c(.5, 0, 2, 1, 1.5, 2, 1, 3)
  y <- c(1, 5, -2, -2, 4, 10, 12)
  obs <- c(2, 1, 3, 1, 2, 1, 2)
  comp <- c(1, 1, 1, 2, 2, 2, 3)
  s <- obs * (y - ave(obs * y, comp, FUN = sum) / ave(obs, comp, FUN = sum))
  cuts <- vapply(1:126, function(k) {
    side <- as.logical(intToBits(k)[1:7])
    capacity <- sum(abs(a) * w[gid] * (side[u] != side[v]))
    if (capacity > 0) abs(sum(s[side])) / capacity else 0
  }, 0)
  testthat::local_mocked_bindings(groupfused_lambda_max_ratio_cpp = function(...)
    stop("unexpected denoising solve"))
  got <- sparsenal:::lambda_max_groupfused(NULL, y, D, gid - 1L, w, weights = obs)
  expect_equal(got, 1.005 * max(cuts), tolerance = 1e-9)
  gh <- sparsenal:::.groupfused_graph_head
  expect_null(gh(s, D, rep(1:4, 2), rep(1, 4)))
  expect_null(gh(s + 1, D, gid, rep(1, 8)))
  D[1, 1] <- -3
  expect_null(gh(s, D, gid, rep(1, 8)))
})

test_that("the selection certificate handles overlaps and checks proposed zeros", {
  # X = I. Both overlapping blocks share a zero coefficient, and only
  # the first block is active at lambda = 1. At lambda = 4 both vanish.
  X <- diag(3)
  y <- c(3, 0, .5)
  D <- Matrix::sparseMatrix(i = 1:4, j = c(1, 2, 2, 3), x = 1)
  B <- cbind(c(1e-10, 0, 0), c(2, 0, 1e-10))
  Z <- cbind(c(3, 0, 0, .5), c(1, 0, 0, .5))
  id <- c(0L, 0L, 1L, 1L)
  cert <- function(D, Z, B) sparsenal:::.selection_certify_cpp(
    X, y, D, id, c(1, 1), c(4, 1), B, Z, 1e-6, TRUE)
  out <- cert(D, Z, B)
  expect_equal(out$beta, cbind(c(0, 0, 0), c(2, 0, 0)))
  expect_equal(out$zeroed, c(1L, 1L))
  expect_lt(max(out$gap), 1e-12)
  expect_lt(max(out$parts), 1e-12)
  expect_length(cert(-D, Z, B), 0)
  expect_length(cert(D * 0, Z, B), 0)
  expect_length(cert(D, Z, B + .01), 0)
  testthat::local_mocked_bindings(.selection_certify_cpp = function(...) list())
  ref <- sparsenal:::.groupfused_gap_certify(X, y, D, id, c(1, 1), c(4, 1),
    B, c(1e-10, 1e-10), Z, 1e-6, exact_zero = TRUE, head_zero = 1L)
  expect_equal(out$beta, ref$beta)
  expect_equal(out$zeroed, ref$zeroed)
  expect_equal(out$parts, ref$parts, tolerance = 1e-12)
})
