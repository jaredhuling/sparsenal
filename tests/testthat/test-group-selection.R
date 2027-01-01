# A signed and scaled permutation is also a change of variables for the
# group penalty. Compare against the general path in the original units.
test_that("disjoint contrasts preserve the grouped objective and its certificates", {
  skip_if_not_installed("withr")
  set.seed(7260413)
  n <- 173L
  p <- 160L
  x <- matrix(rnorm(n * p), n)
  x[, 4] <- x[, 3]
  x[, 7] <- round(x[, 7])
  j <- sample.int(p)
  v <- runif(p, 0.5, 1.7) * rep(c(-1, 1), p / 2)
  D <- Matrix::sparseMatrix(i = seq_len(p), j = j, x = v)
  g <- sample(rep(seq_len(32), each = 5L))
  w <- runif(32L, 0.8, 2)
  obs <- runif(n, 0.25, 2)
  obs[1:3] <- 0
  off <- rnorm(n, sd = 0.2)
  eta <- off + 0.45 * x[, 1] - 0.3 * x[, 6]
  outcomes <- list(gaussian = eta + rnorm(n), binomial = rbinom(n, 1, plogis(eta)),
                   poisson = rpois(n, exp(eta)))
  grid <- c(12, 72, 24, 7)
  run <- function(fam, use, grid, control = list()) {
    withr::with_envvar(c(SPARSENAL_GROUP_SELECTION = use, SSNAL_GLM_GROUP_NEWTON = "1"),
      sparsenal(x, outcomes[[fam]], D = D, d.groups = g, group.weights = w,
                penalty = "groupfused", weights = obs, offset = off,
                family = fam, lambda = grid, control = control))
  }
  pred <- function(f) sweep(x %*% as.matrix(f$beta), 2L, f$a0, "+")
  for (fam in names(outcomes)) {
    fast <- run(fam, "1", grid)
    ref <- run(fam, "0", grid)
    expect_true(all(fast$certified) && all(ref$certified))
    expect_true(all(grepl("group-selection-newton", fast$diagnostics$solver_route)))
    expect_false(any(grepl("group-selection-newton", ref$diagnostics$solver_route)))
    expect_equal(fast$lambda, sort(grid, decreasing = TRUE), tolerance = 1e-12)
    expect_lt(max(abs(fast$objective / ref$objective - 1)), 1e-6)
    expect_lt(max(sqrt(colMeans((pred(fast) - pred(ref))^2))), 1e-4)
    if (fam == "gaussian") {
      expect_equal(fast$kkt, pmax(fast$kkt_stationarity, fast$kkt_complementarity,
                                  fast$kkt_feasibility), tolerance = 1e-9)
    } else {
      single <- run(fam, "1", grid[1])
      expect_true(all(single$certified))
      expect_lt(abs(single$objective / fast$objective[3] - 1), 1e-6)
    }
    custom <- run(fam, "1", grid, list(max_inner = 490L))
    expect_false(any(grepl("group-selection-newton", custom$diagnostics$solver_route)))
  }
})

test_that("a formula with groups and separate lasso terms fits the specified model", {
  skip_if_not_installed("withr")
  set.seed(18307691)
  n <- 235L
  cn <- paste0("v", seq_len(160))
  x <- matrix(rnorm(n * length(cn)), n, dimnames = list(NULL, cn))
  d <- data.frame(w = runif(n, 0.2, 1.5), offset_y = rnorm(n, sd = 0.3))
  d$y <- rbinom(n, 1, plogis(x[, 8] - x[, 9] + d$offset_y))
  d$block <- x
  idx <- sample.int(ncol(x))
  sets <- split(cn[idx[1:150]], rep(seq_len(30), each = 5))
  rest <- cn[idx[151:160]]
  groups <- integer(ncol(x))
  groups[idx] <- c(rep(seq_len(30), each = 5), 31:40)
  form <- y ~ group(sets) + lasso(rest) + offset(offset_y)
  fast <- withr::with_envvar(c(SPARSENAL_GROUP_SELECTION = "1", SSNAL_GLM_GROUP_NEWTON = "1"),
    sparsenal(form, data = d, weights = w, family = "binomial", nlambda = 9L,
              lambda.min.ratio = 0.05))
  ref <- sparsenal(x, d$y, weights = d$w, offset = d$offset_y, groups = groups,
                   penalty = "group", family = "binomial", lambda = fast$lambda)
  expect_true(all(fast$certified) && all(ref$certified))
  expect_true(all(grepl("group-selection-newton", fast$diagnostics$solver_route)))
  expect_identical(rownames(fast$beta), cn[idx])
  expect_lt(max(abs(fast$objective - ref$objective)), 1e-6)
  expect_equal(unname(as.matrix(fast$beta)[cn, , drop = FALSE]),
               unname(as.matrix(ref$beta)), tolerance = 1e-5)
  expect_equal(unname(predict(fast, d[1:5, ], type = "link")),
               unname(predict(ref, x[1:5, ], newoffset = d$offset_y[1:5], type = "link")),
               tolerance = 1e-5)
})

test_that("nonselection operators are left to the group fused solver", {
  p <- 150L
  id <- rep(0:29, each = 5)
  w <- rep(1, 30)
  x <- matrix(seq_len(p * 100L) / 100, 100)
  y <- seq_len(nrow(x))
  run <- function(D, weights = w) {
    sparsenal:::.group_selection_path(x, y, D, id, weights, c(20, 10, 2), 1e-6)
  }
  dup <- Matrix::sparseMatrix(i = seq_len(p), j = c(1, 1, 3:p), x = 1)
  edge <- Matrix::Diagonal(p) + Matrix::sparseMatrix(i = 1L, j = 2L, x = -1, dims = c(p, p))
  expect_null(run(dup))
  expect_null(run(edge))
  expect_null(run(Matrix::Diagonal(p), c(0, w[-1])))
  expect_null(run(Matrix::Diagonal(p, c(1e-10, rep(1, p - 1L)))))
})

test_that("groups and individual penalties on the same predictors give the sparse group lasso", {
  skip_if_not_installed("withr")
  set.seed(8319703)
  n <- 191L
  p <- 150L
  cn <- paste0("x", seq_len(p))
  x <- matrix(rnorm(n * p), n, dimnames = list(NULL, cn))
  g <- rep(seq_len(25), each = 6L)
  weight <- runif(max(g), 1, 2)
  sets <- unname(split(cn, g))
  cols <- sample(cn)
  d <- data.frame(w = runif(n, 0.5, 2), a = rnorm(n, sd = 0.2))
  d$w[1:4] <- 0
  d$predictors <- x
  eta <- d$a + 0.5 * x[, 1] - 0.25 * x[, 3]
  outcomes <- list(gaussian = eta + rnorm(n), binomial = rbinom(n, 1, plogis(eta)),
                   poisson = rpois(n, exp(eta)))
  form <- y ~ group(sets, weights = weight, multiplier = 0.7) +
    lasso(cols, multiplier = 0.3) + offset(a)
  grid <- c(0.6, 0.2, 0.09, 0.06)
  b <- function(f) as.matrix(f$beta)[cn, , drop = FALSE]
  for (fam in names(outcomes)) {
    d$y <- outcomes[[fam]]
    run <- function(flag) {
      withr::with_envvar(c(SPARSENAL_GROUP_SELECTION = flag),
        sparsenal(form, data = d, weights = w, family = fam, lambda = grid))
    }
    fast <- run("1")
    ref <- run("0")
    direct <- sparsenal(x, d$y, family = fam, weights = d$w, offset = d$a,
                        groups = g, group.weights = weight, alpha = 0.3,
                        penalty = "group", lambda = grid)
    expect_true(all(fast$certified) && all(ref$certified) && all(direct$certified))
    selection <- "sparse-group-selection-newton"
    expect_true(all(grepl(selection, fast$diagnostics$solver_route)))
    expect_false(any(grepl(selection, ref$diagnostics$solver_route)))
    for (f in list(ref, direct)) {
      expect_equal(as.numeric(fast$lambda), as.numeric(f$lambda), tolerance = 1e-10)
      expect_lt(max(abs(fast$objective - f$objective)), 1e-6)
      expect_lt(max(abs(b(fast) - b(f))), 1e-4)
      expect_lt(max(abs(fast$a0 - f$a0)), 1e-4)
    }
  }
})

test_that("signed selection rows recover both sets of sparse group multipliers", {
  skip_if_not_installed("withr")
  set.seed(61511071)
  n <- 175L
  p <- 132L
  x <- matrix(rnorm(n * p), n)
  y <- x[, 1] + rnorm(n)
  j <- rep(seq_len(p), 2L)
  id <- c(rep(1:22, each = 6L), 22 + seq_len(p))
  perm <- sample.int(length(j))
  key <- sample.int(max(id))
  v <- rep(runif(p, 0.4, 2), 2L) * sample(c(-1, 1), length(j), TRUE)
  w <- c(runif(22, 0.8, 1.9), rep(0.24, p))[order(key)]
  D <- Matrix::sparseMatrix(i = seq_along(perm), j = j[perm], x = v[perm])
  g <- key[id[perm]]
  run <- function(flag) {
    withr::with_envvar(c(SPARSENAL_GROUP_SELECTION = flag),
      sparsenal(x, y, D = D, penalty = "groupfused", d.groups = g,
                group.weights = w, lambda = c(90, 35, 10)))
  }
  fast <- run("1")
  ref <- run("0")
  expect_true(all(fast$certified) && all(ref$certified))
  expect_true(all(grepl("sparse-group-selection-newton", fast$diagnostics$solver_route)))
  expect_lt(max(abs(fast$objective / ref$objective - 1)), 1e-6)
  expect_lt(max(abs(x %*% (as.matrix(fast$beta) - as.matrix(ref$beta)))), 1e-4)
  expect_equal(fast$kkt, pmax(fast$kkt_stationarity, fast$kkt_complementarity,
                              fast$kkt_feasibility), tolerance = 1e-9)
  # Unequal singleton weights, unequal scales, missing or repeated columns,
  # and differences between columns require the general solver.
  bad <- function(cols = j, values = v, weights = w) {
    op <- Matrix::sparseMatrix(i = seq_along(perm), j = cols[perm],
                               x = values[perm], dims = c(2L * p, p))
    sparsenal:::.group_selection_path(x, y, op, g - 1L, weights,
                                      c(90, 35, 10), 1e-6)
  }
  expect_null(bad(weights = replace(w, key[23L], 0.5)))
  expect_null(bad(values = replace(v, 1L, v[1L] * 1.8)))
  expect_null(bad(cols = replace(j, p + 1L, 2L)))
  expect_null(bad(cols = replace(j, 2L, 1L)))
})
