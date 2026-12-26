test_that("graph summaries identify regions, boundaries, and isolated vertices", {
  z <- structure_summary(c(a = 1, b = 1, c = 3, island = 8),
                         edges = rbind(c(1, 2), c(2, 3)))
  expect_s3_class(z, "sparsenal_structure")
  expect_identical(z$kind, "graph")
  expect_identical(z$vertices$component, c(1L, 1L, 2L, 3L))
  expect_equal(z$components$size, c(2, 1, 1))
  expect_equal(z$edges$difference, c(0, 2))
  expect_equal(z$edges$boundary, c(FALSE, TRUE))
  expect_equal(z$vertices$label, c("a", "b", "c", "island"))
  expect_output(print(z), "3 connected regions")
})

test_that("transitive regions expose drift and internal above-tolerance edges", {
  b <- c(0, 0.06, 0.12)
  z <- structure_summary(b, edges = rbind(c(1, 2), c(2, 3), c(1, 3)), tol = 0.1)
  expect_equal(z$vertices$component, rep(1, 3))
  expect_equal(z$components$range, 0.12)
  expect_true(z$components$range_exceeds_tolerance)
  expect_equal(z$edges$above_tolerance, c(FALSE, FALSE, TRUE))
  expect_false(any(z$edges$boundary))
  expect_equal(z$components$internal_above_tolerance, 1)
  expect_equal(z$edges$status[3], "internal contrast above tolerance")
})

test_that("edge scaling, orientation and order do not change regions", {
  b <- c(0, 0.03, 1, 1.02, 9)
  e <- rbind(c(1, 2), c(2, 3), c(3, 4), c(1, 4))
  a <- structure_summary(b, edges = e, tol = 0.05)
  z <- structure_summary(b, edges = e, weights = c(1e-100, 1e100, 4, 0.2), tol = 0.05)
  rev <- structure_summary(b, edges = e[4:1, 2:1], tol = 0.05)
  expect_equal(z$vertices$component, a$vertices$component)
  expect_equal(rev$vertices$component, a$vertices$component)
  expect_equal(z$edges$weighted_difference,
               z$edges$difference * c(1e-100, 1e100, 4, 0.2))
  inferred <- structure_summary(b, D = graph_diff_matrix(e, 5, c(2, 3, 4, 5)), tol = 0.05)
  expect_equal(inferred$vertices$component, a$vertices$component)
  expect_equal(inferred$edges$weight, c(2, 3, 4, 5))
})

test_that("zero edges, self-loops, duplicate edges and lost topology are explicit", {
  e <- rbind(c(1, 2), c(2, 3), c(2, 2), c(1, 2))
  w <- c(1, 0, 4, 2)
  z <- structure_summary(c(1, 1, 1, 1), edges = e, weights = w)
  expect_equal(z$vertices$component, c(1, 1, 2, 3))
  expect_equal(z$edges$weight, w)
  expect_equal(z$edges$eligible, c(TRUE, FALSE, FALSE, TRUE))
  expect_equal(z$edges$connects, c(TRUE, FALSE, FALSE, TRUE))
  lost <- structure_summary(rep(1, 4), D = graph_diff_matrix(e, 4, w))
  expect_true(all(is.na(lost$edges$from[2:3])))
  expect_equal(lost$vertices$component, z$vertices$component)
  one <- structure_summary(5, edges = matrix(c(1, 1), 1), weights = 4)
  expect_equal(one$components$size, 1)
  expect_equal(one$edges$weight, 4)
  expect_false(one$edges$eligible)
  zero <- structure_summary(rep(1, 3), D = matrix(0, 2, 3))
  expect_identical(zero$kind, "contrasts")
  expect_null(zero$components)
})

test_that("general operators show actual contrasts without inventing regions", {
  D <- trendfilter_matrix(6, 2)
  z <- structure_summary(1:6, D = D)
  expect_identical(z$kind, "contrasts")
  expect_null(z$components)
  expect_null(z$edges)
  expect_true(all(is.na(z$vertices$component)))
  expect_equal(z$contrasts$contrast, rep(0, 4))
  expect_equal(z$contrasts$row_scale, rep(2, 4))
  b <- c(0, 1, 4, 4, 5, 6)
  z <- structure_summary(b, D = D, tol = 0.1)
  expect_equal(z$contrasts$contrast, diff(b, differences = 2))
  changed <- structure_summary(b, D = Matrix::Diagonal(4, c(-2, 4, 1e-100, 1e100)) %*% D, tol = 0.1)
  expect_equal(changed$contrasts$active, z$contrasts$active)
  expect_equal(abs(changed$contrasts$normalized_contrast), abs(z$contrasts$normalized_contrast))
  mixed <- rbind(as.matrix(fusion_matrix_1d(3)), c(1, 0, 0))
  expect_identical(structure_summary(c(1, 1, 1), D = mixed)$kind, "contrasts")
})

test_that("relative tolerances are local and stored separately from certification", {
  z <- structure_summary(c(100, 101, 1e8), D = fusion_matrix_1d(3), tol = 0, relative_tol = 0.01)
  expect_equal(z$edges$threshold, c(1.01, 1e6))
  expect_equal(z$vertices$component, c(1, 1, 2))
  expect_equal(z$tolerance, list(absolute = 0, relative = 0.01))
  expect_true(is.na(z$selection$certified))
})

test_that("path selection reports the exact selected column and CV rule", {
  fit <- structure(list(beta = cbind(c(1,1,1), c(1,1,2), c(1,2,3)),
    lambda = c(10, 2, 0.1), D = fusion_matrix_1d(3), family = "poisson",
    penalty = "genmcp", certified = c(TRUE, FALSE, TRUE), kkt = c(0, 1e-2, 0)), class = "sparsenal")
  expect_error(structure_summary(fit), "Choose one s")
  z <- structure_summary(fit, s = 1.8)
  expect_equal(z$vertices$coefficient, c(1, 1, 2))
  expect_equal(z$selection$requested, 1.8)
  expect_equal(z$selection$lambda, 2)
  expect_identical(z$selection$index, 2L)
  expect_false(z$selection$certified)
  expect_equal(z$selection$residual, 1e-2)
  expect_identical(z$structure_source, "stored fit operator")
  cv <- structure(list(sparsenal.fit = fit, lambda.1se = 2, lambda.min = 0.1), class = "cv.sparsenal")
  expect_equal(structure_summary(cv)$selection$requested, "lambda.1se")
  expect_equal(structure_summary(cv)$selection$lambda, 2)
  expect_equal(structure_summary(cv, s = "lambda.min")$selection$lambda, 0.1)
  expect_error(structure_summary(cv, s = c("lambda.min", "lambda.1se")), "Choose one")
  expect_error(structure_summary(fit, s = c(1, 2)), "s must")
  expect_error(structure_summary(fit, s = 0), "positive")
})

test_that("union-find matches an independent graph reachability reference", {
  set.seed(161015)
  for (iter in seq_len(30)) {
    p <- 15L
    e <- matrix(sample.int(p, 60, replace = TRUE), ncol = 2)
    b <- sample(c(0, 0.04, 0.08, 1), p, replace = TRUE)
    w <- sample(c(0, 1, 3), nrow(e), replace = TRUE)
    z <- structure_summary(b, edges = e, weights = w, tol = 0.05)
    adj <- diag(TRUE, p)
    keep <- w > 0 & abs(b[e[, 1]] - b[e[, 2]]) <= 0.05
    for (j in which(keep)) { adj[e[j,1],e[j,2]] <- TRUE; adj[e[j,2],e[j,1]] <- TRUE }
    for (k in seq_len(p)) adj <- adj | outer(adj[, k], adj[k, ], "&")
    expect_equal(outer(z$vertices$component, z$vertices$component, "=="), adj)
  }
})

test_that("structure summaries validate coordinates, values, and overrides", {
  D <- fusion_matrix_1d(3)
  for (bad in list(NA_real_, Inf, c(1, 2), -1, "1", 1+0i)) {
    expect_error(structure_summary(1:3, D = D, tol = bad), "tol must")
    expect_error(structure_summary(1:3, D = D, relative_tol = bad), "relative_tol must")
  }
  expect_error(structure_summary(c(1, NA, 3), D = D), "finite")
  expect_error(structure_summary(numeric(), D = D), "nonempty")
  expect_error(structure_summary(1:3), "Supply D")
  expect_error(structure_summary(1:3, D = matrix(1, 2, 2)), "one column")
  expect_error(structure_summary(1:3, D = matrix(Inf, 1, 3)), "finite")
  expect_error(structure_summary(1:3, D = D, weights = 1), "requires edges")
  expect_error(structure_summary(1:3, D = D, labels = "a"), "labels must")
  expect_error(structure_summary(1:3, D = D, edges = rbind(c(2,1), c(3,2))), "reproduce D")
  expect_error(structure_summary(1:3, D = D, s = 1), "only to fitted")
  expect_error(structure_summary(c(-1e308, 1e308), D = fusion_matrix_1d(2)), "overflow")
})

test_that("summaries retain sparse scale and describe public fitted coefficients", {
  n <- 10000L
  z <- structure_summary(rep(1, n), D = fusion_matrix_1d(n))
  expect_equal(nrow(z$components), 1)
  expect_equal(z$components$size, n)
  expect_equal(nrow(z$terms), 2 * (n - 1))
  expect_lt(as.numeric(object.size(z)), 6e6)
  set.seed(151016)
  x <- matrix(rnorm(30 * 4), 30, 4)
  fit <- sparsenal(x, as.numeric(x %*% c(1, 1, 2, 2)), penalty = "genlasso",
                   D = fusion_matrix_1d(4), lambda = c(2, 0.5), tol = 1e-8,
                   control = list(fdev = 0, devmax = 2))
  z <- structure_summary(fit, s = 0.5)
  expect_equal(z$vertices$coefficient, as.numeric(fit$beta[, 2]))
  expect_equal(z$contrasts$contrast, as.numeric(fit$D %*% fit$beta[, 2]))
  expect_identical(z$selection$certified, fit$certified[2])
})
