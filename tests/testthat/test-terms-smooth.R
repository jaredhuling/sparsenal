# A model whose only term is fuse(f) is a smoothing problem for the level means
# (.terms_smooth_path in R/terms-fit.R). The general solver is the reference.

smooth_data <- function(n, levels, seed) {
  set.seed(seed)
  t <- sample(rep_len(seq_len(levels), n))
  data.frame(t = t, u = cumsum(1 + (seq_len(levels) %% 3))[t], v = runif(n, 0.4, 2), y = 2 * abs(t / levels - 0.5) + rnorm(n, sd = 0.4))
}
general <- function(code) withr::with_envvar(c(SSNAL_TERMS_SMOOTH = "0"), code)
exact_route <- function(fit) all(grepl("fused1d-exact|trend-exact|intercept", fit$diagnostics$solver_route))

# Loss (mean) plus penalty, from the definition; the MCP has the concavity 1 / gamma
# in the units of the rows of D.
by_hand <- function(fit, d, x, w = rep(1, nrow(d))) {
  op <- fit$term_penalty
  vapply(seq_along(fit$lambda), function(l) {
    b <- as.matrix(fit$beta)[, l]; r <- abs(as.numeric(op$D %*% b)); s <- fit$lambda[l] * op$w
    pen <- if (is.null(fit$gamma)) s * r else ifelse(r <= fit$gamma * s, s * r - r^2 / (2 * fit$gamma), fit$gamma * s^2 / 2)
    sum(w * (d$y - fit$a0[l] - x %*% b)^2) / (2 * sum(w)) + sum(pen)
  }, 0)
}
design <- function(d, ref = 1L) { x <- outer(d$t, seq_len(max(d$t)), `==`) * 1; x[, -ref] }

test_that("a single fuse() term is solved exactly and matches the general solver", {
  d <- smooth_data(300, 40, 20270110L); x <- design(d)
  for (f in list(y ~ fuse(t), y ~ fuse(t, order = 2), y ~ fuse(u, order = 2))) for (wt in list(NULL, d$v)) {
    a <- sparsenal(f, data = d, weights = wt, nlambda = 15); b <- general(sparsenal(f, data = d, weights = wt, nlambda = 15))
    expect_true(exact_route(a), info = toString(unique(a$diagnostics$solver_route))); expect_false(any(grepl("exact", b$diagnostics$solver_route)))
    expect_true(all(a$certified))
    expect_identical(length(a$lambda), length(b$lambda))
    expect_equal(a$lambda, b$lambda, tolerance = 1e-6)
    expect_equal(rownames(a$beta), rownames(b$beta))
    oa <- by_hand(a, d, x, wt %||% rep(1, 300)); ob <- by_hand(b, d, x, wt %||% rep(1, 300))
    expect_lt(max(abs(oa - ob) / ob), 1e-6)
    expect_equal(a$objective, oa, tolerance = 1e-6)
    expect_equal(predict(a, d), predict(b, d), tolerance = 1e-3)
  }
})

test_that("the MCP has the same objective, and its solutions are stationary", {
  d <- smooth_data(400, 30, 20270111L); x <- design(d)
  for (f in list(y ~ fuse(t), y ~ fuse(t, order = 2))) {
    a <- sparsenal(f, data = d, penalty = "mcp", nlambda = 12); b <- general(sparsenal(f, data = d, penalty = "mcp", nlambda = 12))
    expect_true(all(a$certified))
    expect_equal(a$lambda, b$lambda[seq_along(a$lambda)], tolerance = 1e-6)
    expect_equal(a$objective, by_hand(a, d, x), tolerance = 1e-6)
    expect_equal(b$objective, by_hand(b, d, x), tolerance = 1e-6)
  }
})

test_that("levels without observations agree with the general solver", {
  d <- smooth_data(300, 40, 20270112L); x <- design(d)
  for (o in 1:2) for (gone in list(c(5, 6, 20), 40L, 1L)) {
    k <- !d$t %in% gone; e <- d[k, ]; xe <- x[k, ]
    term <- fuse(1:39, reference = TRUE, order = o)
    a <- sparsenal(xe, e$y, terms = term, nlambda = 10); b <- general(sparsenal(xe, e$y, terms = term, nlambda = 10))
    expect_true(exact_route(a), info = toString(unique(a$diagnostics$solver_route))); expect_true(all(a$certified))
    expect_equal(a$lambda, b$lambda[seq_along(a$lambda)], tolerance = 1e-5)
    oa <- by_hand(a, e, xe); ob <- by_hand(b, e, xe)[seq_along(oa)]
    expect_lt(max(abs(oa - ob) / ob), 1e-6)
  }
})

test_that("cross-validation, another reference level and other models work as before", {
  d <- smooth_data(200, 25, 20270113L)
  fold <- rep_len(1:5, 200)
  a <- cv.sparsenal(y ~ fuse(t, order = 2), data = d, foldid = fold, nlambda = 15)
  b <- general(cv.sparsenal(y ~ fuse(t, order = 2), data = d, foldid = fold, nlambda = 15))
  k <- seq_len(min(length(a$cvm), length(b$cvm)))
  expect_equal(a$cvm[k], b$cvm[k], tolerance = 1e-4)
  d$g <- factor(d$t, levels = 1:25, ordered = TRUE)
  r <- sparsenal(y ~ fuse(g, reference = "9"), data = d, nlambda = 8)
  f <- sparsenal(y ~ fuse(g), data = d, nlambda = 8)
  expect_true(exact_route(r), info = toString(unique(r$diagnostics$solver_route)))
  expect_equal(unname(predict(r, d)), unname(predict(f, d)), tolerance = 1e-6)
  for (m in list(y ~ fuse(t) + v, y ~ fuse(t, order = 3), y ~ fuse(g, direction = "increasing")))
    expect_false(any(grepl("fused1d-exact|trend-exact", suppressMessages(sparsenal(m, data = d, nlambda = 4))$diagnostics$solver_route)))
})
