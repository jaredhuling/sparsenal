# Models with terms (R/terms.R, R/terms-fit.R).
terms_data <- function(n = 200) {
  set.seed(20261223)
  f <- factor(sample(1:6, n, TRUE), levels = 1:6)
  z <- matrix(rnorm(n * 9), n) %*% diag(rep(c(1, 3, 0.4), 3)); colnames(z) <- paste0("z", 1:9)
  x <- cbind(stats::model.matrix(~ f)[, -1], z)
  eta <- c(0, 0, 0, 1, 1, 1)[f] + z[, 1] - 0.3 * z[, 2] + 0.8 * z[, 3]
  eta <- eta - mean(eta)
  list(x = x, z = z, n = n, eta = eta,
       y = list(gaussian = eta + rnorm(n), binomial = rbinom(n, 1, stats::plogis(eta)), poisson = rpois(n, exp(eta / 2)),
                cox = cbind(time = rexp(n, exp(eta)), status = rbinom(n, 1, 0.7))))
}

# Noise levels of the blocks id of D, by the definition in ?penalty_terms.
noise_level <- function(x, D, id = seq_len(nrow(D)), w = rep(1, nrow(x))) {
  D <- as.matrix(D); w <- w / mean(w)
  x <- sqrt(w) * sweep(x, 2, colSums(w * x) / sum(w))
  s <- svd(D, nv = ncol(D)); on <- which(s$d > 1e-9 * s$d[1])
  N <- s$v[, setdiff(seq_len(ncol(D)), on), drop = FALSE]
  if (ncol(N)) x <- stats::lm.fit(x %*% N, x)$residuals
  z <- x %*% s$v[, on] %*% diag(1 / s$d[on], length(on)) %*% t(s$u[, on])
  unname(sqrt(drop(rowsum(colMeans(z^2), id))))
}

test_that("one term reproduces the penalty that it describes", {
  d <- terms_data()
  overlapping <- list(1:4, 4:7, 7:9)
  for (family in names(d$y)) for (penalty in c("lasso", "mcp")) {
    y <- d$y[[family]]
    fit <- function(...) do.call(sparsenal, c(list(d$z, y, family = family), if (penalty == "mcp") list(gamma = 3), list(...)))
    grouped <- if (penalty == "lasso") "group" else "groupmcp"
    same <- function(term, ...) {
      a <- fit(penalty = penalty, terms = term, nlambda = 8, lambda.min.ratio = 0.05)
      b <- fit(lambda = a$lambda, ...)
      expect_true(all(a$certified))
      expect_equal(unname(a$beta), unname(b$beta), tolerance = 1e-4)
      if (family != "cox") expect_equal(a$a0, b$a0, tolerance = 1e-4)
      expect_equal(a$objective, b$objective, tolerance = 1e-9)
    }
    same(lasso(colnames(d$z)), penalty = penalty)
    same(list(group(list(1:3, 4:6, 7:9))), penalty = grouped, groups = rep(1:3, each = 3))
    same(group(overlapping), penalty = grouped, groups = overlapping)
    same(hierarchy(overlapping, weights = sqrt(lengths(overlapping))), penalty = grouped, groups = overlapping, overlap = "direct")
    same(group(overlapping, weights = sqrt(lengths(overlapping)), overlap = "direct"), penalty = grouped, groups = overlapping, overlap = "direct")
  }
})

test_that("the default weights of overlapping blocks are the documented ones and keep the path of a single term", {
  d <- terms_data(); x <- d$x; y <- d$y$gaussian
  sets <- list(1:6, 1:3, 4:6, 2:3)
  m <- c(2, 3, 3, 2, 2, 2)              # the number of blocks that contain each column
  noise <- vapply(sets, function(g) sqrt(sum(1 / m[g]^2)), 0)
  w <- sqrt(lengths(sets)); w <- w * sum(noise) / sum(w)
  others <- lasso(7:ncol(x))
  direct <- function(groups, ...) group(groups, overlap = "direct", ...)
  for (blocks in list(hierarchy, direct)) for (penalty in c("lasso", "mcp")) {
    a <- sparsenal(x, y, terms = list(blocks(sets), others), penalty = penalty, nlambda = 8)
    b <- sparsenal(x, y, terms = list(blocks(sets, weights = w), others), penalty = penalty, lambda = a$lambda)
    expect_equal(a$beta, b$beta, tolerance = 1e-10)
    a <- sparsenal(x[, 1:6], y, terms = blocks(sets), penalty = penalty, nlambda = 8)
    b <- sparsenal(x[, 1:6], y, terms = blocks(sets, weights = sqrt(lengths(sets))), penalty = penalty, nlambda = 8)
    expect_equal(a$beta, b$beta, tolerance = 1e-5)
    expect_equal(a$lambda * sum(noise) / sum(sqrt(lengths(sets))), b$lambda, tolerance = 1e-8)
  }
  apart <- list(1:3, 4:6)               # without overlap the term is a group term
  a <- sparsenal(x, y, terms = list(hierarchy(apart), others), nlambda = 8)
  b <- sparsenal(x, y, terms = list(group(apart), others), lambda = a$lambda)
  expect_equal(a$beta, b$beta, tolerance = 1e-6)
})

test_that("a model with several terms minimizes the documented objective", {
  d <- terms_data(); x <- d$x; n <- d$n
  s <- sqrt(colMeans(scale(x, scale = FALSE)^2))
  above <- outer(as.integer(apply(cbind(x[, 1:5] == 0, x[, 1:5]), 1, function(v) if (any(v[6:10] == 1)) which(v[6:10] == 1) + 1 else 1)), 2:6, ">=")
  v <- sqrt(colMeans(above) * (1 - colMeans(above)))     # sd of the indicator of a higher level
  expect_equal(noise_level(x[, 1:5], graph_diff_matrix(cbind(1:5, 2:6), 6)[, -1]), v)
  terms <- list(fuse(1:5, reference = "f1"), lasso(paste0("z", 1:3), multiplier = 2), group(list(9:11, 12:14)))
  rho <- function(t, l, k) if (all(k == 0)) l * t else ifelse(t <= l / k, l * t - k * t^2 / 2, l^2 / (2 * k))
  for (family in c("gaussian", "binomial", "cox")) for (penalty in c("lasso", "mcp")) {
    y <- d$y[[family]]
    fit <- do.call(sparsenal, c(list(x, y, family = family, penalty = penalty), if (penalty == "mcp") list(gamma = 3),
                                list(terms = terms, nlambda = 8, lambda.min.ratio = 0.05)))
    expect_true(all(fit$certified))
    k <- if (penalty == "lasso") 0 else if (family == "binomial") 1 / fit$gamma_effective else 1 / 3
    hand <- function(a0, b, l) {
      e <- a0 + drop(x %*% b); u <- s * b
      loss <- switch(family, gaussian = mean((y - e)^2) / 2, binomial = mean(log1p(exp(e)) - y * e),
        cox = sum(vapply(which(y[, 2] == 1), function(i) log(sum(exp(e[y[, 1] >= y[i, 1]]))) - e[i], 0)) / n)
      loss + sum(rho(abs(diff(c(0, b[1:5]))), v * l, k * v^2)) + sum(rho(abs(u[6:8]), 2 * l, k)) +
        rho(sqrt(sum(u[9:11]^2)), sqrt(3) * l, k) + rho(sqrt(sum(u[12:14]^2)), sqrt(3) * l, k)
    }
    for (l in c(3, 6)) {
      a0 <- if (family == "cox") 0 else fit$a0[l]
      value <- hand(a0, fit$beta[, l], fit$lambda[l])
      expect_equal(value, fit$objective[l], tolerance = 1e-10)
      worse <- replicate(40, hand(a0, fit$beta[, l] + 1e-3 * rnorm(14) * rbinom(14, 1, 0.4), fit$lambda[l]))
      expect_true(all(worse > value))
    }
  }
})

test_that("fuse() gives the differences of adjacent, all and neighboring coefficients", {
  d <- terms_data(); y <- d$y$gaussian; x <- d$x
  xc <- scale(x, scale = FALSE)
  by_hand <- function(fit, D, id = seq_len(nrow(D))) {
    on <- colSums(D != 0) > 0
    w <- noise_level(xc[, on], D[, on], id)
    D <- rbind(D, diag(sqrt(colMeans(xc^2)))[6:14, ])
    hand <- sparsenal(xc, y - mean(y), penalty = "groupfused", D = D, d.groups = c(id, max(id) + 1:9),
                      group.weights = c(w, rep(1, 9)), lambda = d$n * fit$lambda)
    expect_equal(unname(fit$beta), unname(hand$beta), tolerance = 1e-5)
  }
  z <- lasso(6:14)
  path <- function(term) sparsenal(x, y, terms = list(term, z), nlambda = 8, lambda.min.ratio = 0.05)
  pad <- function(D) cbind(as.matrix(D), matrix(0, nrow(D), 9))
  levels6 <- function(E) pad(graph_diff_matrix(E, 6)[, -1])
  by_hand(path(fuse(1:5, reference = TRUE)), levels6(cbind(1:5, 2:6)))
  by_hand(path(fuse(1:5, "all", reference = TRUE)), levels6(t(utils::combn(6, 2))))
  E <- cbind(c("f1", "f2", "f6"), c("f3", "f4", "f5")); E <- rbind(E, c("f2", "f1"), c("f4", "f5"))
  by_hand(path(fuse(1:5, E, reference = "f1")), levels6(cbind(c(1, 2, 6, 2, 4), c(3, 4, 5, 1, 5))))
  by_hand(path(fuse(paste0("f", 2:6), order = 2)), pad(trendfilter_matrix(5, 2)))
  # two coefficients in each of two units
  units <- list(a = c(1, 3), b = c(2, 4))
  D <- pad(rbind(c(-1, 1, 0, 0, 0), c(0, 0, -1, 1, 0)))
  x5 <- list(fuse(units), z, lasso(5, weights = 0))
  apart <- sparsenal(x, y, terms = x5, nlambda = 8, lambda.min.ratio = 0.05)
  by_hand(apart, D)
  x5[[1]] <- fuse(units, joint = TRUE)
  by_hand(sparsenal(x, y, terms = x5, nlambda = 8, lambda.min.ratio = 0.05), D, c(1, 1))
  # weights of the analyst, and the original scale, use no noise level
  f <- fuse(1:5, reference = TRUE)
  given <- sparsenal(x, y, terms = list(fuse(1:5, reference = TRUE, weights = rep(1, 5)), z), lambda = c(0.1, 0.05))
  raw <- function(term) sparsenal(x, y, terms = list(term, z), standardize = FALSE, lambda = c(0.1, 0.05))$beta
  expect_equal(raw(f), raw(fuse(1:5, reference = TRUE, weights = rep(1, 5))))
  expect_gt(max(abs(given$beta - sparsenal(x, y, terms = list(f, z), lambda = c(0.1, 0.05))$beta)), 1e-3)
})

test_that("default weights of fuse() equal the noise levels of the differences", {
  weights <- function(term, x, w = NULL, mcp = FALSE) {
    s <- standardize_inputs(x, numeric(nrow(x)), TRUE, w)
    X <- sweep(x, 2, as.numeric(s$center))
    .resolve_terms(term, colnames(x), ncol(x), as.numeric(s$scale), X, w, TRUE, "penalized", mcp)
  }
  set.seed(20261230)
  n <- 120; f <- factor(sample(1:9, n, TRUE, prob = 1 / (1:9)), levels = 1:9)
  x <- stats::model.matrix(~ f)[, -1]; z <- matrix(rnorm(n * 8), n)
  w <- rep(1:3, length.out = n); w <- w / mean(w)
  grid <- rbind(cbind(1:6, 4:9), cbind(c(1, 2, 4, 5, 7, 8), c(2, 3, 5, 6, 8, 9)))
  for (E in list(cbind(1:8, 2:9), t(utils::combn(9, 2)), grid)) for (wt in list(NULL, w)) {
    D <- graph_diff_matrix(E, 9)[, -1]
    expect_equal(weights(fuse(1:8, E, reference = TRUE), x, wt)$w, noise_level(x, D, w = wt %||% rep(1, n)), tolerance = 1e-9)
  }
  # columns without a reference level: the free direction is removed first
  expect_equal(weights(fuse(1:8, "all"), z)$w, noise_level(z, graph_diff_matrix(t(utils::combn(8, 2)), 8)), tolerance = 1e-9)
  expect_equal(weights(fuse(1:8, order = 3), z)$w, noise_level(z, trendfilter_matrix(8, 3)), tolerance = 1e-9)
  wide <- z[1:6, ]                                          # fewer observations than coefficients
  expect_equal(weights(fuse(1:8, order = 2), wide)$w, pmax(noise_level(wide, trendfilter_matrix(8, 2)),
               max(noise_level(wide, trendfilter_matrix(8, 2))) / sqrt(6)), tolerance = 1e-8)
  # with the MCP, a row and its weight are scaled together
  a <- weights(fuse(1:8, reference = TRUE), x, mcp = TRUE); b <- weights(fuse(1:8, reference = TRUE), x)
  expect_equal(a$w, rep(1, 8)); expect_equal(as.matrix(a$D), b$w * as.matrix(b$D))
  # a level without observations has a positive weight
  x0 <- x; x0[, 4] <- 0
  expect_true(all(weights(fuse(1:8, reference = TRUE), x0)$w > 0))
  expect_true(all(sparsenal(x0, z[, 1], terms = fuse(1:8, "all", reference = TRUE), penalty = "mcp", nlambda = 5)$certified))
})

test_that("hierarchy() selects an interaction only with both main effects", {
  set.seed(20261224)
  n <- 150; m <- matrix(rnorm(n * 6), n, dimnames = list(NULL, letters[1:6]))
  E <- t(utils::combn(letters[1:6], 2))
  inter <- m[, E[, 1]] * m[, E[, 2]]; colnames(inter) <- paste(E[, 1], E[, 2], sep = ":")
  x <- cbind(m, inter)
  y <- m[, 1] + m[, 2] + 1.5 * inter[, "a:b"] + inter[, "c:d"] + rnorm(n)
  term <- hierarchy(main = letters[1:6], interactions = colnames(inter), parents = E)
  for (penalty in c("lasso", "mcp")) {
    fit <- sparsenal(x, y, terms = term, penalty = penalty, nlambda = 20, lambda.min.ratio = 0.02)
    expect_true(all(fit$certified))
    on <- fit$beta != 0
    expect_true(any(on[colnames(inter), ]))
    for (i in seq_len(nrow(E))) expect_false(any(on[colnames(inter)[i], ] & !(on[E[i, 1], ] & on[E[i, 2], ])))
  }
  blocks <- c(lapply(1:6, function(j) c(j, 6 + which(E[, 1] == letters[j] | E[, 2] == letters[j]))), as.list(7:21))
  # each interaction is in three blocks, so the default weights are sqrt(size) times a constant below 1
  constant <- (6 * sqrt(1 + 5 / 9) + 15 / 3) / (6 * sqrt(6) + 15)
  direct <- sparsenal(x, y, penalty = "groupmcp", groups = blocks, overlap = "direct", gamma = 3, lambda = fit$lambda * constant)
  expect_equal(unname(fit$beta), unname(direct$beta), tolerance = 1e-5)
})

test_that("columns in no term are free or penalized one at a time, and are named once", {
  d <- terms_data(); y <- d$y$gaussian
  term <- fuse(1:5, reference = TRUE)
  expect_message(fit <- sparsenal(d$x, y, terms = term, other = "unpenalized", nlambda = 5), "9 column\\(s\\) in no term, not penalized: z1, z2")
  free <- stats::lm.fit(cbind(1, d$z), y)$coefficients
  expect_equal(unname(fit$beta[6:14, 1]), unname(free[-1]), tolerance = 1e-5)
  expect_message(fit <- sparsenal(d$x, y, terms = term, nlambda = 5), "9 column\\(s\\) in no term, penalized one at a time")
  both <- sparsenal(d$x, y, terms = list(term, lasso(6:14)), lambda = fit$lambda)
  expect_equal(fit$beta, both$beta)
  suppressMessages({
    expect_equal(sparsenal(d$x, y, terms = term, other = "penalized", lambda = fit$lambda)$beta, both$beta)
    cox <- function(...) sparsenal(d$x, d$y$cox, family = "cox", ties = "breslow", nlambda = 5, ...)
    expect_equal(cox(terms = term)$beta, cox(terms = list(term, lasso(6:14)))$beta)
    cv <- cv.sparsenal(d$x, y, terms = term, nfolds = 3, nlambda = 5)
    expect_identical(cv$sparsenal.fit$other, "penalized")
  })
  shown <- 0
  withCallingHandlers(cv.sparsenal(d$x, y, terms = term, nfolds = 3, nlambda = 5),
                      message = function(m) { shown <<- shown + 1; invokeRestart("muffleMessage") })
  expect_identical(shown, 1)
})

test_that("cross-validation fits the terms on each training sample", {
  d <- terms_data(); fold <- rep(1:4, length.out = d$n)
  terms <- list(fuse(1:5, reference = TRUE), group(list(6:8, 9:11, 12:14)))
  for (family in c("gaussian", "binomial")) for (penalty in c("lasso", "mcp")) {
    y <- d$y[[family]]
    cv <- cv.sparsenal(d$x, y, family = family, penalty = penalty, terms = terms, foldid = fold, nlambda = 8,
                       lambda.min.ratio = 0.05)
    loss <- sapply(1:4, function(k) {
      fit <- sparsenal(d$x[fold != k, ], y[fold != k], family = family, penalty = penalty, terms = terms, lambda = cv$lambda)
      e <- sweep(d$x[fold == k, ] %*% fit$beta, 2, fit$a0, "+"); yk <- y[fold == k]
      if (family == "gaussian") colMeans((yk - e)^2) else colMeans(2 * (log1p(exp(e)) - yk * e))
    })
    expect_equal(cv$cvm[-1], rowMeans(loss)[-1], tolerance = 1e-5)   # the first fit is zero (test-cv-jump.R)
    at <- match(cv$lambda.min, cv$lambda)
    expect_equal(as.numeric(predict(cv, d$x[1:3, ], s = "lambda.min")),
                 as.numeric(cv$sparsenal.fit$a0[at] + d$x[1:3, ] %*% cv$sparsenal.fit$beta[, at]))
  }
  cox <- cv.sparsenal(d$x, d$y$cox, family = "cox", ties = "breslow", terms = terms, foldid = fold, nlambda = 8, lambda.min.ratio = 0.05)
  expect_true(all(is.finite(cox$cvm)))
})

test_that("observation weights equal repeated rows, and offsets enter the predictor", {
  d <- terms_data(120); w <- rep(1:3, 40); rows <- rep(1:120, w)
  terms <- list(fuse(1:5, reference = TRUE), lasso(6:14))
  off <- d$z[, 5] / 5
  for (family in c("gaussian", "poisson")) for (penalty in c("lasso", "mcp")) {
    y <- d$y[[family]]
    a <- sparsenal(d$x, y, family = family, penalty = penalty, terms = terms, weights = w, offset = off, nlambda = 6,
                   lambda.min.ratio = 0.05)
    b <- sparsenal(d$x[rows, ], y[rows], family = family, penalty = penalty, terms = terms, offset = off[rows],
                   lambda = a$lambda)
    expect_equal(unname(a$beta), unname(b$beta), tolerance = 1e-4)
    expect_equal(a$a0, b$a0, tolerance = 1e-4)
  }
})

test_that("invalid terms and undetermined coefficients are reported", {
  d <- terms_data(); x <- d$x; y <- d$y$gaussian
  full <- cbind(f1 = 1 - rowSums(x[, 1:5]), x)
  expect_error(sparsenal(full, y, terms = list(fuse(1:6), lasso(7:15))), "do not determine them.*reference level")
  expect_error(sparsenal(x[1:10, ], y[1:10], terms = list(lasso(1:2)), other = "unpenalized") |> suppressMessages(), "12 are in no term")
  expect_error(sparsenal(x, y, terms = lasso("age")), "not found: age")
  expect_error(sparsenal(x, y, terms = lasso(15)), "between 1 and 14")
  expect_error(sparsenal(x, y, terms = "z1"), "must be a list of")
  expect_error(sparsenal(x, y, penalty = "ssl", terms = lasso(1:14)), "penalty = 'lasso' or 'mcp'")
  expect_error(sparsenal(x, y, D = diag(14), terms = lasso(1:14)), "do not support the argument\\(s\\) D")
  expect_error(sparsenal(x, y, terms = list(group(list(1:3, 3:5)), lasso(5:14))), "cannot appear in another term")
  expect_error(sparsenal(x, y, terms = group(list(1:3, 4:6), weights = 1)), "weights must be 2")
  expect_error(sparsenal(methods::as(x, "CsparseMatrix"), y, terms = lasso(1:14)), "dense x")
  expect_error(fuse(1:5, "all", order = 2), "requires neighbors")
  expect_error(fuse(list(1:2, 3:4), reference = TRUE), "not to a list")
  expect_error(hierarchy(list(1:3), main = 1:3), "either tree")
  expect_error(cv.sparsenal(x, y, terms = lasso(1:14), method = "alo"), "not available with terms")
  fit <- sparsenal(x, y, terms = lasso(1:14), nlambda = 5)
  expect_s3_class(infer(fit, data = x, y = y, s = fit$lambda[3], seed = 1), "split_terms")
  expect_output(print(fit), "lasso of 1 term")
  expect_output(print(lasso(1:14)), "14 columns")
})

test_that("a map with unpenalized columns needs few steps", {
  set.seed(20261227)
  k <- 10; n <- 1200
  region <- factor(sample(k^2, n, TRUE), levels = seq_len(k^2))
  at <- matrix(seq_len(k^2), k)
  E <- rbind(cbind(c(at[-k, ]), c(at[-1, ])), cbind(c(at[, -k]), c(at[, -1])))
  z <- matrix(rnorm(n * 3), n)
  x <- cbind(stats::model.matrix(~ region)[, -1], z)
  y <- rbinom(n, 1, stats::plogis((row(at) > 5)[region] + z[, 1] / 2 - 0.5))
  term <- list(fuse(1:(k^2 - 1), E, reference = TRUE), lasso(k^2 - 1 + 1:3, weights = numeric(3)))
  fit <- sparsenal(x, y, family = "binomial", terms = term, lambda.min.ratio = 1e-4)
  expect_true(all(fit$certified))
  expect_lt(max(fit$diagnostics$glm_outer), 60)
  mcp <- sparsenal(x, y, family = "binomial", penalty = "mcp", terms = term, nlambda = 30, lambda.min.ratio = 1e-2)
  expect_true(all(mcp$certified))
})
