# The argument layer of sparsenal(), cv.sparsenal(), fit_robust() and
# cv_robust() (R/arguments.R).
make_seed <- function(k) 7100L + 13L * as.integer(k)
arg_data <- function(k, n = 60, p = 12) {
  set.seed(make_seed(k))
  x <- matrix(rnorm(n * p), n, p)
  y <- drop(x[, 1:3] %*% c(2, -1.5, 1)) + rnorm(n)
  list(x = x, y = y, z = rbinom(n, 1, plogis(y)), n = n, p = p)
}
same_fit <- function(a, b) {
  keep <- setdiff(intersect(names(a), names(b)), c("call", "fit_spec", "diagnostics", "native"))
  for (nm in keep) expect_identical(a[[nm]], b[[nm]], info = nm)
}
test_that("an argument that the penalty does not use is an error", {
  d <- arg_data(1); D <- diff(diag(d$p)); g <- rep(1:4, each = 3)
  expect_error(sparsenal(d$x, d$y, D = D), "penalty = 'genlasso'")
  expect_error(sparsenal(d$x, d$y, alpha = 0.5), "ridge = 0.5")
  expect_error(sparsenal(d$x, d$y, gamma = 3), "concavity")
  expect_error(sparsenal(d$x, d$y, tau = 0.3), "twin")
  expect_error(sparsenal(d$x, d$y, group.weights = rep(1, 4)), "requires `groups`")
  expect_error(sparsenal(d$x, d$y, lambda1 = 2), "ssl")
  expect_error(sparsenal(d$x, d$y, other = "unpenalized"), "requires `terms`")
  expect_error(sparsenal(d$x, d$y, penalty = "mcp", d.groups = g), "does not use D")
  expect_error(sparsenal(d$x, d$y, penalty = "genlasso", D = D, groups = g), "d.groups")
  expect_error(sparsenal(d$x, d$y, penalty = "ssl", lambda = 1), "lambda0")
  expect_error(sparsenal(d$x, d$y, penalty = "ssl", dfmax = 3), "decreases")
  expect_error(sparsenal(d$x, d$y, strata = rep(1:2, 30)), "strata")
  expect_error(cv.sparsenal(d$x, d$y, alpha = 0.5, nfolds = 3), "ridge")
  # the defaults written out are not errors
  expect_s3_class(sparsenal(d$x, d$y, alpha = 0, gamma = 0, tau = 0.15, nlambda = 5), "sparsenal")
})

test_that("unknown arguments are errors and name the replacement where there is one", {
  d <- arg_data(2)
  expect_error(sparsenal(d$x, d$y, thresh = 1e-8), "`tol`")
  expect_error(sparsenal(d$x, d$y, exclude = 2), "penalty.factor = Inf")
  expect_error(sparsenal(d$x, d$y, control = list(max_outter = 5)), "Unknown solver control")
  expect_error(sparsenal(d$x, d$y, "mcp"), "name of a penalty")
  expect_error(sparsenal(d$x, d$y, penalty = "scad"), "should be one of")
})

test_that("solver settings are given in control", {
  d <- arg_data(3)
  for (f in list(sparsenal, cv.sparsenal)) {
    expect_error(f(d$x, d$y, fdev = 0, max_outer = 5), "sparsenal.control(fdev = ..., max_outer = ...)", fixed = TRUE)
    expect_error(f(d$x, d$y, fdev = 0, control = sparsenal.control(fdev = 0)), "given in `control`")
    expect_error(f(d$x, d$y, lambda_min_ratio = 0.1), "the argument is `lambda.min.ratio`", fixed = TRUE)
    expect_error(f(d$x, d$y, control = list(ties = "efron")), "Unknown solver control")
  }
  expect_error(cv.sparsenal(d$x, d$y, fold.stop = TRUE), "sparsenal.control(fold.stop = ...)", fixed = TRUE)
  expect_error(sparsenal(d$x, d$y, fold.stop = TRUE), "cv.sparsenal")
  expect_error(sparsenal(d$x, d$y, control = sparsenal.control(fold.stop = TRUE)), "cv.sparsenal")
  # the settings have the values given
  a <- sparsenal(d$x, d$y, control = sparsenal.control(fdev = 0, devmax = 2, solver = "direct"))
  b <- sparsenal:::.sparsenal_fit(d$x, d$y, fdev = 0, devmax = 2, solver = "direct")
  same_fit(a, b)
  expect_length(a$lambda, 100)
  expect_silent({
    sparsenal(d$x, d$y, control = sparsenal.control(fdev = 0))
    cv.sparsenal(d$x, d$y, nfolds = 3)
  })
})

test_that("weights, offset and strata are arguments", {
  d <- arg_data(4); w <- rep(1:2, length.out = d$n); o <- 0.1 * d$x[, 5]
  expect_true(all(c("weights", "offset", "strata", "control") %in% names(formals(sparsenal))))
  a <- sparsenal(d$x, d$z, family = "binomial", weights = w, offset = o)
  b <- sparsenal:::.sparsenal_fit(d$x, d$z, family = "binomial", weights = w, offset = o)
  same_fit(a, b)
  skip_if_not_installed("survival")
  tm <- rexp(d$n, exp(d$x[, 1])); s <- rep(1:2, length.out = d$n)
  a <- sparsenal(d$x, survival::Surv(tm, rep(1, d$n)), family = "cox", ties = "breslow", strata = s, nlambda = 10)
  b <- sparsenal(d$x, survival::Surv(tm, rep(1, d$n)), family = "cox", ties = "breslow", nlambda = 10)
  expect_false(isTRUE(all.equal(as.matrix(a$beta), as.matrix(b$beta))))
})

test_that("penalty names and their aliases give the same fits", {
  d <- arg_data(5); g <- rep(1:4, each = 3); D <- diff(diag(d$p))
  f <- function(...) sparsenal(d$x, d$y, ..., nlambda = 8)
  same_fit(f(penalty = "twin"), f(penalty = "twin.b"))
  same_fit(f(groups = g), f(penalty = "sgl", groups = g))
  same_fit(f(penalty = "mcp", groups = g), f(penalty = "groupmcp", groups = g))
  same_fit(f(penalty = "genlasso", D = D, d.groups = rep(1, 11)), f(penalty = "groupfused", D = D, d.groups = rep(1, 11)))
  same_fit(f(penalty = "MCP"), f(penalty = "mcp"))
})

test_that("cv.sparsenal() accepts the model arguments of sparsenal()", {
  d <- arg_data(6); g <- rep(1:4, each = 3); id <- rep_len(1:5, d$n)
  cv <- cv.sparsenal(d$x, d$y, groups = g, alpha = 0.3, weights = rep(1:2, length.out = d$n), foldid = id,
                     control = sparsenal.control(fdev = 0))
  fit <- sparsenal(d$x, d$y, groups = g, alpha = 0.3, weights = rep(1:2, length.out = d$n),
                   control = sparsenal.control(fdev = 0))
  expect_identical(as.matrix(cv$sparsenal.fit$beta), as.matrix(fit$beta))
  expect_error(cv.sparsenal(d$x, d$y, nfold.typo = 3), "Unknown")
})

test_that("dfmax and pmax end the paths of MCP, TWIN and the group penalties", {
  d <- arg_data(7, n = 100, p = 40); g <- rep(1:10, each = 4)
  check <- function(...) {
    full <- sparsenal(d$x, ..., nlambda = 30)
    df <- colSums(as.matrix(full$beta) != 0)
    k <- which(df > 6 & seq_along(df) >= 5)[1L]
    cut <- sparsenal(d$x, ..., nlambda = 30, dfmax = 6)
    expect_lt(k, length(full$lambda))
    expect_equal(length(cut$lambda), k)
    expect_identical(as.matrix(cut$beta), as.matrix(full$beta)[, seq_len(k), drop = FALSE])
    ever <- vapply(seq_along(df), function(j) sum(rowSums(as.matrix(full$beta)[, seq_len(j), drop = FALSE] != 0) > 0), 0)
    k <- which(ever > 9 & seq_along(ever) >= 5)[1L]
    expect_equal(length(sparsenal(d$x, ..., nlambda = 30, pmax = 9)$lambda), k)
  }
  check(d$y, penalty = "mcp")
  check(d$y, penalty = "twin", tau = 0.5)
  check(d$y, groups = g)
  check(d$y, penalty = "mcp", groups = g)
  check(d$z, family = "binomial", penalty = "mcp")
  check(d$z, family = "binomial", penalty = "twin", tau = 1)
  check(d$z, family = "binomial", groups = g, alpha = 0.5)
  check(d$z, family = "binomial", penalty = "genlasso", D = diag(40))
})

test_that("fit_robust() and cv_robust() take level", {
  d <- arg_data(8)
  expect_identical(fit_robust(d$x, d$y, level = 0.05)$alpha, 0.05)
  expect_error(fit_robust(d$x, d$y, alpha = 0.05), "the penalty fraction is `level`", fixed = TRUE)
  expect_error(cv_robust(d$x, d$y, alpha = 0.05), "the penalty fraction is `level`", fixed = TRUE)
  expect_error(fit_robust(d$x, d$y, levels = 0.05), "Unknown argument")
  expect_error(fit_robust(d$x, d$y, tau = 0.2), "TWIN")
  expect_error(fit_robust(d$x, d$y, lambda = 0.1, delta = 1, level = 0.05), "have no effect")
})
