# Summaries and plots of the terms of a model (R/terms-summary.R, R/terms-plot.R).
terms_data <- function() {
  withr::local_seed(20261224)
  n <- 600
  d <- data.frame(age = factor(sample(c("a1", "a2", "a3", "a4", "a5"), n, TRUE), ordered = TRUE),
                  job = sample(LETTERS[1:6], n, TRUE), site = sample(c("s1", "s2", "s3"), n, TRUE),
                  t = sample(1:12, n, TRUE), dose = runif(n, 0, 3), matrix(rnorm(9 * n), n, dimnames = list(NULL, paste0("g", 1:9))))
  d$y <- (d$age > "a2") + 1.5 * (d$job %in% c("B", "E")) + d$g1 * (d$site != "s1") + 0.3 * pmax(0, d$t - 6) +
    sin(2 * d$dose) + d$g2 + d$g3 + d$g2 * d$g3 + d$g5 + rnorm(n, sd = 0.7)
  d
}
sets <- list(A = c("g5", "g6"), B = c("g6", "g7"), C = c("g8", "g9"))
form <- y ~ fuse(age) + fuse(job) + fuse(g1, by = site) + fuse(t, order = 2) + group(splines::bs(dose, df = 5)) +
  hierarchy((g2 + g3 + g4)^2) + group(sets, overlap = "latent")
environment(form) <- environment()

test_that("the tables describe the fitted coefficients", {
  skip_if_not_installed("splines")
  d <- terms_data()
  for (penalty in c("lasso", "mcp")) {
    fit <- sparsenal(form, data = d, penalty = penalty, nlambda = 30)
    l <- 15L; b <- fit$beta[, l]
    s <- summary(fit, s = fit$lambda[l])
    expect_s3_class(s, "sparsenal_model_summary")
    z <- s$tables
    expect_identical(names(z)[1:3], c("fuse(age)", "fuse(job)", "fuse(g1, by = site)"))
    info <- fit$design$info
    age <- z[["fuse(age)"]]
    expect_identical(age$level, levels(d$age))
    expect_equal(age$coefficient, c(0, unname(b[paste0("age", levels(d$age)[-1L])])))
    expect_identical(age$observations, as.integer(table(d$age)))
    # Sets: adjacent ordered levels, and unordered levels, with one coefficient.
    expect_identical(age$set, cumsum(c(TRUE, abs(diff(age$coefficient)) > 1e-6)))
    job <- z[["fuse(job)"]]
    expect_identical(job$set, match(round(job$coefficient, 5), unique(round(job$coefficient, 5))))
    slope <- z[["fuse(g1, by = site)"]]
    expect_identical(slope$level, c("s1", "s2", "s3"))
    expect_equal(sort(slope$coefficient), sort(unname(b[unlist(info[[3L]]$columns)])), tolerance = 1e-12)
    # A change of slope is a second difference that is not zero.
    trend <- z[["fuse(t, order = 2)"]]
    expect_identical(which(trend$change), 1L + which(abs(diff(trend$coefficient, differences = 2)) > 1e-7))
    inter <- z[["hierarchy((g2 + g3 + g4)^2)"]]
    expect_identical(inter$effect, c("g2", "g3", "g4", "g2:g3", "g2:g4", "g3:g4"))
    expect_equal(inter$coefficient, unname(b[inter$effect]))
    expect_identical(inter$selected, inter$coefficient != 0)
    if (inter$selected[4L]) expect_true(all(inter$selected[1:2]))
    # Latent groups: the parts of the coefficients add up to the coefficients.
    parts <- z[['group(sets, overlap = "latent")']]
    expect_identical(parts$group, names(sets))
    latent <- rowsum(fit$latent[, l], fit$term_penalty$from)
    expect_equal(as.numeric(latent), unname(b), tolerance = 1e-12)
    expect_identical(parts$selected, parts$norm > 0)
    early <- summary(fit, s = fit$lambda[8L])$tables[['group(sets, overlap = "latent")']]
    expect_identical(early$selected, c(TRUE, FALSE, FALSE))
  }
})

test_that("the sets are connected components, not equal values alone", {
  E <- cbind(c(1, 4, 2), c(2, 5, 3))
  expect_identical(sparsenal:::.term_sets(E, 6L), c(1L, 1L, 1L, 2L, 2L, 3L))
  expect_identical(sparsenal:::.term_sets(E[0, , drop = FALSE], 3L), 1:3)
  withr::local_seed(5)
  for (r in 1:20) {
    k <- 30L; E <- matrix(sample(k, 40, TRUE), ncol = 2)
    ours <- sparsenal:::.term_sets(E, k)
    reach <- diag(k) > 0; reach[rbind(E, E[, 2:1])] <- TRUE
    for (i in 1:6) reach <- (reach %*% reach) > 0
    expect_identical(ours, match(apply(reach, 1, function(v) which(v)[1]), unique(apply(reach, 1, function(v) which(v)[1]))))
  }
})

test_that("MCP fits have exact zeros", {
  d <- terms_data()
  fit <- sparsenal(y ~ fuse(age) + group(sets, overlap = "latent") + lasso(g2, g3, g4), data = d, penalty = "mcp", nlambda = 40)
  size <- abs(fit$beta[fit$beta != 0])
  expect_gt(min(size), 1e-8)
  expect_identical(as.integer(colSums(fit$beta != 0)), fit$df)
})

test_that("summary and print cover cross-validation, other models and ordinary fits", {
  d <- terms_data()
  cv <- cv.sparsenal(form, data = d, nlambda = 25, nfolds = 4)
  s <- summary(cv)
  expect_identical(s$lambda, cv$lambda.1se)
  expect_equal(s$measure$value, cv$cvm[match(cv$lambda.1se, cv$lambda)])
  expect_identical(summary(cv, s = "lambda.min")$lambda, cv$lambda.min)
  expect_output(print(s), "fuse\\(age\\): 5 levels in")
  expect_output(print(s), "coefficients are differences from a1")
  expect_output(print(s), "structured terms with the lasso penalty")
  expect_output(print(s), "change point")
  expect_output(print(summary(cv, s = max(cv$lambda))), "fuse\\(age\\): all 5 levels share a coefficient")
  # The summary of the path is unchanged.
  expect_output(expect_identical(summary(cv$sparsenal.fit), cv$sparsenal.fit), "Lambda|lambda")
  expect_error(summary(cv, s = c(0.1, 0.2)), "single value")

  x <- as.matrix(d[paste0("g", 1:9)])
  lasso <- cv.sparsenal(x, d$y, nlambda = 20, nfolds = 4)
  z <- summary(lasso)
  expect_identical(z$tables[[1L]]$column, colnames(x))
  expect_equal(z$tables[[1L]]$coefficient, as.numeric(coef(lasso, s = "lambda.1se"))[-1L])
  expect_output(print(z), "of 9 nonzero")
  # Terms of a matrix.
  m <- summary(sparsenal(unname(x), d$y, terms = list(fuse(1:4), group(5:7)), other = "unpenalized", nlambda = 20), s = 0.1)
  expect_identical(names(m$tables), c("fuse(1, 2, 3, 4)", "group(5, 6, 7)", "Columns in no term, not penalized"))
  expect_identical(m$tables[[3L]]$column, c("V8", "V9"))

  d$time <- rexp(nrow(d), exp(d$g1)); d$event <- rbinom(nrow(d), 1, 0.7)
  cox <- cv.sparsenal(survival::Surv(time, event) ~ fuse(age) + group(g1, g2), data = d, family = "cox", ties = "breslow", nlambda = 15, nfolds = 3)
  expect_output(print(summary(cox)), "^Cox model")
  expect_s3_class(summary(cox$sparsenal.fit, s = cox$lambda.min), "sparsenal_model_summary")
})

test_that("each kind of term has a plot", {
  skip_on_cran()
  skip_if_not_installed("ggplot2", "3.5.0")
  skip_if_not_installed("splines")
  d <- terms_data()
  cv <- cv.sparsenal(form, data = d, penalty = "mcp", nlambda = 25, nfolds = 4)
  draws <- function(p) { expect_s3_class(p, "ggplot"); expect_silent(ggplot2::ggplot_build(p)); invisible(p) }
  for (term in list("age", "job", "g1", "t", "dose", 6, 7, "fuse( age )", "hierarchy((g2+g3+g4)^2)")) draws(plot(cv, term = term))
  draws(plot(cv)); draws(plot(cv, term = "age", s = "lambda.min", main = "Age")); draws(plot(cv$sparsenal.fit, term = "age", s = 0.1))
  # The curve of a transformed variable is its part of the linear predictor.
  p <- plot(cv, term = "dose")
  grid <- d[rep(1L, nrow(p$data)), ]; grid$dose <- p$data$x
  eta <- as.numeric(predict(cv, newdata = grid, s = "lambda.1se"))
  expect_equal(p$data$effect - p$data$effect[1L], eta - eta[1L], tolerance = 1e-8)
  expect_identical(plot(cv, term = "age")$data$coefficient, summary(cv)$tables[["fuse(age)"]]$coefficient)

  expect_error(plot(cv, term = "zzz"), "term must name one term")
  expect_error(plot(cv, term = "g6"), "term must name one term")
  expect_error(plot(cv$sparsenal.fit, term = "age"), "s, the value of lambda")
  expect_error(plot(cv, map = data.frame(a = 1)), "name it with term")
  expect_error(plot(cv, term = "dose", map = data.frame(a = 1)), "map requires a fuse")
})

test_that("maps show the borders of the fused regions", {
  skip_on_cran()
  skip_if_not_installed("ggplot2", "3.5.0")
  withr::local_seed(11)
  # Nine square regions in a 3 by 3 grid.
  cells <- expand.grid(i = 1:3, j = 1:3); name <- paste0("r", 1:9)
  square <- do.call(rbind, lapply(1:9, function(k) data.frame(long = cells$i[k] + c(0, 1, 1, 0, 0), lat = cells$j[k] + c(0, 0, 1, 1, 0),
                                                              group = k, region = name[k])))
  pairs <- which(as.matrix(dist(cells)) == 1, arr.ind = TRUE); pairs <- cbind(name[pairs[, 1]], name[pairs[, 2]])
  d <- data.frame(r = sample(name, 900, TRUE)); d$y <- 2 * (d$r %in% c("r3", "r6", "r9")) + rnorm(900, sd = 0.5)
  cv <- cv.sparsenal(y ~ fuse(r, neighbors = pairs), data = d, penalty = "mcp", nlambda = 25, nfolds = 4)
  expect_identical(max(summary(cv)$tables[[1L]]$set), 2L)
  p <- plot(cv, term = "r", map = square)
  edges <- ggplot2::layer_data(p, 2L)
  # Outer border of 12 sides, and the 3 sides between the two sets.
  expect_identical(nrow(edges), 15L)
  inner <- edges$x == 3 & edges$xend == 3
  expect_identical(sum(inner), 3L)
  fill <- ggplot2::layer_data(p, 1L)
  expect_identical(length(unique(fill$fill)), 2L)
  expect_error(plot(cv, term = "r", map = square, by = "zz"), "by must name")
  expect_error(plot(cv, term = "r", map = transform(square, region = "x")), "no column of map")
  expect_message(plot(cv, term = "r", map = square[square$region != "r1", ]), "not on the map")

  skip_if_not_installed("sf")
  shape <- sf::st_sf(region = name, geometry = sf::st_sfc(lapply(split(square, square$group), function(v) sf::st_polygon(list(as.matrix(v[c("long", "lat")]))))))
  expect_silent(ggplot2::ggplot_build(plot(cv, term = "r", map = shape)))
})

test_that("trends combined with other terms take few iterations with MCP", {
  # The duals of a point were as inaccurate as the general solver's, and the
  # solves repeated until their limit on the number of steps.
  d <- terms_data()
  fit <- sparsenal(y ~ fuse(t, order = 2) + fuse(age), data = d, penalty = "mcp", nlambda = 40)
  expect_true(all(fit$certified))
  expect_lt(max(fit$npasses), 60)
})
