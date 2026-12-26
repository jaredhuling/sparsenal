# Inference after selection for models with terms (R/terms-infer.R).
infer_data <- function(n = 600, family = "gaussian") {
  withr::local_seed(20261225)
  d <- data.frame(age = factor(sample(paste0("a", 1:5), n, TRUE), ordered = TRUE), job = sample(LETTERS[1:6], n, TRUE),
                  site = sample(c("s1", "s2", "s3"), n, TRUE), t = sample(1:12, n, TRUE), dose = runif(n, 0, 3),
                  matrix(rnorm(6 * n), n, dimnames = list(NULL, paste0("g", 1:6))))
  m <- (d$age > "a2") + 1.5 * (d$job %in% c("B", "E")) + d$g1 * (d$site != "s1") + 0.3 * pmax(0, d$t - 6) + sin(2 * d$dose) +
    d$g2 + d$g3 + d$g2 * d$g3
  d$y <- switch(family, gaussian = m + rnorm(n, sd = 0.7), poisson = rpois(n, exp(0.4 * m)), binomial = rbinom(n, 1, plogis(1.5 * m - 2)))
  d
}
infer_form <- y ~ fuse(age) + fuse(job) + fuse(g1, by = site) + fuse(t, order = 2) + group(splines::bs(dose, df = 5)) +
  hierarchy((g2 + g3 + g4)^2) + g5 + g6

test_that("the refit equals least squares on the selected structure", {
  skip_on_cran()
  skip_if_not_installed("splines")
  d <- infer_data()
  for (penalty in c("lasso", "mcp")) {
    cv <- suppressMessages(cv.sparsenal(infer_form, data = d, penalty = penalty, nfolds = 5, nlambda = 40))
    o <- suppressMessages(infer(cv, data = d, s = "lambda.1se", sigma = 0.7, nfolds = 5, seed = 3))
    expect_s3_class(o, c("split_terms", "split_infer", "sparsenal_psi"), exact = TRUE)
    z <- summary(o$selection)$tables
    # The inference copy, and a design built from the summary of the selection.
    set.seed(3); v <- d$y - rnorm(nrow(d), sd = 0.7)
    age <- factor(z[["fuse(age)"]]$set[match(d$age, z[["fuse(age)"]]$level)])
    job <- z[["fuse(job)"]]; job <- stats::relevel(factor(job$set[match(d$job, job$level)]), as.character(job$set[job$level == "A"]))
    f <- o$theta; on <- names(f)
    expect_length(grep("^age: ", on), nlevels(age) - 1L)
    expect_length(grep("^job: ", on), nlevels(job) - 1L)
    rows <- vapply(strsplit(sub("^job: ", "", grep("^job: ", on, value = TRUE)), ", "), function(l) length(unique(z[["fuse(job)"]]$set[z[["fuse(job)"]]$level %in% l])), 0L)
    expect_true(all(rows == 1L))
    # Fitted values by an independent route: the model with factors of sets.
    slope <- z[["fuse(g1, by = site)"]]; slope <- factor(slope$set[match(d$site, slope$level)])
    X <- cbind(model.matrix(~ age + job), if (nlevels(slope) > 1L) model.matrix(~ 0 + slope) * d$g1 else d$g1)
    knot <- z[["fuse(t, order = 2)"]]; knot <- knot$level[knot$change]
    X <- cbind(X, d$t, vapply(as.numeric(knot), function(k) pmax(0, d$t - k), numeric(nrow(d))))
    if (z[["group(splines::bs(dose, df = 5))"]]$selected) X <- cbind(X, splines::bs(d$dose, df = 5))
    h <- z[["hierarchy((g2 + g3 + g4)^2)"]]
    for (e in h$effect[h$selected]) X <- cbind(X, Reduce(`*`, d[strsplit(e, ":")[[1L]]]))
    rest <- z[["Columns in no term"]]
    for (e in rest$column[rest$selected]) X <- cbind(X, d[[e]])
    expect_identical(qr(X)$rank, length(f))
    fit <- lm.fit(X, v)
    x <- sparsenal:::.formula_newx(cv$sparsenal.fit$design, d)$x
    l <- match(o$selection_lambda, o$selection$sparsenal.fit$lambda)
    Z <- cbind(1, sparsenal:::.terms_selected_design(o$selection$sparsenal.fit, l, x)$Z)
    expect_equal(as.numeric(Z %*% f), as.numeric(fit$fitted.values), tolerance = 1e-8)
    expect_equal(unname(o$vcov), 2 * 0.7^2 * unname(solve(crossprod(Z))), tolerance = 1e-8)
    # Intervals and joint tests.
    se <- sqrt(diag(o$vcov))[o$table$term]
    expect_equal(o$table$conf.high - o$table$conf.low, unname(2 * qnorm(0.975) * se))
    at <- grep("^age: ", on)
    expect_equal(o$tests$statistic[o$tests$term == "fuse(age)"], sum(f[at] * solve(o$vcov[at, at, drop = FALSE], f[at])))
    expect_identical(o$tests$df[o$tests$term == "fuse(age)"], length(at))
    L <- numeric(length(f)); L[at[1L]] <- -1; L[grep("^job: ", on)[1L]] <- 1
    expect_equal(split_contrast(o, L)$estimate, sum(L * f))
  }
})

test_that("the selection copy and the seed determine the result", {
  skip_on_cran()
  skip_if_not_installed("splines")
  d <- infer_data(400)
  cv <- cv.sparsenal(y ~ fuse(age) + fuse(job), data = d, nfolds = 5)
  set.seed(1); before <- .Random.seed
  a <- infer(cv, data = d, seed = 5, nfolds = 5)
  expect_identical(.Random.seed, before)
  b <- infer(cv, d, seed = 5, nfolds = 5)
  expect_identical(a$table, b$table)
  expect_false(identical(a$table, infer(cv, d, seed = 6, nfolds = 5)$table))
  # Without a supplied noise level: the residuals of the fit on all columns.
  expect_equal(a$sigma, summary(lm(y ~ factor(age, ordered = FALSE) + job, data = d))$sigma)
  expect_identical(a$nuisance_source, "estimated")
  # Rows with missing values are those of the fit.
  e <- d; e$age[3] <- NA
  g <- cv.sparsenal(y ~ fuse(age) + fuse(job), data = e, nfolds = 5)
  expect_equal(infer(g, data = e, seed = 5)$sigma, summary(lm(y ~ factor(age, ordered = FALSE) + job, data = e))$sigma)
})

test_that("binomial and Poisson models", {
  skip_on_cran()
  skip_if_not_installed("splines")
  for (family in c("binomial", "poisson")) {
    d <- infer_data(900, family)
    cv <- suppressMessages(cv.sparsenal(infer_form, data = d, family = family, penalty = "mcp", nfolds = 5, nlambda = 30))
    o <- suppressMessages(infer(cv, data = d, s = "lambda.1se", nfolds = 5, seed = 4))
    set.seed(4)
    x <- sparsenal:::.formula_newx(cv$sparsenal.fit$design, d)$x
    l <- match(o$selection_lambda, o$selection$sparsenal.fit$lambda)
    Z <- cbind(1, sparsenal:::.terms_selected_design(o$selection$sparsenal.fit, l, x)$Z)
    if (family == "poisson") {
      v <- d$y - rbinom(900, d$y, 0.5); shift <- rep(log(0.5), 900)
    } else {
      flip <- rbinom(900, 1, 0.8); u <- ifelse(flip == 1, 1 - d$y, d$y); v <- d$y
      shift <- ifelse(u == 1, 1, -1) * log(0.2 / 0.8)
    }
    g <- glm(v ~ Z - 1, family = family, offset = shift, control = list(epsilon = 1e-10))
    expect_equal(unname(o$theta), unname(coef(g)), tolerance = 1e-6)
    expect_equal(unname(o$vcov), unname(vcov(g)), tolerance = 1e-5)
  }
})

test_that("printing and errors", {
  d <- infer_data(300)
  cv <- cv.sparsenal(y ~ fuse(age) + fuse(job) + g5, data = d, nfolds = 5)
  o <- infer(cv, data = d, seed = 5, nfolds = 5)
  text <- paste(utils::capture.output(print(o)), collapse = "\n")
  expect_match(text, "fuse(job): joint test p", fixed = TRUE)
  expect_match(text, "B, E", fixed = TRUE)
  expect_error(infer(cv), "data = data")
  expect_error(infer(cv, data = d, method = "polyhedral"), "split")
  expect_error(infer(cv, data = d[1:100, ]), "rows|length")
  w <- cv.sparsenal(y ~ fuse(age) + fuse(job), data = d, weights = rep(1:2, 150), nfolds = 5)
  expect_error(infer(w, data = d), "weights")
  # A formula without terms uses the methods for coefficient penalties.
  p <- cv.sparsenal(y ~ g1 + g2 + g3 + g4, data = d, nfolds = 5)
  expect_identical(infer(p, data = d, seed = 2)$table, infer(p, as.matrix(d[paste0("g", 1:4)]), d$y, seed = 2)$table)
})
