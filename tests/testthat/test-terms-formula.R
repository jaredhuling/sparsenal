# The formula interface (R/terms-formula.R), compared with matrices built by hand.
formula_data <- function(n = 240) {
  set.seed(20261224)
  regions <- paste0("r", 1:9)
  d <- data.frame(age = factor(sample(c("young", "middle", "old", "oldest"), n, TRUE), c("young", "middle", "old", "oldest"), ordered = TRUE),
                  region = factor(sample(regions, n, TRUE), regions), site = sample(c("A", "B", "C"), n, TRUE),
                  time = sample(c(1, 2, 4, 7, 11, 12), n, TRUE), dose = runif(n), sex = sample(c("F", "M"), n, TRUE))
  d <- cbind(d, matrix(rnorm(n * 6), n, dimnames = list(NULL, paste0("g", 1:6))))
  eta <- (d$age > "middle") + (as.integer(d$region) > 5) + d$g1 + 0.5 * d$g2 * d$g1 + (d$site == "A") * d$g3 - 1
  d$y <- eta + rnorm(n); d$event <- rbinom(n, 1, stats::plogis(eta)); d$t <- rexp(n, exp(eta / 2)); d$status <- rbinom(n, 1, 0.7)
  d
}
edges <- cbind(paste0("r", c(1, 2, 4, 5, 7, 8, 1:6)), paste0("r", c(2, 3, 5, 6, 8, 9, 4:9)))
indicators <- function(f, first = 1L) { f <- factor(f); sapply(levels(f)[-first], function(l) as.numeric(f == l)) }
same_fit <- function(a, b, tolerance = 1e-7) {
  expect_true(all(a$certified))
  expect_equal(a$lambda, b$lambda); expect_equal(unname(a$beta), unname(b$beta), tolerance = tolerance)
  expect_equal(a$a0, b$a0, tolerance = tolerance)
}

test_that("a formula gives the fit of the matrix version", {
  skip_on_cran()
  d <- formula_data()
  x <- cbind(indicators(d$age), indicators(d$region), as.matrix(d[paste0("g", 1:5)]), sexM = as.numeric(d$sex == "M"))
  colnames(x)[1:3] <- paste0("age", colnames(x)[1:3]); colnames(x)[4:11] <- paste0("region", colnames(x)[4:11])
  sets <- list(one = c("g1", "g2", "g3"), two = c("g3", "g4", "g5"))
  E <- matrix(match(edges, paste0("r", 1:9)), ncol = 2)
  terms <- list(fuse(1:3, reference = "young"), fuse(4:11, E, reference = "r1"), group(list(12:14, 14:16), multiplier = 2))
  form <- ~ fuse(age) + fuse(region, neighbors = edges) + group(sets, multiplier = 2) + sex
  for (family in c("gaussian", "binomial", "cox")) for (penalty in c("lasso", "mcp")) {
    f <- switch(family, gaussian = stats::update(form, y ~ .), binomial = stats::update(form, event ~ .),
                cox = stats::update(form, survival::Surv(t, status) ~ .))
    environment(f) <- environment()
    y <- switch(family, gaussian = d$y, binomial = d$event, cox = cbind(d$t, d$status))
    expect_message(a <- sparsenal(f, data = d, family = family, penalty = penalty, nlambda = 6, lambda.min.ratio = 0.05), "no term.*: sexM")
    b <- suppressMessages(sparsenal(x, y, terms = terms, family = family, penalty = penalty, nlambda = 6, lambda.min.ratio = 0.05))
    same_fit(a, b)
    expect_identical(rownames(a$beta), colnames(x))
    expect_equal(unname(predict(a, d)), unname(predict(b, x)), tolerance = 1e-10)
    expect_equal(predict(a, newdata = d[5:9, ], s = a$lambda[3], type = "response"),
                 predict(a, d, s = a$lambda[3], type = "response")[5:9, , drop = FALSE])
    fold <- rep(1:4, length.out = nrow(d))
    ca <- suppressMessages(cv.sparsenal(f, d, family = family, penalty = penalty, nlambda = 5, foldid = fold, lambda.min.ratio = 0.05))
    cb <- suppressMessages(cv.sparsenal(x, y, terms = terms, family = family, penalty = penalty, nlambda = 5, foldid = fold, lambda.min.ratio = 0.05))
    expect_equal(ca$cvm, cb$cvm, tolerance = 1e-8)
    expect_equal(unname(predict(ca, newdata = d)), unname(predict(cb, x)), tolerance = 1e-8)
    expect_equal(unname(coef(ca, s = "lambda.min")), unname(coef(cb, s = "lambda.min")), tolerance = 1e-7)
    expect_output(print(a), "Formula: "); expect_output(print(ca), "Formula: ")
  }
})

test_that("fuse() codes ordered, unordered and numeric variables", {
  d <- formula_data(); d$y <- d$y - mean(d$y); y <- d$y
  fit <- function(f, ...) { environment(f) <- parent.frame(); sparsenal(f, d, nlambda = 6, lambda.min.ratio = 0.01, ...) }
  hand <- function(x, ...) sparsenal(unname(x), y, nlambda = 6, lambda.min.ratio = 0.01, ...)
  same_fit(fit(y ~ fuse(age)), hand(indicators(d$age), terms = fuse(1:3, reference = TRUE)))
  same_fit(fit(y ~ fuse(site)), hand(indicators(d$site), terms = fuse(1:2, "all", reference = TRUE)))
  same_fit(fit(y ~ fuse(site, "adjacent")), hand(indicators(d$site), terms = fuse(1:2, reference = TRUE)))
  same_fit(fit(y ~ fuse(time, weights = 1:5)), hand(indicators(d$time), terms = fuse(1:5, reference = TRUE, weights = 1:5)))
  # differences of order 2 use the spacing of the values
  D <- as.matrix(trendfilter_matrix_irregular(c(1, 2, 4, 7, 11, 12), 2))[, -1]
  a <- fit(y ~ fuse(time, order = 2))
  X <- scale(indicators(d$time), scale = FALSE)
  b <- sparsenal(X, y, penalty = "groupfused", D = D, d.groups = 1:4, lambda = nrow(d) * a$lambda, group.weights = local({
    N <- X %*% c(1, 3, 6, 10, 11); Z <- stats::lm.fit(N, X)$residuals
    sqrt(colMeans((Z %*% t(D) %*% solve(D %*% t(D)))^2)) }))
  expect_equal(unname(a$beta), unname(b$beta), tolerance = 1e-5)
  # with a strong penalty the coefficients are linear in time
  expect_equal(unname(a$beta[, 1]), a$beta[[1, 1]] * c(1, 3, 6, 10, 11), tolerance = 1e-5)
  # the reference level changes the coding and not the fitted values
  for (penalty in c("lasso", "mcp")) {
    a <- fit(y ~ fuse(region, neighbors = edges), penalty = penalty)
    b <- sparsenal(y ~ fuse(region, neighbors = edges, reference = "r5"), d, lambda = a$lambda, penalty = penalty)
    expect_false("regionr5" %in% rownames(b$beta))
    expect_equal(predict(a, d), predict(b, d), tolerance = 1e-5)
  }
})

test_that("slopes by group, splines and columns given as a matrix", {
  d <- formula_data(); y <- d$y; n <- nrow(d)
  fit <- function(f, ...) { environment(f) <- parent.frame(); suppressMessages(sparsenal(f, d, nlambda = 6, lambda.min.ratio = 0.01, ...)) }
  hand <- function(x, ...) suppressMessages(sparsenal(unname(x), y, nlambda = 6, lambda.min.ratio = 0.01, ...))
  S <- cbind(d$site == "A", d$site == "B", d$site == "C")
  x <- cbind(d$g3 * S, d$g4 * S)[, c(1, 4, 2, 5, 3, 6)]
  units <- list(1:2, 3:4, 5:6)
  a <- fit(y ~ fuse(cbind(g3, g4), by = site, joint = TRUE))
  same_fit(a, hand(x, terms = fuse(units, "all", joint = TRUE)))
  expect_equal(unname(predict(a, d[1:5, ])), unname(predict(a, x[1:5, ])))
  same_fit(fit(y ~ fuse(c("g3", "g4"), by = site)), hand(x, terms = fuse(units, "all")))
  B <- splines::bs(d$dose, df = 5)
  a <- fit(y ~ group(splines::bs(dose, df = 5)) + group(g1, g2))
  same_fit(a, hand(cbind(B, d$g1, d$g2), terms = group(list(1:5, 6:7))))
  # the knots of the training data are used for new data
  new <- data.frame(dose = c(0.2, 0.5, 0.6), g1 = 0, g2 = 1)
  expect_equal(unname(predict(a, new)), unname(predict(a, cbind(stats::predict(B, new$dose), 0, 1))), tolerance = 1e-10)
  # a matrix in the data has the names of its own columns
  d$curve <- as.matrix(d[paste0("g", 1:6)]); colnames(d$curve) <- paste0("c", 1:6)
  same_fit(a <- fit(y ~ fuse(curve, order = 2)), hand(d$curve, terms = fuse(1:6, order = 2)))
  expect_identical(rownames(a$beta), paste0("c", 1:6))
  sets <- list(c("c1", "c2"), c("c3", "c4", "c5"))
  same_fit(fit(y ~ group(sets) + lasso("g1")), hand(cbind(d$curve[, 1:5], d$g1), terms = list(group(list(1:2, 3:5)), lasso(6))))
  # a column in two terms enters x once
  a <- fit(y ~ group(g1, g2, g3) + lasso(g1, g2, g3) + g4)
  expect_identical(rownames(a$beta), paste0("g", 1:4))
  same_fit(a, hand(d$curve[, 1:4], terms = list(group(1:3), lasso(1:3))))
})

test_that("hierarchy() expands products of centered variables, or uses branches", {
  d <- formula_data(); M <- d$sex == "M"
  X <- cbind(d$g1, d$g2, M); C <- scale(X, scale = FALSE)
  x <- cbind(X, C[, 1] * C[, 2], C[, 1] * C[, 3], C[, 2] * C[, 3])
  term <- hierarchy(main = 1:3, interactions = 4:6, parents = rbind(1:2, c(1, 3), 2:3))
  for (penalty in c("lasso", "mcp")) {
    a <- sparsenal(y ~ hierarchy((g1 + g2 + sex)^2), d, penalty = penalty, nlambda = 6, lambda.min.ratio = 0.05)
    same_fit(a, sparsenal(unname(x), d$y, terms = term, penalty = penalty, nlambda = 6, lambda.min.ratio = 0.05))
    expect_equal(unname(predict(a, d[7:9, ])), unname(predict(a, x[7:9, ])), tolerance = 1e-10)
  }
  expect_identical(rownames(a$beta), c("g1", "g2", "sexM", "g1:g2", "g1:sexM", "g2:sexM"))
  b <- sparsenal(y ~ hierarchy(g1 * g2 + sex), d, nlambda = 4)
  expect_identical(rownames(b$beta), c("g1", "g2", "sexM", "g1:g2"))
  wide <- sparsenal(y ~ hierarchy(splines::bs(dose) * age), d, nlambda = 4)
  expect_identical(nrow(wide$beta), 3L + 3L + 9L)
  expect_true(all(wide$certified))
  branches <- list(all = paste0("g", 1:6), left = c("g1", "g2"), right = c("g3", "g4"))
  same_fit(sparsenal(y ~ hierarchy(branches), d, nlambda = 5),
           sparsenal(as.matrix(d[paste0("g", 1:6)]), d$y, terms = hierarchy(list(1:6, 1:2, 3:4)), nlambda = 5))
})

test_that("missing values, weights, offsets and strata follow the rows of the data", {
  d <- formula_data(); d$w <- rep(1:3, length.out = nrow(d)); d$e <- d$g6 / 5; d$fold <- rep(1:5, length.out = nrow(d))
  holes <- d; holes$age[3] <- NA; holes$g1[10] <- NA; holes$w[20] <- NA; holes$y[31] <- NA; holes$sex[40] <- NA
  whole <- d[-c(3, 10, 20, 31, 40), ]
  form <- y ~ fuse(age) + lasso(g1) + sex + offset(e)
  for (family in c("gaussian", "poisson")) {
    if (family == "poisson") { holes$y <- round(exp(holes$y / 2)); whole$y <- round(exp(whole$y / 2)) }
    expect_message(expect_message(a <- sparsenal(form, holes, family = family, weights = w, nlambda = 5), "5 row\\(s\\) with missing"), "sexM")
    b <- suppressMessages(sparsenal(form, whole, family = family, weights = whole$w, nlambda = 5))
    same_fit(a, b)
    expect_identical(a$rows, setdiff(seq_len(nrow(d)), c(3L, 10L, 20L, 31L, 40L)))
    x <- cbind(indicators(whole$age), whole$g1, whole$sex == "M")
    same_fit(a, suppressMessages(sparsenal(x, whole$y, terms = list(fuse(1:3, reference = TRUE), lasso(4)), family = family,
                                           weights = whole$w, offset = whole$e, nlambda = 5)))
  }
  p <- predict(a, holes[1:12, ], newoffset = rep(1, 12))
  expect_identical(which(is.na(p[, 1])), c(3L, 10L))
  expect_equal(p[-c(3, 10), ], unname(predict(a, whole[1:10, ])) + 1, ignore_attr = TRUE)
  cv <- suppressMessages(cv.sparsenal(form, holes, weights = w, foldid = fold, family = "poisson", nlambda = 5))
  same <- suppressMessages(cv.sparsenal(form, whole, weights = w, foldid = fold, family = "poisson", nlambda = 5))
  expect_equal(cv$cvm, same$cvm)
  expect_equal(sparsenal(y ~ fuse(age) + offset(g6 / 5), d, nlambda = 5)$beta, sparsenal(y ~ fuse(age) + offset(e), d, nlambda = 5)$beta)
  cox <- sparsenal(survival::Surv(t, status) ~ fuse(age) + strata(site) + offset(e), d, family = "cox", ties = "breslow", nlambda = 5)
  hand <- sparsenal(indicators(d$age), cbind(d$t, d$status), terms = fuse(1:3, reference = TRUE), family = "cox", ties = "breslow", nlambda = 5,
                    strata = d$site, offset = d$e)
  same_fit(cox, hand)
  expect_equal(unname(predict(cox, d)), unname(predict(hand, indicators(d$age), newoffset = d$e)))
})

test_that("neighbors can be pairs or an adjacency matrix, and levels without observations are kept", {
  d <- formula_data(); r <- paste0("r", 1:9)
  fit <- function(E, data = d, ...) sparsenal(y ~ fuse(region, neighbors = E, ...), data, lambda = c(0.2, 0.1, 0.05))
  a <- fit(edges)
  A <- matrix(0, 9, 9, dimnames = list(r, r)); A[edges] <- 1
  expect_equal(fit(A)$beta, a$beta, tolerance = 1e-6)
  expect_equal(fit(A + t(A))$beta, a$beta, tolerance = 1e-6)
  both <- data.frame(from = c(edges, r), to = c(edges[, 2:1], r))      # both directions, and each region with itself
  expect_equal(fit(both)$beta, a$beta)
  expect_message(b <- fit(rbind(edges, c("r1", "elsewhere"))), "1 pair\\(s\\).*elsewhere")
  expect_equal(b$beta, a$beta)
  few <- d[d$region != "r5", ]
  expect_message(e <- fit(edges, few), "1 level\\(s\\) without observations.*r5")
  expect_true("regionr5" %in% rownames(e$beta)); expect_true(all(e$certified))
  expect_true(all(is.finite(predict(e, data.frame(region = "r5")))))
  few$region <- droplevels(few$region)
  expect_message(e <- fit(edges, few), "4 pair\\(s\\).*r5")
  expect_error(predict(e, data.frame(region = c("r1", "r5"))), "region has value\\(s\\) that are not in the training data: r5")
  expect_message(fit(edges[edges[, 1] != "r1", ]), "1 level\\(s\\) have no neighbor.*r1")
  codes <- transform(d, region = 100L + as.integer(region)); numbers <- matrix(100L + match(edges, r), ncol = 2)
  expect_equal(unname(fit(numbers, codes)$beta), unname(a$beta), tolerance = 1e-6)
  twice <- fit(both, weights = rep(2, nrow(both)))
  expect_equal(twice$beta, fit(edges, weights = rep(2, nrow(edges)))$beta)
})

test_that("the coefficient of a level without observations follows its neighbors", {
  set.seed(20261405)
  n <- 240; time <- sample(12, n, TRUE)
  d <- data.frame(time = factor(time, levels = 1:12, ordered = TRUE), y = 5 + 3 * (time > 4) + rnorm(n, sd = 0.3))
  few <- d[d$time != "9", ]                                  # levels 8 and 10 have means near 8
  pairs <- cbind(1:11, 2:12)
  for (penalty in c("lasso", "mcp")) {
    fit <- suppressMessages(sparsenal(y ~ fuse(time, neighbors = pairs), few, penalty = penalty, lambda = c(0.1, 0.02)))
    mu <- as.matrix(predict(fit, data.frame(time = factor(1:12, levels = 1:12, ordered = TRUE))))
    expect_true(all(mu[9, ] >= pmin(mu[8, ], mu[10, ]) - 1e-6 & mu[9, ] <= pmax(mu[8, ], mu[10, ]) + 1e-6))
    expect_true(all(mu[9, ] > 7))
  }
  # one observation for each level: every fold leaves levels empty
  one <- data.frame(t = 1:60, y = 10 + 5 * (1:60 > 30) + rnorm(60, sd = 0.5))
  for (penalty in c("lasso", "mcp")) {
    cv <- cv.sparsenal(y ~ fuse(t), one, penalty = penalty, foldid = rep(1:5, 12))
    expect_lt(min(cv$cvm), 1)                                # the variance of y is near 6.6
  }
})

test_that("factors with many unordered levels stay on the fast solver", {
  set.seed(20261228)
  n <- 1200; f <- sample(120, n, TRUE)
  d <- data.frame(f = factor(f), y = (f > 60) + rnorm(n))
  for (penalty in c("lasso", "mcp")) {
    fit <- sparsenal(y ~ fuse(f), d, penalty = penalty, nlambda = 8, lambda.min.ratio = 0.05)
    expect_true(all(fit$certified))
    if (penalty == "lasso") expect_true(all(grepl("graph-exact", fit$diagnostics$solver_route)))
  }
})

test_that("a formula without terms, and `.`", {
  d <- formula_data(); g <- paste0("g", 1:6); x <- as.matrix(d[g])
  small <- d[c("y", g)]
  same_fit(a <- sparsenal(y ~ ., small, penalty = "mcp", gamma = 3, nlambda = 6), sparsenal(x, d$y, penalty = "mcp", gamma = 3, nlambda = 6))
  expect_null(a$terms)
  expect_equal(unname(predict(a, small[1:4, ])), unname(predict(a, x[1:4, ])))
  expect_identical(rownames(sparsenal(y ~ . - g2, small, nlambda = 3)$beta), g[-2])
  expect_identical(rownames(sparsenal(log(dose) ~ g1 * sex + poly(g2, 2), d, nlambda = 3)$beta), c("g1", "sexM", "poly(g2, 2)1", "poly(g2, 2)2", "g1:sexM"))
  expect_identical(rownames(suppressMessages(sparsenal(y ~ fuse(age) + ., d[c("y", "age", "sex", "g1")], nlambda = 3))$beta),
                   c("agemiddle", "ageold", "ageoldest", "sexM", "g1"))
  y <- d$y; g1 <- d$g1; g2 <- d$g2
  expect_equal(sparsenal(y ~ g1 + g2, nlambda = 4)$beta, sparsenal(y ~ g1 + g2, d, nlambda = 4)$beta)
  expect_equal(cv.sparsenal(formula = y ~ g1 + g2, data = d, nfolds = 3, foldid = rep(1:3, 80))$cvm,
               cv.sparsenal(x[, 1:2], d$y, foldid = rep(1:3, 80))$cvm)
})

test_that("invalid formulas are reported", {
  d <- formula_data(); bad <- function(f, message, ...) { environment(f) <- parent.frame(); expect_error(suppressMessages(sparsenal(f, d, ...)), message) }
  bad(~ fuse(age), "needs a response"); bad(y ~ fuse(age) - 1, "intercept"); bad(y ~ 0 + g1, "intercept")
  bad(y ~ fuse(missing_variable), "missing_variable"); bad(y ~ fuse(age):sex, "term by itself"); bad(y ~ .^2, "term by itself")
  bad(y ~ lasso(g1 + g2), "separate variables by commas"); bad(y ~ fuse(age, neighbours = edges), "unused argument")
  bad(y ~ group(g1, size = 2), "no argument size"); bad(y ~ hierarchy(g1:g2), "main effects"); bad(y ~ hierarchy(g1 + g2), "no interaction")
  bad(y ~ hierarchy(g1 * g2 * g3), "more than two"); bad(y ~ fuse(age, neighbors = cbind("a", "b")), "no pair")
  bad(y ~ fuse(site, order = 2), "ordered factor"); bad(y ~ fuse(age, reference = "none"), "reference must be one of")
  bad(y ~ fuse(factor(rep(1, 240))), "single level"); expect_error(sparsenal(y ~ fuse(f), data.frame(y = rnorm(400), f = factor(1:400))), "400 levels without an order")
  bad(y ~ g1 + strata(site), "requires family"); bad(y ~ g1, "requires a term", other = "unpenalized"); bad(y ~ fuse(age), "penalty = 'lasso' or 'mcp'", penalty = "ssl")
  bad(y ~ group(list("g1", "none") |> lapply(paste0, "_x")), "names no column")
  expect_error(sparsenal(y ~ g1, d, terms = lasso(1)), "given in the formula")
  expect_error(sparsenal(as.matrix(d$g1), d$y, data = d), "requires a formula")
  expect_error(sparsenal(y ~ g1, d$y), "second argument is data")
  a <- sparsenal(y ~ g1 + g2, d, nlambda = 3)
  expect_error(predict(a, d["g1"]), "no column g2")
})

test_that("matrix columns in named sets retain order, repeats and name precedence", {
  d <- formula_data(60L)
  d$block <- as.matrix(d[paste0("g", 1:6)])
  colnames(d$block) <- paste0("x", 1:6)
  sets <- list(first = c("x6", "x2", "x2"), second = c("x5", "x2"))
  form <- y ~ group(sets)
  design <- function(d) sparsenal:::.formula_design(form, d, list(), FALSE)
  a <- design(d)
  expect_identical(colnames(a$x), c("x6", "x2", "x5"))
  expect_equal(unname(a$x), unname(d$block[, c(6, 2, 5)]))
  expect_identical(a$design$info[[1L]]$labels, names(sets))
  expect_equal(unname(sparsenal:::.formula_newx(a$design, d[2:4, ])$x),
               unname(a$x[2:4, , drop = FALSE]))
  d$x2 <- d$g4
  expect_equal(unname(design(d)$x[, 2]), d$x2)
  d$second <- d$block
  expect_error(design(d), "more than one matrix")
})
