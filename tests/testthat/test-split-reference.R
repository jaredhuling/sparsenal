test_that("Gamma split tests and intervals use the residual df of the refit", {
  x <- matrix(seq(-1, 1, length.out = 16))
  y <- exp(.45 * x[, 1] + .3 * sin(seq_len(nrow(x))))
  seed <- 20261230L + 21L
  set.seed(seed)
  v <- (1 - rbeta(length(y), 2.5, 2.5)) * y
  ref <- glm(v ~ x, family = Gamma(link = "log"))
  tab <- summary(ref)$coefficients
  for (lev in c(.90, .95, .99)) {
    fit <- split_infer(x, y, family = "gamma", shape = 5,
                       active = 1, seed = seed, level = lev)
    a <- fit$table
    margin <- qt((1 + lev) / 2, df.residual(ref)) * tab[, 2]
    expect_equal(a$estimate, unname(tab[, 1]))
    expect_equal(a$p.value, unname(tab[, 4]))
    expect_equal(a$conf.low, unname(tab[, 1] - margin))
    expect_equal(a$conf.high, unname(tab[, 1] + margin))
    expect_equal(a$p.value < 1 - lev, a$conf.low > 0 | a$conf.high < 0)
  }
})

test_that("split_infer validates the interval level before drawing a response", {
  for (lev in list(0, 1, NA_real_, Inf, c(.9, .95), "95%"))
    expect_error(split_infer(matrix(1:10), 1:10, level = lev), "level")
})

test_that("Poisson and binomial refits retain normal intervals", {
  x <- matrix(seq(-1, 1, length.out = 50))
  for (fam in c("poisson", "binomial")) {
    y <- if (fam == "poisson") rep(1:5, 10) else rep(0:1, 25)
    tab <- split_infer(x, y, family = fam, active = 1, seed = 20261231)$table
    expect_equal(tab$conf.high, tab$estimate + qnorm(.975) * tab$std.error)
    expect_equal(tab$p.value, 2 * pnorm(-abs(tab$statistic)))
  }
})

test_that("a supplied split model has valid observations and identifiable columns", {
  x <- cbind(a = 1:40, b = 1:40)
  y <- rep(1:4, 10)
  for (a in list(-1, 0, 1.2, 3, NA, NaN, Inf, c(1, 1), TRUE, "1", matrix(1)))
    expect_error(split_infer(x, y, sigma = 1, active = a), "active")
  for (yy in list(y[-1], replace(y, 2, Inf)))
    expect_error(split_infer(x, yy, sigma = 1, active = 1), "one finite")
  for (fam in c("poisson", "gamma", "binomial"))
    expect_error(split_infer(x, if (fam == "binomial") y %% 2 else y,
                             family = fam, shape = 5, active = 1:2, seed = 11),
                 "rank-deficient")
})
