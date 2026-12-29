# With the default lambda sequence the first fit is the null model. Its
# coefficients are exactly zero for every data set, so rounding error in the
# largest lambda may not leave coefficients of size 1e-16.
test_that("the first fit of a path has coefficients that are exactly zero", {
  p <- 20L
  id <- rep(seq_len(p / 5L), each = 5L)
  D <- rbind(fusion_matrix_1d(p), Matrix::Diagonal(p))
  penalties <- list(
    lasso = list(penalty = "lasso"), mcp = list(penalty = "mcp"), twin = list(penalty = "twin"),
    group = list(penalty = "group", groups = id), groupmcp = list(penalty = "groupmcp", groups = id),
    `sparse group` = list(penalty = "group", groups = id, alpha = 0.5), fused = list(penalty = "genlasso", D = D),
    `overlapping groups` = list(penalty = "group", groups = list(1:6, 5:12, 11:20)))
  for (family in c("gaussian", "binomial", "poisson", "cox")) for (s in 1:4) {
    set.seed(20261228L + s)
    n <- c(60L, 150L)[s %% 2L + 1L]
    x <- matrix(rnorm(n * p), n) %*% diag(exp(rnorm(p)))
    eta <- drop(scale(x)[, 1:4] %*% c(0.8, -0.6, 0.5, 0.4))
    y <- switch(family, gaussian = eta + rnorm(n), binomial = rbinom(n, 1, plogis(eta)), poisson = rpois(n, exp(pmin(eta, 3))),
                cox = cbind(time = rexp(n, exp(eta)), status = rbinom(n, 1, 0.7)))
    for (name in names(penalties)) {
      fit <- do.call(sparsenal, c(list(x, y, family = family, nlambda = 3), penalties[[name]]))
      expect_identical(sum(fit$beta[, 1] != 0), 0L, label = paste("nonzero coefficients:", family, name, s))
    }
  }
})
