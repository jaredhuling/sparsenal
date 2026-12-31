test_that("closed likelihood domains account for boundary normals and free groups", {
  # The outcome depends on a difference in the group with weight zero.
  # The intercept and this difference are jointly movable. The feasible
  # interval is determined by all observations, including observations on the boundary.
  set.seed(553087773L)
  n <- 112
  X <- matrix(rnorm(n * 8), n)
  invisible(rnorm(n))
  h <- X[, 2] - X[, 1]
  eta <- 0.4 * h + 0.14 * X[, 6]
  for (fam in list(binomial("log"), poisson("identity"), poisson("sqrt"))) {
    logbin <- fam$family == "binomial"
    y <- if (logbin) rbinom(n, 1, plogis(eta)) else rpois(n, 1.65 * exp(eta))
    w <- sample(1:3, n, TRUE)
    off <- runif(n, -0.05, 0.05)
    dir <- if (logbin) -1 else 1
    for (pen in c("group", "groupmcp", "mcp", "ssl")) {
      a <- list(x = X, y = y, family = fam, weights = w, offset = off, penalty = pen)
      if (startsWith(pen, "group")) {
        a$groups <- rep(1:4, each = 2)
        a$group.weights <- c(0, rep(sqrt(2), 3))
      } else a$penalty.factor <- c(0, 0, rep(1, 6))
      if (grepl("mcp", pen)) a$gamma_scale <- "none"
      if (pen == "ssl") {
        a$lambda0 <- c(4, 15)
        a$theta <- 0.35
      } else a$lambda <- c(0.15, 0.04)
      f <- do.call(sparsenal, a)
      e <- predict(f, X, type = "link", newoffset = off)
      expect_true(all(f$certified), info = paste(fam$link, pen))
      expect_gte(min(dir * e), -1e-12)
      for (j in seq_len(ncol(e))) {
        # Starting from the fitted point move into the interior, with
        # the intercept compensating just enough to preserve feasibility.
        for (v in list(h, -h, rep(dir, n))) {
          loss <- function(t) {
            z <- e[, j] + t * v
            z <- z + dir * max(0, 1e-13 - min(dir * z))
            mu <- fam$linkinv(z)
            sum(fam$dev.resids(y, mu, w)) / (2 * sum(w))
          }
          expect_lt(loss(0) - optimize(loss, c(0, 0.5), tol = 1e-9)$objective, 1e-6)
        }
      }
    }
  }
})
