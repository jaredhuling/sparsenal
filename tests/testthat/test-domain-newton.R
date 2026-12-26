# Newton steps that hold linear predictors at zero for the likelihoods with a
# closed domain (inst/include/genlasso_domain_newton.h): Poisson models with
# the square root and identity links, and log-binomial models.

chain_rows <- function(p) Matrix::bandSparse(p - 1, p, k = 0:1, diagonals = list(rep(-1, p - 1), rep(1, p - 1)))
sim_domain <- function(link, n, p, seed) {
  set.seed(seed)
  x <- matrix(rnorm(n * p), n)
  b <- rep(0, p); k <- p %/% 6; b[(k + 1):(2 * k)] <- 1; b[(4 * k + 1):(5 * k)] <- -1
  e <- 0.7 * drop(x %*% b) / sqrt(sum(b^2))
  y <- switch(link, sqrt = rpois(n, pmax(0.8 + e, 0)^2), identity = rpois(n, pmax(1 + e, 0)),
              log = rbinom(n, 1, exp(pmin(-0.8 + e, 0))))
  list(x = x, y = y, family = switch(link, sqrt = poisson("sqrt"), identity = poisson("identity"), log = binomial("log")))
}
domain_loss <- function(link, y, e, w = 1) sum(w * switch(link,
  sqrt = e^2 - ifelse(y > 0, 2 * y * log(e), 0), identity = e - ifelse(y > 0, y * log(e), 0),
  log = -y * e - ifelse(y < 1, log(-expm1(e)), 0)))
inside <- function(link, e) if (link == "log") all(e <= 0) else all(e >= 0)
old_route <- function(code) withr::with_envvar(c(SSNAL_DOMAIN_NEWTON = "0"), code)

test_that("generalized lasso fits with means at the boundary agree with the previous solver", {
  skip_on_cran()
  for (link in c("sqrt", "identity", "log")) for (type in c("chain", "sparse", "trend")) {
    d <- sim_domain(link, 120, 24, 9101)
    D <- switch(type, chain = chain_rows(24), sparse = rbind(chain_rows(24), Matrix::Diagonal(24)),
                trend = chain_rows(23) %*% chain_rows(24))
    new <- sparsenal(d$x, d$y, family = d$family, penalty = "genlasso", D = D, nlambda = 6, lambda.min.ratio = 0.01)
    old <- old_route(sparsenal(d$x, d$y, family = d$family, penalty = "genlasso", D = D, lambda = new$lambda))
    e1 <- sweep(d$x %*% new$beta, 2, new$a0, "+"); e0 <- sweep(d$x %*% old$beta, 2, old$a0, "+")
    info <- paste(link, type)
    expect_true(all(new$certified), info = info)
    expect_gt(sum(abs(e1[, 6]) < 1e-8), 0)
    expect_true(all(if (link == "log") e1 < 0 else e1 > 0), info = info)
    expect_lt(max(abs(e1 - e0)), 2e-4)
    F <- function(e, b, l) domain_loss(link, d$y, e) + l * sum(abs(as.numeric(D %*% b)))
    for (k in 1:6) expect_lt(F(e1[, k], new$beta[, k], new$lambda[k]) - F(e0[, k], old$beta[, k], new$lambda[k]), 1e-3 * abs(F(e0[, k], old$beta[, k], new$lambda[k])))
  }
})

test_that("feasible moves do not lower the generalized MCP objective, and few stages are needed", {
  skip_on_cran()
  for (link in c("sqrt", "identity", "log")) {
    d <- sim_domain(link, 150, 24, 9203); D <- rbind(chain_rows(24), Matrix::Diagonal(24)); gam <- 3
    set.seed(9204); w <- sample(1:2, 150, TRUE)
    f <- sparsenal(d$x, d$y, family = d$family, penalty = "genmcp", D = D, gamma = gam, weights = w, nlambda = 6,
                   lambda.min.ratio = 0.03)
    expect_true(all(f$certified), info = link)
    expect_lt(sum(f$lla_stages), 60)
    xc <- sweep(d$x, 2, colSums(w * d$x) / sum(w)); cc <- sum(w * xc^2) / 24
    F <- function(b, a, l) {
      t <- abs(as.numeric(D %*% b))
      domain_loss(link, d$y, a + drop(d$x %*% b), w) +
        sum(ifelse(t <= gam * l / cc, l * t - cc * t^2 / (2 * gam), gam * l^2 / (2 * cc)))
    }
    set.seed(9205); tried <- 0
    for (k in 4:6) {
      b <- f$beta[, k]; a <- f$a0[k]; at <- F(b, a, f$lambda[k]); s <- if (link == "log") -1 else 1
      expect_gt(sum(abs(a + d$x %*% b) < 1e-8), 0)
      for (r in 1:200) {
        v <- if (r %% 2) rnorm(24) else as.numeric(seq_len(24) %in% (sample(24, 1) + 0:sample(6, 1)))
        b1 <- b + sample(c(-1, 1), 1) * 1e-4 * v
        a1 <- a + s * max(0, -min(s * (a + d$x %*% b1)))      # the smallest move back into the domain
        tried <- tried + 1
        expect_gt(F(b1, a1, f$lambda[k]), at - 1e-9 * abs(at))
      }
    }
  }
})

test_that("rows with prior weight zero, offsets and sparse designs are supported", {
  for (link in c("sqrt", "identity", "log")) {
    d <- sim_domain(link, 150, 24, 9301)
    set.seed(9302); w <- rep(1:0, c(130, 20)); off <- rnorm(150, 0, 0.1)
    x <- d$x * (matrix(runif(150 * 24), 150) < 0.3); D <- chain_rows(24)
    for (pen in c("genlasso", "genmcp")) {
      f <- sparsenal(x, d$y, family = d$family, penalty = pen, D = D, weights = w, offset = off, nlambda = 6)
      g <- sparsenal(Matrix::Matrix(x, sparse = TRUE), d$y, family = d$family, penalty = pen, D = D, weights = w,
                     offset = off, lambda = f$lambda)
      expect_true(all(f$certified) && all(g$certified), info = paste(link, pen))
      e <- sweep(x %*% f$beta, 2, f$a0, "+") + off
      expect_true(all(if (link == "log") e < 0 else e > 0))
      if (pen == "genlasso") expect_equal(as.matrix(g$beta), as.matrix(f$beta), tolerance = 1e-4, ignore_attr = TRUE)
    }
  }
})

test_that("paths with more predictors than observations end with finite certificates", {
  for (link in c("sqrt", "identity", "log")) {
    d <- sim_domain(link, 40, 60, 9401)
    f <- suppressWarnings(sparsenal(d$x, d$y, family = d$family, penalty = "genmcp",
                                    D = rbind(chain_rows(60), Matrix::Diagonal(60)), nlambda = 8))
    expect_true(all(is.finite(f$kkt)), info = link)
    expect_true(all(f$certified[-length(f$lambda)]), info = link)
  }
})
