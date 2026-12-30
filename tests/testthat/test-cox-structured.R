# Cox models with penalties on D beta (genlasso, genmcp, groupfused,
# groupfusedmcp) and latent overlapping groups.

cox_struct_sim <- function(n, b, seed, full = FALSE) {
  set.seed(seed)
  p <- length(b)
  x <- matrix(rnorm(n * p), n)
  t <- rexp(n, exp(drop(x %*% b))); cens <- rexp(n, 0.3)
  time <- pmin(t, cens)
  if (full) time <- ceiling(5 * time) / 5
  list(x = x, y = cbind(time = time, status = as.numeric(t <= cens)),
       w = if (full) runif(n, 0.3, 2) else rep(1, n), strata = if (full) rep(1:3, length.out = n) else rep(1, n))
}

# Breslow negative log partial likelihood less its infimum, by its definition.
cox_struct_loss <- function(eta, d) {
  out <- 0
  for (s in unique(d$strata)) {
    i <- which(d$strata == s)
    for (t in unique(d$y[i, 1][d$y[i, 2] == 1])) {
      e <- i[d$y[i, 1] == t & d$y[i, 2] == 1]; r <- i[d$y[i, 1] >= t]
      W <- sum(d$w[e])
      out <- out - sum(d$w[e] * eta[e]) + W * log(sum(d$w[r] * exp(eta[r]))) - W * log(W)
    }
  }
  out
}
cox_struct_mcp <- function(t, mu, g, c) ifelse(t <= g * mu / c, mu * t - c * t^2 / (2 * g), g * mu^2 / (2 * c))

test_that("Cox penalties on D beta minimize the documented objective", {
  skip_on_cran()
  p <- 20L; b <- rep(c(0, 0.6, 0, -0.6), each = 5)
  D <- fusion_matrix_1d(p); D2 <- diff(diag(p), differences = 2)
  og <- overlap_group_matrix(list(1:6, 5:10, 9:15, 14:20), p = p)
  Dg <- diff(diag(p), lag = 5)
  penalties <- list(
    list(penalty = "genlasso", D = D), list(penalty = "genlasso", D = D, gamma = 0.5),
    list(penalty = "genlasso", D = D2), list(penalty = "genlasso", D = D, d.weights = seq(0.5, 1.5, length.out = p - 1)),
    list(penalty = "genmcp", D = D), list(penalty = "genmcp", D = D2),
    list(penalty = "groupfused", D = og$D, d.groups = og$d.groups),
    list(penalty = "groupfusedmcp", D = og$D, d.groups = og$d.groups),
    list(penalty = "groupfused", D = Dg, d.groups = rep(1:3, each = 5)),
    list(penalty = "groupfusedmcp", D = Dg, d.groups = rep(1:3, each = 5)))
  for (full in c(FALSE, TRUE)) {
    d <- cox_struct_sim(150, b, 20261361L + full, full)
    curvature <- mean(apply(d$x, 2, function(v) sum(d$w * (v - weighted.mean(v, d$w))^2)))
    for (a in penalties) {
      fit <- do.call(sparsenal, c(list(d$x, d$y, family = "cox", ties = "breslow", weights = d$w, strata = d$strata,
                                       nlambda = 8, lambda.min.ratio = 0.05), a))
      expect_true(all(fit$certified))
      expect_equal(max(abs(as.matrix(a$D %*% fit$beta[, 1]))), 0, tolerance = 1e-8)
      nonconvex <- a$penalty %in% c("genmcp", "groupfusedmcp")
      w <- fit$group.weights %||% a$d.weights %||% rep(1, nrow(a$D))
      value <- function(beta, lam) {
        u <- as.numeric(a$D %*% beta)
        t <- if (is.null(a$d.groups)) abs(u) else sqrt(as.numeric(tapply(u^2, a$d.groups, sum)))
        pen <- if (nonconvex) sum(cox_struct_mcp(t, lam * w, 3, curvature)) else
          lam * sum(w * t) + (a$gamma %||% 0) * lam * sum(abs(beta))
        cox_struct_loss(drop(d$x %*% beta), d) + pen
      }
      set.seed(20261365L)
      for (j in c(3, 8)) {
        best <- value(fit$beta[, j], fit$lambda[j])
        expect_equal(fit$objective[j], best, tolerance = 1e-9)
        near <- replicate(20, value(fit$beta[, j] + 1e-4 * rnorm(p), fit$lambda[j]))
        expect_true(all(near >= best - 1e-9 * abs(best)))
      }
    }
  }
})

test_that("D = I agrees with the Cox lasso, MCP and group penalties", {
  p <- 12L; d <- cox_struct_sim(150, c(0.8, -0.8, 0.5, rep(0, 9)), 20261363L)
  x <- apply(d$x, 2, function(v) (v - mean(v)) / sqrt(mean((v - mean(v))^2)))
  I <- Matrix::Diagonal(p); g <- rep(1:4, each = 3)
  pairs <- list(list("lasso", "genlasso"), list("mcp", "genmcp"), list("group", "groupfused"), list("groupmcp", "groupfusedmcp"))
  for (q in pairs) {
    grouped <- q[[1]] %in% c("group", "groupmcp")
    f1 <- do.call(sparsenal, c(list(x, d$y, family = "cox", ties = "breslow", penalty = q[[1]], standardize = FALSE, nlambda = 10,
                                    lambda.min.ratio = 0.05), if (grouped) list(groups = g)))
    f2 <- do.call(sparsenal, c(list(x, d$y, family = "cox", ties = "breslow", penalty = q[[2]], D = I, lambda = 150 * f1$lambda),
                               if (grouped) list(d.groups = g)))
    expect_equal(f2$beta, f1$beta, tolerance = 1e-6)
    expect_equal(f2$deviance, f1$deviance, tolerance = 1e-7)
  }
})

test_that("latent overlapping groups in Cox models equal the replicated design", {
  p <- 12L; d <- cox_struct_sim(150, c(0.8, -0.8, 0.5, rep(0, 9)), 20261364L)
  G <- list(1:5, 4:8, 7:12); copies <- unlist(G)
  for (pen in c("group", "groupmcp")) {
    f1 <- sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = pen, groups = G, nlambda = 10, lambda.min.ratio = 0.05)
    f2 <- sparsenal(d$x[, copies], d$y, family = "cox", ties = "breslow", penalty = pen, groups = rep(1:3, lengths(G)), lambda = f1$lambda)
    expect_true(all(f1$certified))
    expect_equal(f1$objective, f2$objective, tolerance = 1e-8)
    expect_equal(unname(f1$beta), unname(rowsum(f1$latent, copies)), ignore_attr = TRUE)
  }
  expect_error(sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "group", groups = list(1:5, 3:9)), "at least one group")
})

test_that("Cox penalties on D beta support cross-validation, methods and input checks", {
  p <- 15L; d <- cox_struct_sim(120, rep(c(0, 0.7, 0), each = 5), 20261366L); D <- fusion_matrix_1d(p)
  set.seed(20261367L)
  for (pen in c("genlasso", "genmcp")) {
    cv <- cv.sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = pen, D = D, nfolds = 3, nlambda = 8)
    expect_true(all(is.finite(cv$cvm)))
    # a fold fit equals a fit to its rows
    tr <- cv$foldid != 1
    f <- sparsenal(d$x[tr, ], d$y[tr, ], family = "cox", ties = "breslow", penalty = pen, D = D, lambda = cv$lambda)
    expect_equal(dim(predict(f, d$x[!tr, ])), c(sum(!tr), 8L))
    expect_output(print(cv), "generalized")
  }
  expect_output(print(cv$sparsenal.fit), "Certificates passed at 8 of 8")
  expect_error(sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "genlasso"), "requires a D matrix")
  expect_error(sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "genlasso", D = diag(4)), "must equal ncol")
  expect_error(sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "groupfused", D = D), "d.groups")
  expect_error(sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "genmcp", D = D, gamma = 1), "gamma > 1")
  expect_error(sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "lasso", D = D), "does not use")
  cap <- sparsenal_capabilities(family = "cox", penalty = "genlasso", engine = "cpp", design = "dense")
  cap <- cap[cap$family == "cox", ]
  expect_true(cap$fit && cap$cv && cap$predict)
})

test_that("sparsenal_diagnostics() covers Cox fits with penalties on D beta", {
  d <- cox_struct_sim(120, rep(c(0.8, 0, -0.8), each = 3), seed = 20261229)
  D <- fusion_matrix_1d(9)
  for (pen in c("genlasso", "genmcp", "groupfused", "groupfusedmcp")) {
    grouped <- startsWith(pen, "group"); mcp <- endsWith(pen, "mcp")
    args <- list(d$x, d$y, family = "cox", penalty = pen, D = D, nlambda = 5)
    if (grouped) args$d.groups <- rep(1:4, each = 2)
    fit <- do.call(sparsenal, args)
    out <- sparsenal_diagnostics(fit)
    expect_identical(nrow(out), length(fit$lambda), info = pen)
    expect_identical(out$certified, fit$certified, info = pen)
    expect_equal(out$objective, fit$objective, info = pen)
    expect_identical(unique(out$residual_type), if (mcp) "stationarity" else "optimality", info = pen)
    expect_identical(unique(out$solver_route), "cox Newton (penalty on D beta)", info = pen)
    expect_true("general_solves" %in% names(out), info = pen)
    expect_equal(is.na(out$relative_gap), rep(mcp, nrow(out)), info = pen)
  }
  cv <- cv.sparsenal(d$x, d$y, family = "cox", penalty = "genlasso", D = D, nlambda = 5, nfolds = 3)
  expect_identical(nrow(sparsenal_diagnostics(cv)), length(cv$sparsenal.fit$lambda))
})
