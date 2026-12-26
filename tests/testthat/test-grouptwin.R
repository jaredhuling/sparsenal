# Group TWIN (penalty = "grouptwin.a" / "grouptwin.b"): lambda sum_g w_g rho(||beta_g||; tau).
.gt_rho <- function(u, v, t) if (v == 0) ifelse(u <= 0, 0, ifelse(u <= 4 * t / 3, 1 - ((u - t) / t)^2, (32 * t / 27) / u)) else
  ifelse(u <= 0, 0, ifelse(u < 1.5 * t, 1 - ((u - t) / t)^2, ifelse(u <= 2 * t, ((u - 2 * t) / t)^2 + .5, .5)))

test_that("the block solver is the global minimizer of the group TWIN block problem", {
  skip_on_cran()
  set.seed(20261020)
  for (rep in 1:30) {
    v <- rep %% 2; tau <- runif(1, 0.2, 1); th <- runif(1, 0, pi)
    Q <- cbind(c(cos(th), sin(th)), c(-sin(th), cos(th))); e <- runif(2, 0.05, 2)
    H <- Q %*% diag(e) %*% t(Q); c <- drop(H %*% rnorm(2, sd = 1.5 * tau)); mu <- runif(1, 0.01, 1) * tau * sqrt(sum(c^2))
    f <- function(u) 0.5 * sum(u * (H %*% u)) - sum(c * u) + mu * .gt_rho(sqrt(sum(u^2)), v, tau)
    u <- group_twin_block_cpp(H, c, mu, v, tau, c(0, 0))
    R <- 4 * max(sqrt(sum(c^2)) / min(e), 3 * tau)
    grid <- expand.grid(a = seq(0, 2 * pi, length.out = 361), r = seq(0, R, length.out = 400))
    best <- min(apply(grid, 1, function(z) f(z[2] * c(cos(z[1]), sin(z[1])))), 0)
    expect_lte(f(u), best + 1e-9 * (1 + abs(best)))
  }
})

test_that("group TWIN paths on correlated groups are certified, for both shapes", {
  set.seed(4); n <- 200; k <- 4; ng <- 15; p <- k * ng
  Z <- matrix(rnorm(n * p), n, p); grp <- rep(seq_len(ng), each = k)
  X <- Z + Z[, rep((seq_len(ng) - 1) * k + 1, each = k)]
  y <- drop(X[, 1:8] %*% rep(c(1, -0.5), 4)) + rnorm(n)
  for (pen in c("grouptwin.a", "grouptwin.b")) {
    f <- sparsenal(X, y, penalty = pen, groups = grp, nlambda = 25, control = list(fdev = 0))
    expect_equal(length(f$lambda), 25L)
    expect_true(all(f$certified))
    expect_true(all(f$beta[, 1] == 0))
  }
})

test_that("singleton groups reproduce the TWIN lasso objective and path head", {
  set.seed(5); n <- 150; p <- 20; X <- matrix(rnorm(n * p), n, p)
  y <- drop(X[, 1:4] %*% c(1, -1, 0.8, 0.5)) + rnorm(n)
  ft <- sparsenal(X, y, penalty = "twin.b", nlambda = 15)
  fg <- sparsenal(X, y, penalty = "grouptwin.b", groups = seq_len(p), group.weights = rep(1, p),
                  lambda = ft$lambda)
  expect_true(all(fg$certified))
  # Both are certified local minimizers; the group fit is never worse by more than rounding
  # at lambdas where both land in the same basin, and the objectives agree at the head.
  expect_equal(fg$objective[1:3], ft$objective[1:3], tolerance = 1e-8)
  s <- sparsenal:::standardize_inputs(X, y)
  lg <- group_twin_lambda_max_cpp(s$Xs / sqrt(n), s$yc / sqrt(n), 0:(p - 1), rep(1, p), 1L, 0.15)
  lt <- sparsenal:::.twin_lambda_max(crossprod(s$Xs / sqrt(n), s$yc / sqrt(n)), 1L, 0.15)
  expect_equal(lg, lt, tolerance = 0.011)   # .twin_lambda_max brackets to a 1.01 ratio
})

test_that("group TWIN is reachable from cv.sparsenal; sparse x is refused", {
  set.seed(6); n <- 120; p <- 30; X <- matrix(rnorm(n * p), n, p); grp <- rep(1:10, each = 3)
  y <- drop(X[, 1:3] %*% c(1, -1, 1)) + rnorm(n)
  cv <- cv.sparsenal(X, y, penalty = "grouptwin.b", groups = grp, nfolds = 3, nlambda = 12)
  expect_true(is.finite(cv$lambda.min))
  expect_error(sparsenal(Matrix::Matrix(X, sparse = TRUE), y, penalty = "grouptwin.b", groups = grp), "dense")
})

test_that("twin.a groups with dependent columns are not certified (unbounded descent)", {
  # All four levels of each factor are coded, so each centered group has rank 3:
  # its null direction leaves the fit unchanged while the group norm grows, and
  # beyond tau twin.a then lowers the objective toward an unattained infimum.
  set.seed(20261029); n <- 80
  F <- replicate(3, sample(1:4, n, TRUE))
  X <- do.call(cbind, lapply(1:3, function(g) outer(F[, g], 1:4, "==") * 1))
  grp <- rep(1:3, each = 4)
  y <- drop(X[, 1:4] %*% c(0, 1.5, -1, 2)) + rnorm(n)
  fa <- suppressWarnings(sparsenal(X, y, penalty = "grouptwin.a", groups = grp, nlambda = 20))
  flagged <- fa$stopping_reason == "unbounded_descent"
  expect_true(any(flagged))
  expect_false(any(fa$certified[flagged]))
  expect_true(all(fa$kkt[flagged] <= fa$tol))   # the residual passes; the flag does not rest on it
  expect_warning(sparsenal(X, y, penalty = "grouptwin.a", groups = grp, nlambda = 20), "not a local minimizer")
  # Along the group's null direction (a constant shift of its raw coefficients,
  # absorbed by the intercept) the objective falls.
  j <- which(flagged)[1]; s <- fa$fit_spec
  Xs <- scale(X, s$center, s$scale); bs <- fa$beta[, j] * s$scale
  g <- which.max(tapply(bs^2, grp, sum)); v <- s$scale * (grp == g)
  expect_lt(max(abs(Xs %*% v)), 1e-10)
  obj <- function(b) {
    tn <- sqrt(tapply(b^2, grp, sum))
    sum((y - mean(y) - Xs %*% b)^2) / (2 * n) + fa$lambda[j] * sum(fa$group.weights * .gt_rho(tn, 0, s$tau))
  }
  expect_equal(obj(bs), fa$objective[j], tolerance = 1e-8)
  expect_lt(obj(bs + 100 * v), obj(bs))
  # twin.b on the same groups and twin.a on full-rank groups are unaffected.
  fb <- sparsenal(X, y, penalty = "grouptwin.b", groups = grp, nlambda = 20)
  expect_false(any(fb$stopping_reason == "unbounded_descent"))
  fr <- suppressWarnings(sparsenal(X[, -c(1, 5, 9)], y, penalty = "grouptwin.a",
                                   groups = grp[-c(1, 5, 9)], nlambda = 20))
  expect_false(any(fr$stopping_reason == "unbounded_descent"))
})

test_that("cv.sparsenal names unbounded descent when no twin.a lambda can be certified", {
  set.seed(20261029); n <- 80
  F <- replicate(3, sample(1:4, n, TRUE))
  X <- do.call(cbind, lapply(1:3, function(g) outer(F[, g], 1:4, "==") * 1))
  grp <- rep(1:3, each = 4)
  y <- drop(X[, 1:4] %*% c(0, 1.5, -1, 2)) + rnorm(n)
  res <- tryCatch(suppressWarnings(cv.sparsenal(X, y, penalty = "grouptwin.a", groups = grp,
                                                nlambda = 20, nfolds = 3)), error = identity)
  if (inherits(res, "error")) {
    expect_match(conditionMessage(res), "unbounded descent")
    expect_match(conditionMessage(res), "twin.b")
  } else {
    i <- match(res$lambda.min, res$lambda)
    expect_false(res$sparsenal.fit$stopping_reason[i] %in% "unbounded_descent")
  }
})
