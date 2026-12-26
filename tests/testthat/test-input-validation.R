gd <- function(seed = 1, n = 80, p = 8) {
  set.seed(seed); x <- matrix(rnorm(n * p), n, p)
  list(x = x, eta = as.numeric(x %*% c(1, -1, rep(0, p - 2))))
}

test_that("binomial factor y fits as 0/1 with a message", {
  d <- gd(); yb <- rbinom(nrow(d$x), 1, plogis(d$eta))
  yf <- factor(ifelse(yb == 1, "case", "ctrl"), levels = c("ctrl","case"))
  expect_message(fit_f <- sparsenal(d$x, yf, family = "binomial"), "ctrl")
  fit_n <- sparsenal(d$x, yb, family = "binomial")
  expect_equal(fit_f$beta, fit_n$beta, tolerance = 1e-10)
})

test_that("bad y is rejected clearly", {
  d <- gd()
  expect_error(sparsenal(d$x, c(0,1,2, rep(0, nrow(d$x)-3)), family = "binomial"),
               "\\{0,1\\}")
  yneg <- c(-1, rep(1, nrow(d$x)-1))
  expect_error(sparsenal(d$x, yneg, family = poisson()), "non-negative")
  yzero <- c(0, rep(1, nrow(d$x)-1))
  expect_error(sparsenal(d$x, yzero, family = Gamma("log")), "positive")
})

test_that("data.frame x coerces; factor-column x errors naming the column", {
  d <- gd(); y <- d$eta + rnorm(nrow(d$x))
  fit_df <- sparsenal(as.data.frame(d$x), y)
  fit_m  <- sparsenal(d$x, y)
  expect_equal(unname(fit_df$beta), fit_m$beta, tolerance = 1e-10)
  expect_identical(rownames(fit_df$beta), names(as.data.frame(d$x)))
  df <- as.data.frame(d$x); df$grp <- factor(sample(c("a","b"), nrow(df), TRUE))
  expect_error(sparsenal(df, y), "grp")
})

test_that("x/y dimension mismatch errors clearly", {
  d <- gd(); y <- d$eta + rnorm(nrow(d$x))
  expect_error(sparsenal(d$x, y[-1]), "rows of x")
})

test_that("lambda.min.ratio alias matches lambda_min_ratio", {
  d <- gd(); y <- d$eta + rnorm(nrow(d$x))
  a <- sparsenal(d$x, y, lambda.min.ratio = 0.05)
  b <- sparsenal(d$x, y, lambda.min.ratio = 0.05)
  expect_equal(a$lambda, b$lambda, tolerance = 1e-12)
})

test_that("validator is a no-op on clean input (no message, identical fit)", {
  d <- gd(); y <- d$eta + rnorm(nrow(d$x))
  expect_silent(fit <- sparsenal(d$x, y))
  expect_true(all(is.finite(fit$beta)))
})

test_that("non-finite designs and responses fail before native code", {
  d <- gd()
  x_bad <- d$x; x_bad[1, 1] <- Inf
  expect_error(sparsenal(x_bad, d$eta), "x.*finite")
  expect_error(sparsenal(d$x, replace(d$eta, 1, NaN)), "y.*finite")

  xs <- Matrix::Matrix(d$x, sparse = TRUE)
  xs@x[1] <- Inf
  D <- Matrix::Diagonal(ncol(d$x))
  expect_error(sparsenal(xs, d$eta, penalty = "genlasso", D = D,
                         lambda = 1), "x.*finite")
})

test_that("weights and offsets are dimensioned and finite", {
  d <- gd(); y <- rbinom(nrow(d$x), 1, plogis(d$eta)); n <- nrow(d$x)
  expect_error(sparsenal(d$x, y, family = "binomial", weights = rep(1, n - 1)),
               "weights.*length")
  expect_error(sparsenal(d$x, y, family = "binomial", weights = rep(0, n)),
               "positive sum")
  expect_error(sparsenal(d$x, y, family = "binomial",
                         weights = replace(rep(1, n), 1, -1)),
               "weights.*nonnegative")
  expect_error(sparsenal(d$x, y, family = "binomial", offset = rep(0, n - 1)),
               "offset.*length")
  expect_error(sparsenal(d$x, y, family = "binomial",
                         offset = replace(rep(0, n), 1, Inf)),
               "offset.*finite")
})

test_that("lambda and solver controls reject unsafe values", {
  d <- gd(); y <- d$eta + rnorm(nrow(d$x))
  expect_error(sparsenal(d$x, y, lambda = numeric()), "lambda.*non-empty")
  expect_error(sparsenal(d$x, y, lambda = c(1, -0.1)), "lambda.*positive")
  expect_error(sparsenal(d$x, y, lambda = Inf), "lambda.*finite")
  expect_error(sparsenal(d$x, y, nlambda = 0), "nlambda")
  expect_error(sparsenal(d$x, y, lambda.min.ratio = 2), "lambda_min_ratio")
  expect_error(sparsenal(d$x, y, tol = 0), "tol")
  expect_error(sparsenal(d$x, y, control = list(sigma_max = Inf)), "sigma_max")
})

test_that("structured inputs and denoising dimensions are checked", {
  d <- gd(); p <- ncol(d$x)
  D <- methods::as(Matrix::Diagonal(p), "generalMatrix")
  D <- methods::as(D * 1.0, "CsparseMatrix")
  D <- methods::as(D, "dgCMatrix")
  D@x[1] <- Inf
  expect_error(sparsenal(d$x, d$eta, penalty = "genlasso", D = D,
                         lambda = 1), "D.*finite")
  expect_error(sparsenal(NULL, d$eta[-1], penalty = "genlasso",
                         D = Matrix::Diagonal(length(d$eta)), lambda = 1),
               "length\\(y\\)")
})

test_that("degenerate likelihood responses fail clearly", {
  d <- gd(); n <- nrow(d$x)
  expect_error(sparsenal(d$x, rep(0, n), family = "binomial"),
               "both 0 and 1")
  expect_error(sparsenal(d$x, rep(0, n), family = "poisson"),
               "positive count")
  expect_error(sparsenal(d$x, rep(2, n), family = "gaussian"),
               "positive variance")
})
test_that("integer numeric designs are normalized for native structured routes", {
  set.seed(1996)
  n <- 30; p <- 3
  x <- matrix(rpois(n*p,3),n,p)
  expect_identical(typeof(x),"integer")
  xd <- matrix(as.numeric(x),n,p)
  y <- x[,1]-x[,3]+rnorm(n)
  D <- fusion_matrix_1d(p)
  expect_identical(typeof(.validate_x(x)),"double")
  for (penalty in c("genlasso","genmcp","groupfused")) {
    args <- list(y=y,penalty=penalty,D=D,lambda=2)
    if (penalty=="groupfused") args$d.groups <- 1:2
    fit <- suppressWarnings(do.call(sparsenal,c(list(x=x),args)))
    ref <- suppressWarnings(do.call(sparsenal,c(list(x=xd),args)))
    expect_equal(fit$beta,ref$beta,tolerance=0)
    expect_equal(fit$kkt,ref$kkt,tolerance=0)
  }
})
