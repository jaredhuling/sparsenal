test_that("plot runs for each xvar without error", {
  set.seed(1); n <- 100; p <- 10
  x <- matrix(rnorm(n * p), n, p)
  y <- as.numeric(x %*% c(2, -1, rep(0, p - 2))) + rnorm(n)
  fit <- sparsenal(x, y, penalty = "lasso")
  skip_if_not_installed("ggplot2", "3.5.0")
  tmp <- tempfile(fileext = ".pdf"); pdf(tmp)
  on.exit({ dev.off(); unlink(tmp) }, add = TRUE)
  for (p in list(plot(fit, xvar = "lambda"), plot(fit, xvar = "norm"),
                 plot(fit, xvar = "dev"), plot(fit, xvar = "lambda", label = TRUE))) {
    expect_s3_class(p, "ggplot")
    expect_no_warning(ggplot2::ggplotGrob(p))
  }
})
