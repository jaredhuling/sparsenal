# Printed header of infer() results: what was selected, how, and what is tested.

psi_print_data <- function(seed, n = 80, p = 8, signal = 1.2) {
  set.seed(seed)
  x <- matrix(rnorm(n * p), n, p, dimnames = list(NULL, paste0("x", seq_len(p))))
  y <- drop(x %*% c(rep(signal, 3), rep(0, p - 3)) + rnorm(n))
  list(x = x, y = y)
}

test_that("the split header states the randomized copy, rule, lambda, refit and selected set", {
  d <- psi_print_data(20261116)
  cv <- cv.sparsenal(d$x, d$y, nfolds = 3, nlambda = 8, parallel = FALSE)
  res <- infer(cv, d$x, d$y, s = "lambda.1se", sigma = 1, nfolds = 3, nlambda = 8,
               seed = 20261117, parallel = FALSE)
  out <- capture.output(print(res))
  expect_identical(out[1], "Post-selection inference by randomized splitting")
  expect_identical(out[2], sprintf(
    "Selection: repeated on a randomized copy of y (noise ratio 1); lambda.1se = %s on that copy",
    format(signif(res$selection_lambda, 4))))
  expect_identical(out[3],
    "Estimates: unpenalized least-squares refit on the independent inference copy of y")
  expect_identical(out[4], sprintf("Selected (%d): %s", length(res$selected),
                                   paste(colnames(d$x)[res$selected], collapse = ", ")))
  expect_identical(res$select_s, "lambda.1se")
  expect_true(any(out == "Validity: conditional Gaussian"))
  expect_output(summary(res), "Post-selection inference by randomized splitting")
})

test_that("the polyhedral header states the fixed-lambda conditioning", {
  d <- psi_print_data(20261118)
  fit <- sparsenal(d$x, d$y, lambda = 0.2, tol = 1e-8)
  res <- infer(fit, d$x, d$y, s = 0.2, sigma = 1)
  out <- capture.output(print(res))
  expect_identical(out[1], "Post-selection inference by the polyhedral method (lasso)")
  expect_identical(out[2], paste0("Inference: conditional on the selection event at the ",
                                  "fixed lambda = 0.2, using all of y"))
  expect_match(out[3], "^Selected \\([0-9]+\\): x1")
  # The path fit and the fixed-lambda refit agree here, so no comparison note.
  expect_setequal(unname(res$fit_selected), res$selected)
  expect_false(any(grepl("path fit's set", out)))
})

test_that("infer() stores the fit's own selected set at s", {
  d <- psi_print_data(20261119)
  cv <- cv.sparsenal(d$x, d$y, nfolds = 3, nlambda = 8, parallel = FALSE)
  for (rule in c("lambda.min", "lambda.1se")) {
    res <- infer(cv, d$x, d$y, s = rule, sigma = 1, nfolds = 3, nlambda = 8,
                 seed = 20261120, parallel = FALSE)
    b <- as.numeric(coef(cv, s = rule))[-1]
    expect_false(is.null(res$fit_selected))
    expect_identical(unname(res$fit_selected), which(abs(b) > 1e-8))
    expect_identical(names(res$fit_selected), colnames(d$x)[abs(b) > 1e-8])
  }
  # A plain path fit without s names no lambda, so there is nothing to compare.
  fit <- sparsenal(d$x, d$y, nlambda = 6)
  res <- infer(fit, d$x, d$y, sigma = 1, nfolds = 3, nlambda = 6, seed = 20261121,
               parallel = FALSE)
  expect_null(res$fit_selected)
  # Structural (generalized lasso) results compare boundary rows of D.
  D <- fusion_matrix_1d(ncol(d$x))
  gfit <- sparsenal(d$x, d$y, penalty = "genlasso", D = D, lambda = 2, tol = 1e-8)
  gres <- infer(gfit, d$x, d$y, s = 2, sigma = 1)
  expect_setequal(gres$fit_selected, which(abs(as.numeric(D %*% gfit$beta[, 1])) > 1e-8))
})

test_that("the comparison note appears exactly when the two sets differ", {
  note <- "The fit's own set from all of y"
  # mtcars at lambda.1se: the fit on all of y and the split selection differ.
  x <- as.matrix(mtcars[, -1]); y <- mtcars$mpg
  set.seed(20261108)
  cv <- cv.sparsenal(x, y, parallel = FALSE)
  res <- infer(cv, x, y, s = "lambda.1se", seed = 20261122)
  differ <- !setequal(unname(res$fit_selected), res$selected)
  out <- capture.output(print(res))
  expect_true(differ)
  expect_identical(sum(grepl(note, out, fixed = TRUE)), 1L)
  expect_true(any(grepl(paste0("(", paste(names(res$fit_selected), collapse = ", "),
                               ") is shown for comparison only and is not tested."),
                        out, fixed = TRUE)))
  # Strong signals: both selections recover the same set, and no note is printed.
  d <- psi_print_data(20261123, n = 200, signal = 3)
  cv2 <- cv.sparsenal(d$x, d$y, nfolds = 5, parallel = FALSE)
  res2 <- infer(cv2, d$x, d$y, s = "lambda.1se", sigma = 1, seed = 20261124)
  expect_setequal(unname(res2$fit_selected), res2$selected)
  expect_false(any(grepl(note, capture.output(print(res2)), fixed = TRUE)))
  # The note follows the comparison itself, in both directions.
  res2$fit_selected <- c(x1 = 1L)
  expect_identical(sum(grepl(note, capture.output(print(res2)), fixed = TRUE)), 1L)
  res$fit_selected <- stats::setNames(res$selected, colnames(x)[res$selected])
  expect_false(any(grepl(note, capture.output(print(res)), fixed = TRUE)))
})
