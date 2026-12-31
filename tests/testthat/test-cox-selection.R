test_that("both Cox selection rules exclude uncertified full and training fits", {
  skip_if_not_installed("testthat", "3.2.0")
  set.seed(sum(utf8ToInt("Cox eligibility for both selection rules")))
  n <- 120L
  x <- matrix(rnorm(n * 4), n)
  y <- cbind(time = rexp(n, exp(x[, 1])), status = rep(c(1, 0, 1, 1), 30))
  fold <- rep_len(1:3, n)
  fit <- .sparsenal_cox
  none <- FALSE
  # Isolate certification from the solver's numerical stopping behavior.
  local_mocked_bindings(.sparsenal_cox = function(...) {
    f <- fit(...)
    if (none) f$certified[] <- FALSE else if (is.null(list(...)$.rows))
      f$certified[1] <- FALSE else f$certified[3] <- FALSE
    f
  }, .package = "sparsenal")
  for (measure in c("deviance", "deviance.lp", "C")) {
    expect_warning(z <- cv.sparsenal(x, y, family = "cox", foldid = fold,
      lambda = c(0.2, 0.08, 0.03), type.measure = measure), "excluded 2 of 3")
    expect_identical(z$eligible, c(FALSE, TRUE, FALSE))
    expect_true(all(is.na(z$cvm[c(1, 3)])))
    expect_true(all(is.na(z$cvsd[c(1, 3)])))
    expect_true(all(z$index == 2))
    expect_true(all(z$fold_uncertified == 1L))
    expect_true(all(!z$fold_diagnostics$certified[3, ]))
    detail <- sparsenal_diagnostics(z, folds = TRUE)
    expect_identical(detail$eligible, rep(z$eligible, 4))
  }
  none <- TRUE
  expect_error(cv.sparsenal(x, y, family = "cox", lambda = c(0.2, 0.08),
                             foldid = fold), "No lambda is certified")
})

test_that("a Cox training fold must contain information", {
  x <- cbind(sin(1:90), cos(1:90))
  fold <- rep_len(1:3, 90L)
  y <- cbind(time = seq_len(90), status = as.numeric(fold == 1))
  cv <- function(id, w) cv.sparsenal(x, y, family = "cox", weights = w,
                                      lambda = c(0.5, 0.3), foldid = id)
  expect_error(cv(replace(fold, 2, NA), rep(1, 90)), "nonmissing")
  expect_error(cv(fold, rep(1, 90)), "training fold needs an event")
  y[, 2] <- 1
  expect_error(cv(fold, as.numeric(fold != 2)), "positive total weight")
})
