# The duality gap is checked before the active-set polish, which then runs only
# on points not yet accurate to rounding level (.genlasso_gap_screen), and tall
# designs are solved from X'X (genlasso_face_gram_pays). Neither changes the fit.

chain_data <- function(n, p, seed) {
  set.seed(seed)
  x <- matrix(rnorm(n * p), n) + rnorm(n)
  b <- rep(c(0, 1, -0.5, 0.7), length.out = 8)[cut(seq_len(p), 8, labels = FALSE)]
  list(x = x, y = drop(x %*% b) + rnorm(n))
}
fit_with <- function(env, ...) {
  old <- Sys.getenv(names(env), unset = NA, names = TRUE)
  do.call(Sys.setenv, as.list(env))
  on.exit(for (k in names(env)) if (is.na(old[[k]])) Sys.unsetenv(k) else do.call(Sys.setenv, as.list(old[k])))
  sparsenal(..., penalty = "genlasso")
}

test_that("the gap screen and the X'X route leave the path unchanged", {
  grid <- {
    id <- matrix(1:36, 6)
    graph_diff_matrix(rbind(cbind(c(id[-6, ]), c(id[-1, ])), cbind(c(id[, -6]), c(id[, -1]))), 36)
  }
  cases <- list(
    list(chain_data(200, 40, 885201), fusion_matrix_1d(40), 0),
    list(chain_data(200, 40, 885202), fusion_matrix_1d(40), 0.3),
    list(chain_data(30, 60, 885203), fusion_matrix_1d(60), 0),
    list(chain_data(150, 36, 885204), grid, 0),
    list(chain_data(150, 40, 885205), trendfilter_matrix(40, 1), 0))
  for (cs in cases) {
    d <- cs[[1]]
    new <- sparsenal(d$x, d$y, penalty = "genlasso", D = cs[[2]], gamma = cs[[3]], nlambda = 25)
    old <- fit_with(c(SSNAL_GAP_SCREEN = "0", SSNAL_FACE_GRAM = "0"), d$x, d$y, D = cs[[2]],
                    gamma = cs[[3]], nlambda = 25)
    expect_equal(new$lambda, old$lambda)
    expect_true(all(new$certified))
    expect_lt(max(new$gap), 1e-6)
    expect_equal(as.matrix(new$beta), as.matrix(old$beta), tolerance = 1e-8)
    expect_equal(new$objective, old$objective, tolerance = 1e-10)
    # the reported deviance is that of the returned coefficients
    expect_equal(new$deviance, unname(colSums((d$y - d$x %*% as.matrix(new$beta))^2)), tolerance = 1e-10)
  }
})

test_that("reported deviance and objective respect observation weights", {
  d <- chain_data(200, 40, 885206)
  w <- rep(c(0.5, 1, 2.5, 4), 50)
  new <- sparsenal(d$x, d$y, penalty = "genlasso", D = fusion_matrix_1d(40), weights = w, nlambda = 15)
  old <- fit_with(c(SSNAL_GAP_SCREEN = "0"), d$x, d$y, D = fusion_matrix_1d(40), weights = w, nlambda = 15)
  expect_equal(new$deviance, old$deviance, tolerance = 1e-10)
  expect_equal(new$objective, old$objective, tolerance = 1e-10)
  z <- d$y; D <- fusion_matrix_1d(200)
  s <- sparsenal(NULL, z, penalty = "genlasso", D = D, weights = w, nlambda = 15)
  r2 <- (as.matrix(s$beta) - z)^2
  ratio <- s$deviance / colSums(w * r2)
  expect_equal(ratio, rep(ratio[1], length(ratio)), tolerance = 1e-8)
})

test_that("points that are certified but not yet accurate are still polished", {
  id <- matrix(1:400, 20)
  D <- graph_diff_matrix(rbind(cbind(c(id[-20, ]), c(id[-1, ])), cbind(c(id[, -20]), c(id[, -1]))), 400)
  set.seed(885207)
  y <- as.numeric(outer(1:20, 1:20, function(i, j) (i > 10) + (j > 12))) + rnorm(400)
  f <- sparsenal(NULL, y, penalty = "genlasso", D = D, nlambda = 20)
  old <- fit_with(c(SSNAL_GAP_SCREEN = "0"), NULL, y, D = D, nlambda = 20)
  expect_true(all(f$certified))
  # every point is as accurate as with the polish tried on all of them
  expect_true(all(f$kkt <= pmax(old$kkt, 1e-9)))
  expect_equal(as.matrix(f$beta), as.matrix(old$beta), tolerance = 1e-8)
})
