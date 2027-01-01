test_that("equal first differences define a prediction across an empty run", {
  n <- 144L
  k <- rep(c(1L, 2L, 5L, 6L), length.out = n)
  g <- ordered(LETTERS[k], levels = LETTERS[1:6])
  d <- data.frame(g = g, y = 1 + (k >= 5) * 3 + sin(seq_len(n)) / 10)
  E <- cbind(LETTERS[1:5], LETTERS[2:6])[c(2, 5, 4, 3, 1), 2:1]
  target <- data.frame(g = LETTERS[1:6])
  for (p in c("lasso", "mcp")) for (ref in c("A", "C", "F")) {
    f <- suppressMessages(sparsenal(y ~ fuse(g, neighbors = E, reference = ref),
                                    data = d, penalty = p, lambda = c(.08, .02)))
    expect_true(all(f$certified))
    z <- as.matrix(predict(f, target))
    expect_true(all(z[5, ] - z[2, ] > 2))
    for (i in 3:4) {
      a <- if (p == "mcp") 0 else (i - 2) / 3
      expect_equal(z[i, ], (1 - a) * z[2, ] + a * z[5, ], tolerance = 1e-8)
    }
    expect_equal(sparsenal_diagnostics(f)$empty_runs, c(1L, 1L))
    expect_equal(f$empty_levels[[1L]]$applied, 1:2)
    expect_error(predict(f, data.frame(g = "G")), "not in the training data")
    # Evaluate the original penalty, including both empty levels.
    op <- f$term_penalty
    m <- abs(as.matrix(op$D %*% f$beta))
    r <- outer(op$w, f$lambda)
    penalty <- if (p == "lasso") r * m else r * pmin(m, r * f$gamma) -
      pmin(m, r * f$gamma)^2 / (2 * f$gamma)
    loss <- colMeans((d$y - z[k, ])^2) / 2
    expect_equal(loss + colSums(penalty), f$objective, tolerance = 1e-7)
    X <- .formula_newx(f$design, d)$x
    sel <- .terms_selected_design(f, 1L, X)
    expect_equal(qr(cbind(1, sel$Z))$rank, 1L + ncol(sel$Z))
    expect_false(any(grepl("C|D", sel$label)))
  }
})

test_that("joint slopes agree across column orders when a fold omits a level", {
  set.seed(sum(utf8ToInt("joint slopes across an empty level")))
  k <- rep(1:5, 36)
  x <- rnorm(length(k)); z <- rnorm(length(k)); a <- rnorm(length(k))
  d <- data.frame(g = ordered(k), x = x, z = z, a = a,
                  y = (k > 3) * (2 * x - z) + a + rnorm(length(k)) / 10)
  fold <- rep(1:3, length.out = nrow(d)); fold[k == 3] <- 1L
  I <- diag(5)[k, ]
  B <- do.call(cbind, lapply(1:5, function(i) I[, i] * cbind(x, z)))
  X <- cbind(a, B)
  units <- lapply(1:5, function(i) 2L * i + 0:1)
  for (p in c("lasso", "mcp")) {
    opts <- list(penalty = p, other = "unpenalized", lambda = c(.08, .03),
                 foldid = fold, threads = 1)
    cv <- suppressMessages(do.call(cv.sparsenal, c(list(x = y ~ fuse(cbind(x, z),
      by = g, joint = TRUE) + a, data = d), opts), quote = TRUE))
    hand <- suppressMessages(do.call(cv.sparsenal, c(list(x = X, y = d$y,
      terms = fuse(units, joint = TRUE)), opts)))
    expect_true(all(cv$eligible & hand$eligible))
    expect_equal(cv$cvm, hand$cvm, tolerance = 1e-6)
    dg <- sparsenal_diagnostics(cv, folds = TRUE)
    expect_equal(dg$empty_runs, as.integer(dg$sample == "fold-1"))
    f <- suppressMessages(sparsenal(X, d$y, weights = as.numeric(fold != 1),
      lambda = opts$lambda, terms = fuse(units, joint = TRUE), penalty = p,
      other = "unpenalized"))
    b <- f$beta
    target <- if (p == "mcp") b[units[[2]], ] else (b[units[[2]], ] + b[units[[4]], ]) / 2
    expect_equal(unname(b[units[[3]], ]), unname(target), tolerance = 1e-8)
  }
})

test_that("only isolated gaps with equal edge costs use the convention", {
  i <- rep(c(1, 2, 4, 5), 10)
  X <- outer(i, 2:5, "==") * 1
  y <- (i > 3) * 2 + sin(seq_along(i)) / 10
  fit <- function(...) sparsenal(X, y, terms = list(...), lambda = .06)
  expect_null(fit(fuse(1:4, reference = TRUE, weights = c(1, 1, 1 + 1e-14, 1)))$empty_levels)
  expect_null(fit(fuse(1:4, reference = TRUE), lasso(2L))$empty_levels)
  expect_null(fit(fuse(1:4, reference = TRUE, order = 2))$empty_levels)
  expect_null(fit(fuse(1:4, reference = TRUE, neighbors = "all"))$empty_levels)
  weak <- fit(fuse(1:4, reference = TRUE, weights = c(1, 1, 2, 1)))
  expect_equal(weak$beta[2, ], weak$beta[3, ], tolerance = 1e-7)
})

test_that("empty levels interpolate on the linear predictor scale", {
  set.seed(sum(utf8ToInt("two gaps in a chain with a missing reference")))
  k <- rep(c(1L, 3L, 4L, 6L), 60)
  g <- ordered(LETTERS[k], levels = LETTERS[1:6])
  edges <- cbind(LETTERS[1:5], LETTERS[2:6])
  target <- data.frame(g = LETTERS[1:6])
  eta <- c(-1, 0, .9, 1, 0, -.9)[k]
  ys <- list(binomial = rbinom(length(k), 1, plogis(eta)),
             poisson = rpois(length(k), exp(eta)),
             cox = cbind(time = rexp(length(k), exp(eta)), status = 1))
  for (family in names(ys)) {
    d <- data.frame(g = g)
    d$y <- ys[[family]]
    f <- suppressMessages(sparsenal(y ~ fuse(g, neighbors = edges, reference = "E"),
      data = d, family = family, lambda = c(.02, .01)))
    expect_true(all(f$certified))
    z <- as.matrix(predict(f, target, type = "link"))
    expect_equal(z[2L, ], (z[1L, ] + z[3L, ]) / 2, tolerance = 1e-7)
    expect_equal(z[5L, ], (z[4L, ] + z[6L, ]) / 2, tolerance = 1e-7)
    expect_true(all(sparsenal_diagnostics(f)$empty_runs == 2L))
  }
})

test_that("a missing reference contributes neither a column nor a label to the refit", {
  seed <- sum(utf8ToInt("Gaussian refit with an empty reference"))
  withr::local_seed(seed)
  lev <- LETTERS[1:6]
  edges <- cbind(lev[-6L], lev[-1L])
  g <- ordered(rep(c("A", "B", "E", "F"), 40L), levels = lev)
  d <- data.frame(g = g, y = 2 * (g > "C") + rnorm(length(g), sd = 0.25))
  cv <- suppressMessages(cv.sparsenal(y ~ fuse(g, neighbors = edges, reference = "C"),
    data = d, lambda = c(.08, .03), nfolds = 3, threads = 1))
  o <- suppressMessages(infer(cv, data = d, sigma = .25, s = "lambda.min",
                              nfolds = 3, seed = seed + 1L))
  part <- o$parts[[1L]]$groups[[1L]]
  expect_false(any(grepl("C|D", c(part$label, part$reference))))
  sets <- summary(o$selection, s = "lambda.min")$tables[[1L]]
  id <- sets$set[match(as.character(g), sets$level)]
  # Directly compute the mean and its variance in each observed set
  # from the Gaussian copy reserved for inference.
  set.seed(seed + 1L)
  v <- d$y - rnorm(nrow(d), sd = .25)
  Z <- matrix(1, nrow(d), length(o$theta))
  for (i in seq_along(part$cols)) {
    labels <- strsplit(part$label[i], ", ", fixed = TRUE)[[1L]]
    Z[, 1L + part$cols[i]] <- as.character(g) %in% labels
  }
  expect_equal(ncol(Z), length(unique(id)))
  expect_equal(drop(Z %*% o$theta), ave(v, id), tolerance = 1e-8)
  se2 <- rowSums((Z %*% o$vcov) * Z)
  expect_equal(se2, 2 * .25^2 / ave(v, id, FUN = length), tolerance = 1e-8)
})

test_that("fold diagnostics retain the counters reported by each solver", {
  # A training fold with a missing year can switch to the general solver.
  d <- data.frame(year = as.numeric(stats::time(datasets::Nile)), flow = as.numeric(datasets::Nile))
  withr::local_seed(20261898L)
  fold <- sample(rep_len(1:10, nrow(d)))
  cv <- cv.sparsenal(flow ~ fuse(year), data = d, foldid = fold, threads = 1)
  diag <- sparsenal_diagnostics(cv, folds = TRUE)
  paths <- c(list(cv$sparsenal.fit$diagnostics), cv$fold_diagnostics$paths)
  expect_equal(nrow(diag), sum(vapply(paths, nrow, 0L)))
  fields <- unique(unlist(lapply(paths, names), use.names = FALSE))
  expect_true(all(fields %in% names(diag)))
  for (k in seq_along(paths)) {
    rows <- diag$sample == if (k == 1L) "full" else paste0("fold-", k - 1L)
    x <- paths[[k]]
    expect_equal(diag$empty_runs[rows], x$empty_runs)
    expect_equal(diag$solver_route[rows], x$solver_route)
    expect_true(all(is.na(diag[rows, setdiff(fields, names(x)), drop = FALSE])))
  }
})
