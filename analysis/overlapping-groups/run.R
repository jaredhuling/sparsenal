# Studies for vignettes/articles/overlapping-groups.Rmd: a rectangle of nonzero
# coefficients on a grid, an image with tree-structured wavelet coefficients,
# sets of genes with a survival outcome, and the strength of concrete.
#
#   Rscript analysis/overlapping-groups/run.R [--quick] [--only=rectangle,image,genes,concrete]
#
# Run from the package root. Results go to
# vignettes/articles/results/overlapping-groups/<block>.rds, and with --quick to
# analysis/overlapping-groups/output/.

suppressPackageStartupMessages({library(sparsenal); library(Matrix)})
source("analysis/_common.R")
args <- commandArgs(TRUE)
quick <- "--quick" %in% args
only <- sub("^--only=", "", grep("^--only=", args, value = TRUE))
blocks <- if (length(only)) strsplit(only, ",")[[1]] else c("rectangle", "image", "genes", "concrete")
save_block <- function(obj, name) {
  if (!quick) return(write_results(obj, "overlapping-groups", name))
  dir.create("analysis/overlapping-groups/output", showWarnings = FALSE)
  saveRDS(obj, file.path("analysis/overlapping-groups/output", paste0(name, ".rds")))
}
quiet <- function(e) suppressMessages(suppressWarnings(e))
estimate <- function(cv, p, s = "lambda.min") tail(as.numeric(as.matrix(coef(cv, s = s))), p)
wrong <- function(b, truth) c(missed = sum(b == 0 & truth != 0), false = sum(b != 0 & truth == 0))
relative <- function(b, truth) sqrt(sum((b - truth)^2) / sum(truth^2))

## A 5 by 7 rectangle of coefficients equal to one on a 12 by 12 grid, with
## standard normal predictors and noise sd 1. Direct groups are the 44 half
## planes. "adjusted" uses the weights (W3) of Jenatton, Audibert and Bach (2011).
if ("rectangle" %in% blocks) {
  k <- 12; p <- k * k
  grid <- expand.grid(row = 1:k, column = 1:k)
  truth <- as.numeric(grid$row %in% 4:8 & grid$column %in% 3:9)
  sides <- list(lapply(1:(k - 1), function(i) which(grid$row <= i)), lapply(k:2, function(i) which(grid$row >= i)),
                lapply(1:(k - 1), function(i) which(grid$column <= i)), lapply(k:2, function(i) which(grid$column >= i)))
  half <- do.call(c, sides)
  corners <- expand.grid(i = 1:(k - 2), j = 1:(k - 2))
  patches <- lapply(seq_len(nrow(corners)), function(g)
    which(grid$row %in% (corners$i[g] + 0:2) & grid$column %in% (corners$j[g] + 0:2)))
  inside <- unlist(lapply(sides, function(s) lapply(seq_along(s), function(g)     # smaller groups of the same side
    rowSums(vapply(seq_along(s), function(h) h < g & s[[g]] %in% s[[h]], logical(length(s[[g]])))))))
  one <- rep(1, length(half))
  O <- overlap_group_matrix(half, p = p)
  adjusted <- as(Diagonal(x = 0.5^inside) %*% O$D, "CsparseMatrix")
  fit <- function(x, y, method, penalty, fold) switch(method,
    lasso = cv.sparsenal(x, y, penalty = penalty, foldid = fold),
    latent = cv.sparsenal(x, y, terms = group(patches), penalty = penalty, foldid = fold),
    direct = cv.sparsenal(x, y, terms = group(half, weights = one, overlap = "direct"), penalty = penalty, foldid = fold),
    direct_default = cv.sparsenal(x, y, terms = group(half, overlap = "direct"), penalty = penalty, foldid = fold),
    direct_adjusted = cv.sparsenal(x, y, penalty = c(lasso = "groupfused", mcp = "groupfusedmcp")[[penalty]], D = adjusted,
                                   d.groups = O$d.groups, group.weights = one, foldid = fold))
  reps <- if (quick) 1L else 50L
  sizes <- if (quick) c(100, 200) else c(100, 150, 200, 300)
  out <- NULL; example <- list()
  for (n in sizes) for (r in seq_len(reps)) {
    set.seed(make_seed("overlapping-groups", "rectangle", n, r))
    x <- matrix(rnorm(n * p), n)
    y <- drop(x %*% truth) + rnorm(n)
    fold <- sample(rep_len(1:5, n))
    for (m in c("lasso", "latent", "direct", "direct_default", "direct_adjusted")) for (penalty in c("lasso", "mcp")) {
      time <- system.time(cv <- quiet(fit(x, y, m, penalty, fold)))[[3]]
      b <- estimate(cv, p)
      e <- wrong(b, truth)
      out <- rbind(out, data.frame(n = n, rep = r, method = m, penalty = penalty, error = relative(b, truth), missed = e[[1]],
                                   false = e[[2]], exact = sum(e) == 0, time = time, certified = all(cv$sparsenal.fit$certified)))
      if (n == 200 && r == 1L && m %in% c("lasso", "latent", "direct")) {
        f <- cv$sparsenal.fit
        example[[paste(m, penalty, sep = "_")]] <- list(b = b, lambda = f$lambda, chosen = match(cv$lambda.min, f$lambda),
                                                        beta = as.matrix(f$beta))
      }
    }
  }
  a <- aggregate(cbind(error, missed, false, time) ~ penalty + method + n, out, median)
  a$exact <- aggregate(exact ~ penalty + method + n, out, mean)$exact
  print(a, digits = 2)
  save_block(list(reps = out, truth = truth, k = k, example = example), "rectangle")
}

## Haar wavelet coefficients of a 64 by 64 image, noise sd 0.25. Each node of
## the tree is a square with three coefficients, and its children are the four
## squares inside it. The value of lambda has the smallest error.
if ("image" %in% blocks) {
  k <- 64
  grid <- expand.grid(row = 1:k, column = 1:k)
  u <- (grid$column - (k + 1) / 2) / (0.42 * k); v <- (grid$row - (k + 1) / 2) / (0.42 * k)
  image <- matrix(0.15 + 0.85 * (u^2 + v^2 < 1) - 0.7 * ((u + 0.38)^2 + (v + 0.3)^2 < 0.022) -
    0.7 * ((u - 0.38)^2 + (v + 0.3)^2 < 0.022) - 0.7 * (u^2 + v^2 < 0.5 & u^2 + v^2 > 0.33 & v > 0.12), k)
  forward <- function(M) {                          # coarse to fine, three coefficients per square
    out <- list()
    while (nrow(M) > 1) {
      o <- seq(1, nrow(M), 2)
      a <- M[o, o, drop = FALSE]; b <- M[o + 1, o, drop = FALSE]; c <- M[o, o + 1, drop = FALSE]; d <- M[o + 1, o + 1, drop = FALSE]
      out <- c(list(rbind(c(a + b - c - d), c(a - b + c - d), c(a - b - c + d)) / 2), out)
      M <- (a + b + c + d) / 2
    }
    list(mean = M[1], w = do.call(cbind, out))
  }
  backward <- function(mean, w) {
    M <- matrix(mean, 1); used <- 0
    while (nrow(M) < k) {
      m <- nrow(M); z <- w[, used + seq_len(m^2), drop = FALSE]; used <- used + m^2
      h <- matrix(z[1, ], m); l <- matrix(z[2, ], m); g <- matrix(z[3, ], m)
      R <- matrix(0, 2 * m, 2 * m); o <- seq(1, 2 * m, 2)
      R[o, o] <- M + h + l + g; R[o + 1, o] <- M + h - l - g; R[o, o + 1] <- M - h + l - g; R[o + 1, o + 1] <- M - h - l + g
      M <- R / 2
    }
    M
  }
  levels <- log2(k); first <- cumsum(c(0, 4^(0:(levels - 1)))); nodes <- first[levels + 1]
  parent <- integer(nodes)
  for (l in 2:levels) {
    a <- expand.grid(r = 1:2^(l - 1), c = 1:2^(l - 1))
    parent[first[l] + seq_len(nrow(a))] <- first[l - 1] + (ceiling(a$c / 2) - 1) * 2^(l - 2) + ceiling(a$r / 2)
  }
  branch <- as.list(seq_len(nodes))
  for (j in nodes:2) branch[[parent[j]]] <- c(branch[[parent[j]]], branch[[j]])
  columns <- lapply(branch, function(j) c(rbind(3 * j - 2, 3 * j - 1, 3 * j)))
  O <- overlap_group_matrix(columns, p = 3 * nodes)
  fits <- list(
    lasso = function(w, l) sparsenal(NULL, w, penalty = "genlasso", D = Diagonal(3 * nodes), lambda = l),
    tree_lasso = function(w, l) sparsenal(NULL, w, penalty = "groupfused", D = O$D, d.groups = O$d.groups,
                                          group.weights = rep(1, nodes), lambda = l),
    tree_mcp = function(w, l) sparsenal(NULL, w, penalty = "groupfusedmcp", D = O$D, d.groups = O$d.groups,
                                        group.weights = rep(1, nodes), lambda = l))
  reps <- if (quick) 2L else 20L
  out <- NULL; example <- NULL
  for (r in seq_len(reps)) {
    set.seed(make_seed("overlapping-groups", "image", r))
    noisy <- image + matrix(rnorm(k^2, sd = 0.25), k)
    w <- forward(noisy)
    stopifnot(max(abs(backward(w$mean, w$w) - noisy)) < 1e-10)
    y <- as.numeric(w$w); target <- as.numeric(forward(image)$w)
    if (r == 1L) example <- list(noisy = noisy, estimate = list(), selected = list(), lambda = list())
    for (m in names(fits)) {
      l <- exp(seq(log(2), log(0.1), length.out = 40))
      time <- system.time(f <- quiet(fits[[m]](y, l)))[[3]]
      B <- as.matrix(f$beta)
      j <- which.min(colSums((B - target)^2))
      on <- colSums(matrix(B[, j] != 0, 3)) > 0
      est <- backward(w$mean, matrix(B[, j], 3))
      out <- rbind(out, data.frame(rep = r, method = m, mse = mean((est - image)^2), nodes = sum(on),
        orphans = sum(on[-1] & !on[parent[-1]]), time = time, certified = all(f$certified), edge = j %in% c(1, length(l))))
      if (r == 1L) { example$estimate[[m]] <- est; example$selected[[m]] <- on; example$lambda[[m]] <- f$lambda[j]; example$beta[[m]] <- B[, j] }
    }
  }
  print(aggregate(cbind(mse, nodes, orphans, time) ~ method, out, median)); print(table(out$certified, out$edge))
  save_block(list(reps = out, image = image, k = k, nodes = nodes, first = first, noise = mean((noisy - image)^2), example = example), "image")
}

## Eight sets of ten genes, neighbors sharing three; sets 3 and 6 affect the
## hazard. Independent standard normal expression, exponential censoring.
if ("genes" %in% blocks) {
  sets <- lapply(0:7, function(i) 7 * i + 1:10); p <- 59
  truth <- numeric(p); truth[unlist(sets[c(3, 6)])] <- 0.4
  n <- 200; reps <- if (quick) 2L else 50L
  out <- NULL; example <- list()
  for (r in seq_len(reps)) {
    set.seed(make_seed("overlapping-groups", "genes", r))
    x <- matrix(rnorm(n * p), n, dimnames = list(NULL, paste0("g", seq_len(p))))
    time <- rexp(n, exp(drop(x %*% truth))); censored <- rexp(n, 0.3)
    y <- cbind(time = pmin(time, censored), status = as.numeric(time <= censored))
    fold <- sample(rep_len(1:5, n))
    for (m in c("lasso", "direct", "latent")) for (penalty in c("lasso", "mcp")) {
      sec <- system.time(cv <- quiet(cv.sparsenal(x, y, family = "cox", penalty = penalty, foldid = fold,
        terms = if (m == "lasso") lasso(seq_len(p)) else group(sets, overlap = m))))[[3]]
      b <- estimate(cv, p); e <- wrong(b, truth)
      out <- rbind(out, data.frame(rep = r, method = m, penalty = penalty, error = relative(b, truth), missed = e[[1]],
                                   false = e[[2]], exact = sum(e) == 0, events = sum(y[, 2]), time = sec))
      if (r == 1L) example[[paste(m, penalty, sep = "_")]] <- b
    }
  }
  a <- aggregate(cbind(error, missed, false, events, time) ~ penalty + method, out, median)
  a$exact <- aggregate(exact ~ penalty + method, out, sum)$exact
  print(a, digits = 3)
  save_block(list(reps = out, truth = truth, sets = sets, n = n, example = example), "genes")
}

## Concrete strength: eight variables and their 28 products. Mixtures (recipes)
## are divided at random, 80 percent for fitting.
if ("concrete" %in% blocks) {
  d <- read.csv("vignettes/articles/data/concrete/concrete-strength.csv")
  d$log_age <- log(d$age_days); names(d)[6:7] <- c("coarse", "fine")
  v <- c("cement", "slag", "fly_ash", "water", "plasticizer", "coarse", "fine", "log_age")
  pairs <- t(combn(8, 2)); mix <- as.integer(factor(d$recipe))
  d <- d[c("strength_mpa", v)]                      # the file has columns `role` and `fold` for another study
  reps <- if (quick) 2L else 50L
  model <- reformulate(sprintf("hierarchy((%s)^2)", paste(v, collapse = " + ")), "strength_mpa")
  out <- NULL
  for (r in seq_len(reps)) {
    set.seed(make_seed("overlapping-groups", "concrete", r))
    keep <- mix %in% sample(max(mix), round(0.8 * max(mix)))
    train <- d[keep, ]; test <- d[!keep, ]
    fold <- sample(rep_len(1:10, max(mix)))[mix[keep]]
    center <- colMeans(train[v])
    design <- function(z) { z <- sweep(as.matrix(z[v]), 2, center); cbind(z, z[, pairs[, 1]] * z[, pairs[, 2]]) }
    error <- function(f) mean((test$strength_mpa - f)^2)
    add <- function(m, s, f, on) out <<- rbind(out, data.frame(rep = r, method = m, s = s, error = error(f), main = sum(on[1:8]),
      interactions = sum(on[-(1:8)]), orphans = sum(on[-(1:8)] & !(on[pairs[, 1]] & on[pairs[, 2]]))))
    add("main", "", predict(lm(reformulate(v, "strength_mpa"), train), test), rep(c(TRUE, FALSE), c(8, 28)))
    for (penalty in c("lasso", "mcp")) {
      a <- quiet(cv.sparsenal(design(train), train$strength_mpa, penalty = penalty, foldid = fold))
      h <- quiet(cv.sparsenal(model, data = train, penalty = penalty, foldid = fold))
      for (s in c("lambda.min", "lambda.1se")) {
        add(penalty, s, as.numeric(predict(a, design(test), s = s)), estimate(a, 36, s) != 0)
        add(paste0("hierarchy_", penalty), s, as.numeric(predict(h, test, s = s)), estimate(h, 36, s) != 0)
      }
    }
  }
  print(aggregate(cbind(error, main, interactions, orphans) ~ s + method, out, mean), digits = 3)
  save_block(list(reps = out, n = nrow(d), mixtures = max(mix)), "concrete")
}
