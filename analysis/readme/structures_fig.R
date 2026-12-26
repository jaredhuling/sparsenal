# Opening figure of the README: one simulated example for each kind of
# structure, with the values that generated the data and the estimate at the
# cross-validated lambda. Run from the package root:
#   Rscript analysis/readme/structures_fig.R
# Writes man/figures/README-structures.png. The figure is drawn at the width at
# which GitHub shows it (about 850 pixels), so its text is not reduced.
source(file.path("analysis", "_common.R"))
source(file.path("vignettes", "_style.R"))
suppressPackageStartupMessages({ library(ggplot2); library(patchwork); library(sparsenal) })

cols <- sn_family_colors
truth_col <- "grey72"
look <- theme_sn(12) +
  theme(plot.title = element_text(size = 13, face = "bold", margin = margin(b = 1)),
        plot.subtitle = element_text(size = 11, colour = "grey30", margin = margin(b = 5)),
        axis.title = element_text(size = 11), axis.text = element_text(size = 10.5),
        legend.position = "none", plot.margin = margin(4, 9, 8, 4))
est <- function(fit) { b <- as.numeric(coef(fit, s = "lambda.1se")); if (length(b) %% 2) b[-1] else b }
seed <- function(k) set.seed(make_seed("readme", "structures", k))

## Coefficients of a regression: truth as wide gray bars, estimate as points
stems <- function(b, bh, title, subtitle, colour, xlab = "Predictor") {
  d <- data.frame(j = seq_along(b), b = b, bh = bh, on = bh != 0)
  ggplot(d, aes(j)) + geom_hline(yintercept = 0, colour = "grey80", linewidth = 0.3) +
    geom_segment(aes(xend = j, y = 0, yend = b), colour = truth_col, linewidth = 2.6) +
    geom_segment(data = d[d$on, ], aes(xend = j, y = 0, yend = bh), colour = colour, linewidth = 0.6) +
    geom_point(aes(y = bh, size = on), colour = colour) + scale_size_manual(values = c(0.5, 1.7)) +
    labs(x = xlab, y = "Coefficient", title = title, subtitle = subtitle) + look
}
## Values along a sequence: observations, truth and estimate
sequence <- function(y, f, fh, title, subtitle, colour, step = FALSE) {
  d <- data.frame(i = seq_along(y), y = y, f = f, fh = fh)
  line <- if (step) function(...) geom_step(..., direction = "mid") else geom_line
  ggplot(d, aes(i)) + geom_point(aes(y = y), colour = truth_col, size = 0.8) +
    line(aes(y = fh), colour = colour, linewidth = 1) +
    labs(x = "Position", y = "Response", title = title, subtitle = subtitle) + look
}

n <- 150; p <- 40
seed(1); x <- matrix(rnorm(n * p), n); b1 <- numeric(p); b1[c(4, 11, 19, 27, 36)] <- c(1.2, -0.9, 0.7, 1.4, -1.1)
y <- drop(x %*% b1) + rnorm(n, sd = 1.5)
f1 <- cv.sparsenal(x, y, penalty = "mcp")
p1 <- stems(b1, est(f1), "A few predictors", 'penalty = "mcp"', cols[["mcp"]])

seed(2); g <- rep(1:8, each = 5); x <- matrix(rnorm(n * p), n); b2 <- numeric(p)
b2[g == 2] <- c(0.8, 0.5, -0.6, 0.9, 0.4); b2[g == 6] <- c(-0.7, -0.9, 0.6, -0.5, 0.8)
y <- drop(x %*% b2) + rnorm(n, sd = 1.5)
f2 <- cv.sparsenal(x, y, penalty = "group", groups = g)
p2 <- stems(b2, est(f2), "Groups of predictors", 'penalty = "group"', cols[["lasso"]])

seed(3); m <- 200; f <- rep(c(0, 2, 0.8, 3, 1), c(45, 40, 50, 25, 40)); y <- f + rnorm(m, sd = 0.6)
f3 <- cv.sparsenal(NULL, y, penalty = "genmcp", D = fusion_matrix_1d(m))
p3 <- sequence(y, f, est(f3), "Change points", 'penalty = "genmcp"', cols[["mcp"]], step = TRUE)

seed(4); f <- approx(c(1, 60, 130, m), c(0, 2.5, 0.7, 2.2), seq_len(m))$y; y <- f + rnorm(m, sd = 0.45)
f4 <- cv.sparsenal(NULL, y, penalty = "genlasso", D = trendfilter_matrix(m, 2))
p4 <- sequence(y, f, est(f4), "Piecewise trends", 'penalty = "genlasso"', cols[["fusion"]])

## Regions on a graph: a grid of cells with an edge between neighbors
k <- 32; cell <- expand.grid(row = seq_len(k), col = seq_len(k)); id <- matrix(seq_len(k^2), k)
f <- with(cell, ifelse((row - 11)^2 + (col - 12)^2 < 50, 2, 0) + ifelse(row > 19 & row < 28 & col > 15 & col < 29, 1, 0))
D <- graph_diff_matrix(rbind(cbind(c(id[-k, ]), c(id[-1, ])), cbind(c(id[, -k]), c(id[, -1]))), k^2)
seed(5); y <- f + rnorm(k^2, sd = 0.8)
f5 <- cv.sparsenal(NULL, y, penalty = "genlasso", D = D)
d5 <- rbind(data.frame(cell, v = y, what = "data"), data.frame(cell, v = est(f5), what = "estimate"))
p5 <- ggplot(d5, aes(col, row, fill = pmin(pmax(v, -0.8), 2.8))) + geom_raster() + facet_wrap(~what) +
  scale_fill_gradient(low = "white", high = cols[["fusion"]]) + coord_equal(expand = FALSE) +
  labs(x = NULL, y = NULL, title = "Regions on a graph", subtitle = 'penalty = "genlasso"') + look +
  theme(axis.text = element_blank(), axis.ticks = element_blank(), panel.grid = element_blank(),
        strip.text = element_text(size = 11), panel.spacing = unit(6, "pt"))

## Nonlinear effects: a few of eight candidate predictors
seed(6); n <- 300; X <- as.data.frame(matrix(runif(n * 8, -1, 1), n)); names(X) <- paste0("x", 1:8)
h <- list(x1 = function(u) 1.5 * sin(2.6 * u), x4 = function(u) 2 * u^2)
X$y <- h$x1(X$x1) + h$x4(X$x4) + rnorm(n, sd = 0.6)
f6 <- fit_additive(y ~ x1 + x2 + x3 + x4 + x5 + x6 + x7 + x8, data = X, penalty = "mcp", seed = make_seed("readme", "structures", "additive"))
st6 <- summary(f6)$states; sel <- names(st6)[st6 != "absent"]
e6 <- do.call(rbind, lapply(sel, function(v) { e <- additive_effects(f6, terms = v, target = "inference", interval = "simultaneous")
  data.frame(v = v, x = e$x, estimate = e$estimate, lower = e$lower, upper = e$upper) }))
# stated in the README caption: x1 and x4 have an effect, x8 is selected without one
z8 <- e6[e6$v == "x8", ]; stopifnot(identical(sel, c("x1", "x4", "x8")), all(z8$lower < 0 & z8$upper > 0),
  all(vapply(c("x1", "x4"), function(v) any(e6$lower[e6$v == v] > 0 | e6$upper[e6$v == v] < 0), NA)))
grid <- seq(-1, 1, length.out = 101); vars <- paste0("x", 1:8)
t6 <- do.call(rbind, lapply(vars, function(v) data.frame(v = v, x = grid, truth = if (is.null(h[[v]])) 0 else h[[v]](grid) - mean(h[[v]](X[[v]])))))
p6 <- ggplot(t6, aes(x)) + geom_line(aes(y = truth), colour = truth_col, linewidth = 1.8) +
  geom_ribbon(data = e6, aes(ymin = lower, ymax = upper), fill = sn_tint("mcp", 0.18)) +
  geom_line(data = e6, aes(y = estimate), colour = cols[["mcp"]], linewidth = 0.9) +
  geom_line(data = t6[!t6$v %in% sel, ], aes(y = 0), colour = cols[["mcp"]], linewidth = 0.9) +
  facet_wrap(~v, nrow = 2) + scale_x_continuous(breaks = NULL) + scale_y_continuous(breaks = c(-1, 0, 1)) +
  labs(x = "Predictor value", y = "Effect", title = "A few nonlinear effects", subtitle = "fit_additive()") + look +
  theme(strip.text = element_text(size = 10, margin = margin(1, 0, 1, 0)), panel.spacing = unit(4, "pt"), panel.grid.minor = element_blank())

fig <- (p1 | p2 | p3) / (p4 | p5 | p6)
ggsave(file.path("man", "figures", "README-structures.png"), fig, width = 8.8, height = 5.3, dpi = 200, bg = "white")
cat("lambda.1se fits; predictors selected in the first panel:", which(est(f1) != 0), "\n")
cat("nonlinear effects selected:", sel, "\n")
