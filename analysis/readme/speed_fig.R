# Headline speed figure of the README: the time of the fastest other package
# divided by sparsenal's, one dot per data set and one row per model, at the
# default settings and at the same accuracy. Run from the package root:
#   Rscript analysis/readme/speed_fig.R
# Results: scaling.rds (scaling.R), fused_n.rds (structured.R --fused-n) and
# overlap_matched.rds (overlap_matched.R). The benchmark article has every size
# and package.
source(file.path("analysis", "_common.R"))
source(file.path("vignettes", "_style.R"))
source(file.path("analysis", "benchmark", "scaling_plot.R"))
suppressPackageStartupMessages({ library(ggplot2); library(patchwork) })
scal <- read_results("benchmark", "scaling")
heads <- list(default = c("At default settings", "own stopping rules"),
              matched = c("At the same accuracy", "both within 1e-6 of the solution"))

# One row per size and panel: ratio, the other package, and whether it reached
# the accuracy. Where none did, the ratio uses the quickest failed run.
# MCP: the KKT residual alone at the same accuracy (refresh_scaling.R).
m <- scaling_speedup(scal, "matched"); stopifnot(all(m$reached_s))
tried <- scaling_long(scal, "matched", fastest = FALSE); tried <- tried[tried$solver != "sparsenal", ]
for (i in which(!m$reached_o)) {
  z <- tried[tried$key == m$key[i] & tried$n == m$n[i] & tried$p == m$p[i] & tried$measure == m$measure[i], ]
  m$who[i] <- z$solver[which.min(z$seconds)]
}
df <- scaling_fastest(scal, "default"); df <- df[df$reached_c, ]
d <- rbind(data.frame(key = df$key, panel = "default", ratio = df$ratio, who = df$solver, ok = TRUE),
           data.frame(key = m$key, panel = m$measure, ratio = m$speedup, who = m$who, ok = m$reached_o))
d$stopped <- FALSE; d <- d[d$key != "fused_signal", ]
# Fusion on trees, grids and maps: genlasso computes exact solutions, so both panels have the same comparison.
fu <- fused_ratio(read_results("benchmark", "fused_n")$table, c("tree", "grid", "map"))
for (k in names(heads)) d <- rbind(d, data.frame(key = paste0("fused_", fu$pattern), panel = k, ratio = fu$ratio, who = "genlasso", ok = TRUE, stopped = !fu$finished))
# Overlapping groups: vennLasso at its default and at the first tolerance with an objective within 1e-6 of the smallest.
ov <- overlap_ratio(read_results("benchmark", "overlap_matched")$table)
for (k in names(heads)) d <- rbind(d, data.frame(key = "overlap", panel = k, ratio = ov[[k]], who = "vennLasso", ok = TRUE, stopped = FALSE))
keys <- rev(c("lasso_gaussian", "lasso_binomial", "mcp_gaussian", "group_gaussian", "overlap", "huber_lasso", "fused_tree", "fused_grid", "fused_map", "fused_regression"))
fam <- c(lasso_gaussian = "lasso", lasso_binomial = "lasso", group_gaussian = "lasso", mcp_gaussian = "mcp",
         fused_regression = "fusion", fused_signal = "fusion", fused_tree = "fusion", fused_grid = "fusion", fused_map = "fusion", overlap = "lasso", huber_lasso = "lasso")
d$fam <- fam[d$key]; d$fill <- ifelse(d$ok, d$fam, "open"); d$row <- match(d$key, keys)
model <- c(gsub("\n", " ", scaling_labels), fused_tree = "Fused lasso on a tree", fused_grid = "Fused lasso on a grid", fused_map = "Fused lasso on a map", overlap = "Overlapping groups")[keys]
versus <- tapply(d$who, d$key, function(w) {                     # every package that was fastest at some size
  w <- names(sort(-table(w)))
  paste0("vs ", paste(w[seq_len(min(2, length(w)))], collapse = ", "), if (length(w) > 2) paste0(",\n", paste(w[-(1:2)], collapse = ", ")))
})[keys]
versus[keys == "overlap"] <- "linear, logistic, Cox;\nvs vennLasso"

# Each dot takes the position closest to the center of its row at which it does not cover an earlier dot.
stagger <- function(r, wide = 0.17, high = 0.25) {
  x <- log10(r); shift <- rep(NA_real_, length(r)); at <- c(0, 0.5, -0.5, 1, -1) * high
  for (i in order(x)) {
    gap <- vapply(at, function(a) { k <- which(!is.na(shift)); if (length(k)) min(sqrt(((x[k] - x[i]) / wide)^2 + ((shift[k] - a) / high)^2)) else Inf }, 0)
    shift[i] <- if (any(gap >= 0.95)) at[which(gap >= 0.95)[1]] else at[which.max(gap)]
  }
  shift
}
d$y <- d$row + ave(d$ratio, d$panel, d$key, FUN = stagger)

# Each panel covers its own data; widths are proportional to the log range, so
# a factor of ten has the same width in every panel.
lim <- lapply(names(heads), function(k) 10^(log10(range(1, d$ratio[d$panel == k])) + c(-0.17, 0.3))); names(lim) <- names(heads)
panel <- function(k) {
  z <- d[d$panel == k, ]; first <- k == names(heads)[1]
  g <- ggplot(z, aes(ratio, y)) + geom_vline(xintercept = 1, colour = "grey35", linewidth = 0.5) +
    geom_segment(data = aggregate(ratio ~ row, z, median), aes(xend = ratio, y = row - 0.4, yend = row + 0.4), colour = "grey20", linewidth = 0.9) +
    geom_segment(data = z[z$stopped, ], aes(xend = ratio * 1.5, yend = y, colour = fam), linewidth = 0.8, arrow = grid::arrow(length = unit(5, "pt"), type = "closed")) +
    geom_point(aes(colour = fam, fill = fill), shape = 21, size = 2.6, stroke = 0.7) +
    scale_colour_manual(values = sn_family_colors, guide = "none") +
    scale_fill_manual(values = c(grDevices::adjustcolor(sn_family_colors, 0.6) |> stats::setNames(names(sn_family_colors)), open = "white"), guide = "none") +
    scale_x_log10(NULL, breaks = 10^(-1:3), labels = c("0.1x", "same", "10x", "100x", "1,000x"), expand = expansion(0)) +
    scale_y_continuous(NULL, breaks = seq_along(keys), labels = NULL, limits = c(0.4, length(keys) + 0.6), expand = expansion(0)) +
    coord_cartesian(xlim = lim[[k]], clip = "off") + labs(title = heads[[k]][1], subtitle = heads[[k]][2]) + theme_sn(12.5) +
    theme(panel.grid.minor = element_blank(), panel.grid.major.y = element_line(colour = "grey92"), panel.border = element_blank(),
          axis.ticks.y = element_blank(), axis.text.x = element_text(size = 10.5),
          plot.title = element_text(size = 12, face = "bold", margin = margin(b = 1)),
          plot.subtitle = element_text(size = 10.8, colour = "grey30", margin = margin(b = 6)),
          plot.margin = margin(4, 9, 2, if (first) 134 else 5))
  if (first) g <- g +
    annotate("text", x = lim[[k]][1] * 0.9, y = seq_along(keys) + 0.17, label = model, hjust = 1, size = 4.1, colour = "grey15") +
    annotate("text", x = lim[[k]][1] * 0.9, y = seq_along(keys) - 0.02, label = versus, hjust = 1, vjust = 1, size = 3.4,
             lineheight = 0.95, colour = "grey40")
  g
}
foot <- ggplot() + annotate("segment", x = 5.55, xend = 5.9, y = 0, yend = 0, linewidth = 0.8, colour = "grey30", arrow = grid::arrow(length = unit(5, "pt"), type = "closed")) +
  annotate("point", x = c(-0.6, 1.75, 5.55), y = 0, shape = 21, size = 2.6, stroke = 0.7, colour = "grey30", fill = c("grey65", "white", "grey65")) +
  annotate("text", x = c(-0.48, 1.87, 6.0), y = 0, hjust = 0, size = 3.7, colour = "grey20",
           label = c("reached the accuracy", "not reached (quickest failed run)", "stopped after 10 min")) +
  annotate("text", x = 3.6, y = 1, size = 4, colour = "grey15", label = "Fastest other package's time divided by sparsenal's time (log scale)") +
  coord_cartesian(xlim = c(0, 7.3), ylim = c(-0.5, 1.4), clip = "off") + theme_void()
fig <- wrap_plots(lapply(names(heads), panel), nrow = 1, widths = vapply(lim, function(v) diff(log10(v)), 0)) / foot +
  plot_layout(heights = c(12, 1.4))
ggsave(file.path("man", "figures", "README-speed.png"), fig, width = 8.2, height = 6.9, dpi = 200, bg = "white")
print(aggregate(ratio ~ panel + key, d, function(r) round(c(sizes = length(r), min = min(r), median = median(r), max = max(r)), 2)))
