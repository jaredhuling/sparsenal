# Speed figure of the README: the time of the fastest other package divided by
# sparsenal's, one dot per size of the scaling benchmark and one row per model,
# at the default settings, at the same objective, and at the same objective and
# KKT residual. Reads the benchmark results; run from the package root:
#   Rscript analysis/readme/speed_fig.R                  three panels
#   Rscript analysis/readme/speed_fig.R --two-panels     without the middle panel
# The benchmark article draws every size and every package.
source(file.path("analysis", "_common.R"))
source(file.path("vignettes", "_style.R"))
source(file.path("analysis", "benchmark", "scaling_plot.R"))
suppressPackageStartupMessages({ library(ggplot2); library(patchwork) })
scal <- read_results("benchmark", "scaling")
heads <- list(default   = c("At default settings", "each package's own stopping rule"),
              objective = c("At the same objective", "objective within 1e-6"),
              matched   = c("At the same accuracy", "objective and KKT within 1e-6"))
if ("--two-panels" %in% commandArgs(trailingOnly = TRUE)) heads$objective <- NULL

# One row per size and panel: ratio, the other package, and whether it reached
# the accuracy. Where none did, the ratio uses the quickest failed run.
# MCP: the KKT residual alone in the last panel (refresh_scaling.R); sizes at
# which sparsenal stops at another local solution than the reference are left
# out of the middle panel.
m <- scaling_speedup(scal, c("matched", "objective"))
stopifnot(all(m$reached_s | (m$key == "mcp_gaussian" & m$measure == "objective"))); m <- m[m$reached_s, ]
tried <- scaling_long(scal, c("matched", "objective"), fastest = FALSE); tried <- tried[tried$solver != "sparsenal", ]
for (i in which(!m$reached_o)) {
  z <- tried[tried$key == m$key[i] & tried$n == m$n[i] & tried$p == m$p[i] & tried$measure == m$measure[i], ]
  m$who[i] <- z$solver[which.min(z$seconds)]
}
df <- scaling_fastest(scal, "default"); df <- df[df$reached_c, ]
d <- rbind(data.frame(key = df$key, panel = "default", ratio = df$ratio, who = df$solver, ok = TRUE),
           data.frame(key = m$key, panel = m$measure, ratio = m$speedup, who = m$who, ok = m$reached_o))
d <- d[d$panel %in% names(heads), ]
mm <- m[m$measure == "matched", ]
keys <- names(sort(tapply(mm$speedup, mm$key, median)))          # rows ordered by the median of the last panel
fam <- c(lasso_gaussian = "lasso", lasso_binomial = "lasso", group_gaussian = "lasso", mcp_gaussian = "mcp",
         fused_regression = "fusion", fused_signal = "fusion", huber_lasso = "lasso")
d$fam <- fam[d$key]; d$fill <- ifelse(d$ok, d$fam, "open"); d$row <- match(d$key, keys)
model <- gsub("\n", " ", scaling_labels)[keys]
versus <- tapply(d$who, d$key, function(w) {                     # every package that was fastest at some size
  w <- names(sort(-table(w)))
  paste0("vs ", paste(w[seq_len(min(2, length(w)))], collapse = ", "), if (length(w) > 2) paste0(",\n", paste(w[-(1:2)], collapse = ", ")))
})[keys]

# Dots closer than 0.12 on the log10 scale are shifted up and down by turns.
stagger <- function(r, near = 0.12, by = 0.13) {
  o <- order(r); shift <- numeric(length(r)); side <- 1
  for (j in seq_along(o)[-1]) if (log10(r[o[j]] / r[o[j - 1]]) < near) {
    if (shift[o[j - 1]] == 0) shift[o[j - 1]] <- -by * side
    shift[o[j]] <- by * side; side <- -side
  }
  shift
}
d$y <- d$row + ave(d$ratio, d$panel, d$key, FUN = stagger)

# Each panel covers its own data; widths are proportional to the log range, so
# a factor of ten has the same width in every panel.
lim <- lapply(names(heads), function(k) 10^(log10(range(1, d$ratio[d$panel == k])) + c(-0.17, 0.17))); names(lim) <- names(heads)
panel <- function(k) {
  z <- d[d$panel == k, ]; first <- k == names(heads)[1]
  g <- ggplot(z, aes(ratio, y)) + geom_vline(xintercept = 1, colour = "grey35", linewidth = 0.5) +
    geom_point(data = aggregate(ratio ~ row, z, median), aes(y = row), shape = 124, size = 8, colour = "grey20") +
    geom_point(aes(colour = fam, fill = fill), shape = 21, size = 2.5, stroke = 0.9) +
    scale_colour_manual(values = sn_family_colors, guide = "none") +
    scale_fill_manual(values = c(sn_family_colors, open = "white"), guide = "none") +
    scale_x_log10(NULL, breaks = 10^(-1:3), labels = c("0.1", "1", "10", "100", "1,000"), expand = expansion(0)) +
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
foot <- ggplot() + annotate("point", x = c(0, 3.4), y = 0, shape = 21, size = 2.9, stroke = 0.9, colour = "grey30", fill = c("grey30", "white")) +
  annotate("text", x = c(0.12, 3.52), y = 0, hjust = 0, size = 3.7, colour = "grey20",
           label = c("another package reached the accuracy", "none did (quickest failed run used)")) +
  annotate("text", x = 3.2, y = 1, size = 4, colour = "grey15", label = "Fastest other package's time divided by sparsenal's time (log scale)") +
  coord_cartesian(xlim = c(-0.3, 6.9), ylim = c(-0.5, 1.4), clip = "off") + theme_void()
fig <- wrap_plots(lapply(names(heads), panel), nrow = 1, widths = vapply(lim, function(v) diff(log10(v)), 0)) / foot +
  plot_layout(heights = c(12, 1.4))
ggsave(file.path("man", "figures", "README-speed.png"), fig, width = 8.8, height = 5.1, dpi = 200, bg = "white")
print(aggregate(ratio ~ panel + key, d, function(r) round(c(sizes = length(r), min = min(r), median = median(r), max = max(r)), 2)))
