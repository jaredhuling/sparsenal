# README figure of the structured penalties and Cox models: the time of each
# other package divided by the time of sparsenal, from the stored results of
# analysis/benchmark/structured.R (30 values of lambda, default settings).
#   Rscript analysis/readme/structured_fig.R     (run from the package root)
library(ggplot2)
source(file.path("vignettes", "_style.R"))
tt <- readRDS(file.path("vignettes", "articles", "results", "benchmark", "structured.rds"))$table
stopifnot(all(tt$finished))
rows <- utils::read.table(sep = "|", header = TRUE, strip.white = TRUE, stringsAsFactors = FALSE, text = "
problem                 | part                              | label
grid                    | Fused lasso and trend filtering   | Grid
image                   | Fused lasso and trend filtering   | Image
line_tall               | Fused lasso and trend filtering   | Line
line_wide               | Fused lasso and trend filtering   | Line
line_logistic           | Fused lasso and trend filtering   | Line, logistic
line_cox                | Fused lasso and trend filtering   | Line, Cox
signal                  | Fused lasso and trend filtering   | Signal
trend                   | Fused lasso and trend filtering   | Linear trend
overlap_direct_tall     | Overlapping groups, direct        | Linear
overlap_direct_wide     | Overlapping groups, direct        | Linear
overlap_direct_logistic | Overlapping groups, direct        | Logistic
overlap_direct_cox      | Overlapping groups, direct        | Cox
overlap_latent_tall     | Overlapping groups, latent        | Linear
overlap_latent_wide     | Overlapping groups, latent        | Linear
overlap_latent_logistic | Overlapping groups, latent        | Logistic
groupmcp_wide           | Groups without overlap            | Group MCP
sgl_wide                | Groups without overlap            | Sparse group lasso
cox_tall                | Lasso for Cox models              | Lasso
cox_wide                | Lasso for Cox models              | Lasso
")
own <- tt[tt$solver == "sparsenal", ]
rows$size <- own$size[match(rows$problem, own$problem)]; rows$own <- own$seconds[match(rows$problem, own$problem)]
rows$part <- factor(rows$part, unique(rows$part)); rows$y <- -(seq_len(nrow(rows)) + 1.35 * as.integer(rows$part))
d <- merge(tt[tt$solver != "sparsenal", c("problem", "solver", "seconds")], rows, by = "problem")
d$ratio <- d$seconds / d$own
# A name is written next to its point. Points too close for separate names share one label, in order of time.
decade <- 0.95                                              # inches per factor of 10, approximately
wide <- function(s) 0.066 * nchar(s) + 0.12
lab <- do.call(rbind, lapply(split(d, d$problem), function(z) {
  z <- z[order(z$ratio), ]; x <- log10(z$ratio) * decade; out <- list(); k <- 1L
  left <- if (any(x < -0.02)) which(x < 0) else integer()   # faster than sparsenal: names on the left
  if (length(left)) { out[[1]] <- data.frame(z[1, ], name = paste(z$solver[left], collapse = ", "), hjust = 1); k <- max(left) + 1L }
  while (k <= nrow(z)) {
    j <- k
    while (j < nrow(z) && x[j + 1] - x[j] < wide(paste(z$solver[k:j], collapse = ", "))) j <- j + 1L
    out[[length(out) + 1L]] <- data.frame(z[j, ], name = paste(z$solver[k:j], collapse = ", "), hjust = 0); k <- j + 1L
  }
  do.call(rbind, out)
}))
secs <- function(x) ifelse(x < 0.0995, sprintf("%.3f", x), sprintf("%.2f", x))
fusion <- as.integer(rows$part) == 1L
rows$color <- ifelse(fusion, sn_family_colors[["fusion"]], ifelse(rows$problem == "groupmcp_wide", sn_family_colors[["mcp"]], sn_family_colors[["lasso"]]))
d$color <- rows$color[match(d$problem, rows$problem)]
heads <- aggregate(y ~ part, rows, max); heads$y <- heads$y + 0.95
rng <- c(0.022, 9000); top <- max(heads$y) + 1.15
at <- function(inches) rng[1] * 10^(-inches / decade)       # positions of the columns, left of the panel
far <- lab$ratio * 10^(wide(lab$name) / decade) > rng[2]      # no room on the right: names left of the group of points
if (any(far)) {
  left <- tapply(d$ratio, d$problem, min)
  lab$ratio[far] <- left[as.character(lab$problem[far])]
  lab$hjust[far] <- 1
}
fig <- ggplot(d, aes(ratio, y)) +
  geom_segment(data = rows, aes(x = rng[1], xend = rng[2], yend = y), colour = "grey92", linewidth = 0.4) +
  annotate("segment", x = 10^c(-1, 1:3), xend = 10^c(-1, 1:3), y = min(rows$y) - 0.6, yend = max(heads$y) + 0.4, colour = "grey92", linewidth = 0.4) +
  annotate("segment", x = 1, xend = 1, y = min(rows$y) - 0.6, yend = max(heads$y) + 0.4, colour = "grey30", linewidth = 0.6) +
  geom_segment(aes(x = 1, xend = ratio, yend = y, colour = color), linewidth = 0.6, alpha = 0.4) +
  geom_point(aes(colour = color), size = 2.7) +
  geom_label(data = lab, aes(label = name, hjust = hjust, x = ratio * ifelse(hjust == 1, 1 / 1.2, 1.2)), size = 3.4, colour = "grey15",
             fill = "white", border.colour = NA, label.padding = grid::unit(0.06, "lines")) +
  geom_text(data = heads, aes(x = at(3.55), label = part), hjust = 0, fontface = "bold", size = 3.9, colour = "grey10") +
  geom_text(data = rows, aes(x = at(3.45), label = label), hjust = 0, size = 3.7, colour = "grey15") +
  geom_text(data = rows, aes(x = at(2.02), label = size), hjust = 0, size = 3.4, colour = "grey40") +
  geom_text(data = rows, aes(x = at(0.08), label = secs(own)), hjust = 1, size = 3.5, colour = "grey15") +
  annotate("text", x = at(0.08), y = top, label = "sparsenal,\nseconds", hjust = 1, size = 3.4, lineheight = 0.9, colour = "grey15") +
  annotate("text", x = c(1 / 1.15, 1.15), y = top, label = c("other package\nfaster", "sparsenal\nfaster"), hjust = c(1, 0), size = 3.4, lineheight = 0.9, colour = "grey15") +
  scale_colour_identity() +
  scale_x_log10("Time of the other package divided by the time of sparsenal (log scale)", breaks = 10^(-1:3), labels = c("0.1", "1", "10", "100", "1,000"), expand = expansion(0)) +
  scale_y_continuous(NULL, breaks = NULL, expand = expansion(0)) +
  coord_cartesian(xlim = rng, ylim = c(min(rows$y) - 0.6, top + 0.7), clip = "off") + theme_sn(12.5) +
  theme(panel.grid = element_blank(), panel.border = element_blank(), axis.ticks.y = element_blank(), axis.text.x = element_text(size = 10.5),
        axis.title.x = element_text(size = 11), plot.margin = margin(2, 6, 4, 3.62 * 72))
ggsave(file.path("man", "figures", "README-structured-speed.png"), fig, width = 3.75 + decade * diff(log10(rng)), height = 7.2, dpi = 200, bg = "white")
print(d[order(-d$y, d$ratio), c("problem", "solver", "ratio")], digits = 3, row.names = FALSE)
