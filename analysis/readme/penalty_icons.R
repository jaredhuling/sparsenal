# Small pictures of the four kinds of structure in the penalty table of the
# README. Run from the package root:   Rscript analysis/readme/penalty_icons.R
# Transparent background, so they can be read on GitHub's light and dark pages.
source(file.path("vignettes", "_style.R"))
suppressPackageStartupMessages(library(ggplot2))
lasso <- sn_family_colors[["lasso"]]; fusion <- sn_family_colors[["fusion"]]; gray <- "#8C8C8C"
icon <- function(name, ...) {
  g <- ggplot() + geom_hline(yintercept = 0, colour = gray, linewidth = 0.5) + list(...) +
    coord_cartesian(xlim = c(0.3, 12.7), ylim = c(-1.25, 1.25), expand = FALSE) + theme_void() +
    theme(plot.background = element_rect(fill = "transparent", colour = NA))
  ggsave(file.path("man", "figures", paste0("README-icon-", name, ".png")), g, width = 1.5, height = 0.62, dpi = 300, bg = "transparent")
}
stems <- function(b) { d <- data.frame(x = seq_along(b), b = b, on = b != 0)
  list(geom_segment(data = d[d$on, ], aes(x, 0, xend = x, yend = b), colour = lasso, linewidth = 0.9),
       geom_point(data = d, aes(x, b), colour = ifelse(d$on, lasso, gray), size = ifelse(d$on, 1.5, 0.8))) }
steps <- function(b, col) { r <- rle(b); e <- cumsum(r$lengths); s <- e - r$lengths
  geom_segment(data = data.frame(s = s + 0.6, e = e + 0.4, v = r$values), aes(s, v, xend = e, yend = v), colour = col, linewidth = 1.3, lineend = "round") }
boxes <- annotate("rect", xmin = c(0.55, 4.55, 8.55), xmax = c(4.45, 8.45, 12.45), ymin = -1.15, ymax = 1.15, fill = NA, colour = gray, linewidth = 0.35, linetype = "22")
icon("single", stems(c(0, 0, 0.9, 0, 0, 0, -0.7, 0, 0, 0, 0.5, 0)))
icon("groups", boxes, stems(c(0.8, -0.5, 0.6, 0.9, 0, 0, 0, 0, -0.6, 0.4, -0.9, -0.5)))
icon("differences", steps(c(rep(-0.6, 4), rep(0.8, 5), rep(0.1, 3)), fusion))
icon("groupdiff", geom_vline(xintercept = c(4.5, 9.5), colour = gray, linewidth = 0.35, linetype = "22"),
     steps(c(rep(0.9, 4), rep(0.35, 5), rep(1, 3)), fusion), steps(c(rep(-0.9, 4), rep(-0.35, 5), rep(-0.75, 3)), "#8E3A8A"))
