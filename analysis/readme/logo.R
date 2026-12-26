# Package hex sticker: the name above a fused lasso fit through noisy points,
# one segment per color of the shared palette. The lettering marks three words:
# "sparse" starts thin and white, "arsenal" is slanted, and "nal" (the
# semismooth Newton augmented Lagrangian method) is bold and green. Weight and
# color change gradually from letter to letter.
#   Rscript analysis/readme/logo.R     (run from the package root)
# Writes man/figures/logo.png, which the README header and pkgdown use. Needs
# systemfonts and sysfonts, and an internet connection to fetch the font
# (Space Grotesk) from Google Fonts.
suppressPackageStartupMessages(library(grid))
source(file.path("analysis", "_common.R"))

navy <- "#0B1F33"; border <- "#2B6CB0"; grey <- "#8FA3B8"
seg_cols <- c("#5AA9F0", "#C657CD", "#2EC4A5", "#F2A93B")   # lighter versions of the palette for a dark ground

# ---- lettering ----
name <- strsplit("sparsenal", "")[[1]]
weight <- c(300, 300, 400, 400, 500, 600, 700, 700, 700)
green <- c(0, 0, 0, 0.16, 0.36, 0.62, 1, 1, 1)              # share of green in each letter
in_arsenal <- seq_along(name) > 2
cols <- rgb(colorRamp(c("#FFFFFF", seg_cols[3]))(green), maxColorValue = 255)

# sysfonts stores the font files in the session's temporary directory.
for (w in c(300, 400, 500, 600)) sysfonts::font_add_google("Space Grotesk", paste0("logo", w), regular.wt = w, bold.wt = 700)
files <- list.files(tempdir(), pattern = "[.]ttf$", full.names = TRUE)
info <- systemfonts::font_info(path = files)
label <- c("300" = "light", "400" = "normal", "500" = "medium", "600" = "semibold", "700" = "bold")
font_file <- function(w, italic) {
  hit <- files[info$weight == label[[as.character(w)]] & info$italic == italic]
  if (!length(hit)) stop("font weight ", w, " was not downloaded")
  hit[1]
}

em <- 1000
outline <- lapply(seq_along(name), function(i) {
  f <- font_file(weight[i], FALSE)
  g <- systemfonts::glyph_info(name[i], path = f, size = em)
  o <- systemfonts::glyph_outline(g$index, f, size = em, tolerance = 0.5)
  list(x = o$x + 0.2 * o$y * in_arsenal[i], y = o$y, id = o$contour, advance = g$x_advance)
})
start <- cumsum(c(0, head(vapply(outline, `[[`, 0, "advance"), -1)))
xr <- range(unlist(Map(function(o, s) o$x + s, outline, start)))

# ---- fused lasso picture ----
set.seed(make_seed("readme", "logo"))
x <- seq(1, 60, by = 1.5)
knots <- c(1, 15.5, 27.5, 45.5, 60); level <- c(0.2, 1.4, 0.7, 1.9)
y <- level[findInterval(x, knots, rightmost.closed = TRUE)] + rnorm(length(x), sd = 0.22)
px <- function(v) (v - 30.5) / 59 * 1.10
py <- function(v) -0.72 + v / 1.9 * 0.58

# ---- drawing, in units where the hexagon has radius 1.12 ----
out <- file.path("man", "figures", "logo.png")
width <- 2
png(out, width, width * 2.31 / 2, units = "in", res = 300, bg = "transparent")
pushViewport(viewport(xscale = c(-1, 1), yscale = c(-1.155, 1.155)))
hexagon <- function(r, fill) {
  a <- pi / 6 + (0:5) * pi / 3
  grid.polygon(r * cos(a), r * sin(a), default.units = "native", gp = gpar(fill = fill, col = NA))
}
hexagon(1.12, border)
hexagon(1.07, navy)
grid.points(px(x), py(y), pch = 16, size = unit(0.047, "native"), gp = gpar(col = grey, alpha = 0.45))
for (k in 1:3) grid.lines(px(knots[k + 1]), py(level[k + 0:1]), default.units = "native", gp = gpar(col = "white", alpha = 0.4, lwd = 1, lty = "22"))
for (k in 1:4) grid.lines(px(knots[k + 0:1]) + c(0.03, -0.03), py(level[k]), default.units = "native", gp = gpar(col = seg_cols[k], lwd = 5, lineend = "round"))
size <- 1.62 / diff(xr)
for (i in seq_along(name)) {
  o <- outline[[i]]
  grid.path((o$x + start[i] - mean(xr)) * size, o$y * size + 0.28, id = o$id, rule = "winding", default.units = "native", gp = gpar(fill = cols[i], col = NA))
}
invisible(dev.off())
cat("wrote", out, "\n")
