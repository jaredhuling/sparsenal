# Thumbnail for the gallery card: strain GM05296, chromosomes 10 and 11, with
# the generalized MCP fit at the thinning choice (tuned without the truth).
#   Rscript analysis/coriell/thumb.R
source(file.path("analysis", "_common.R"))
source(file.path("vignettes", "_style.R"))
z <- read_results("coriell", "fits")[["GM05296"]]
k <- which(z$chromosome %in% c(10, 11))
grDevices::png(file.path("vignettes", "articles", "figures", "coriell-thumb.png"),
               width = 400, height = 250)
op <- graphics::par(mar = c(0.5, 0.5, 0.5, 0.5))
plot(k, z$y[k], pch = 16, cex = 0.5, col = "#B0B0B0", axes = FALSE, xlab = "", ylab = "",
     ylim = c(-1.1, 0.9))
graphics::box(col = "#D0D0D0")
graphics::lines(k, z$mu[k], lwd = 1.5)
graphics::lines(k, z$methods$genmcp$beta$thin[k], col = sn_palette[["sparsenal-MCP"]], lwd = 2.5)
graphics::par(op)
grDevices::dev.off()
