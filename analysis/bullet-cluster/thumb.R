# Thumbnail for the gallery card: the Poisson total variation fit to the stack
# of all ten observations at the thinning choice of lambda (log brightness).
#   Rscript analysis/bullet-cluster/thumb.R
source(file.path("analysis", "_common.R"))
r <- read_results("bullet-cluster", "summary")
N <- r$meta$N
z <- matrix(r$stack$map_selected, N, N) / log(10)
z <- z[, 26:125]                                   # central 150 x 100 pixels for a wide card
lim <- stats::quantile(z, c(0.01, 0.999))
z <- pmin(pmax(z, lim[1]), lim[2])
grDevices::png(file.path("vignettes", "articles", "figures", "bullet-cluster-thumb.png"), width = 400, height = 267)
op <- graphics::par(mar = c(0, 0, 0, 0))
graphics::image(seq_len(N), seq_len(ncol(z)), z, col = grDevices::hcl.colors(256, "Inferno"),
                axes = FALSE, xlab = "", ylab = "", useRaster = TRUE, asp = 1)
graphics::par(op)
grDevices::dev.off()
