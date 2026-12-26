# Thumbnail for the gallery card: the graph fused lasso fit at the thinning
# choice, with policy borders in black.
#   Rscript analysis/county/thumb.R
source(file.path("analysis", "_common.R"))
source(file.path("analysis", "county", "map.R"))
r <- read_results("county", "summary")
ddir <- file.path("vignettes", "articles", "data", "county")
d <- utils::read.csv(file.path(ddir, "county_change.csv"), colClasses = c(fips = "character"))
polys <- readRDS(file.path(ddir, "map_polygons.rds"))
grDevices::png(file.path("vignettes", "articles", "figures", "county-thumb.png"), width = 400, height = 250)
op <- graphics::par(mar = c(0.2, 0.2, 0.2, 0.2))
draw_county_map(r$theta$fused, d$fips, polys, lwd_policy = 1, state_lwd = 0.3)
graphics::par(op)
grDevices::dev.off()
