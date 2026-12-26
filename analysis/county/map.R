# Map helper for the county study (article figures and thumbnail). Defines
# functions only; base graphics, no spatial packages needed.

# Sequential colors for the change in percentage points: darker is a larger
# fall in the uninsured rate. Breaks are fixed so that every map shares them.
county_breaks <- c(-Inf, -14, -11, -9, -7, -5, -3, 0, Inf)
county_colors <- grDevices::hcl.colors(length(county_breaks) - 1L, "YlGnBu", rev = FALSE)

# values: one number per county, in the order of fips. polys: the list read
# from map_polygons.rds. border: "type" draws policy borders (black, thick)
# and placebo borders (white, thin) over state outlines; "none" draws state
# outlines only.
draw_county_map <- function(values, fips, polys, border = c("type", "none"), lwd_policy = 1.6,
                            state_col = "#FFFFFF", state_lwd = 0.5, county_lwd = 0.05) {
  border <- match.arg(border)
  cp <- polys$county
  col <- county_colors[findInterval(values, county_breaks, left.open = TRUE)]
  # Outer rings only (ring key "polygon ring", ring 1 is the outer boundary),
  # drawn largest first so that a county enclosed by another stays visible.
  cp <- cp[sub("^.* ", "", cp$ring) == "1", ]
  rings <- split(cp[, c("x", "y")], factor(cp$ring, levels = unique(cp$ring)))
  ring_ids <- vapply(split(cp$id, factor(cp$ring, levels = unique(cp$ring))), `[`, "", 1L)
  area <- vapply(rings, function(r) abs(sum(r$x * c(r$y[-1], r$y[1]) - c(r$x[-1], r$x[1]) * r$y)) / 2, 0)
  o <- order(-area); rings <- rings[o]; ring_ids <- ring_ids[o]
  ring_col <- col[match(ring_ids, fips)]
  xy <- do.call(rbind, lapply(rings, function(r) rbind(r, c(NA, NA))))
  graphics::par(bg = "white")
  graphics::plot.new()
  graphics::plot.window(range(cp$x), range(cp$y), asp = 1)
  graphics::polygon(xy$x, xy$y, col = ring_col, border = ring_col, lwd = county_lwd)
  sp <- polys$state
  srings <- split(sp[, c("x", "y")], factor(sp$ring, levels = unique(sp$ring)))
  sxy <- do.call(rbind, lapply(srings, function(r) rbind(r, c(NA, NA))))
  graphics::polygon(sxy$x, sxy$y, col = NA, border = state_col, lwd = state_lwd)
  if (border == "type") {
    b <- polys$border[polys$border$type == "policy", ]
    for (l in split(b, b$line)) graphics::lines(l$x, l$y, col = "#000000", lwd = lwd_policy)
  }
  invisible(NULL)
}

county_legend <- function(x = "bottomleft", cex = 0.7, title = "Change (points)") {
  lab <- c("below -14", "-14 to -11", "-11 to -9", "-9 to -7", "-7 to -5", "-5 to -3", "-3 to 0", "above 0")
  graphics::legend(x, legend = lab, fill = county_colors, border = NA, bty = "n", cex = cex, title = title)
}

# The same map in ggplot2, for the article: values is a named list of
# per-county vectors (in the order of fips), one facet each, sharing the fixed
# breaks and colors above. Outer rings only, as in draw_county_map(); policy
# borders black, other state lines white.
county_map_gg <- function(values, fips, polys, lwd_policy = 0.5) {
  cp <- polys$county
  # Outer rings only; counties with holes (around enclaves such as Virginia's
  # independent cities) are drawn first so the enclaves stay visible.
  holed <- unique(cp$id[sub("^.* ", "", cp$ring) != "1"])
  cp <- cp[sub("^.* ", "", cp$ring) == "1", ]
  cp$ring <- factor(cp$ring, levels = unique(c(cp$ring[cp$id %in% holed], cp$ring)))
  lab <- c("below -14", "-14 to -11", "-11 to -9", "-9 to -7", "-7 to -5", "-5 to -3", "-3 to 0", "above 0")
  panels <- do.call(rbind, lapply(names(values), function(nm) {
    bin <- findInterval(values[[nm]], county_breaks, left.open = TRUE)
    data.frame(cp[, c("x", "y", "ring")], panel = nm,
               change = factor(lab[bin[match(cp$id, fips)]], levels = lab))
  }))
  panels$panel <- factor(panels$panel, levels = names(values))
  sp <- polys$state
  pb <- polys$border[polys$border$type == "policy", ]
  ggplot2::ggplot() +
    ggplot2::geom_polygon(ggplot2::aes(x, y, group = ring, fill = change), data = panels,
                          color = NA) +
    ggplot2::geom_polygon(ggplot2::aes(x, y, group = ring), data = sp, fill = NA,
                          color = "white", linewidth = 0.2) +
    ggplot2::geom_path(ggplot2::aes(x, y, group = line), data = pb, color = "black",
                       linewidth = lwd_policy) +
    ggplot2::scale_fill_manual("Change (points)", values = stats::setNames(county_colors, lab),
                               drop = FALSE) +
    ggplot2::facet_wrap(~panel, ncol = 1) +
    ggplot2::coord_equal() +
    ggplot2::theme_void(base_size = 11) +
    ggplot2::theme(legend.position = "right", strip.text = ggplot2::element_text(size = 11))
}

# Boundary segments shared by two counties, from the map outlines (columns id,
# id2, x, y, xend, yend). About 98 percent of the neighboring pairs have one;
# the others meet across water or at simplified corners and are not drawn.
county_shared_segments <- function(polys) {
  cp <- polys$county
  seg <- do.call(rbind, lapply(split(cp, cp$ring), function(r) {
    k <- nrow(r)
    data.frame(id = r$id[-k], x = r$x[-k], y = r$y[-k], xend = r$x[-1], yend = r$y[-1])
  }))
  a <- paste(seg$x, seg$y); b <- paste(seg$xend, seg$yend)
  key <- ifelse(a < b, paste(a, b), paste(b, a))
  o <- order(key); at <- which(key[o][-1] == key[o][-length(o)])
  s <- seg[o[at], ]; s$id2 <- seg$id[o[at + 1L]]
  s[s$id != s$id2, ]
}

# Fitted values over part of the map, side by side: one color per region, white
# outlines between regions (neighboring counties with different values), thin
# black state borders and thick black policy borders. states: the two-digit FIPS
# codes of the states that set the extent of the map.
county_regions_gg <- function(values, fips, polys, states, margin = 20) {
  cp <- polys$county
  z <- cp[substr(cp$id, 1, 2) %in% states, ]
  xlim <- range(z$x) + c(-margin, margin); ylim <- range(z$y) + c(-margin, margin)
  s <- county_shared_segments(polys)
  edges <- do.call(rbind, lapply(names(values), function(nm) {
    v <- values[[nm]]; j <- abs(v[match(s$id, fips)] - v[match(s$id2, fips)])
    data.frame(s[!is.na(j) & j > 1e-6, ], panel = nm)
  }))
  edges$panel <- factor(edges$panel, levels = names(values))
  p <- county_map_gg(values, fips, polys, lwd_policy = 1.1)
  p$layers[[1]] <- ggplot2::geom_polygon(ggplot2::aes(x, y, group = ring, fill = change, color = change),
                                         data = p$layers[[1]]$data, linewidth = 0.15)      # no gaps between counties
  p$layers[[2]] <- ggplot2::geom_polygon(ggplot2::aes(x, y, group = ring), data = polys$state, fill = NA,
                                         color = "black", linewidth = 0.2)
  p$layers <- append(p$layers, list(ggplot2::geom_segment(ggplot2::aes(x, y, xend = xend, yend = yend), data = edges,
                                                          color = "white", linewidth = 0.4)), after = 1)
  fill <- p$scales$get_scales("fill"); cols <- fill$palette(0)
  p$coordinates <- ggplot2::coord_equal(xlim = xlim, ylim = ylim, expand = FALSE)
  p + ggplot2::scale_color_manual(values = cols, guide = "none", drop = FALSE) +
    ggplot2::facet_wrap(~panel, nrow = 1) +
    ggplot2::guides(fill = ggplot2::guide_legend(nrow = 1)) +
    ggplot2::theme(legend.position = "bottom", legend.title = ggplot2::element_text(size = 10), legend.text = ggplot2::element_text(size = 9),
                   legend.key.size = ggplot2::unit(11, "pt"), panel.spacing = ggplot2::unit(10, "pt"),
                   strip.text = ggplot2::element_text(size = 12, margin = ggplot2::margin(b = 5)))
}
