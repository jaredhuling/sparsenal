# Run from the package root with Rscript analysis/readme/speed_fig.R.
# The fusion study and the comparison at common accuracy use different designs,
# path lengths and stopping rules. Keep their data, axes and counts separate.
source("analysis/_common.R")
source("analysis/benchmark/scaling_plot.R")
suppressPackageStartupMessages(library(ggplot2))
blue <- "#07538B"
rust <- "#A44612"
ink <- "#193B4F"
strip <- "#E2EDF2"
panels_theme <- theme_minimal(base_size = 12) +
  theme(panel.grid = element_blank(),
        strip.text = element_text(face = "bold", size = 12, colour = ink, margin = margin(6, 0, 6, 0)),
        strip.background = element_rect(fill = strip, colour = NA),
        panel.spacing.x = grid::unit(13, "pt"), axis.text = element_text(colour = ink),
        axis.text.x = element_text(size = 10.5), axis.title = element_text(colour = ink, size = 11.5),
        axis.title.x = element_text(margin = margin(t = 7)),
        plot.margin = margin(4, 9, 4, 4))

# Gaussian fused lasso. The five sizes include the common p = 400 run from
# the study varying n. Never treat a time limit as a completed fit.
fu <- read_results("benchmark", "fused_n")
b <- graph_fusion_runs(fu)
sizes <- sort(unique(b$p))
# Break the line at any uncompleted run.
b$elapsed <- ifelse(b$finished, b$seconds, NA_real_)
elapsed_plot <- function(compact = FALSE) {
  ggplot(b, aes(p, elapsed, group = solver, colour = solver)) +
    geom_hline(yintercept = fu$cap, linetype = "dashed", colour = "#607583", linewidth = .45) +
    geom_line(aes(linetype = solver), linewidth = .82, na.rm = TRUE) +
    geom_point(aes(shape = solver), size = 2.9, na.rm = TRUE) +
    geom_segment(data = b[!b$finished, ], aes(xend = p, y = fu$cap, yend = 2600),
                 arrow = grid::arrow(length = grid::unit(4.5, "pt"), type = "closed"),
                 linewidth = .9, show.legend = FALSE) +
    scale_colour_manual(values = c(sparsenal = blue, genlasso = rust)) +
    scale_shape_manual(values = c(sparsenal = 16, genlasso = 17)) +
    scale_linetype_manual(values = c(sparsenal = "solid", genlasso = "longdash")) +
    scale_y_log10(breaks = c(.01, .1, 1, 10, 100, 600), labels = c("0.01", "0.1", "1", "10", "100", "600"),
                  limits = c(.004, 4600), expand = c(0, 0)) +
    scale_x_continuous(breaks = sizes, labels = format(sizes, trim = TRUE, big.mark = ","),
                       expand = expansion(add = c(175, 255))) +
    facet_wrap(~graph, nrow = if (compact) 3 else 1, axes = "all_x") +
    labs(x = "Number of predictors", y = "Seconds for 30 fits (log scale)", colour = NULL,
         shape = NULL, linetype = NULL, caption = "Arrows mark runs that were incomplete at 600 seconds.") +
    panels_theme +
    theme(panel.spacing.y = grid::unit(10, "pt"), panel.grid.major.y = element_line(colour = "#D6E1E7", linewidth = .32),
          axis.title.y = element_text(margin = margin(r = 8)), axis.text.y = element_text(size = 10.5),
          legend.position = "top", legend.key.width = grid::unit(30, "pt"),
          legend.text = element_text(colour = ink, face = "bold", size = 12),
          legend.margin = margin(0, 0, 0, 0),
          plot.caption = element_text(colour = "#435D6D", size = 10.9, hjust = .5, margin = margin(t = 6)))
}
save_plot <- function(name, plot, width, height) {
  ggsave(file.path("man", "figures", paste0("README-", name, ".png")), plot,
         width = width, height = height, dpi = 200, bg = "white")
}
save_plot("graph-fusion", elapsed_plot(), 9.9, 3.68)
save_plot("graph-fusion-small", elapsed_plot(TRUE), 4.75, 8.35)

# Each row follows one named package over every size. This gives, for example,
# all eight glmnet designs in each lasso comparison. The totals for 50 fits in the
# README instead select the fastest eligible alternative at each size.
scal <- read_results("benchmark", "scaling")
models <- c(tree = "Fused lasso, tree", grid = "Fused lasso, grid", map = "Fused lasso, map",
            image = "Image denoising", line = "Fused lasso, line", signal = "Signal denoising",
            lasso_gaussian = "Gaussian lasso",
            lasso_binomial = "Logistic lasso", group_gaussian = "Group lasso",
            mcp_gaussian = "Gaussian MCP", huber_lasso = "Huber lasso")
plain <- setdiff(names(models), c("tree", "grid", "map", "image", "line", "signal"))
m <- subset(scal$measures, key %in% plain & measure %in% c("default", "matched"))
stopifnot(!anyDuplicated(m[c("point", "measure", "solver")]), all(m$missing[m$reached] == 0))
m$ok <- with(m, reached & is.finite(seconds) & seconds > 0 & is.finite(kkt) & missing == 0)
m$elapsed <- ifelse(m$ok, m$seconds, NA_real_)
s <- subset(m, solver == "sparsenal", c(point, measure, elapsed))
names(s)[3] <- "seconds_s"
z <- merge(subset(m, solver != "sparsenal"), s, by = c("point", "measure"))
stopifnot(nrow(z) == sum(m$solver != "sparsenal"))
regular <- with(z, data.frame(key, panel = measure, n, p, solver, seconds_s, seconds_c = elapsed))

# The 30-fit study used only the default stopping rules. A fit that
# reached the time limit contributes to the count of sizes, never to a ratio.
g <- b[b$solver == "sparsenal", ]
other <- b[b$solver == "genlasso", ]
stopifnot(all(g$finished), identical(g$pattern, other$pattern), identical(g$p, other$p))
graph_rows <- data.frame(key = g$pattern, panel = "graph", n = g$n, p = g$p,
                         solver = "genlasso", seconds_s = g$seconds,
                         seconds_c = ifelse(other$finished, other$seconds, NA_real_))
other_rows <- function(kind) {
  z <- fusion_times(fu, kind)
  packages <- setdiff(names(z), c("p", "sparsenal"))
  do.call(rbind, lapply(packages, function(pkg) {
    data.frame(key = kind, panel = "graph", n = if (kind == "line") 3000 else z$p, p = z$p,
               solver = pkg, seconds_s = z$sparsenal, seconds_c = z[[pkg]])
  }))
}
d <- rbind(regular, graph_rows, other_rows("image"), other_rows("line"), other_rows("signal"))
d$ratio <- d$seconds_c / d$seconds_s
d$ok <- is.finite(d$ratio) & d$ratio > 0
d$index <- match(d$key, names(models))
stopifnot(!anyNA(d$index), !anyDuplicated(d[c("panel", "key", "solver", "n", "p")]))
# Use the same row order in both panels, with glmnet first for the lasso.
rows <- unique(d[c("key", "index", "solver")])
rows <- rows[order(rows$index, rows$solver != "glmnet", rows$solver), ]
rows$model <- unname(models[rows$key])
rows$id <- seq_len(nrow(rows))
d$id <- rows$id[match(paste(d$key, d$solver), paste(rows$key, rows$solver))]
a <- d[d$ok, ]
counts <- do.call(rbind, lapply(split(d, list(d$panel, d$id), drop = TRUE), function(q) {
  data.frame(panel = q$panel[1], id = q$id[1], total = nrow(q), pairs = sum(q$ok),
             median = median(q$ratio[q$ok]))
}))
stopifnot(!anyNA(d$id), sum(counts$pairs) == nrow(a))

# Draw on a common page, with a separate log axis for each comparison.
# This keeps the default ratios near 1 legible even when ratios in the
# common accuracy comparison exceed 1,000. All positions are in points.
ratio_plot <- function(compact = FALSE) {
  width <- if (compact) 440 else 770
  label_width <- if (compact) 142 else 182
  step <- if (compact) 26 else 21
  multiplier <- function(x) paste0(x, "\u00d7")
  bands <- labels <- lines <- points <- list()
  put_text <- function(x, y, text, align = 0, size = 10.8, face = "plain", colour = ink) {
    labels[[length(labels) + 1L]] <<- data.frame(x, y, text, align, size, face, colour)
  }
  shade <- function(l, r, top, bottom, colour) {
    bands[[length(bands) + 1L]] <<- data.frame(l, r, top, bottom, colour)
  }
  rule <- function(x, y, end, to, colour, weight) {
    lines[[length(lines) + 1L]] <<- data.frame(x, y, end, to, colour, weight)
  }
  section <- function(what, title, start) {
    rr <- rows[rows$id %in% counts$id[counts$panel %in% what], ]
    y <- start + 71 + step * (seq_len(nrow(rr)) - .5) +
      5 * (rr$index - min(rr$index))
    last <- max(y) + step / 2
    shade(2, width - 2, start, start + 22, strip)
    put_text(width / 2, start + 11, title, .5, if (compact) 11.6 else 12.6, "bold")
    for (i in unique(rr$index)) {
      at <- which(rr$index == i)
      if (match(i, unique(rr$index)) %% 2L == 1L)
        shade(2, width - 2, min(y[at]) - step / 2, max(y[at]) + step / 2, "#EDF3F6")
      lab <- rr$model[at[1]]
      if (compact) lab <- sub(" ([^ ]+)$", "\n\\1", lab)
      put_text(label_width - 67, mean(range(y[at])), lab, 1, if (compact) 10.4 else 11.6, "bold")
    }
    put_text(label_width - 8, y, rr$solver, 1, if (compact) 10.5 else 11.4)
    put_text(c(label_width - 67, label_width - 8), start + 54, c("Model/Penalty", "Package"),
             1, if (compact) 9.5 else 10.5, "bold")
    for (i in seq_along(what)) {
      k <- what[i]
      limits <- switch(k, graph = c(.12, 2900), default = c(.18, 23), matched = c(.54, 23000))
      ticks <- switch(k, graph = c(.25, .5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000),
                      default = c(.25, .5, 1, 2, 4, 8, 16), matched = 10^(0:4))
      if (compact && k == "graph") ticks <- c(.25, 1, 10, 100, 1000)
      x0 <- label_width + (i - 1) * (width - label_width) / length(what)
      end <- label_width + i * (width - label_width) / length(what)
      x1 <- end - 100
      xpos <- function(v) x0 + (x1 - x0) * log(v / limits[1]) / log(limits[2] / limits[1])
      h <- switch(k, graph = "Default stopping rules",
                  default = "Default stopping rules", matched = "Common accuracy criteria")
      put_text((x0 + end) / 2, start + 33, h, .5, 11.4, "bold", "#244F69")
      put_text(c(end - 74, end - 28), start + 54, c("Median\nratio", "Data sets\nused"), .5, 9.8, "bold")
      tick_labels <- multiplier(format(ticks, scientific = FALSE, trim = TRUE, big.mark = ",", drop0trailing = TRUE))
      put_text(xpos(ticks), start + 54, tick_labels, .5, 9.5, ifelse(ticks == 1, "bold", "plain"))
      rule(xpos(ticks), start + 68, xpos(ticks), last,
           ifelse(ticks == 1, "#41596C", "#D1DFE6"), ifelse(ticks == 1, .55, .27))
      if (i > 1) rule(x0, start + 25, x0, last, "#A9BBC7", .44)
      cc <- counts[counts$panel == k, ]
      yy <- y[match(cc$id, rr$id)]
      md <- ifelse(is.na(cc$median), "",
                   ifelse(cc$median >= 100, formatC(cc$median, big.mark = ",", digits = 0, format = "f"),
                          ifelse(cc$median >= 10, sprintf("%.1f", cc$median), sprintf("%.2f", cc$median))))
      put_text(end - 74, yy, ifelse(nzchar(md), multiplier(md), ""), .5, 10.6, "bold", ifelse(cc$median < 1 & cc$pairs > 0, rust, blue))
      put_text(end - 28, yy, paste0(cc$pairs, "/", cc$total), .5, 10.5)
      if (any(cc$pairs == 0))
        put_text((x0 + x1) / 2, yy[cc$pairs == 0], "None qualified", .5, 9.8, colour = "#4E6171")
      for (id in rr$id) {
        q <- a[a$id == id & a$panel == k, ]
        if (!nrow(q)) next
        q <- q[order(q$ratio), ]
        stopifnot(all(q$ratio > limits[1] & q$ratio < limits[2]))
        q$x <- xpos(q$ratio)
        # Deterministic vertical staggering keeps near-ties distinguishable.
        offset <- integer(nrow(q))
        for (j in seq_len(nrow(q))) {
          overlap <- which(seq_len(nrow(q)) < j & abs(q$x - q$x[j]) < 6.15)
          offset[j] <- min(setdiff(0:nrow(q), offset[overlap]))
        }
        dy <- min(6.1, (step - 4) / max(1, max(offset)))
        q$y <- y[match(id, rr$id)] + (offset - max(offset) / 2) * dy
        q$direction <- ifelse(abs(q$ratio - 1) < 1e-8, "tie", ifelse(q$ratio > 1, "sn", "other"))
        points[[length(points) + 1L]] <<- q
      }
    }
    last
  }
  # Keep the time ratio and the marker key visible above the first panel.
  put_text(width / 2, 11, "Computing time for each package / computing time for sparsenal", .5, if (compact) 11.7 else 13.2, "bold")
  put_text(width / 2, 28, "Orange triangles favor the other package. Blue circles favor sparsenal.", .5, 11.1)
  if (compact) {
    h <- section("default", "Regression, 50 fits per data set", 43)
    h <- section("matched", "Regression, 50 fits per data set", h + 11)
  } else {
    h <- section(c("default", "matched"), "Regression, 50 fits per data set", 43)
  }
  h <- section("graph", "Fused lasso and denoising, 30 fits per data set", h + 11)
  put_text(width / 2, h + 17, "1\u00d7 means equal time. At 2\u00d7 the other package took twice as long.", .5, 10.7)
  put_text(width / 2, h + 33, "Each row reports the median time ratio across data sets.", .5, 10.7)
  put_text(width / 2, h + 49, "Data sets used = number included / number studied.", .5, 10.7)
  put_text(width / 2, h + 65, "Both packages must finish all fits and meet the stated criteria.", .5, 10.7)
  height <- h + 78
  frame <- function(z) do.call(rbind, z)
  g <- ggplot() +
    geom_rect(data = frame(bands), aes(xmin = l, xmax = r, ymin = -bottom, ymax = -top, fill = colour)) +
    scale_fill_identity() +
    geom_segment(data = frame(lines), aes(x, -y, xend = end, yend = -to, colour = colour, linewidth = weight)) +
    scale_linewidth_identity() +
    geom_text(data = frame(labels),
              aes(x, -y, label = text, hjust = align, size = size, fontface = face, colour = colour),
              lineheight = .9, size.unit = "pt") +
    scale_colour_identity() + scale_size_identity() +
    geom_point(data = frame(points), aes(x, -y, shape = direction,
               colour = ifelse(direction == "sn", blue, ifelse(direction == "other", rust, "#455561"))),
               size = 1.95, stroke = .18, alpha = .96) +
    scale_shape_manual(values = c(sn = 16, other = 17, tie = 15), guide = "none") +
    coord_cartesian(xlim = c(0, width), ylim = c(-height, 0), expand = FALSE) +
    theme_void() + theme(plot.margin = margin(0, 0, 0, 0))
  list(plot = g, width = width / 72.27, height = height / 72.27,
       points = frame(points), labels = frame(labels))
}
for (compact in c(FALSE, TRUE)) {
  out <- ratio_plot(compact)
  save_plot(if (compact) "speed-small" else "speed", out$plot, out$width, out$height)
}
