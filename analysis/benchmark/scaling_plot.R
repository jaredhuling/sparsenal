# Scaling figures for the matched-accuracy benchmark: time for a 50-point path
# against n or p, at the targets 1e-6 and 1e-4. Defines functions only; sourced
# by README.Rmd, analysis/readme/speed_fig.R and vignettes/articles/benchmark.Rmd, which
# also source vignettes/_style.R and load ggplot2.

# The scaling table with the panel, row, package and status columns the figures use,
# and the membership of each point in the n axis (p fixed) and the p axis (n fixed).
scaling_plot_data <- function(tb) {
  lab <- c(lasso_gaussian = "Lasso, Gaussian\nvs glmnet", lasso_binomial = "Lasso, binomial\nvs glmnet",
           group_gaussian = "Group lasso\nvs grpreg", mcp_gaussian = "MCP\nvs ncvreg",
           fused_regression = "Fused regression\nvs genlasso", fused_signal = "Fused signal\nvs genlasso",
           huber_lasso = "Huber lasso\nvs hqreg")
  tb$panel <- factor(lab[tb$key], levels = lab)
  tb$pkg <- ifelse(tb$solver == "sparsenal", "sparsenal", "other package")
  tb$status <- ifelse(tb$reached, "reached target",
                 ifelse(tb$n_higher_stationary > 0, "different local solution", "not reached (last setting tried)"))
  tb$status <- factor(tb$status, c("reached target", "not reached (last setting tried)", "different local solution"))
  tb$row <- factor(ifelse(tb$target == 1e-6, "Accuracy 1e-6\n(sparsenal default)", "Accuracy 1e-4"),
                   c("Accuracy 1e-6\n(sparsenal default)", "Accuracy 1e-4"))
  base_p <- c(lasso_gaussian = 1000, lasso_binomial = 1000, group_gaussian = 1000, mcp_gaussian = 1000,
              fused_regression = 500, huber_lasso = 1000)
  base_n <- c(lasso_gaussian = 1000, lasso_binomial = 1000, group_gaussian = 1000, mcp_gaussian = 1000,
              fused_regression = 3000, huber_lasso = 1000)
  tb$on_n <- tb$key == "fused_signal" | (tb$key %in% names(base_p) & tb$p == base_p[tb$key])
  tb$on_p <- tb$key %in% names(base_n) & tb$n == base_n[tb$key]
  tb
}

# One figure: rows are the two accuracy targets, panels the comparisons.
# all_packages = FALSE keeps sparsenal and each panel's original comparator
# (README); TRUE colors every package (benchmark article).
draw_scaling <- function(d, xvar, xlab, all_packages = FALSE) {
  prim <- c(lasso_gaussian = "glmnet", lasso_binomial = "glmnet", group_gaussian = "grpreg", mcp_gaussian = "ncvreg",
            fused_regression = "genlasso", fused_signal = "genlasso", huber_lasso = "hqreg")
  if (!all_packages) d <- d[d$solver == "sparsenal" | d$solver == prim[d$key], ]
  if (all_packages) d$pkg <- d$solver
  d$x <- d[[xvar]]
  d <- d[order(d$status != "reached target"), ]   # open and cross markers on top
  ggplot(d, aes(x, seconds, colour = pkg, group = solver)) +
    geom_line(linewidth = 0.6) +
    geom_point(aes(shape = status), size = 2, fill = "white", stroke = 0.8) +
    facet_grid(row ~ panel, scales = "free_x") +
    scale_x_log10(xlab, labels = function(b) format(b, big.mark = ",", scientific = FALSE, trim = TRUE),
                  guide = guide_axis(angle = 45)) +
    scale_y_log10("Seconds for a 50-point path (log scale)",
                  labels = function(b) format(b, scientific = FALSE, drop0trailing = TRUE, trim = TRUE)) +
    scale_colour_manual(NULL, values = if (all_packages) c(sparsenal = sn_family_colors[["lasso"]], sn_package_colors) else
                          c(sparsenal = sn_family_colors[["lasso"]], `other package` = "grey45")) +
    scale_shape_manual(NULL, values = c(`reached target` = 16, `not reached (last setting tried)` = 21,
                                        `different local solution` = 4), drop = FALSE) +
    theme_sn(9.5) + theme(strip.text.y = element_text(angle = 0, hjust = 0))
}

# Figures by accuracy measure (summarize_scaling.R, scal$measures): matched
# objective and KKT, objective alone, KKT alone, the default settings, and the
# 1e-4 target, with several packages per penalty.
scaling_labels <- c(lasso_gaussian = "Lasso", lasso_binomial = "Logistic lasso", group_gaussian = "Group lasso",
                    mcp_gaussian = "MCP", fused_regression = "Fused lasso\non a line",
                    fused_signal = "Fused lasso\nfor a signal", huber_lasso = "Huber lasso")
# Row labels of the measures (summarize_scaling.R) and of the 1e-4 target.
scaling_rows <- c(matched = "Primary criteria\nat 1e-6", objective = "Objective within 1e-6\n(KKT ignored)",
                  stationary = "KKT within 1e-6\n(objective ignored)", default = "Default settings",
                  loose = "Primary criteria\nat 1e-4")

# The membership of each point in the n axis (p fixed) and the p axis (n fixed).
scaling_axes <- function(tb) {
  base_p <- c(lasso_gaussian = 1000, lasso_binomial = 1000, group_gaussian = 1000, mcp_gaussian = 1000,
              fused_regression = 500, huber_lasso = 1000)
  base_n <- c(lasso_gaussian = 1000, lasso_binomial = 1000, group_gaussian = 1000, mcp_gaussian = 1000,
              fused_regression = 3000, huber_lasso = 1000)
  tb$on_n <- tb$key == "fused_signal" | (tb$key %in% names(base_p) & tb$p == base_p[tb$key])
  tb$on_p <- tb$key %in% names(base_n) & tb$n == base_n[tb$key]
  tb
}

# Long data for the figures from the scaling results (read_results("benchmark",
# "scaling")): one row per point, package and measure, with the columns
# key, n, p, solver, measure, seconds, reached, n_higher_stationary. measures
# are names of scaling_rows; "loose" is the 1e-4 row of scal$table.
# fastest = TRUE replaces the other packages at each point and measure by the
# fastest of them that met the measure (solver "fastest other package"); when
# none did, return an unavailable time and reached = FALSE. The times of
# unsuccessful attempts remain available in the individual package rows.
scaling_long <- function(scal, measures = c("matched", "objective"), fastest = FALSE) {
  ms <- scal$measures[scal$measures$measure %in% measures,
                      c("key", "n", "p", "solver", "measure", "seconds", "reached", "n_higher_stationary")]
  if ("loose" %in% measures) {
    t4 <- scal$table[scal$table$target == 1e-4, ]
    ms <- rbind(ms, data.frame(t4[, c("key", "n", "p", "solver")], measure = "loose",
                               t4[, c("seconds", "reached", "n_higher_stationary")]))
  }
  if (fastest) {
    o <- ms[ms$solver != "sparsenal", ]
    o <- do.call(rbind, lapply(split(o, interaction(o$key, o$n, o$p, o$measure, drop = TRUE)), function(z) {
      r <- z[z$reached, ]
      if (nrow(r)) { r <- r[which.min(r$seconds), ]; r$who <- r$solver }
      else { r <- z[1L, ]; r$who <- "none"; r$seconds <- NA_real_ }
      r$n_higher_stationary <- max(0L, z$n_higher_stationary, na.rm = TRUE)
      r$solver <- "fastest other package"; r }))
    s <- ms[ms$solver == "sparsenal", ]; s$who <- "sparsenal"
    ms <- rbind(s, o)
  }
  ms$row <- factor(scaling_rows[ms$measure], scaling_rows[intersect(names(scaling_rows), measures)])
  ms$panel <- factor(scaling_labels[ms$key], scaling_labels)
  ms$status <- ifelse(ms$reached, "reached target",
                 ifelse(ms$key == "mcp_gaussian" & ms$measure %in% c("matched", "objective", "loose") & ms$n_higher_stationary > 0,
                        "different local solution", "not reached (last setting tried)"))
  ms$status <- factor(ms$status, c("reached target", "not reached (last setting tried)", "different local solution"))
  scaling_axes(ms)
}

# Scaling figure of the benchmark article for the models in `keys`: the largest
# KKT residual at the default settings (top row, default paths that returned
# every lambda only; the dashed line marks 1e-6) and the seconds of each measure
# (scaling_long()), against n or p. Packages are told apart by the name next to
# each line, the point shape and the line type (sn_packages), never by color
# alone. White points missed the measure; a cross marks another local solution.
#   axis  "on_n" (p fixed) or "on_p" (n fixed)
draw_package_scaling <- function(scal, keys, axis, measures = c("matched", "objective", "loose")) {
  room <- if (length(keys) > 3) 1.05 else 0.72     # space for the names, as a fraction of the x range
  xvar <- sub("on_", "", axis); model <- function(k) factor(scaling_labels[k], scaling_labels[keys])
  tm <- scaling_long(scal, measures); tm <- tm[tm[[axis]] & tm$key %in% keys, ]
  dk <- scaling_axes(scal$measures[scal$measures$measure == "default", ])
  dk <- dk[dk[[axis]] & dk$key %in% keys & dk$missing %in% 0 & is.finite(dk$kkt), ]
  top <- "Largest KKT residual\nat default settings"; rows <- c(top, levels(tm$row))
  d <- rbind(data.frame(key = dk$key, x = dk[[xvar]], y = pmax(dk$kkt, 1e-16), solver = dk$solver, row = top, open = FALSE, cross = FALSE),
             data.frame(key = tm$key, x = tm[[xvar]], y = tm$seconds, solver = tm$solver, row = as.character(tm$row),
                        open = tm$status != "reached target", cross = tm$status == "different local solution"))
  d$panel <- model(d$key); d$row <- factor(d$row, rows); d$fill <- ifelse(d$open, "open", d$solver)
  # The last unsuccessful setting is a diagnostic observation. It should
  # never form an endpoint of a line giving time to the requested accuracy.
  d <- d[is.finite(d$y) & d$y > 0, ]
  d <- d[order(d$solver == "sparsenal", d$x), ]                       # sparsenal drawn last
  # name (and, with more than two packages, a small marker) at the right end of each line, moved apart where they would overlap
  # (gap: the height of a name as a fraction of the panel)
  lab <- do.call(rbind, lapply(split(d, d[c("panel", "row")], drop = TRUE), function(z) {
    all_y <- log10(d$y[(d$row == top) == (z$row[1] == top)]); gap <- 0.105 * diff(range(all_y))
    e <- do.call(rbind, lapply(split(z, z$solver), function(s) s[which.max(s$x), ])); e <- e[order(e$y), ]
    v <- w <- log10(e$y); lo <- min(all_y); hi <- max(all_y)
    if (length(v) > 1) for (it in 1:200) {
      for (k in 2:length(v)) if (v[k] - v[k - 1] < gap) { m <- (v[k] + v[k - 1]) / 2; v[k - 1] <- m - gap / 2; v[k] <- m + gap / 2 }
      v <- pmin(pmax(v, lo), hi)
    }
    r <- diff(log10(range(z$x)))
    e$xe <- e$x * 10^(0.045 * r); e$key_shown <- nrow(e) > 2
    e$xl <- max(z$x) * 10^(0.21 * r); e$xt <- max(z$x) * 10^((if (nrow(e) > 2) 0.24 else 0.07) * r); e$xmax <- max(z$x) * 10^(room * r); e$yl <- 10^v
    e }))
  used <- intersect(sn_packages$key, unique(d$solver))
  block <- function(part, first) {
    z <- d[(d$row == top) == first, ]; l <- lab[(lab$row == top) == first, ]
    g <- ggplot(z, aes(x, y, group = solver)) +
      (if (first) geom_hline(yintercept = 1e-6, linetype = "dashed", colour = "grey45", linewidth = 0.4)) +
      geom_segment(data = l[l$key_shown, ], aes(x = xe, xend = xl, y = y, yend = yl), colour = "grey60", linewidth = 0.3) +
      geom_line(data = transform(z, y = ifelse(open, NA_real_, y)),
                aes(colour = solver, linetype = solver, linewidth = solver), na.rm = TRUE) +
      geom_point(aes(colour = solver, shape = solver, fill = fill), size = 2.3, stroke = 0.8) +
      geom_point(data = z[z$cross, ], shape = 4, size = 1.6, stroke = 0.8, colour = "grey10") +
      geom_label(data = l, aes(x = xt, y = yl, label = solver, fontface = ifelse(solver == "sparsenal", "bold", "plain")),
                 hjust = 0, size = 3.3, colour = "grey10", fill = "white", border.colour = NA, label.padding = grid::unit(0.08, "lines")) +
      geom_point(data = l[l$key_shown, ], aes(x = xl, y = yl, colour = solver, shape = solver, fill = solver), size = 1.6, stroke = 0.6) +
      geom_blank(data = l, aes(x = xmax, y = y)) +
      facet_grid(row ~ panel, scales = "free_x") + sn_package_scales(used) +
      scale_x_log10(if (first) NULL else c(on_n = "Number of observations n (log scale)", on_p = "Number of predictors p (log scale)")[[axis]],
                    breaks = function(l) { b <- 10^(2:5) %o% c(1, 3); b <- sort(b); b[b >= l[1] & b <= 1.05 * l[1] * (l[2] / l[1])^(1.1 / (1 + room))] }, minor_breaks = NULL,
                    labels = if (first) NULL else function(b) format(b, big.mark = ",", scientific = FALSE, trim = TRUE),
                    guide = guide_axis(angle = 45)) +
      theme_sn(11) + theme(strip.text.y = element_text(angle = 0, hjust = 0), panel.grid.minor = element_blank())
    if (first) g + scale_y_log10("KKT residual (log scale)", breaks = 10^c(-12, -9, -6, -3, 0),
                                 labels = function(b) parse(text = sprintf("10^%d", round(log10(b))))) else
      g + scale_y_log10("Seconds for a 50-point path (log scale)", breaks = 10^(-3:3),
                        labels = function(b) format(b, scientific = FALSE, drop0trailing = TRUE, trim = TRUE)) +
        theme(strip.text.x = element_blank())
  }
  patchwork::wrap_plots(block(d, TRUE), block(d, FALSE), ncol = 1, heights = c(1, length(measures)))
}

# Ratio of the fastest other package's time to sparsenal's at each point, for
# the measures given (one row per point and measure); reached_o = FALSE when no
# other package met the measure. Only comparisons of complete paths have a ratio.
scaling_speedup <- function(scal, measures = c("matched", "objective")) {
  d <- scaling_long(scal, measures, fastest = TRUE)
  s <- d[d$solver == "sparsenal", c("key", "n", "p", "measure", "seconds", "reached")]
  o <- d[d$solver != "sparsenal", c("key", "n", "p", "measure", "seconds", "reached", "who")]
  m <- merge(s, o, by = c("key", "n", "p", "measure"), suffixes = c("_s", "_o"))
  stopifnot(nrow(m) == nrow(s), !any(duplicated(m[, c("key", "n", "p", "measure")])))
  m$speedup <- ifelse(m$reached_o & m$reached_s, m$seconds_o / m$seconds_s, NA_real_)
  m
}

# sparsenal against the fastest other package meeting a measure at each size:
# one row per point with sparsenal's time (seconds_s, reached_s, gap_s, kkt_s)
# and the fastest other package that met the measure (solver, seconds_c, gap_c,
# kkt_c; NA and reached_c = FALSE when none did), ratio = seconds_c / seconds_s.
# For "default" only the default paths that returned every lambda count.
# meas is a measure of scal$measures, or "loose" (the 1e-4 rows of scal$table).
scaling_fastest <- function(scal, meas) {
  d <- if (meas == "loose") {
    t4 <- scal$table[scal$table$target == 1e-4, ]
    data.frame(t4[, c("key", "n", "p", "solver", "seconds", "reached")], gap = NA_real_, kkt = t4$accuracy)
  } else scal$measures[scal$measures$measure == meas, c("key", "n", "p", "solver", "seconds", "reached", "gap", "kkt")]
  d$reached <- d$reached & is.finite(d$kkt) & is.finite(d$seconds) & d$seconds > 0
  if (meas == "default") {
    missing <- scal$measures$missing[scal$measures$measure == "default"]
    d$reached <- d$reached & missing %in% 0L
  }
  s <- d[d$solver == "sparsenal", c("key", "n", "p", "seconds", "reached", "gap", "kkt")]
  o <- d[d$solver != "sparsenal" & d$reached & is.finite(d$kkt), ]
  o <- o[order(o$seconds), ]
  o <- o[!duplicated(o[, c("key", "n", "p")]), c("key", "n", "p", "solver", "seconds", "gap", "kkt")]
  m <- merge(s, o, by = c("key", "n", "p"), all.x = TRUE, suffixes = c("_s", "_c"))
  names(m)[names(m) == "reached"] <- "reached_s"
  m$reached_c <- !is.na(m$solver)
  m$ratio <- ifelse(m$reached_s & m$reached_c, m$seconds_c / m$seconds_s, NA_real_)
  m[order(m$key, m$n, m$p), ]
}

# Speedup over the fastest other package on the lasso census designs
# (results/benchmark/census_path.rds, analysis/benchmark/census/summarize_path.R):
# one row per design and measure ("matched" or "objective"), with sparsenal's
# time, the fastest other package that met the measure (who, seconds_o), and
# reached_o = FALSE when none did; the ratio is then a lower bound, using the
# smallest over the packages of the time of the tightest setting each ran.
census_speedup <- function(tab, measures = c("matched", "objective")) {
  do.call(rbind, lapply(measures, function(m) {
    sec <- paste0(m, "_seconds"); rch <- paste0(m, "_reached")
    do.call(rbind, lapply(split(tab, tab$cell), function(z) {
      s <- z[z$solver == "sparsenal", ]; o <- z[z$solver != "sparsenal", ]
      r <- o[o[[rch]], ]
      if (nrow(r)) { r <- r[which.min(r[[sec]]), ]; who <- r$solver; so <- r[[sec]]; ok <- TRUE }
      else { who <- "none"; so <- min(o$tightest_seconds, na.rm = TRUE); ok <- FALSE }
      data.frame(cell = s$cell, family = s$family, design = s$design, n = s$n, p = s$p, measure = m,
                 seconds_s = s[[sec]], who = who, seconds_o = so, reached_o = ok, speedup = so / s[[sec]])
    }))
  }))
}
census_design_labels <- c(easy = "easy", corr = "correlated", wide = "wide", tall = "tall", large = "large",
                          sepa = "separable", sparse = "sparse x", tecator = "Tecator")
census_family_labels <- c(gaussian = "Gaussian", binomial = "Logistic", poisson = "Poisson")

# The README figure and table use the same slice of the 30-value graph study.
# Return every run, including fits stopped at the time limit. The article
# also uses the runs at other sample sizes.
graph_fusion_runs <- function(study) {
  graphs <- c(tree = "Binary tree", grid = "Square grid", map = "Nearest-neighbor map")
  sizes <- c(100, 400, 900, 1600, 2500)
  b <- subset(study$table, n == 3000 & pattern %in% names(graphs))
  stopifnot(study$lambdas == 30, study$cap == 600, setequal(b$p, sizes),
            setequal(b$solver, c("sparsenal", "genlasso")), setequal(b$pattern, names(graphs)),
            all(table(b$solver, b$pattern, b$p) == 1), !anyNA(b$finished),
            all(is.finite(b$seconds)), all(b$seconds > 0),
            all(b$seconds[!b$finished] >= study$cap), all(grepl("time limit", b$message[!b$finished])))
  b$graph <- factor(graphs[b$pattern], levels = unname(graphs))
  b$solver <- factor(b$solver, levels = c("sparsenal", "genlasso"))
  b[order(b$graph, b$p, b$solver), ]
}

# Other 30-value comparisons in the same study. Use all signal and image
# sizes and the same predictor counts as the tree, grid and map regressions.
# A time limit contributes to the denominator but never to a time ratio.
fusion_times <- function(study, kind) {
  stopifnot(kind %in% c("image", "signal", "line"))
  z <- study$table[study$table$pattern == kind, ]
  if (kind == "line") z <- z[z$n == 3000, ]
  sizes <- switch(kind, image = c(20, 30, 50, 70, 100, 200, 300)^2,
                  signal = c(1000, 3000, 10000, 30000, 1e5, 3e5, 1e6),
                  line = c(100, 400, 900, 1600, 2500))
  packages <- c("sparsenal", "genlasso", if (kind != "line") "flsa", if (kind != "image") "fusednet")
  stopifnot(study$lambdas == 30, study$cap == 600,
            setequal(z$solver, packages), setequal(z$p, sizes),
            kind == "line" || all(z$p == z$n), all(table(z$p, z$solver) == 1),
            !anyNA(z$finished), all(is.finite(z$seconds)), all(z$seconds > 0),
            all(z$seconds[!z$finished] >= study$cap), all(grepl("time limit", z$message[!z$finished])))
  z$seconds[!z$finished] <- NA_real_
  out <- data.frame(p = sizes)
  for (pkg in packages) {
    part <- z[z$solver == pkg, ]
    out[[pkg]] <- part$seconds[match(sizes, part$p)]
  }
  stopifnot(!anyNA(out$sparsenal))
  out
}

# Fused lasso on trees, grids and maps (fused_n.rds): genlasso's time over
# sparsenal's, one row per size; `finished` is FALSE where genlasso was stopped,
# so the ratio is a lower bound.
fused_ratio <- function(tab, patterns, other = "genlasso") {
  v <- c("pattern", "n", "p", "seconds", "finished")
  z <- merge(tab[tab$solver == "sparsenal" & tab$pattern %in% patterns, v], tab[tab$solver == other, v], by = v[1:3], suffixes = c("_s", "_o"))
  stopifnot(nrow(z) > 0, all(z$finished_s), !anyNA(z$seconds_o))
  data.frame(z[v[1:3]], seconds = z$seconds_s, ratio = z$seconds_o / z$seconds_s, finished = z$finished_o)
}
# Direct overlapping groups (overlap_matched.rds): vennLasso's time over
# sparsenal's at vennLasso's default tolerance, and at the first tolerance with
# an objective within 1e-6 of the smallest at every lambda.
overlap_ratio <- function(tab) do.call(rbind, lapply(split(tab, paste(tab$family, tab$n)), function(o) {
  own <- o$seconds[o$solver == "sparsenal"]; v <- o[o$solver == "vennLasso", ]; v <- v[order(-v$tol), ]; hit <- which(v$excess <= 1e-6)[1]
  stopifnot(!is.na(hit), v$tol[1] == 1e-5)
  data.frame(family = o$family[1], n = o$n[1], seconds = own, default_s = v$seconds[1], matched_s = v$seconds[hit],
             default = v$seconds[1] / own, matched = v$seconds[hit] / own)
}))
